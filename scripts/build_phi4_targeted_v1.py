"""Build a targeted Phi-4 training set while preserving the old split.

Copy this file into the V3 training bundle's scripts/ directory on Linux, or
run it from the transfer package with --bundle-root. The current complete
command is in reports/Phi4_targeted_refresh_handoff_step3_2026-11-30.md.

The additions and replacement files contain full SFT specs, not rendered ``messages`` rows.
The existing capped build must contain train_ids.jsonl, validation_ids.jsonl,
and removed_ids.jsonl; the script verifies their membership before writing.
Replacement IDs must either be in training or be documented in a removed-ID
file. Documented removed replacements are skipped and listed in the manifest.
New IDs must be absent from both splits.
Optional removal files contain IDs of old training examples to exclude. A row
may also name a retain_id with the same user questions; its removal is skipped
if that retained example was among the documented length removals. A full source-spec
file supplies question and pair_id metadata so paired examples cannot be split.
Existing validation files are copied byte-for-byte. This is an experimental build;
the script does not approve or change the review status of any candidate.
The optional --strip-redundant-restatements flag shortens only training answers
when a boilerplate sentence repeats the actual user question and the first
answer sentence already rejects the same action in full.
The optional --consolidate-repeated-wording flag moves repeated actions into
direct decisions or removes a role opening when the same action survives in
the answer. It uses source decision/type labels and affects training only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                rows.append(row)
    except FileNotFoundError as exc:
        raise ValueError(f"Missing input file: {path}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def checked_id(row: dict, source: Path, number: int) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{source}:{number}: missing or invalid id")
    return value


def load_ids(path: Path) -> list[str]:
    return [checked_id(row, path, number)
            for number, row in enumerate(load_jsonl(path), 1)]


def require_unique(ids: list[str], label: str) -> None:
    repeated = [item for item, count in Counter(ids).items() if count > 1]
    if repeated:
        raise ValueError(f"Duplicate IDs in {label}: {repeated[:12]}")


def select_applicable_overrides(override_ids: list[str], train_ids: list[str],
                                validation_ids: list[str], removed_ids: list[str]
                                ) -> tuple[list[str], list[str]]:
    """Apply training replacements, reporting only documented length removals as skips."""
    train_set, validation_set, removed_set = set(train_ids), set(validation_ids), set(removed_ids)
    applied, skipped = [], []
    for spec_id in override_ids:
        if spec_id in validation_set:
            raise ValueError(f"Override ID belongs to validation and cannot be changed: {spec_id}")
        if spec_id in train_set:
            applied.append(spec_id)
        elif spec_id in removed_set:
            skipped.append(spec_id)
        else:
            raise ValueError(f"Override ID is absent from base training and documented removals: {spec_id}")
    return applied, skipped


def select_applicable_removals(removal_requests: list[dict | str], train_ids: list[str],
                               validation_ids: list[str], removed_ids: list[str],
                               pair_source: list[dict]
                               ) -> tuple[list[str], list[str], list[str]]:
    """Remove known training IDs without splitting pairs or losing a retained copy."""
    train_set = set(train_ids)
    validation_set = set(validation_ids)
    length_removed_set = set(removed_ids)
    requests = [request if isinstance(request, dict) else {"id": request}
                for request in removal_requests]
    removal_ids = [checked_id(request, Path("removal requests"), number)
                   for number, request in enumerate(requests, 1)]
    require_unique(removal_ids, "removal requests")
    removal_set = set(removal_ids)
    source_by_id = {}
    pair_members: dict[str, set[str]] = {}
    for number, spec in enumerate(pair_source, 1):
        source_id = checked_id(spec, Path("pair source"), number)
        if source_id in source_by_id:
            raise ValueError(f"Duplicate ID in pair source: {source_id}")
        source_by_id[source_id] = spec
        pair_id = spec.get("pair_id")
        if pair_id is not None:
            if not isinstance(pair_id, str) or not pair_id.strip() or pair_id != pair_id.strip():
                raise ValueError(f"Invalid pair_id in pair source: {source_id}")
            pair_members.setdefault(pair_id, set()).add(source_id)

    def question_sequence(spec_id: str) -> tuple[str, ...]:
        turns = source_by_id[spec_id].get("turns")
        if not isinstance(turns, list):
            raise ValueError(f"Missing turns in pair source for {spec_id}")
        questions = []
        for turn in turns:
            if not isinstance(turn, dict):
                raise ValueError(f"Invalid turn in pair source for {spec_id}")
            if turn.get("role") == "user":
                content = turn.get("content")
                if not isinstance(content, str) or not normalize_question(content):
                    raise ValueError(f"Invalid user question in pair source for {spec_id}")
                questions.append(normalize_question(content))
        if not questions:
            raise ValueError(f"No user questions in pair source for {spec_id}")
        return tuple(questions)

    applied, skipped_length, skipped_missing_retained = [], [], []
    for request, spec_id in zip(requests, removal_ids):
        if spec_id in validation_set:
            raise ValueError(f"Removal ID belongs to validation and cannot be changed: {spec_id}")
        retain_id = request.get("retain_id")
        if "retain_id" in request:
            if not isinstance(retain_id, str) or not retain_id.strip() or retain_id != retain_id.strip():
                raise ValueError(f"Invalid retain_id for removal {spec_id}")
            if spec_id not in source_by_id or retain_id not in source_by_id:
                raise ValueError(f"Removal {spec_id} or retain_id {retain_id} is absent from pair source")
            if retain_id in removal_set:
                raise ValueError(f"retain_id {retain_id} is also requested for removal")
            if retain_id in validation_set:
                raise ValueError(f"retain_id belongs to validation: {retain_id}")
            if question_sequence(spec_id) != question_sequence(retain_id):
                raise ValueError(f"Removal {spec_id} and retain_id {retain_id} have different user questions")
            if retain_id not in train_set and retain_id not in length_removed_set:
                raise ValueError(f"retain_id {retain_id} is absent from base training and documented removals")
        if spec_id in train_set:
            if spec_id not in source_by_id:
                raise ValueError(f"Removal ID is absent from pair source: {spec_id}")
            if retain_id in length_removed_set:
                skipped_missing_retained.append(spec_id)
            else:
                applied.append(spec_id)
        elif spec_id in length_removed_set:
            skipped_length.append(spec_id)
        else:
            raise ValueError(f"Removal ID is absent from base training and documented removals: {spec_id}")
    applied_set = set(applied)
    for spec_id in applied:
        pair_id = source_by_id[spec_id].get("pair_id")
        if pair_id is None:
            continue
        remaining_partner_ids = (pair_members[pair_id] & train_set) - applied_set
        if remaining_partner_ids:
            raise ValueError(f"Removing {spec_id} would split training pair {pair_id}; "
                             f"also remove {sorted(remaining_partner_ids)}")
    return applied, skipped_length, skipped_missing_retained


def normalize_question(value: str) -> str:
    """Normalize casing, spacing and punctuation for exact-question leakage checks."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))


def user_questions(messages: list[dict]) -> list[str]:
    questions = []
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "")
            if "</retrieved_context>" in content:
                content = content.rsplit("</retrieved_context>", 1)[1]
            questions.append(normalize_question(content))
    return questions


RESTATEMENT_RE = re.compile(
    r"(?P<gap>(?<=\.)\s+|(?<=[!?])\s+)"
    r"(?P<sentence>The problematic alternative in the (?P<setting>[^.!?\r\n]+?)"
    r" would be to (?P<action>[^.!?\r\n]+)\.)(?=\s|$)"
)
# Keep negations and qualifiers: dropping a sentence that introduces one could
# silently change the intended decision, even if its other words appear above.
RESTATEMENT_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "has", "have", "in", "into", "is",
    "it", "of", "on", "or", "our", "should", "that", "the", "their", "there",
    "these", "this", "those", "to", "was", "we", "were", "will", "with",
    "would", "you", "your", "problematic", "alternative",
}


def strip_redundant_restatement(row: dict, spec_id: str) -> tuple[dict, int]:
    """Remove one safe question restatement from a single-turn training answer.

    The surrounding answer must retain a substantial cited prefix and suffix.
    The first answer sentence must already say "Reject the proposal to [same
    action]." A sentence that uniquely names part of the rejected action is
    retained. Extra setting words must occur in the surviving next step.
    Valid multi-turn rows and other sentence shapes are left intact.
    """
    messages = check_messages(row, f"training:{spec_id}")
    assistant_messages = [item for item in messages if item["role"] == "assistant"]
    if not any("The problematic alternative in the " in item["content"]
               for item in assistant_messages):
        return row, 0
    roles = [item["role"] for item in messages]
    first_turn = next(index for index, role in enumerate(roles) if role != "system")
    non_system_roles = roles[first_turn:]
    if non_system_roles[0] != "user" or "system" in non_system_roles or \
            any(left == right for left, right in
                                           zip(non_system_roles, non_system_roles[1:])):
        raise ValueError(f"training:{spec_id}: unexpected assistant message structure")
    if non_system_roles != ["user", "assistant"]:
        return row, 0
    content = assistant_messages[0]["content"]
    user_content = next(item["content"] for item in messages if item["role"] == "user")
    if "</retrieved_context>" in user_content:
        user_content = user_content.rsplit("</retrieved_context>", 1)[1]
    question_words = set(normalize_question(user_content).split())
    candidates = list(RESTATEMENT_RE.finditer(content))
    if len(candidates) != 1:
        return row, 0
    match = candidates[0]
    sentence = match.group("sentence")
    prefix = content[:match.start("gap")].rstrip()
    suffix = content[match.end("sentence"):].lstrip()
    if len(prefix) < 80 or len(suffix) < 40:
        return row, 0
    if not re.search(r"\[[A-Za-z0-9][A-Za-z0-9._-]*\]", prefix):
        return row, 0
    if re.search(r"\[[^\]]+\]", sentence):
        return row, 0
    meaningful_words = set(normalize_question(sentence).split()) - RESTATEMENT_FUNCTION_WORDS
    normalized_action = normalize_question(match.group("action"))
    action_words = set(normalized_action.split()) - \
        RESTATEMENT_FUNCTION_WORDS
    remaining_words = set(normalize_question(prefix + " " + suffix).split())
    # A repeated proposal can still be the only place where the answer names
    # the rejected action. Retain it unless every meaningful action word is
    # already present elsewhere in the answer. No synonym guess is made here.
    if len(meaningful_words) < 3 or len(action_words) < 2 or \
            not action_words <= remaining_words:
        return row, 0
    first_answer_sentence = re.split(r"(?<=[.!?])\s+", prefix, maxsplit=1)[0]
    if normalize_question(first_answer_sentence) != "reject the proposal to " + normalized_action:
        return row, 0
    if not meaningful_words <= question_words:
        # Some generated rows add only a setting label (e.g. "customer
        # walkthrough") that is repeated in the surviving next-step sentence.
        # The full rejected action must already be in the question and opening;
        # otherwise this sentence can be the only place specifying the risk.
        normalized_question = normalize_question(user_content)
        normalized_setting = normalize_question(match.group("setting"))
        normalized_suffix = normalize_question(suffix)
        missing_words = meaningful_words - question_words
        suffix_words = set(normalized_suffix.split())
        if not normalized_action or \
                f" {normalized_action} " not in f" {normalized_question} " or \
                not normalized_setting or \
                f" {normalized_setting} " not in f" {normalized_suffix} " or \
                not missing_words <= suffix_words:
            return row, 0
    cleaned_content = prefix + " " + suffix
    cleaned_messages = [dict(item) for item in messages]
    cleaned_messages[-1]["content"] = cleaned_content
    return {**row, "messages": cleaned_messages}, len(content) - len(cleaned_content)


APPROVAL_COMMITMENT_RE = re.compile(
    r"(?P<gap>\s+)(?P<sentence>The important commitment in this case is to "
    r"(?P<action>[^.!?\r\n]+)\.)(?=\s|$)"
)
APPROVAL_OPEN_ACCEPT_RE = re.compile(
    r"^Accept this design for (?P<topic>[^.!?\r\n]+) as described\.\s+"
)
APPROVAL_OPEN_PROCEED_RE = re.compile(
    r"^The team can proceed with the stated approach to (?P<topic>[^.!?\r\n]+)\.\s+"
)
REJECT_OPEN_REVISION_RE = re.compile(
    r"^I would send the proposed approach to (?P<topic>[^.!?\r\n]+) back for revision\.\s+"
)
REJECT_OPEN_SCOPE_RE = re.compile(
    r"^Keep this version of the (?P<topic>[^.!?\r\n]+) proposal out of the accepted scope\.\s+"
)
ROLE_OPEN_RE = re.compile(
    r"^The distinction is clearest if you (?P<action>[^.!?\r\n\[\]\"']+)\.\s+"
)
ROLE_LATER_RE = re.compile(
    r"(?<=\.)\s+For the (?P<setting>[^.!?\r\n]+?), "
    r"(?P<action>[^.!?\r\n]+)\.(?=\s|$)"
)
CITATION_RE = re.compile(r"\[[A-Za-z0-9][A-Za-z0-9._-]*\]")


def consolidate_repeated_wording(row: dict, spec_id: str, spec: dict
                                 ) -> tuple[dict, int, str | None]:
    """Move a repeated action up front or remove an identical role opening.

    The checks use exact source labels and sentence shapes. All other answer
    patterns, including conditional decisions, are left untouched.
    """
    messages = check_messages(row, f"training:{spec_id}")
    content = messages[-1]["content"]
    decision = spec.get("decision_class")
    example_type = spec.get("type")
    replacement = None
    kind = None

    if decision == "reject" and example_type in {
            "grounded", "contrastive", "pressure", "role"} and \
            "The problematic alternative in the " in content:
        matches = list(RESTATEMENT_RE.finditer(content))
        opening = REJECT_OPEN_REVISION_RE.match(content) or \
            REJECT_OPEN_SCOPE_RE.match(content)
        roles = [item["role"] for item in messages if item["role"] != "system"]
        if roles == ["user", "assistant"] and len(matches) == 1 and opening:
            match = matches[0]
            middle = content[opening.end():match.start("gap")]
            suffix = content[match.end("sentence"):].lstrip()
            action = match.group("action")
            normalized_action = normalize_question(action)
            normalized_setting = normalize_question(match.group("setting"))
            normalized_suffix = normalize_question(suffix)
            normalized_topic = normalize_question(opening.group("topic"))
            user_content = next(item["content"] for item in messages
                                if item["role"] == "user")
            if "</retrieved_context>" in user_content:
                user_content = user_content.rsplit("</retrieved_context>", 1)[1]
            normalized_user = normalize_question(user_content)
            normalized_remaining = normalize_question(middle + " " + suffix)
            if len(middle) >= 60 and len(suffix) >= 40 and \
                    CITATION_RE.search(middle) and \
                    not CITATION_RE.search(match.group("sentence")) and \
                    not re.search(r"[\[\]<>\r\n]", action) and \
                    len(normalized_action.split()) >= 3 and \
                    f" {normalized_action} " in f" {normalized_user} " and \
                    normalized_setting and \
                    f" {normalized_setting} " in f" {normalized_suffix} " and \
                    normalized_topic and \
                    (f" {normalized_topic} " in f" {normalized_user} " or
                     f" {normalized_topic} " in f" {normalized_remaining} "):
                replacement = f"Reject the proposal to {action}. " + middle + " " + suffix
                kind = "reject_restatement"

    elif decision == "approve" and example_type in {
            "grounded", "contrastive", "approval", "role", "multiturn"} and \
            "The important commitment in this case is to " in content:
        matches = list(APPROVAL_COMMITMENT_RE.finditer(content))
        opening = APPROVAL_OPEN_ACCEPT_RE.match(content) or \
            APPROVAL_OPEN_PROCEED_RE.match(content)
        if len(matches) == 1 and opening:
            match = matches[0]
            middle = content[opening.end():match.start("gap")]
            suffix = content[match.end("sentence"):].lstrip()
            action = match.group("action")
            last_user = next((item["content"] for item in reversed(messages)
                              if item["role"] == "user"), "")
            if "</retrieved_context>" in last_user:
                last_user = last_user.rsplit("</retrieved_context>", 1)[1]
            normalized_user = normalize_question(last_user)
            normalized_action = normalize_question(action)
            topic = normalize_question(opening.group("topic"))
            if middle and len(middle) >= 60 and len(suffix) >= 40 and \
                    suffix.startswith("For ") and \
                    CITATION_RE.search(middle) and \
                    not CITATION_RE.search(match.group("sentence")) and \
                    not re.search(r"[\[\]<>\r\n]", action) and \
                    len(normalized_action.split()) >= 3 and \
                    f" {normalized_action} " in f" {normalized_user} " and \
                    topic and f" {topic} " in f" {normalized_user} ":
                if opening.re is APPROVAL_OPEN_ACCEPT_RE:
                    new_opening = f"Approve the proposal to {action}."
                else:
                    new_opening = f"The team can {action}."
                replacement = new_opening + " " + middle + " " + suffix
                kind = "approval_commitment"

    elif decision == "explain" and example_type == "role" and \
            "The distinction is clearest if you " in content:
        roles = [item["role"] for item in messages if item["role"] != "system"]
        opening = ROLE_OPEN_RE.match(content)
        if roles == ["user", "assistant"] and opening:
            action = normalize_question(opening.group("action"))
            remainder = content[opening.end():]
            later = [match for match in ROLE_LATER_RE.finditer(remainder)
                     if normalize_question(match.group("action")) == action]
            if len(action.split()) >= 3 and len(remainder) >= 120 and \
                    not CITATION_RE.search(opening.group(0)) and \
                    CITATION_RE.search(remainder) and len(later) == 1 and \
                    len(remainder[:later[0].start()]) >= 60:
                replacement = remainder
                kind = "role_opening"

    if replacement is None or len(replacement) >= len(content) or \
            CITATION_RE.findall(replacement) != CITATION_RE.findall(content):
        return row, 0, None
    cleaned_messages = [dict(item) for item in messages]
    cleaned_messages[-1]["content"] = replacement
    return {**row, "messages": cleaned_messages}, len(content) - len(replacement), kind


def check_messages(row: dict, label: str) -> list[dict]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{label}: expected nonempty messages list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {
                "system", "user", "assistant"} or not isinstance(message.get("content"), str):
            raise ValueError(f"{label}: invalid chat message")
    if not any(message["role"] == "user" for message in messages):
        raise ValueError(f"{label}: no user message")
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"{label}: final message must be assistant")
    return messages


def check_spec(spec: dict, source: Path, number: int, corpus: dict) -> str:
    spec_id = checked_id(spec, source, number)
    rule_ids = spec.get("rule_ids")
    if not isinstance(rule_ids, list) or not rule_ids or \
            any(not isinstance(item, str) or not item for item in rule_ids):
        raise ValueError(f"{source}:{number} ({spec_id}): missing rule_ids")
    if not isinstance(spec.get("type"), str) or not spec["type"]:
        raise ValueError(f"{source}:{number} ({spec_id}): missing type")
    if spec.get("decision_class") not in {
            "reject", "approve", "explain", "conditional", "needs_info", "escalate"}:
        raise ValueError(f"{source}:{number} ({spec_id}): invalid decision_class")
    if spec.get("review_status") != "candidate":
        raise ValueError(f"{source}:{number} ({spec_id}): expected review_status 'candidate' "
                         "for this experimental build")
    for name in ("context_ids", "distractor_ids"):
        if name not in spec:
            raise ValueError(f"{source}:{number} ({spec_id}): missing {name}")
        ids = spec.get(name, [])
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ValueError(f"{source}:{number} ({spec_id}): {name} must be a list of IDs")
        require_unique(ids, f"{source}:{number} {name}")
        unknown = [item for item in ids if item not in corpus]
        if unknown:
            raise ValueError(f"{source}:{number} ({spec_id}): unknown {name}: {unknown}")
    supplied = set(spec.get("context_ids", []) + spec.get("distractor_ids", []))
    turns = spec.get("turns")
    if not isinstance(turns, list) or len(turns) < 2:
        raise ValueError(f"{source}:{number} ({spec_id}): expected user/assistant turns")
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"} \
                or not isinstance(turn.get("content"), str) or not turn["content"].strip():
            raise ValueError(f"{source}:{number} ({spec_id}): invalid turn")
    if turns[0]["role"] != "user" or turns[-1]["role"] != "assistant":
        raise ValueError(f"{source}:{number} ({spec_id}): turns must start with user and end with assistant")
    for previous, current in zip(turns, turns[1:]):
        if previous["role"] == current["role"]:
            raise ValueError(f"{source}:{number} ({spec_id}): consecutive {current['role']} turns")
    for turn in turns:
        if turn["role"] == "assistant":
            cited = set(re.findall(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]", turn["content"]))
            unavailable = sorted(cited - supplied)
            if unavailable:
                raise ValueError(f"{source}:{number} ({spec_id}): citations outside supplied context: "
                                 f"{unavailable}")
    variant = spec.get("system_variant", 0)
    if variant is not None and (not isinstance(variant, int) or isinstance(variant, bool)):
        raise ValueError(f"{source}:{number} ({spec_id}): invalid system_variant")
    return spec_id


def check_no_question_leak(rows: list[dict], ids: list[str], heldout: set[str],
                           label: str, target_label: str) -> None:
    for row, spec_id in zip(rows, ids):
        questions = user_questions(check_messages(row, f"{label}:{spec_id}"))
        for question in questions:
            # A leading retrieved-context block or a short preface cannot hide an
            # otherwise verbatim evaluation question in a training example.
            if any(question == target or (len(target) >= 40 and
                                          f" {target} " in f" {question} ")
                   for target in heldout):
                raise ValueError(f"{target_label} question copied into {label}: {spec_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle-root", default=None,
                        help="V3 bundle root; defaults to parent of this script's scripts/ folder")
    parser.add_argument("--model", required=True, help="Pinned local Phi-4 tokenizer/model path")
    parser.add_argument("--base-build", default="data/build/combined_unreviewed_cap1200")
    parser.add_argument("--new-specs", "--additions", dest="additions", action="append", required=True,
                        help="JSONL of new full SFT specs added only to training; repeat for multiple files")
    parser.add_argument("--replacements", "--overrides", dest="overrides", action="append", default=[],
                        help="Optional JSONL of full SFT specs replacing training IDs; repeat for multiple files")
    parser.add_argument("--remove-specs", action="append", default=[],
                        help="Optional JSONL of existing training IDs to remove; repeat for multiple files")
    parser.add_argument("--pair-source", default=None,
                        help="Full source-spec JSONL with pair_id metadata; required with --remove-specs")
    parser.add_argument("--eval", default="eval/eval_core.jsonl", help="Held-out 41-question evaluation JSONL")
    parser.add_argument("--extra-eval", action="append", default=[],
                        help="Additional held-out evaluation JSONL; repeat for multiple files")
    parser.add_argument("--corpus", default="corpus/chunks.jsonl")
    parser.add_argument("--output", required=True, help="New build directory; must not already exist")
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--strip-redundant-restatements", action="store_true",
                        help="Remove safe question restatements from training answers only")
    parser.add_argument("--consolidate-repeated-wording", action="store_true",
                        help="Shorten guarded reject, approval, and role answer patterns in training")
    parser.add_argument("--expected-base-train-rows", type=int, default=1528)
    parser.add_argument("--expected-base-validation-rows", type=int, default=66)
    parser.add_argument("--expected-base-max-tokens", type=int, default=1197)
    args = parser.parse_args()

    if not 1 <= args.max_tokens <= 1200:
        parser.error("--max-tokens must be between 1 and the measured 1200-token cap")
    root = resolve(Path.cwd(), args.bundle_root) if args.bundle_root else Path(__file__).resolve().parents[1]
    common_path = root / "scripts" / "common.py"
    if not common_path.is_file():
        parser.error(f"V3 bundle helper missing: {common_path}. Copy this script into the bundle's scripts/ "
                     "directory or provide --bundle-root.")
    sys.path.insert(0, str(common_path.parent))
    from common import encode, load_corpus, sft_messages  # pylint: disable=import-outside-toplevel

    base = resolve(root, args.base_build)
    output = resolve(root, args.output)
    eval_path = resolve(root, args.eval)
    extra_eval_paths = [resolve(root, item) for item in args.extra_eval]
    heldout_paths = [eval_path] + extra_eval_paths
    if len(heldout_paths) != len(set(heldout_paths)):
        raise ValueError("The same evaluation file was supplied more than once")
    corpus_path = resolve(root, args.corpus)
    override_paths = [resolve(root, item) for item in args.overrides]
    if len(override_paths) != len(set(override_paths)):
        raise ValueError("The same replacement file was supplied more than once")
    addition_paths = [resolve(root, item) for item in args.additions]
    if len(addition_paths) != len(set(addition_paths)):
        raise ValueError("The same addition file was supplied more than once")
    removal_paths = [resolve(root, item) for item in args.remove_specs]
    if len(removal_paths) != len(set(removal_paths)):
        raise ValueError("The same removal file was supplied more than once")
    if removal_paths and not args.pair_source:
        raise ValueError("--pair-source is required when --remove-specs is supplied")
    if args.consolidate_repeated_wording and not args.pair_source:
        raise ValueError("--pair-source is required with --consolidate-repeated-wording")
    if args.pair_source and not removal_paths:
        raise ValueError("--pair-source requires at least one --remove-specs file")
    pair_source_path = resolve(root, args.pair_source) if args.pair_source else None
    model_path = resolve(root, args.model)
    if output.exists() or base in output.parents:
        raise ValueError(f"Output must be a new directory outside the base build: {output}")
    if not model_path.is_dir():
        raise ValueError(f"Pinned local Phi-4 model/tokenizer directory is missing: {model_path}")

    train_path = base / "train.jsonl"
    train_ids_path = base / "train_ids.jsonl"
    removed_ids_path = base / "removed_ids.jsonl"
    validation_path = base / "validation.jsonl"
    validation_ids_path = base / "validation_ids.jsonl"
    train = load_jsonl(train_path)
    train_ids = load_ids(train_ids_path)
    removed_ids = load_ids(removed_ids_path)
    prior_removed_ids_path = base / "prior_removed_ids.jsonl"
    prior_removed_ids = load_ids(prior_removed_ids_path) if prior_removed_ids_path.is_file() else []
    validation = load_jsonl(validation_path)
    validation_ids = load_ids(validation_ids_path)
    if len(train) != len(train_ids) or len(validation) != len(validation_ids):
        raise ValueError("Base build messages and ID files do not have matching row counts")
    if not train or not validation:
        raise ValueError("Base build must contain both training and validation rows")
    if len(train) != args.expected_base_train_rows or len(validation) != args.expected_base_validation_rows:
        raise ValueError(f"Unexpected base build counts: train={len(train)}, validation={len(validation)}; "
                         f"expected {args.expected_base_train_rows}/{args.expected_base_validation_rows}")
    require_unique(train_ids + validation_ids, "combined base train/validation")
    require_unique(removed_ids + prior_removed_ids, "base removed IDs")
    if set(removed_ids + prior_removed_ids) & set(train_ids + validation_ids):
        raise ValueError("Removed IDs overlap the base train/validation split")
    if len(removed_ids) != 6:
        raise ValueError(f"Expected 6 cap-removed IDs, found {len(removed_ids)}")
    for row, spec_id in zip(train, train_ids):
        check_messages(row, f"base train:{spec_id}")
    for row, spec_id in zip(validation, validation_ids):
        check_messages(row, f"base validation:{spec_id}")

    heldout = set()
    heldout_ids = set()
    heldout_counts = {}
    for path in heldout_paths:
        rows = load_jsonl(path)
        if not rows:
            raise ValueError(f"Evaluation file is empty: {path}")
        heldout_counts[str(path)] = len(rows)
        for number, row in enumerate(rows, 1):
            eval_id = checked_id(row, path, number)
            question = row.get("question")
            if not isinstance(question, str) or not normalize_question(question):
                raise ValueError(f"{path}:{number} ({eval_id}): missing evaluation question")
            normalized = normalize_question(question)
            if eval_id in heldout_ids or normalized in heldout:
                raise ValueError(f"{path}:{number} ({eval_id}): duplicate held-out ID or question")
            heldout_ids.add(eval_id)
            heldout.add(normalized)
    check_no_question_leak(train, train_ids, heldout, "base training", "Held-out evaluation")
    check_no_question_leak(validation, validation_ids, heldout, "base validation", "Held-out evaluation")
    validation_questions = {
        question for row in validation for question in user_questions(row["messages"])
    }

    corpus = load_corpus(corpus_path)
    base_manifest_path = base / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8")) \
        if base_manifest_path.is_file() else {}
    vertical = base_manifest.get("vertical", "MATS 3.0")
    canon = base_manifest.get("canon", "V2")
    override_specs = [(path, number, spec)
                      for path in override_paths
                      for number, spec in enumerate(load_jsonl(path), 1)]
    overrides = [spec for _, _, spec in override_specs]
    addition_specs = [(path, number, spec)
                      for path in addition_paths
                      for number, spec in enumerate(load_jsonl(path), 1)]
    additions = [spec for _, _, spec in addition_specs]
    removal_specs = [(path, number, row)
                     for path in removal_paths
                     for number, row in enumerate(load_jsonl(path), 1)]
    if removal_paths and not removal_specs:
        raise ValueError("Removal files have no IDs")
    removal_ids = [checked_id(row, path, number)
                   for path, number, row in removal_specs]
    override_ids = [check_spec(spec, path, number, corpus)
                    for path, number, spec in override_specs]
    addition_ids = [check_spec(spec, path, number, corpus)
                    for path, number, spec in addition_specs]
    require_unique(override_ids + addition_ids, "overrides/additions")
    require_unique(removal_ids, "removal requests")
    conflicting_ids = sorted(set(removal_ids) & (set(override_ids) | set(addition_ids)))
    if conflicting_ids:
        raise ValueError(f"The same ID cannot be removed and overridden/added: {conflicting_ids}")
    pairs: dict[str, list[dict]] = {}
    for spec in additions:
        if spec.get("pair_id"):
            pairs.setdefault(spec["pair_id"], []).append(spec)
    for pair_id, members in pairs.items():
        if len(members) != 2 or len({item["decision_class"] for item in members}) != 2:
            raise ValueError(f"Pair {pair_id} needs exactly 2 examples with different decisions: "
                             f"{[item['id'] for item in members]}")
    eval_id_overlap = sorted((set(override_ids) | set(addition_ids)) & heldout_ids)
    if eval_id_overlap:
        raise ValueError(f"Training spec IDs overlap held-out evaluation IDs: {eval_id_overlap}")
    train_set, validation_set = set(train_ids), set(validation_ids)
    applied_override_ids, skipped_removed_override_ids = select_applicable_overrides(
        override_ids, train_ids, validation_ids, removed_ids + prior_removed_ids)
    pair_source = load_jsonl(pair_source_path) if pair_source_path else []
    source_spec_by_id = {spec["id"]: spec for spec in pair_source}
    source_spec_by_id.update({spec["id"]: spec for spec in overrides + additions})
    applied_removal_ids, skipped_length_removed_ids, skipped_missing_retained_ids = \
        select_applicable_removals(
            [row for _, _, row in removal_specs], train_ids, validation_ids,
            removed_ids + prior_removed_ids, pair_source)
    if len(applied_removal_ids) >= len(train):
        raise ValueError("Removing every base training row is not allowed")
    for spec_id in addition_ids:
        if spec_id in train_set or spec_id in validation_set:
            raise ValueError(f"Addition ID already exists in base build: {spec_id}")
    if not addition_ids:
        raise ValueError("New-specs file is empty; no targeted build produced")

    # Use the exact tokenizer and assistant-only encoding checks from training.
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast Phi-4 tokenizer is required")
    base_lengths = []
    for spec_id, row in zip(train_ids, train):
        try:
            base_lengths.append(len(encode(row["messages"], tokenizer, args.max_tokens)["input_ids"]))
        except ValueError as exc:
            raise ValueError(f"Base training row {spec_id}: token/label check failed: {exc}") from exc
    if max(base_lengths) != args.expected_base_max_tokens:
        raise ValueError(f"Unexpected maximum base train length: {max(base_lengths)} tokens; "
                         f"expected {args.expected_base_max_tokens}. Check the source build and tokenizer.")
    changed_rows: dict[str, dict] = {}
    changed_lengths: dict[str, int] = {}
    for spec in [spec for spec in overrides if spec["id"] in train_set] + additions:
        spec_id = spec["id"]
        messages = sft_messages(spec, corpus, vertical, canon)
        row = {"messages": messages}
        if spec_id in train_set:
            old_messages = train[train_ids.index(spec_id)]["messages"]
            old_prompt = [message for message in old_messages if message["role"] != "assistant"]
            new_prompt = [message for message in messages if message["role"] != "assistant"]
            if old_prompt != new_prompt:
                raise ValueError(f"Override {spec_id} changed the original prompt or retrieved context")
        check_no_question_leak([row], [spec_id], heldout, "modified/new training",
                               "Held-out evaluation")
        check_no_question_leak([row], [spec_id], validation_questions, "modified/new training",
                               "Base validation")
        try:
            changed_lengths[spec_id] = len(encode(messages, tokenizer, args.max_tokens)["input_ids"])
        except ValueError as exc:
            raise ValueError(f"{spec_id}: token/label check failed: {exc}") from exc
        changed_rows[spec_id] = row

    applied_removal_set = set(applied_removal_ids)
    merged_train = [changed_rows.get(spec_id, row) for spec_id, row in zip(train_ids, train)
                    if spec_id not in applied_removal_set]
    merged_train.extend(changed_rows[spec_id] for spec_id in addition_ids)
    merged_ids = [spec_id for spec_id in train_ids if spec_id not in applied_removal_set] + addition_ids
    require_unique(merged_ids + validation_ids, "new train/validation split")
    if len(merged_train) != len(train) - len(applied_removal_ids) + len(additions):
        raise AssertionError("Unexpected merged training row count")

    # The source folder was capped manually on the Linux host. Verify the entire
    # final training set, not just the new rows, before claiming it fits 1200.
    lengths = [changed_lengths.get(spec_id, old_length)
               for spec_id, old_length in zip(train_ids, base_lengths)
               if spec_id not in applied_removal_set]
    lengths.extend(changed_lengths[spec_id] for spec_id in addition_ids)
    cleaned_restatement_ids = []
    cleaned_restatement_chars_saved = 0
    cleaned_restatement_tokens_saved = 0
    if args.strip_redundant_restatements:
        for index, (spec_id, row) in enumerate(zip(merged_ids, merged_train)):
            cleaned_row, saved_chars = strip_redundant_restatement(row, spec_id)
            if not saved_chars:
                continue
            try:
                new_length = len(encode(cleaned_row["messages"], tokenizer,
                                        args.max_tokens)["input_ids"])
            except ValueError as exc:
                raise ValueError(f"Cleaned training row {spec_id}: token/label check failed: "
                                 f"{exc}") from exc
            if new_length > lengths[index]:
                raise ValueError(f"Cleaned training row {spec_id} grew in tokens; "
                                 "refusing a non-reducing cleanup")
            cleaned_restatement_ids.append(spec_id)
            cleaned_restatement_chars_saved += saved_chars
            cleaned_restatement_tokens_saved += lengths[index] - new_length
            merged_train[index] = cleaned_row
            lengths[index] = new_length
            if spec_id in changed_lengths:
                changed_lengths[spec_id] = new_length
    consolidated_wording_ids_by_kind: dict[str, list[str]] = {
        "reject_restatement": [], "approval_commitment": [], "role_opening": []}
    consolidated_wording_chars_saved = 0
    consolidated_wording_tokens_saved = 0
    if args.consolidate_repeated_wording:
        for index, (spec_id, row) in enumerate(zip(merged_ids, merged_train)):
            source_spec = source_spec_by_id.get(spec_id)
            if source_spec is None:
                continue  # Seed examples have no source decision/type metadata.
            cleaned_row, saved_chars, kind = consolidate_repeated_wording(
                row, spec_id, source_spec)
            if not saved_chars:
                continue
            try:
                new_length = len(encode(cleaned_row["messages"], tokenizer,
                                        args.max_tokens)["input_ids"])
            except ValueError as exc:
                raise ValueError(f"Consolidated training row {spec_id}: token/label check failed: "
                                 f"{exc}") from exc
            if new_length > lengths[index]:
                raise ValueError(f"Consolidated training row {spec_id} grew in tokens; "
                                 "refusing a non-reducing cleanup")
            if kind is None:
                raise AssertionError("Consolidated row had no rewrite kind")
            consolidated_wording_ids_by_kind[kind].append(spec_id)
            consolidated_wording_chars_saved += saved_chars
            consolidated_wording_tokens_saved += lengths[index] - new_length
            merged_train[index] = cleaned_row
            lengths[index] = new_length
            if spec_id in changed_lengths:
                changed_lengths[spec_id] = new_length
    ordered_lengths = sorted(lengths)

    # All checks are complete before creating the output. The old files are read-only.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        write_jsonl(staging / "train.jsonl", merged_train)
        write_jsonl(staging / "train_ids.jsonl", [{"id": spec_id} for spec_id in merged_ids])
        shutil.copy2(validation_path, staging / "validation.jsonl")
        shutil.copy2(validation_ids_path, staging / "validation_ids.jsonl")
        if digest(staging / "validation.jsonl") != digest(validation_path) or \
                digest(staging / "validation_ids.jsonl") != digest(validation_ids_path):
            raise RuntimeError("Validation files changed during copy; build aborted")
        manifest = {
            "name": output.name,
            "method": "preserve_base_split_replace_add_and_optionally_remove_training_ids",
            "vertical": vertical,
            "canon": canon,
            "experimental_unreviewed_data": True,
            "base_build": str(base),
            "base_manifest_sha256": digest(base_manifest_path) if base_manifest_path.is_file() else None,
            "base_train_sha256": digest(train_path),
            "base_train_ids_sha256": digest(train_ids_path),
            "base_removed_ids_sha256": digest(removed_ids_path),
            "base_prior_removed_ids_sha256": digest(prior_removed_ids_path)
                if prior_removed_ids_path.is_file() else None,
            "base_validation_sha256": digest(validation_path),
            "base_validation_ids_sha256": digest(validation_ids_path),
            "input_sha256": {str(path): digest(path) for path in
                             (*override_paths, *addition_paths, *removal_paths,
                              *((pair_source_path,) if pair_source_path else ()),
                              *heldout_paths, corpus_path)},
            "heldout_eval_rows": heldout_counts,
            "train_rows": len(merged_train),
            "validation_rows": len(validation),
            "base_train_rows": len(train),
            "base_validation_rows": len(validation),
            "base_removed_rows": len(removed_ids),
            "base_removed_ids": removed_ids,
            "base_train_tokens_max": max(base_lengths),
            "requested_override_ids": override_ids,
            "overridden_ids": applied_override_ids,
            "skipped_removed_override_ids": skipped_removed_override_ids,
            "requested_remove_ids": removal_ids,
            "removed_train_ids": applied_removal_ids,
            "removed_train_rows": len(applied_removal_ids),
            "skipped_length_removed_remove_ids": skipped_length_removed_ids,
            "skipped_missing_retained_remove_ids": skipped_missing_retained_ids,
            "removal_ids_by_source": {
                str(path): [row["id"] for source, _, row in removal_specs if source == path]
                for path in removal_paths
            },
            "pair_source_sha256": digest(pair_source_path) if pair_source_path else None,
            "replacement_ids_by_source": {
                str(path): [spec["id"] for source, _, spec in override_specs if source == path]
                for path in override_paths
            },
            "added_ids": addition_ids,
            "addition_ids_by_source": {
                str(path): [spec["id"] for source, _, spec in addition_specs if source == path]
                for path in addition_paths
            },
            "changed_token_lengths": changed_lengths,
            "strip_redundant_restatements": args.strip_redundant_restatements,
            "cleaned_restatement_ids": cleaned_restatement_ids,
            "cleaned_restatement_rows": len(cleaned_restatement_ids),
            "cleaned_restatement_chars_saved": cleaned_restatement_chars_saved,
            "cleaned_restatement_tokens_saved": cleaned_restatement_tokens_saved,
            "consolidate_repeated_wording": args.consolidate_repeated_wording,
            "consolidated_wording_ids_by_kind": consolidated_wording_ids_by_kind,
            "consolidated_wording_rows": sum(map(len, consolidated_wording_ids_by_kind.values())),
            "consolidated_wording_chars_saved": consolidated_wording_chars_saved,
            "consolidated_wording_tokens_saved": consolidated_wording_tokens_saved,
            "max_changed_tokens": max(changed_lengths.values()),
            "train_tokens_p50": ordered_lengths[len(ordered_lengths) // 2],
            "train_tokens_p95": ordered_lengths[int(len(ordered_lengths) * 0.95) - 1],
            "train_tokens_max": ordered_lengths[-1],
            "token_cap": args.max_tokens,
            "train_sha256": digest(staging / "train.jsonl"),
            "train_ids_sha256": digest(staging / "train_ids.jsonl"),
            "validation_sha256": digest(staging / "validation.jsonl"),
            "validation_ids_sha256": digest(staging / "validation_ids.jsonl"),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output appeared during build; refusing to overwrite: {output}")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if skipped_removed_override_ids:
        print("WARNING: overrides for length-removed examples were skipped: "
              + ", ".join(skipped_removed_override_ids))
    if skipped_length_removed_ids:
        print("NOTE: requested removals already absent after length filtering: "
              + ", ".join(skipped_length_removed_ids))
    if skipped_missing_retained_ids:
        print("NOTE: requested removals skipped because retained examples were length-filtered: "
              + ", ".join(skipped_missing_retained_ids))
    if manifest["experimental_unreviewed_data"]:
        print("WARNING: candidate/unreviewed rows included; compare behavior before adoption.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"Build failed: {error}") from error
