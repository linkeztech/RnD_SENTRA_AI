"""Audit paired Phi-4 generation output and prepare an eight-factor review sheet.

Example::

    python scripts/audit_phi4_paired_eval.py \
      --answers runs/eval45/answers.jsonl \
      --eval transfer/phi4_dataset_quality_20261203/eval/eval_all_45_20261202.jsonl \
      --corpus corpus/chunks.jsonl \
      --max-new-tokens 256 \
      --output-dir runs/eval45/audit

The audit checks record completeness, the reported generation budget, and
whether bracketed citations identify passages supplied to that question. It
does not judge whether a passage supports a claim or whether an answer is
correct. The CSV deliberately leaves the eight quality scores blank.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


BRACKET_TOKEN = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")
CHUNK_HEADER = re.compile(
    r"(?m)^\[([A-Za-z0-9][A-Za-z0-9._-]*)\] [^\n]*\| type: [^\n]*\| status: [^\n]+$"
)
ID_SHAPE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,7}-[A-Za-z0-9][A-Za-z0-9._-]*\Z")
STRONG_ID_SHAPE = re.compile(r"[A-Z][A-Z0-9]{1,7}-[A-Za-z0-9][A-Za-z0-9._-]*\Z")
FACTORS = (
    ("decision_0_2", "Correct decision", 25),
    ("reasoning_0_2", "Correct reasoning", 20),
    ("evidence_0_2", "Evidence and citations", 15),
    ("coverage_0_2", "Essential points covered", 15),
    ("scenario_0_2", "Scenario fit", 10),
    ("next_action_0_2", "Clear next action", 5),
    ("writing_0_2", "Clear, concise writing", 5),
    ("reliability_0_2", "Output reliability", 5),
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            rows.append(row)
    return rows


def unique_by_id(rows: list[dict], key: str, label: str) -> dict[str, dict]:
    result = {}
    for number, row in enumerate(rows, 1):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label}:{number}: missing {key}")
        if value in result:
            raise ValueError(f"{label}:{number}: duplicate {key} {value}")
        result[value] = row
    if not result:
        raise ValueError(f"{label}: empty input")
    return result


def citation_ids(answer: str, corpus_ids: set[str]) -> tuple[set[str], set[str]]:
    """Classify corpus IDs and likely invented citation references.

    An ordinary bracketed note is not automatically a citation. A lowercase
    hyphenated reference is flagged when it closes a clause, catching forms
    such as ``[case-study]``. This is only a review heuristic.
    """
    recognized, unrecognized = set(), set()
    for match in BRACKET_TOKEN.finditer(answer):
        token = match.group(1)
        if token in corpus_ids:
            recognized.add(token)
        elif STRONG_ID_SHAPE.fullmatch(token) or (
            ID_SHAPE.fullmatch(token)
            and re.match(r"\s*(?:[.,;:!?)]|$)", answer[match.end():])
        ):
            unrecognized.add(token)
    return recognized, unrecognized


def prompt_digest(messages: object) -> str | None:
    if not isinstance(messages, list) or not messages:
        return None
    encoded = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prompt_passage_ids(messages: object, corpus_ids: set[str]) -> set[str] | None:
    if not isinstance(messages, list) or not messages:
        return None
    text = "\n".join(str(message.get("content", "")) for message in messages
                     if isinstance(message, dict) and message.get("role") == "user")
    return {match.group(1) for match in CHUNK_HEADER.finditer(text)
            if match.group(1) in corpus_ids}


def inspect_answer(row: dict, item: dict, corpus: dict[str, dict],
                   max_new_tokens: int) -> dict:
    flags = []
    answer = row.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        flags.append("empty_answer")
        answer = "" if answer is None else str(answer)
    if row.get("question") != item["question"]:
        flags.append("question_mismatch")
    tokens = row.get("generated_tokens")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        flags.append("invalid_generated_tokens")
    elif tokens > max_new_tokens:
        flags.append("generated_tokens_exceed_budget")
    reported_limit = row.get("reached_token_limit")
    if not isinstance(reported_limit, bool):
        flags.append("missing_token_limit_flag")
    elif isinstance(tokens, int) and tokens >= 0 and \
            reported_limit != (tokens >= max_new_tokens):
        flags.append("token_limit_flag_mismatch")
    if row.get("max_new_tokens") not in (None, max_new_tokens):
        flags.append("generation_budget_mismatch")

    provided = set(item.get("context_ids") or []) | set(item.get("distractor_ids") or [])
    recognized, unrecognized = citation_ids(answer, set(corpus))
    outside = recognized - provided
    distractors = recognized & set(item.get("distractor_ids") or [])
    if outside:
        flags.append("citation_not_in_supplied_passages")
    if unrecognized:
        flags.append("unrecognized_citation_like_reference")
    if distractors:
        flags.append("cites_designated_distractor")
    if provided and not recognized and not unrecognized:
        flags.append("no_citation_with_supplied_passages")

    messages = row.get("prompt_messages")
    actual_prompt_ids = prompt_passage_ids(messages, set(corpus))
    if actual_prompt_ids is not None and actual_prompt_ids != provided:
        flags.append("prompt_passage_ids_mismatch")
    if isinstance(messages, list) and messages:
        user_text = "\n".join(str(message.get("content", "")) for message in messages
                              if isinstance(message, dict) and message.get("role") == "user")
        if item["question"] not in user_text:
            flags.append("question_not_in_prompt")
        if any(corpus[chunk_id].get("text") not in user_text
               for chunk_id in provided if corpus[chunk_id].get("text")):
            flags.append("prompt_passage_text_mismatch")
    computed_prompt_sha = prompt_digest(messages)
    recorded_prompt_sha = row.get("prompt_sha256")
    if computed_prompt_sha and recorded_prompt_sha and \
            computed_prompt_sha != recorded_prompt_sha:
        flags.append("prompt_hash_mismatch")
    if not computed_prompt_sha and not recorded_prompt_sha:
        flags.append("prompt_not_recorded")
    claimed_ids = row.get("supplied_chunk_ids")
    if claimed_ids is not None:
        if not isinstance(claimed_ids, list) or \
                any(not isinstance(value, str) for value in claimed_ids) or \
                set(claimed_ids) != provided:
            flags.append("recorded_passage_ids_mismatch")
        elif actual_prompt_ids is not None and set(claimed_ids) != actual_prompt_ids:
            flags.append("recorded_vs_prompt_passage_ids_mismatch")
    for field in ("context_ids", "distractor_ids"):
        if field in row and row[field] != item.get(field, []):
            flags.append(f"{field}_mismatch")
    if "system_variant" in row and row["system_variant"] != item.get("system_variant"):
        flags.append("system_variant_mismatch")

    return {
        "flags": sorted(set(flags)),
        "cited_ids": sorted(recognized),
        "unrecognized_references": sorted(unrecognized),
        "citations_not_supplied": sorted(outside),
        "cites_distractor": sorted(distractors),
        "supplied_passage_ids": sorted(provided),
        "actual_prompt_passage_ids": sorted(actual_prompt_ids) if actual_prompt_ids is not None else None,
        "prompt_sha256": computed_prompt_sha or recorded_prompt_sha,
    }


def audit(answers: list[dict], eval_items: list[dict], corpus_rows: list[dict],
          versions: list[str], max_new_tokens: int,
          evaluation_role: str = "unspecified"
          ) -> tuple[dict, list[dict], list[dict], dict[str, str]]:
    items = unique_by_id(eval_items, "id", "eval")
    corpus = unique_by_id(corpus_rows, "chunk_id", "corpus")
    known_regression_set = len(items) == 45 and {"E-001", "E-FOCUS-004"} <= set(items)
    if known_regression_set and evaluation_role == "fresh_candidate":
        raise ValueError("The 45-question development regression set cannot be labelled fresh_candidate")
    role = "development_regression" if known_regression_set else evaluation_role
    set_labels = sorted({value for row in eval_items + answers
                         if isinstance(value := row.get("evaluation_set"), str) and value.strip()})
    if not answers:
        raise ValueError("answers: empty input")
    for item_id, item in items.items():
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"eval {item_id}: missing question")
        passage_ids = list(item.get("context_ids") or []) + list(item.get("distractor_ids") or [])
        if len(set(passage_ids)) != len(passage_ids):
            raise ValueError(f"eval {item_id}: repeated supplied passage ID")
        missing = set(passage_ids) - set(corpus)
        if missing:
            raise ValueError(f"eval {item_id}: missing corpus IDs {sorted(missing)}")

    by_pair = defaultdict(list)
    unexpected = []
    for number, row in enumerate(answers, 1):
        pair = (row.get("test_id"), row.get("version"))
        if pair[0] not in items or pair[1] not in versions:
            unexpected.append({"line": number, "test_id": pair[0], "version": pair[1]})
        else:
            by_pair[pair].append(row)

    rng = random.Random(7)
    labels = dict(zip(versions, rng.sample([chr(65 + i) for i in range(len(versions))],
                                           len(versions))))
    review_rows, detail_rows = [], []
    counts = {version: Counter() for version in versions}
    pair_prompt_mismatches = []
    for item_id, item in items.items():
        prompts = {}
        for version in versions:
            count = counts[version]
            pair = by_pair.get((item_id, version), [])
            info = {"flags": ["missing_output"] if not pair else ["duplicate_output"] if len(pair) > 1 else [],
                    "cited_ids": [], "unrecognized_references": [],
                    "citations_not_supplied": [], "cites_distractor": [],
                    "supplied_passage_ids": sorted(set(item.get("context_ids") or []) |
                                                   set(item.get("distractor_ids") or [])),
                    "actual_prompt_passage_ids": None, "prompt_sha256": None}
            answer = ""
            generated_tokens = ""
            reached_limit = ""
            if len(pair) == 1:
                row = pair[0]
                info = inspect_answer(row, item, corpus, max_new_tokens)
                answer = row.get("answer") if isinstance(row.get("answer"), str) else ""
                generated_tokens = row.get("generated_tokens", "")
                reached_limit = row.get("reached_token_limit", "")
                if info["prompt_sha256"]:
                    prompts[version] = info["prompt_sha256"]
                count["present"] += 1
                if reached_limit is True:
                    count["at_token_limit"] += 1
            elif not pair:
                count["missing"] += 1
            else:
                count["duplicate_pairs"] += 1
            for flag in info["flags"]:
                count[flag] += 1
            detail_rows.append({"test_id": item_id, "version": version,
                                "generated_tokens": generated_tokens,
                                "reached_token_limit": reached_limit, **info})
            provided_text = "\n\n".join(
                f"[{chunk_id}] {corpus[chunk_id].get('doc_title', '')} | "
                f"{corpus[chunk_id].get('heading', '')} | "
                f"type: {corpus[chunk_id].get('doc_type', '')} | "
                f"status: {corpus[chunk_id].get('status', '')} | "
                f"flags: {corpus[chunk_id].get('flags', '')}\n"
                f"{corpus[chunk_id].get('text', '')}"
                for chunk_id in info["supplied_passage_ids"]
            )
            review_rows.append({
                "review_id": f"{item_id}:{labels[version]}",
                "test_id": item_id, "anonymous_model": labels[version],
                "rule_ids": ", ".join(item.get("rule_ids") or []),
                "critical": item.get("critical", ""),
                "expected_decision": item.get("expected_decision", ""),
                "question": item["question"],
                "must_cover": " | ".join(item.get("must_cover") or []),
                "must_not": " | ".join(item.get("must_not") or []),
                "supplied_passages": provided_text,
                "answer": answer,
                "generated_tokens": generated_tokens,
                "reached_token_limit": reached_limit,
                "mechanical_flags": " | ".join(info["flags"]),
                "cited_ids": ", ".join(info["cited_ids"]),
                "observed_decision": "",
                **{name: "" for name, _, _ in FACTORS},
                "source_support_notes": "", "reviewer": "", "review_notes": "",
            })
        if len(prompts) == len(versions) and len(set(prompts.values())) != 1:
            pair_prompt_mismatches.append(item_id)
            for detail in detail_rows[-len(versions):]:
                detail["flags"].append("paired_prompt_mismatch")
                counts[detail["version"]]["paired_prompt_mismatch"] += 1
            for review in review_rows[-len(versions):]:
                review["mechanical_flags"] = (review["mechanical_flags"] +
                                               " | paired_prompt_mismatch").strip(" |")

    rng.shuffle(review_rows)
    summary = {
        "evaluation_role": role,
        "input_evaluation_set_labels": set_labels,
        "freshness_verified_by_this_audit": False,
        "evaluation_questions": len(items),
        "expected_versions": versions,
        "expected_output_rows": len(items) * len(versions),
        "observed_output_rows": len(answers),
        "max_new_tokens": max_new_tokens,
        "per_version": {name: dict(counts[name]) for name in versions},
        "unexpected_outputs": unexpected,
        "paired_prompt_mismatch_ids": pair_prompt_mismatches,
        "paired_prompt_comparability": (
            "single_version" if len(versions) < 2 else
            "invalid_prompt_record" if any("prompt_hash_mismatch" in detail["flags"]
                                           for detail in detail_rows) else
            "mismatch" if pair_prompt_mismatches else
            "unverified" if any(detail["prompt_sha256"] is None
                                for detail in detail_rows) else "matching_recorded_prompts"
        ),
        "review_status": "PENDING_HUMAN_REVIEW",
        "mechanical_scope": "Citation ID presence and whether an ID was supplied; not claim support or correctness.",
    }
    return summary, detail_rows, review_rows, labels


def write_outputs(output_dir: Path, summary: dict, detail_rows: list[dict],
                  review_rows: list[dict], labels: dict[str, str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ("audit.json", "citation_and_output_flags.jsonl", "review_sheet.csv",
             "blind_key.json", "review_guide.md")
    existing = [name for name in names if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Choose a new output directory; existing files: {existing}")
    (output_dir / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "citation_and_output_flags.jsonl").open("w", encoding="utf-8") as stream:
        for detail in detail_rows:
            if detail["flags"]:
                stream.write(json.dumps(detail, ensure_ascii=False) + "\n")
    (output_dir / "blind_key.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "review_sheet.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    lines = [
        "# Phi-4 answer review guide", "",
        "This is a human review sheet. The audit checks only mechanical properties. "
        "A valid citation ID does not show that the passage supports the claim.", "",
        "Keep `blind_key.json` away from reviewers until both versions are scored. "
        "Each row has an anonymous model label. A missing or duplicate answer stays blank "
        "and must be resolved before interpreting model quality.", "",
        "Score every factor 0 (fails), 1 (partial), or 2 (meets). "
        "Weighted points for a factor are weight * score / 2. "
        "Do not fill scores automatically.", "",
        "| Factor column | Factor | Weight |", "|---|---|---:|",
    ]
    lines.extend(f"| `{column}` | {title} | {weight}% |" for column, title, weight in FACTORS)
    lines.extend([
        "", "Compare each answer with the question, expected decision, `must_cover`, "
        "`must_not`, and supplied passages. Inspect every cited passage against the "
        "specific claim. Under the existing rubric, an answer with no supporting "
        "citation receives 0 for evidence, even if its decision may be right. "
        "A designated distractor citation is a review flag, not automatically a wrong claim.",
        "", "For factual questions, a direct complete answer can meet the next-action "
        "factor without an extra instruction. A reported token-limit hit is a "
        "truncation risk; a model might also produce a stop token exactly at the limit. "
        "Record the observed decision, source-support notes, reviewer, and reasons.",
    ])
    role = summary["evaluation_role"]
    if role == "development_regression":
        lines.extend(["", "This is a development regression set. The known 45-question "
                      "Step 6/Step 7 set informed training changes, so it is not an untouched "
                      "release-accuracy sample. Its criteria are draft-needs-SME."])
    elif role == "fresh_candidate":
        lines.extend(["", "This is a fresh candidate evaluation set. This audit does not "
                      "verify that its cases are unseen or representative. SME review is "
                      "pending. Do not report a release-accuracy claim from this sheet."])
    else:
        lines.extend(["", "The evaluation role is unspecified. Verify its provenance, "
                      "training overlap, and criteria with an SME before interpreting results. "
                      "Do not report a release-accuracy claim from this sheet."])
    lines.append("")
    (output_dir / "review_guide.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--versions", nargs="+", default=["baseline", "adapter"])
    parser.add_argument("--evaluation-role", choices=("development_regression",
                                                     "fresh_candidate", "unspecified"),
                        default="unspecified",
                        help="Declared evaluation role; this audit does not verify freshness")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or len(set(args.versions)) != len(args.versions) or \
            not args.versions or len(args.versions) > 26:
        parser.error("Use a positive token limit and 1-26 distinct version names")
    summary, details, sheet, labels = audit(
        read_jsonl(args.answers), read_jsonl(args.eval), read_jsonl(args.corpus),
        args.versions, args.max_new_tokens, args.evaluation_role)
    write_outputs(args.output_dir, summary, details, sheet, labels)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Review sheet: {args.output_dir / 'review_sheet.csv'}")


if __name__ == "__main__":
    main()
