"""Reconstruct the capped V3 Phi-4 training build when its Linux files are lost.

Copy this script into the V3 bundle's ``scripts/`` directory. Supply the exact
precombined candidate source (1559 specs), the original 42-row seed file, and
the pinned local Phi-4 tokenizer. Example::

    python scripts/build_phi4_from_sources_v1.py \
      --model "$PHI4" \
      --combined-specs generation/candidates/combined_without_longest_reconstructed.jsonl \
      --extra-eval eval/targeted_holdout_v1.jsonl \
      --output data/build/combined_unreviewed_cap1200_reconstructed

This deliberately uses the V3 assembler's original split and shuffle algorithm.
It verifies the logged source and initial split hashes, removes the unique
1405-token training row, and then removes six further rows above 1200 tokens.
Validation is preserved, including rows above 1200 if any. The result is a new
versioned build, never a modification of the old build. It contains unreviewed
examples and is suitable only for an experimental comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


REFERENCE = {
    "seed_sha16": "5583e086c319fbd5",
    "combined_sha16": "0928f35845590961",
    "corpus_sha16": "2e4ae50a480d0674",
    "assembled_train_sha16": "fea750297de19bd3",
    "assembled_validation_sha16": "93d3bcc4e4638d23",
    "seed_rows": 42,
    "combined_rows": 1559,
    "assembled_train_rows": 1535,
    "assembled_validation_rows": 66,
    "first_removed_tokens": 1405,
    "after_first_max_tokens": 1373,
    "cap_removed_rows": 6,
    "final_train_rows": 1528,
    "final_train_max_tokens": 1197,
}
TOKEN_CAP = 1200
SEED = 13
VALIDATION_SHARE = 0.08
ALLOWED_UNREVIEWED_STATUSES = {"approved", "draft-needs-SME", "candidate", "needs_edit"}
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Missing input file: {path}")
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
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def jsonl_bytes(rows: list[dict]) -> bytes:
    # Matches V3 common.write_jsonl exactly on Linux, including key order.
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_bytes(jsonl_bytes(rows))


def check_reference(label: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError(
            f"{label} differs from the logged original: got {actual}, expected {expected}. "
            "Do not claim this is the old build; check source order and file versions."
        )


def check_spec(spec: dict, source: Path, number: int, corpus: dict) -> None:
    spec_id = spec.get("id")
    if not isinstance(spec_id, str) or not spec_id or spec_id != spec_id.strip():
        raise ValueError(f"{source}:{number}: invalid spec ID")
    if not isinstance(spec.get("rule_ids"), list) or not spec["rule_ids"]:
        raise ValueError(f"{source}:{number} ({spec_id}): missing rule_ids")
    if not isinstance(spec.get("type"), str) or not spec["type"]:
        raise ValueError(f"{source}:{number} ({spec_id}): missing type")
    if spec.get("decision_class") not in {
        "reject", "approve", "explain", "conditional", "needs_info", "escalate"
    }:
        raise ValueError(f"{source}:{number} ({spec_id}): invalid decision_class")
    for field in ("context_ids", "distractor_ids"):
        ids = spec.get(field)
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise ValueError(f"{source}:{number} ({spec_id}): invalid {field}")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{source}:{number} ({spec_id}): duplicate {field}")
        unknown = [x for x in ids if x not in corpus]
        if unknown:
            raise ValueError(f"{source}:{number} ({spec_id}): unknown {field}: {unknown}")
    supplied = set(spec["context_ids"] + spec["distractor_ids"])
    turns = spec.get("turns")
    if not isinstance(turns, list) or len(turns) < 2:
        raise ValueError(f"{source}:{number} ({spec_id}): missing conversation")
    if turns[0].get("role") != "user" or turns[-1].get("role") != "assistant":
        raise ValueError(f"{source}:{number} ({spec_id}): invalid turn order")
    for i, turn in enumerate(turns):
        role = turn.get("role")
        content = turn.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            raise ValueError(f"{source}:{number} ({spec_id}): invalid turn {i}")
        if i and turns[i - 1]["role"] == role:
            raise ValueError(f"{source}:{number} ({spec_id}): repeated {role} turn")
        if role == "assistant":
            unknown_citations = sorted(set(CITATION_RE.findall(content)) - supplied)
            if unknown_citations:
                raise ValueError(
                    f"{source}:{number} ({spec_id}): citations without supplied passages: "
                    f"{unknown_citations}"
                )


def assemble_original(seed: list[dict], combined: list[dict], corpus: dict,
                      sft_messages) -> tuple[list[dict], list[dict], Counter]:
    """Mirror V3 assemble_dataset.py with --allow-unreviewed and no replay."""
    specs = seed + combined
    kept = [s for s in specs if s.get("review_status") in ALLOWED_UNREVIEWED_STATUSES]
    dropped = Counter(s.get("review_status") for s in specs if s not in kept)
    if dropped:
        raise ValueError(f"Original source unexpectedly drops statuses: {dict(dropped)}")
    groups = defaultdict(list)
    for spec in kept:
        groups[spec.get("pair_id") or spec["id"]].append(spec)
    strata = defaultdict(list)
    for key, members in groups.items():
        first = members[0]
        strata[(first["rule_ids"][0], first["type"])].append(key)
    rng = random.Random(SEED)
    val_keys = set()
    for keys in strata.values():
        rng.shuffle(keys)
        count = int(round(len(keys) * VALIDATION_SHARE))
        val_keys.update(keys[:count])
    if not val_keys:
        all_keys = sorted(groups)
        rng.shuffle(all_keys)
        val_keys = set(all_keys[:max(1, int(len(all_keys) * VALIDATION_SHARE))])

    def render(keys: set[str]) -> list[dict]:
        rows = []
        for key in sorted(keys):
            for spec in groups[key]:
                rows.append({
                    "id": spec["id"],
                    "messages": sft_messages(spec, corpus, "MATS 3.0", "V2"),
                })
        return rows

    train = render(set(groups) - val_keys)
    validation = render(val_keys)
    rng.shuffle(train)
    return train, validation, dropped


def messages_file(rows: list[dict]) -> bytes:
    return jsonl_bytes([{"messages": row["messages"]} for row in rows])


def normalize_question(content: str) -> str:
    if "</retrieved_context>" in content:
        content = content.rsplit("</retrieved_context>", 1)[1]
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", content).casefold()))


def question_index(rows: list[dict]) -> dict[str, list[str]]:
    index = defaultdict(list)
    for row in rows:
        for message in row["messages"]:
            if message["role"] == "user":
                question = normalize_question(message["content"])
                if question:
                    index[question].append(row["id"])
    return dict(index)


def leakage_report(train: list[dict], validation: list[dict],
                   eval_paths: list[Path]) -> dict:
    train_questions = question_index(train)
    validation_questions = question_index(validation)
    cross_split = [
        {"question": question, "train_ids": ids,
         "validation_ids": validation_questions[question]}
        for question, ids in train_questions.items() if question in validation_questions
    ]
    eval_questions: dict[str, list[str]] = defaultdict(list)
    for path in eval_paths:
        for number, row in enumerate(read_jsonl(path), 1):
            question = row.get("question")
            if not isinstance(question, str) or not normalize_question(question):
                raise ValueError(f"{path}:{number}: invalid evaluation question")
            eval_questions[normalize_question(question)].append(row.get("id", f"row-{number}"))
    eval_overlaps = [
        {"question": question, "eval_ids": ids,
         "train_ids": train_questions.get(question, []),
         "validation_ids": validation_questions.get(question, [])}
        for question, ids in eval_questions.items()
        if question in train_questions or question in validation_questions
    ]
    return {
        "train_validation_exact_question_overlap": cross_split,
        "heldout_eval_exact_question_overlap": eval_overlaps,
        "train_validation_overlap_count": len(cross_split),
        "heldout_eval_overlap_count": len(eval_overlaps),
    }


def token_lengths(rows: list[dict], tokenizer, encode) -> list[int]:
    lengths = []
    for row in rows:
        try:
            lengths.append(len(encode(row["messages"], tokenizer, 100000)["input_ids"]))
        except ValueError as exc:
            raise ValueError(f"{row['id']}: assistant-label/tokenizer check failed: {exc}") from exc
    return lengths


def cap_original_training(full_train: list[dict], full_lengths: list[int]) -> tuple[
        list[tuple[dict, int]], dict, list[dict]]:
    """Repeat the two recorded Linux removals while preserving training order."""
    if len(full_train) != len(full_lengths) or not full_train:
        raise ValueError("Training rows and token lengths must align")
    if max(full_lengths) != REFERENCE["first_removed_tokens"]:
        raise ValueError(f"Expected a 1405-token longest training example, found {max(full_lengths)}")
    longest_positions = [i for i, length in enumerate(full_lengths)
                         if length == REFERENCE["first_removed_tokens"]]
    if len(longest_positions) != 1:
        raise ValueError(f"Expected one longest training example, found {len(longest_positions)}")
    longest_pos = longest_positions[0]
    first_removed = {"id": full_train[longest_pos]["id"],
                     "tokens": full_lengths[longest_pos], "reason": "prior_longest_removal"}
    after_first = [(row, length) for i, (row, length) in
                   enumerate(zip(full_train, full_lengths)) if i != longest_pos]
    if max(length for _, length in after_first) != REFERENCE["after_first_max_tokens"]:
        raise ValueError("After the first removal, expected a 1373-token maximum")
    kept = [(row, length) for row, length in after_first if length <= TOKEN_CAP]
    cap_removed = [{"id": row["id"], "tokens": length, "reason": "over_1200_tokens"}
                   for row, length in after_first if length > TOKEN_CAP]
    if len(cap_removed) != REFERENCE["cap_removed_rows"] or \
            len(kept) != REFERENCE["final_train_rows"] or \
            max(length for _, length in kept) != REFERENCE["final_train_max_tokens"]:
        raise ValueError(
            f"Capped build differs from logged run: removed={len(cap_removed)}, "
            f"kept={len(kept)}, max={max(length for _, length in kept)}"
        )
    return kept, first_removed, cap_removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle-root", help="V3 bundle root; defaults to parent of this script")
    parser.add_argument("--seed-specs", default="data/seed/seed_sft.jsonl")
    parser.add_argument("--combined-specs", required=True,
                        help="Exact 1559-row precombined source, in original row order")
    parser.add_argument("--corpus", default="corpus/chunks.jsonl")
    parser.add_argument("--eval", default="eval/eval_core.jsonl")
    parser.add_argument("--extra-eval", action="append", default=[])
    parser.add_argument("--model", required=True, help="Pinned local Phi-4 tokenizer snapshot")
    parser.add_argument("--output", required=True, help="New build folder, never an existing one")
    args = parser.parse_args()

    root = resolve(Path.cwd(), args.bundle_root) if args.bundle_root else Path(__file__).resolve().parents[1]
    common_path = root / "scripts" / "common.py"
    if not common_path.is_file():
        raise ValueError(f"V3 common.py missing: {common_path}")
    sys.path.insert(0, str(common_path.parent))
    from common import encode, load_corpus, sft_messages  # pylint: disable=import-outside-toplevel

    seed_path = resolve(root, args.seed_specs)
    combined_path = resolve(root, args.combined_specs)
    corpus_path = resolve(root, args.corpus)
    eval_paths = [resolve(root, args.eval)] + [resolve(root, x) for x in args.extra_eval]
    model_path = resolve(root, args.model)
    output = resolve(root, args.output)
    if output.exists():
        raise ValueError(f"Output already exists; refusing to overwrite: {output}")
    if len(eval_paths) != len(set(eval_paths)):
        raise ValueError("Evaluation files were repeated")
    if not model_path.is_dir() or not (model_path / "tokenizer.json").is_file():
        raise ValueError(f"Pinned local fast tokenizer missing: {model_path}")

    check_reference("seed source SHA16", sha256(seed_path)[:16], REFERENCE["seed_sha16"])
    check_reference("combined source SHA16", sha256(combined_path)[:16], REFERENCE["combined_sha16"])
    check_reference("corpus SHA16", sha256(corpus_path)[:16], REFERENCE["corpus_sha16"])
    seed_specs = read_jsonl(seed_path)
    combined_specs = read_jsonl(combined_path)
    if len(seed_specs) != REFERENCE["seed_rows"] or len(combined_specs) != REFERENCE["combined_rows"]:
        raise ValueError(f"Unexpected source counts: seed={len(seed_specs)}, "
                         f"combined={len(combined_specs)}")
    ids = [spec.get("id") for spec in seed_specs + combined_specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate spec IDs across seed and combined sources")
    corpus = load_corpus(corpus_path)
    for path, specs in ((seed_path, seed_specs), (combined_path, combined_specs)):
        for number, spec in enumerate(specs, 1):
            check_spec(spec, path, number, corpus)

    full_train, validation, dropped = assemble_original(
        seed_specs, combined_specs, corpus, sft_messages)
    full_train_bytes = messages_file(full_train)
    validation_bytes = messages_file(validation)
    check_reference("original assembled train SHA16", sha16(full_train_bytes),
                    REFERENCE["assembled_train_sha16"])
    check_reference("original assembled validation SHA16", sha16(validation_bytes),
                    REFERENCE["assembled_validation_sha16"])
    if len(full_train) != REFERENCE["assembled_train_rows"] or \
            len(validation) != REFERENCE["assembled_validation_rows"]:
        raise ValueError("Assembled row counts differ from the original logged run")

    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Pinned Phi-4 tokenizer must be fast")
    full_lengths = token_lengths(full_train, tokenizer, encode)
    validation_lengths = token_lengths(validation, tokenizer, encode)
    kept, first_removed, cap_removed = cap_original_training(full_train, full_lengths)
    train = [row for row, _ in kept]
    if set(row["id"] for row in train) & set(row["id"] for row in validation):
        raise ValueError("Train and validation ID membership overlaps")
    if first_removed["id"] in {row["id"] for row in cap_removed}:
        raise AssertionError("The first removal was counted again among the six cap removals")

    leakage = leakage_report(train, validation, eval_paths)
    final_lengths = sorted(length for _, length in kept)
    validation_over_cap = [
        {"id": row["id"], "tokens": length}
        for row, length in zip(validation, validation_lengths) if length > TOKEN_CAP
    ]
    input_paths = [seed_path, combined_path, corpus_path, common_path, *eval_paths]
    manifest = {
        "name": output.name,
        "method": "exact_original_assemble_then_unique_longest_then_train_cap1200",
        "experimental_unreviewed_data": True,
        "old_run_hashes_match": True,
        "old_run_rebuilt_from_sources": True,
        "old_cap_build_byte_identity_unverified": True,
        "vertical": "MATS 3.0",
        "canon": "V2",
        "seed": SEED,
        "validation_share": VALIDATION_SHARE,
        "token_cap_train_only": TOKEN_CAP,
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "tokenizer_snapshot": str(model_path),
        "tokenizer_json_sha256": sha256(model_path / "tokenizer.json"),
        "original_assembled_train_sha16": sha16(full_train_bytes),
        "original_assembled_validation_sha16": sha16(validation_bytes),
        "original_assembled_train_rows": len(full_train),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "first_removed": first_removed,
        "cap_removed_rows": len(cap_removed),
        "cap_removed_ids": [row["id"] for row in cap_removed],
        "train_tokens_p50": final_lengths[len(final_lengths) // 2],
        "train_tokens_p95": final_lengths[int(len(final_lengths) * .95) - 1],
        "train_tokens_max": final_lengths[-1],
        "validation_tokens_max": max(validation_lengths),
        "validation_over_1200": validation_over_cap,
        "status_dropped": dict(dropped),
        "question_leakage": {
            "train_validation_exact_question_overlap_count":
                leakage["train_validation_overlap_count"],
            "heldout_eval_exact_question_overlap_count":
                leakage["heldout_eval_overlap_count"],
        },
    }

    # All checks finish before the new directory is created. No source is edited.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        write_jsonl(staging / "train.jsonl", [{"messages": row["messages"]} for row in train])
        write_jsonl(staging / "train_ids.jsonl", [{"id": row["id"]} for row in train])
        write_jsonl(staging / "validation.jsonl",
                    [{"messages": row["messages"]} for row in validation])
        write_jsonl(staging / "validation_ids.jsonl", [{"id": row["id"]} for row in validation])
        write_jsonl(staging / "removed_ids.jsonl", cap_removed)
        write_jsonl(staging / "prior_removed_ids.jsonl", [first_removed])
        (staging / "question_leakage.json").write_text(
            json.dumps(leakage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if sha256(staging / "validation.jsonl")[:16] != REFERENCE["assembled_validation_sha16"]:
            raise AssertionError("Validation changed while writing the reconstructed build")
        manifest["output_sha256"] = {
            path.name: sha256(path)
            for path in staging.iterdir() if path.is_file() and path.name != "manifest.json"
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output appeared during build; refusing to overwrite: {output}")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if leakage["train_validation_overlap_count"] or leakage["heldout_eval_overlap_count"]:
        print("WARNING: exact-question overlap found; inspect question_leakage.json before training.")
    if validation_over_cap:
        print("WARNING: validation contains rows over 1200 tokens; they were preserved.")
    print("WARNING: unreviewed/candidate rows included. Compare the model before any release.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Reconstruction failed: {exc}") from exc
