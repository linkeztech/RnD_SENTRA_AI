"""Build the Step 8 Phi-4 quality delta from the verified Step 7 split.

Use this packaged copy with the verified Step 7 build on Linux. Example:

    python scripts/build_phi4_targeted_retrain.py \
      --model "$PHI4" \
      --base-build data/build/combined_cleaned_step7_20261202 \
      --overrides generation/candidates/quality_overrides_20261203.jsonl \
      --additions generation/candidates/quality_additions_20261203.jsonl \
      --drop-ids generation/candidates/quality_drop_ids_20261203.jsonl \
      --eval eval/eval_all_45_20261202.jsonl \
      --output data/build/combined_quality_step8_20261203

The two optional input files contain full SFT specs, not rendered ``messages`` rows.
An override ID must already be in the training split. Addition IDs must be new.
Nothing is marked approved by this script; candidate data remains experimental.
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
    for name in ("context_ids", "distractor_ids"):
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
    parser.add_argument("--overrides", help="JSONL of full SFT specs replacing training IDs")
    parser.add_argument("--additions", help="JSONL of new full SFT specs added only to training")
    parser.add_argument("--drop-ids", required=True,
                        help="JSONL of duplicate training IDs to remove, each with id and duplicate_of")
    parser.add_argument("--eval", default="eval/eval_core.jsonl", help="Held-out 41-question evaluation JSONL")
    parser.add_argument("--extra-eval", action="append", default=[],
                        help="Additional held-out evaluation JSONL; repeat for multiple files")
    parser.add_argument("--corpus", default="corpus/chunks.jsonl")
    parser.add_argument("--output", required=True, help="New build directory; must not already exist")
    parser.add_argument("--max-tokens", type=int, default=1200)
    args = parser.parse_args()

    if not args.overrides and not args.additions:
        parser.error("Supply --overrides, --additions, or both")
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
    override_path = resolve(root, args.overrides) if args.overrides else None
    addition_path = resolve(root, args.additions) if args.additions else None
    drop_path = resolve(root, args.drop_ids)
    model_path = resolve(root, args.model)
    if output.exists() or base in output.parents:
        raise ValueError(f"Output must be a new directory outside the base build: {output}")
    if not model_path.is_dir():
        raise ValueError(f"Pinned local Phi-4 model/tokenizer directory is missing: {model_path}")

    train_path = base / "train.jsonl"
    train_ids_path = base / "train_ids.jsonl"
    validation_path = base / "validation.jsonl"
    validation_ids_path = base / "validation_ids.jsonl"
    train = load_jsonl(train_path)
    train_ids = load_ids(train_ids_path)
    validation = load_jsonl(validation_path)
    validation_ids = load_ids(validation_ids_path)
    if len(train) != len(train_ids) or len(validation) != len(validation_ids):
        raise ValueError("Base build messages and ID files do not have matching row counts")
    if not train or not validation:
        raise ValueError("Base build must contain both training and validation rows")
    require_unique(train_ids + validation_ids, "combined base train/validation")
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
    overrides = load_jsonl(override_path) if override_path else []
    additions = load_jsonl(addition_path) if addition_path else []
    drop_rows = load_jsonl(drop_path)
    if not drop_rows:
        raise ValueError("Drop-ID file is empty; no duplicate rows selected")
    drop_ids = [checked_id(row, drop_path, n) for n, row in enumerate(drop_rows, 1)]
    require_unique(drop_ids, "drop IDs")
    drop_representatives = {}
    for number, row in enumerate(drop_rows, 1):
        representative = row.get("duplicate_of")
        if not isinstance(representative, str) or not representative.strip() or \
                representative != representative.strip() or representative == row["id"]:
            raise ValueError(f"{drop_path}:{number}: invalid duplicate_of")
        drop_representatives[row["id"]] = representative
    override_ids = [check_spec(spec, override_path, n, corpus)
                    for n, spec in enumerate(overrides, 1)]
    addition_ids = [check_spec(spec, addition_path, n, corpus)
                    for n, spec in enumerate(additions, 1)]
    require_unique(override_ids + addition_ids, "overrides/additions")
    eval_id_overlap = sorted((set(override_ids) | set(addition_ids)) & heldout_ids)
    if eval_id_overlap:
        raise ValueError(f"Training spec IDs overlap held-out evaluation IDs: {eval_id_overlap}")
    train_set, validation_set = set(train_ids), set(validation_ids)
    if not set(drop_ids) <= train_set:
        raise ValueError(f"Drop IDs absent from base training: {sorted(set(drop_ids) - train_set)}")
    if set(drop_ids) & set(override_ids):
        raise ValueError("An ID cannot be both dropped and overridden")
    if set(drop_ids) & heldout_ids:
        raise ValueError("Drop IDs overlap held-out evaluation IDs")
    for spec_id in override_ids:
        if spec_id in validation_set:
            raise ValueError(f"Override ID belongs to validation and cannot be changed: {spec_id}")
        if spec_id not in train_set:
            raise ValueError(f"Override ID is absent from base training split: {spec_id}")
    for spec_id in addition_ids:
        if spec_id in train_set or spec_id in validation_set:
            raise ValueError(f"Addition ID already exists in base build: {spec_id}")
    # A drop is allowed only for an exact normalized question sequence that is
    # still represented by another retained Step 7 training row.
    dropped = set(drop_ids)
    base_by_id = dict(zip(train_ids, train))
    for row_id, representative in drop_representatives.items():
        if representative not in train_set or representative in dropped:
            raise ValueError(f"Drop representative is absent or also dropped: {row_id} -> {representative}")
        if user_questions(base_by_id[row_id]["messages"]) != \
                user_questions(base_by_id[representative]["messages"]):
            raise ValueError(f"Drop ID does not duplicate its retained question: {row_id} -> {representative}")
    if not override_ids and not addition_ids:
        raise ValueError("Both input spec files are empty; no build produced")

    # Use the exact tokenizer and assistant-only encoding checks from training.
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast Phi-4 tokenizer is required")
    base_questions = {spec_id: user_questions(row["messages"])
                      for spec_id, row in zip(train_ids, train)}
    changed_rows: dict[str, dict] = {}
    lengths: dict[str, int] = {}
    for spec in overrides + additions:
        spec_id = spec["id"]
        messages = sft_messages(spec, corpus, vertical, canon)
        if spec_id in train_set and user_questions(messages) != base_questions[spec_id]:
            raise ValueError(f"Override changes the original user question: {spec_id}")
        row = {"messages": messages}
        check_no_question_leak([row], [spec_id], heldout, "modified/new training",
                               "Held-out evaluation")
        check_no_question_leak([row], [spec_id], validation_questions, "modified/new training",
                               "Base validation")
        try:
            lengths[spec_id] = len(encode(messages, tokenizer, args.max_tokens)["input_ids"])
        except ValueError as exc:
            raise ValueError(f"{spec_id}: token/label check failed: {exc}") from exc
        changed_rows[spec_id] = row

    merged_train = [changed_rows.get(spec_id, row) for spec_id, row in zip(train_ids, train)
                    if spec_id not in dropped]
    merged_train.extend(changed_rows[spec_id] for spec_id in addition_ids)
    merged_ids = [spec_id for spec_id in train_ids if spec_id not in dropped] + addition_ids
    require_unique(merged_ids + validation_ids, "new train/validation split")
    if len(merged_train) != len(train) - len(drop_ids) + len(additions):
        raise AssertionError("Unexpected merged training row count")

    # All checks are complete before creating the output. The old files are read-only.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        write_jsonl(staging / "train.jsonl", merged_train)
        write_jsonl(staging / "train_ids.jsonl", [{"id": spec_id} for spec_id in merged_ids])
        shutil.copy2(validation_path, staging / "validation.jsonl")
        shutil.copy2(validation_ids_path, staging / "validation_ids.jsonl")
        manifest = {
            "name": output.name,
            "method": "preserve_base_split_drop_duplicate_training_ids_replace_training_ids_append_new_training_ids",
            "vertical": vertical,
            "canon": canon,
            "experimental_unreviewed_data": any(
                spec.get("review_status") != "approved" for spec in overrides + additions),
            "base_build": str(base),
            "base_manifest_sha256": digest(base_manifest_path) if base_manifest_path.is_file() else None,
            "base_train_sha256": digest(train_path),
            "base_train_ids_sha256": digest(train_ids_path),
            "base_validation_sha256": digest(validation_path),
            "base_validation_ids_sha256": digest(validation_ids_path),
            "input_sha256": {str(path): digest(path) for path in
                             (override_path, addition_path, drop_path, *heldout_paths, corpus_path) if path},
            "heldout_eval_rows": heldout_counts,
            "train_rows": len(merged_train),
            "validation_rows": len(validation),
            "overridden_ids": override_ids,
            "dropped_ids": drop_ids,
            "drop_duplicate_of": drop_representatives,
            "dropped_rows": len(drop_ids),
            "added_ids": addition_ids,
            "changed_token_lengths": lengths,
            "max_changed_tokens": max(lengths.values()),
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
    if manifest["experimental_unreviewed_data"]:
        print("WARNING: candidate/unreviewed rows included; compare behavior before adoption.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"Build failed: {error}") from error
