"""Check a Step 7 Phi-4 build against its already verified Step 6 parent.

This check uses only the standard library. The builder has already used the
pinned Phi-4 tokenizer to reject new rows above 1,200 tokens. This script
independently checks split preservation, row/manifest hashes, pair membership,
and wording overlap with the fixed 45-question holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    require(path.is_file(), f"Missing file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing file: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(result, dict), f"Expected JSON object: {path}")
    return result


def read_jsonl(path: Path) -> list[dict]:
    require(path.is_file(), f"Missing file: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        require(isinstance(row, dict), f"Expected JSON object: {path}:{number}")
        rows.append(row)
    require(rows, f"Empty JSONL: {path}")
    return rows


def ids(rows: list[dict], label: str) -> list[str]:
    values = [row.get("id") for row in rows]
    require(all(isinstance(value, str) and value and value == value.strip()
                for value in values), f"Invalid ID in {label}")
    require(len(values) == len(set(values)), f"Repeated ID in {label}")
    return values


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def user_questions(messages: list[dict]) -> list[str]:
    questions = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        require(isinstance(content, str), "Invalid user message")
        if "</retrieved_context>" in content:
            content = content.rsplit("</retrieved_context>", 1)[1]
        question = normalized(content)
        require(bool(question), "Empty user question")
        questions.append(question)
    require(bool(questions), "Training row has no user question")
    return questions


def similarity(left: str, right: str) -> float:
    a, b = set(left.split()), set(right.split())
    return len(a & b) / len(a | b) if a or b else 1.0


def verify(base: Path, build: Path, additions: Path, evaluations: list[Path],
           *, expected_base_rows: int = 1489, expected_validation_rows: int = 66,
           expected_eval_rows: int = 45, wording_cutoff: float = 0.80) -> dict:
    base_manifest = read_json(base / "manifest.json")
    manifest = read_json(build / "manifest.json")
    require(base_manifest.get("method") ==
            "pair_safe_train_embargo_against_fixed_validation_questions",
            "Base build is not the verified Step 6 final-build type")
    require(base_manifest.get("input_token_cap") == 1200 and
            0 < base_manifest.get("input_train_tokens_max", 0) <= 1200,
            "Base build has no verified 1,200-token training cap")
    require(manifest.get("method") ==
            "preserve_base_split_replace_training_ids_append_new_training_ids",
            "Unexpected Step 7 build method")
    require(manifest.get("base_manifest_sha256") == sha(base / "manifest.json"),
            "Step 7 was built from a different base manifest")
    recorded_inputs = manifest.get("input_sha256", {})
    require(isinstance(recorded_inputs, dict), "Step 7 manifest has no source hashes")
    for path in [additions, *evaluations]:
        require(recorded_inputs.get(str(path)) == sha(path),
                f"Step 7 manifest does not match its source: {path}")

    base_train = read_jsonl(base / "train.jsonl")
    base_train_ids = ids(read_jsonl(base / "train_ids.jsonl"), "base training")
    base_validation = read_jsonl(base / "validation.jsonl")
    base_validation_ids = ids(read_jsonl(base / "validation_ids.jsonl"), "base validation")
    train = read_jsonl(build / "train.jsonl")
    train_ids = ids(read_jsonl(build / "train_ids.jsonl"), "new training")
    validation = read_jsonl(build / "validation.jsonl")
    validation_ids = ids(read_jsonl(build / "validation_ids.jsonl"), "new validation")
    specs = read_jsonl(additions)
    added_ids = ids(specs, "Step 7 additions")

    require(len(base_train) == len(base_train_ids) == expected_base_rows,
            f"Expected {expected_base_rows} Step 6 training rows")
    require(len(base_validation) == len(base_validation_ids) == expected_validation_rows,
            f"Expected {expected_validation_rows} Step 6 validation rows")
    require(len(train) == len(train_ids) == len(base_train) + len(specs),
            "Step 7 training row count differs from base + additions")
    require(len(validation) == len(validation_ids) == len(base_validation),
            "Validation row count changed")
    require(train[:len(base_train)] == base_train and
            train_ids[:len(base_train_ids)] == base_train_ids,
            "Step 7 changed an existing training row or its order")
    require(validation == base_validation and validation_ids == base_validation_ids,
            "Step 7 changed validation data")
    require(train_ids[len(base_train_ids):] == added_ids,
            "Added training IDs differ from the Step 7 specs")
    require(not (set(train_ids) & set(validation_ids)),
            "Training and validation share an ID")
    require(manifest.get("added_ids") == added_ids and
            manifest.get("overridden_ids") == [],
            "Step 7 manifest does not describe additions-only training")
    require(manifest.get("train_rows") == len(train) and
            manifest.get("validation_rows") == len(validation),
            "Step 7 manifest row counts differ from the files")
    require(manifest.get("token_cap") == 1200 and
            0 < manifest.get("max_changed_tokens", 0) <= 1200,
            "New examples have not passed the 1,200-token cap")
    require(set(manifest.get("changed_token_lengths", {})) == set(added_ids),
            "Token lengths do not cover exactly the new rows")

    for path, key in (
        (base / "train.jsonl", "base_train_sha256"),
        (base / "train_ids.jsonl", "base_train_ids_sha256"),
        (base / "validation.jsonl", "base_validation_sha256"),
        (base / "validation_ids.jsonl", "base_validation_ids_sha256"),
        (build / "train.jsonl", "train_sha256"),
        (build / "train_ids.jsonl", "train_ids_sha256"),
        (build / "validation.jsonl", "validation_sha256"),
        (build / "validation_ids.jsonl", "validation_ids_sha256"),
    ):
        require(manifest.get(key) == sha(path), f"Manifest hash mismatch: {key}")
    require(base_manifest.get("train_sha256") == sha(base / "train.jsonl") and
            base_manifest.get("train_ids_sha256") == sha(base / "train_ids.jsonl") and
            base_manifest.get("validation_sha256") == sha(base / "validation.jsonl") and
            base_manifest.get("validation_ids_sha256") == sha(base / "validation_ids.jsonl"),
            "Step 6 base files differ from their own manifest")

    eval_rows = [item for path in evaluations for item in read_jsonl(path)]
    eval_ids = ids(eval_rows, "45 held-out questions")
    require(len(eval_rows) == expected_eval_rows,
            f"Expected {expected_eval_rows} held-out questions; found {len(eval_rows)}")
    require(not (set(train_ids) & set(eval_ids)), "Training contains a held-out ID")
    eval_questions = [normalized(item.get("question", "")) for item in eval_rows]
    require(all(eval_questions) and len(eval_questions) == len(set(eval_questions)),
            "Held-out questions are missing or repeated")

    base_questions = [q for row in base_train for q in user_questions(row["messages"])]
    validation_questions = [q for row in validation for q in user_questions(row["messages"])]
    new_questions = [normalized(turn["content"]) for spec in specs
                     for turn in spec.get("turns", []) if turn.get("role") == "user"]
    require(len(new_questions) == len(specs) and all(new_questions),
            "Expected one nonempty user question in each Step 7 spec")
    require(len(new_questions) == len(set(new_questions)),
            "Two Step 7 specs ask the same question")
    max_holdout, max_validation, max_base = 0.0, 0.0, 0.0
    for spec, question in zip(specs, new_questions):
        require(spec.get("review_status") == "candidate",
                f"New example was silently marked approved: {spec.get('id')}")
        citations = set(re.findall(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]",
                                   " ".join(turn["content"] for turn in spec["turns"]
                                            if turn.get("role") == "assistant")))
        require(bool(citations) and citations <= set(spec.get("context_ids", [])),
                f"Citation outside supporting context: {spec['id']}")
        holdout_sim = max(similarity(question, other) for other in eval_questions)
        validation_sim = max(similarity(question, other) for other in validation_questions)
        base_sim = max(similarity(question, other) for other in base_questions)
        max_holdout = max(max_holdout, holdout_sim)
        max_validation = max(max_validation, validation_sim)
        max_base = max(max_base, base_sim)
        require(holdout_sim < wording_cutoff,
                f"New question resembles held-out question: {spec['id']} ({holdout_sim:.3f})")
        require(validation_sim < wording_cutoff,
                f"New question resembles validation question: {spec['id']} ({validation_sim:.3f})")
        require(question not in base_questions,
                f"New question repeats existing training question: {spec['id']}")

    pairs = defaultdict(list)
    for spec in specs:
        if spec.get("pair_id"):
            pairs[spec["pair_id"]].append(spec["id"])
    require(all(len(members) == 2 for members in pairs.values()),
            "A Step 7 contrastive pair was split or has an unexpected size")

    report = {
        "status": "PASS",
        "base_train_rows": len(base_train),
        "new_training_examples": len(specs),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "heldout_questions": len(eval_rows),
        "train_token_cap": 1200,
        "new_train_tokens_max": manifest["max_changed_tokens"],
        "pair_count": len(pairs),
        "max_word_set_similarity_to_heldout": round(max_holdout, 3),
        "max_word_set_similarity_to_validation": round(max_validation, 3),
        "max_word_set_similarity_to_prior_training": round(max_base, 3),
        "note": "Mechanical verification only; this does not establish answer quality.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-build", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--additions", required=True, type=Path)
    parser.add_argument("--eval", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.base_build.resolve(), args.build.resolve(),
                    args.additions.resolve(), [path.resolve() for path in args.eval])
    require(not args.output.exists(), f"Report directory already exists: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "targeted_repair_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "targeted_repair_verification.md").write_text(
        "# Phi-4 targeted repair verification\n\n"
        "Result: **PASS**\n\n"
        f"Training: {report['base_train_rows']} existing + "
        f"{report['new_training_examples']} new = {report['train_rows']} rows.\n\n"
        f"Validation: {report['validation_rows']} unchanged rows.\n\n"
        f"Held-out questions: {report['heldout_questions']} unchanged and excluded from training.\n\n"
        f"Longest new training row: {report['new_train_tokens_max']} tokens "
        f"(limit {report['train_token_cap']}).\n\n"
        "This checks the data files. It does not train or evaluate the model.\n",
        encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
