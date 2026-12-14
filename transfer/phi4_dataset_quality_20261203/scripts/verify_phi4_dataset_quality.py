"""Verify a targeted data-quality build against the verified Step 7 split.

The Linux builder checks the pinned Phi-4 tokenizer before writing its output.
This independent check verifies lineage, split preservation, declared changes,
file hashes, and separation from the fixed 45-question development evaluation.
It does not assess whether an answer's claims are true or improve model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


BASE_ROWS = 1503
VALIDATION_ROWS = 66
EVAL_ROWS = 45
TOKEN_CAP = 1200
WORDING_CUTOFF = 0.80
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")
CONTEXT_HEADER_RE = re.compile(r"^\[([A-Za-z0-9][A-Za-z0-9._-]*)\] .+ \| type: .+ \| status:", re.MULTILINE)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    require(path.is_file(), f"Missing file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path, *, allow_empty: bool = False) -> list[dict]:
    require(path.is_file(), f"Missing file: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        require(isinstance(row, dict), f"Expected JSON object: {path}:{number}")
        rows.append(row)
    require(allow_empty or bool(rows), f"Empty JSONL: {path}")
    return rows


def ids(rows: list[dict], label: str) -> list[str]:
    values = [row.get("id") for row in rows]
    require(all(isinstance(value, str) and value and value == value.strip()
                for value in values), f"Invalid ID in {label}")
    require(len(values) == len(set(values)), f"Repeated ID in {label}")
    return values


def normalize(value: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def questions(messages: list[dict], label: str) -> list[str]:
    require(isinstance(messages, list) and messages, f"Missing messages: {label}")
    result = []
    for message in messages:
        require(isinstance(message, dict), f"Invalid message: {label}")
        if message.get("role") != "user":
            continue
        content = message.get("content")
        require(isinstance(content, str), f"Invalid user content: {label}")
        if "</retrieved_context>" in content:
            content = content.rsplit("</retrieved_context>", 1)[1]
        value = normalize(content)
        require(bool(value), f"Empty user question: {label}")
        result.append(value)
    require(bool(result), f"No user question: {label}")
    return result


def spec_questions(spec: dict) -> list[str]:
    turns = spec.get("turns")
    require(isinstance(turns, list) and turns, f"Invalid turns: {spec.get('id')}")
    result = [normalize(turn.get("content", "")) for turn in turns
              if isinstance(turn, dict) and turn.get("role") == "user"]
    require(result and all(result), f"Missing user question: {spec.get('id')}")
    return result


def similarity(left: str, right: str) -> float:
    a, b = set(left.split()), set(right.split())
    return len(a & b) / len(a | b) if a or b else 1.0


def check_rendered_citations(rows: list[dict], row_ids: list[str],
                             corpus_ids: set[str]) -> dict:
    """Check every final training answer against its rendered source block."""
    markers = 0
    cited_ids: set[str] = set()
    uncited_without_context = 0
    for row_id, row in zip(row_ids, rows):
        available: set[str] = set()
        for message in row["messages"]:
            if message.get("role") != "user":
                continue
            content = message["content"]
            has_start = "<retrieved_context>" in content
            has_end = "</retrieved_context>" in content
            require(has_start == has_end,
                    f"Unbalanced retrieved context in training row: {row_id}")
            if has_start:
                require(content.count("<retrieved_context>") == 1 and
                        content.count("</retrieved_context>") == 1,
                        f"Repeated retrieved context block: {row_id}")
                block = content.split("<retrieved_context>", 1)[1].split(
                    "</retrieved_context>", 1)[0]
                headers = CONTEXT_HEADER_RE.findall(block)
                require(headers and len(headers) == len(set(headers)),
                        f"Missing or repeated retrieved passage header: {row_id}")
                require(set(headers) <= corpus_ids,
                        f"Unknown retrieved passage in training row: {row_id}")
                available.update(headers)
        for message in row["messages"]:
            if message.get("role") != "assistant":
                continue
            citations = CITATION_RE.findall(message["content"])
            require(citations or not available,
                    f"Answer has retrieved context but no citation: {row_id}")
            if not citations:
                uncited_without_context += 1
            for citation in citations:
                require(citation in available,
                        f"Answer cites a passage outside its retrieved context: "
                        f"{row_id} [{citation}]")
                markers += 1
                cited_ids.add(citation)
    return {
        "citation_markers_checked": markers,
        "distinct_cited_passages": len(cited_ids),
        "answer_turns_without_citation_or_context": uncited_without_context,
    }


def verify(base: Path, build: Path, overrides_path: Path, additions_path: Path,
           drops_path: Path, eval_path: Path, corpus_path: Path) -> dict:
    base_manifest = read_json(base / "manifest.json")
    manifest = read_json(build / "manifest.json")
    require(base.name == "combined_cleaned_step7_20261202",
            "Base must be the verified Step 7 build")
    require(base_manifest.get("name") == base.name and
            base_manifest.get("method") ==
            "preserve_base_split_replace_training_ids_append_new_training_ids",
            "Unexpected Step 7 base manifest")
    require(base_manifest.get("train_rows") == BASE_ROWS and
            base_manifest.get("validation_rows") == VALIDATION_ROWS and
            base_manifest.get("token_cap") == TOKEN_CAP and
            0 < base_manifest.get("max_changed_tokens", 0) <= TOKEN_CAP,
            "Step 7 base has unexpected counts or token-cap record")
    require(manifest.get("method") ==
            "preserve_base_split_drop_duplicate_training_ids_replace_training_ids_append_new_training_ids",
            "Unexpected new build method")
    require(Path(manifest.get("base_build", "")).resolve() == base,
            "New build does not name the selected Step 7 base")
    require(manifest.get("base_manifest_sha256") == sha(base / "manifest.json"),
            "New build does not match the Step 7 manifest")

    base_files = {
        "train_sha256": "train.jsonl",
        "train_ids_sha256": "train_ids.jsonl",
        "validation_sha256": "validation.jsonl",
        "validation_ids_sha256": "validation_ids.jsonl",
    }
    new_base_keys = {
        "base_train_sha256": "train.jsonl",
        "base_train_ids_sha256": "train_ids.jsonl",
        "base_validation_sha256": "validation.jsonl",
        "base_validation_ids_sha256": "validation_ids.jsonl",
    }
    for key, filename in base_files.items():
        require(base_manifest.get(key) == sha(base / filename),
                f"Step 7 base hash mismatch: {key}")
        require(manifest.get(key) == sha(build / filename),
                f"New build hash mismatch: {key}")
    for key, filename in new_base_keys.items():
        require(manifest.get(key) == sha(base / filename),
                f"New build references the wrong base file: {key}")

    recorded = manifest.get("input_sha256")
    require(isinstance(recorded, dict), "Missing input hashes in new manifest")
    for path in (overrides_path, additions_path, drops_path, eval_path, corpus_path):
        require(recorded.get(str(path)) == sha(path),
                f"New manifest does not match input: {path}")

    base_train = read_jsonl(base / "train.jsonl")
    base_train_ids = ids(read_jsonl(base / "train_ids.jsonl"), "Step 7 training")
    base_validation = read_jsonl(base / "validation.jsonl")
    base_validation_ids = ids(read_jsonl(base / "validation_ids.jsonl"),
                              "Step 7 validation")
    train = read_jsonl(build / "train.jsonl")
    train_ids = ids(read_jsonl(build / "train_ids.jsonl"), "new training")
    validation = read_jsonl(build / "validation.jsonl")
    validation_ids = ids(read_jsonl(build / "validation_ids.jsonl"),
                         "new validation")
    corpus_rows = read_jsonl(corpus_path)
    corpus_ids = [row.get("chunk_id") for row in corpus_rows]
    require(all(isinstance(value, str) and value for value in corpus_ids) and
            len(corpus_ids) == len(set(corpus_ids)),
            "Corpus has missing or repeated passage IDs")
    overrides = read_jsonl(overrides_path, allow_empty=True)
    additions = read_jsonl(additions_path)
    drops = read_jsonl(drops_path)
    override_ids = ids(overrides, "overrides")
    addition_ids = ids(additions, "additions")
    drop_ids = ids(drops, "drops")
    drop_set = set(drop_ids)
    drop_representatives = {}
    for row in drops:
        representative = row.get("duplicate_of")
        require(isinstance(representative, str) and representative and
                representative == representative.strip() and
                representative != row["id"],
                f"Invalid duplicate_of for dropped row: {row['id']}")
        drop_representatives[row["id"]] = representative
    require(not set(override_ids) & set(addition_ids),
            "An ID appears as both an override and an addition")
    require(not drop_set & set(override_ids),
            "An ID appears as both a drop and an override")
    require(len(base_train) == len(base_train_ids) == BASE_ROWS,
            f"Expected {BASE_ROWS} Step 7 training rows")
    require(len(base_validation) == len(base_validation_ids) == VALIDATION_ROWS,
            f"Expected {VALIDATION_ROWS} Step 7 validation rows")
    require(set(override_ids) <= set(base_train_ids),
            "An override ID is missing from Step 7 training")
    require(drop_set <= set(base_train_ids),
            "A drop ID is missing from Step 7 training")
    require(not set(addition_ids) & (set(base_train_ids) | set(base_validation_ids)),
            "An addition ID already exists in the Step 7 split")
    retained_ids = [row_id for row_id in base_train_ids if row_id not in drop_set]
    require(len(train) == len(train_ids) == len(retained_ids) + len(additions),
            "New training count differs from retained base plus additions")
    require(train_ids == retained_ids + addition_ids,
            "Retained training IDs were reordered or additions were not appended")
    require(not set(train_ids) & set(validation_ids),
            "New training and validation share an ID")
    require(validation_ids == base_validation_ids and
            validation == base_validation,
            "Validation rows or IDs changed")
    require(sha(build / "validation.jsonl") == sha(base / "validation.jsonl") and
            sha(build / "validation_ids.jsonl") == sha(base / "validation_ids.jsonl"),
            "Validation files are not byte-identical")
    base_by_id = dict(zip(base_train_ids, base_train))
    train_by_id = dict(zip(train_ids, train))
    for row_id in drop_ids:
        representative = drop_representatives[row_id]
        require(representative in retained_ids,
                f"Drop representative is absent or also dropped: {row_id} -> {representative}")
        require(questions(base_by_id[row_id]["messages"], row_id) ==
                questions(base_by_id[representative]["messages"], representative),
                f"Dropped row does not duplicate its retained training question: "
                f"{row_id} -> {representative}")
    actual_changes = {row_id for row_id in retained_ids
                      if base_by_id[row_id] != train_by_id[row_id]}
    require(actual_changes == set(override_ids),
            "Changed training rows do not match exactly the declared override IDs: "
            f"actual={sorted(actual_changes)}, declared={sorted(override_ids)}")
    require(manifest.get("overridden_ids") == override_ids and
            manifest.get("dropped_ids") == drop_ids and
            manifest.get("drop_duplicate_of") == drop_representatives and
            manifest.get("dropped_rows") == len(drop_ids) and
            manifest.get("added_ids") == addition_ids,
            "Manifest change IDs differ from source files")
    require(manifest.get("train_rows") == len(train) and
            manifest.get("validation_rows") == len(validation),
            "Manifest row counts differ from output files")

    changed = manifest.get("changed_token_lengths")
    require(isinstance(changed, dict) and
            set(changed) == set(override_ids) | set(addition_ids),
            "Token-length records do not cover exactly the changed/new rows")
    require(manifest.get("token_cap") == TOKEN_CAP and
            all(isinstance(value, int) and not isinstance(value, bool) and
                0 < value <= TOKEN_CAP for value in changed.values()) and
            manifest.get("max_changed_tokens") == max(changed.values()),
            "Modified/new examples did not pass the 1,200-token check")

    eval_rows = read_jsonl(eval_path)
    eval_ids = ids(eval_rows, "held-out evaluation")
    require(len(eval_rows) == EVAL_ROWS,
            f"Expected {EVAL_ROWS} held-out questions; found {len(eval_rows)}")
    require(not set(train_ids) & set(eval_ids),
            "A held-out ID appears in training")
    eval_questions = [normalize(row.get("question", "")) for row in eval_rows]
    require(all(eval_questions) and len(set(eval_questions)) == EVAL_ROWS,
            "Held-out questions are empty or repeated")
    eval_set = set(eval_questions)
    base_questions = {row_id: questions(row["messages"], row_id)
                      for row_id, row in zip(base_train_ids, base_train)}
    validation_questions = [q for row in validation
                            for q in questions(row["messages"], "validation")]
    all_train_questions = [q for row_id, row in zip(train_ids, train)
                           for q in questions(row["messages"], row_id)]
    require(not eval_set & set(all_train_questions),
            "A held-out question appears verbatim in training")
    question_sequences = [tuple(questions(row["messages"], row_id))
                          for row_id, row in zip(train_ids, train)]
    require(len(set(question_sequences)) == len(question_sequences),
            "An exact training question sequence is repeated")
    repeated_individual_turns = sum(
        count - 1 for count in Counter(all_train_questions).values() if count > 1
    )
    citation_report = check_rendered_citations(train, train_ids, set(corpus_ids))

    changed_specs = overrides + additions
    max_eval_similarity = 0.0
    max_validation_similarity = 0.0
    max_prior_similarity = 0.0
    addition_questions: set[str] = set()
    for spec in changed_specs:
        spec_id = spec["id"]
        source_questions = spec_questions(spec)
        if spec_id in override_ids:
            require(source_questions == base_questions[spec_id],
                    f"Override changed the original user question: {spec_id}")
        rendered_questions = questions(
            train[train_ids.index(spec_id)]["messages"], spec_id)
        require(source_questions == rendered_questions,
                f"Rendered question differs from spec: {spec_id}")
        require(train[train_ids.index(spec_id)]["messages"][-1].get("content") ==
                spec["turns"][-1].get("content"),
                f"Rendered answer differs from spec: {spec_id}")
        citations = set(re.findall(
            r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]",
            " ".join(turn.get("content", "") for turn in spec["turns"]
                     if turn.get("role") == "assistant")))
        require(citations <= set(spec.get("context_ids", [])),
                f"Answer cites a distractor or unavailable passage: {spec_id}")
        for question in source_questions:
            eval_similarity = max(similarity(question, item)
                                  for item in eval_questions)
            validation_similarity = max(similarity(question, item)
                                        for item in validation_questions)
            max_eval_similarity = max(max_eval_similarity, eval_similarity)
            max_validation_similarity = max(max_validation_similarity,
                                            validation_similarity)
            require(eval_similarity < WORDING_CUTOFF,
                    f"Question too similar to held-out evaluation: "
                    f"{spec_id} ({eval_similarity:.3f})")
            require(validation_similarity < WORDING_CUTOFF,
                    f"Question too similar to validation: "
                    f"{spec_id} ({validation_similarity:.3f})")
            if spec_id in addition_ids:
                require(question not in addition_questions,
                        f"Repeated new question: {spec_id}")
                require(not any(question in prior for prior in
                                base_questions.values()),
                        f"New question repeats a prior training question: {spec_id}")
                addition_questions.add(question)
            else:
                require(question not in addition_questions,
                        f"Override question repeats an addition: {spec_id}")
            prior = [prior_question for prior_id, prior_questions in
                     base_questions.items() if prior_id != spec_id and prior_id not in drop_set
                     for prior_question in prior_questions]
            if prior:
                max_prior_similarity = max(max_prior_similarity,
                    max(similarity(question, item) for item in prior))

    # An override may correct one side of a pair already present in the base.
    # New pairs, by contrast, must arrive together.
    pairs: dict[str, list[str]] = defaultdict(list)
    for spec in additions:
        if spec.get("pair_id"):
            pairs[spec["pair_id"]].append(spec["id"])
    require(all(len(members) == 2 for members in pairs.values()),
            "A new contrastive pair is incomplete")
    statuses = Counter(str(spec.get("review_status", "missing"))
                       for spec in changed_specs)
    require(manifest.get("experimental_unreviewed_data") ==
            any(spec.get("review_status") != "approved"
                for spec in changed_specs),
            "Manifest review-status flag does not match the source specs")
    return {
        "status": "PASS",
        "base_training_rows": BASE_ROWS,
        "dropped_duplicate_rows": len(drop_ids),
        "overridden_training_rows": len(override_ids),
        "new_training_rows": len(addition_ids),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "heldout_questions": len(eval_rows),
        "remaining_exact_question_sequences": 0,
        "repeated_individual_question_turns": repeated_individual_turns,
        **citation_report,
        "token_cap": TOKEN_CAP,
        "longest_changed_row_tokens": max(changed.values()),
        "max_word_set_similarity_to_heldout": round(max_eval_similarity, 3),
        "max_word_set_similarity_to_validation": round(max_validation_similarity, 3),
        "max_word_set_similarity_to_prior_training": round(max_prior_similarity, 3),
        "new_paired_groups": len(pairs),
        "source_review_statuses": dict(statuses),
        "note": "Mechanical verification only; answer quality and human approval are not established.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-build", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--overrides", required=True, type=Path)
    parser.add_argument("--additions", required=True, type=Path)
    parser.add_argument("--drop-ids", required=True, type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify(*(path.resolve() for path in (
        args.base_build, args.build, args.overrides, args.additions,
        args.drop_ids, args.eval, args.corpus)))
    require(not args.output.exists(), f"Report output already exists: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "quality_dataset_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "quality_dataset_verification.md").write_text(
        "# Phi-4 data quality build verification\n\n"
        "Result: **PASS**\n\n"
        f"Training: {report['base_training_rows']} previous rows, "
        f"{report['dropped_duplicate_rows']} duplicate questions removed, "
        f"{report['overridden_training_rows']} replaced in place, "
        f"{report['new_training_rows']} appended; "
        f"{report['training_rows']} total.\n\n"
        f"Validation: {report['validation_rows']} byte-identical rows.\n\n"
        f"Held-out evaluation: {report['heldout_questions']} questions "
        "excluded from training.\n\n"
        f"Exact repeated question sequences remaining: "
        f"{report['remaining_exact_question_sequences']}; "
        f"individual question turns reused in distinct conversations: "
        f"{report['repeated_individual_question_turns']}.\n\n"
        f"Citations: {report['citation_markers_checked']} markers checked "
        f"against rendered source passages in all training rows.\n\n"
        f"Longest changed/new row: {report['longest_changed_row_tokens']} "
        f"tokens (limit {TOKEN_CAP}).\n\n"
        f"Source review statuses: {report['source_review_statuses']}.\n\n"
        "This verifies dataset structure and lineage. It does not train the "
        "model or establish answer quality.\n",
        encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
