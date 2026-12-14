"""Read-only question repetition audit for an assembled Phi-4 dataset.

Example (run from the Linux training bundle):

    python scripts/audit_phi4_training_repetition.py \
      --build data/build/combined_unreviewed_cap1200 \
      --output reports/question_repetition_cap1200

The build must contain train.jsonl, train_ids.jsonl, validation.jsonl, and
validation_ids.jsonl. Its rows and IDs must be in the same order. The audit
reports pairs for review; similarity alone is not a reason to delete a row.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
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
                    raise ValueError(f"{path}:{line_number}: expected an object")
                rows.append(row)
    except FileNotFoundError as exc:
        raise ValueError(f"Missing build file: {path}") from exc
    return rows


def normalize_question(value: str) -> str:
    """Ignore case, punctuation and whitespace, but retain the question words."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))


def user_text(content: str) -> str:
    # Rendered SFT examples can prepend retrieved document passages to a user
    # message. Compare the actual question, not those passages.
    if "</retrieved_context>" in content:
        return content.rsplit("</retrieved_context>", 1)[1].strip()
    return content.strip()


def answer_after(messages: list[dict], position: int) -> str:
    for message in messages[position + 1:]:
        if message["role"] == "user":
            break
        if message["role"] == "assistant":
            return " ".join(message["content"].split())[:240]
    return ""


def load_split(build: Path, split: str) -> list[dict]:
    rows_path = build / f"{split}.jsonl"
    ids_path = build / f"{split}_ids.jsonl"
    rows, id_rows = read_jsonl(rows_path), read_jsonl(ids_path)
    if not rows or len(rows) != len(id_rows):
        raise ValueError(f"{split}: empty split or row/ID count mismatch "
                         f"({len(rows)} rows, {len(id_rows)} IDs)")

    questions = []
    seen_ids = set()
    for row_number, (row, id_row) in enumerate(zip(rows, id_rows), 1):
        record_id = id_row.get("id")
        if (not isinstance(record_id, str) or not record_id.strip() or
                record_id != record_id.strip()):
            raise ValueError(f"{ids_path}:{row_number}: missing ID")
        if record_id in seen_ids:
            raise ValueError(f"{ids_path}:{row_number}: duplicate ID {record_id}")
        seen_ids.add(record_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{rows_path}:{row_number}: missing messages")
        found_user = False
        for position, message in enumerate(messages):
            if (not isinstance(message, dict) or
                    message.get("role") not in {"system", "user", "assistant"} or
                    not isinstance(message.get("content"), str)):
                raise ValueError(f"{rows_path}:{row_number}: invalid message")
            if message["role"] != "user":
                continue
            found_user = True
            question = user_text(message["content"])
            normalized = normalize_question(question)
            if not normalized:
                raise ValueError(f"{rows_path}:{row_number}: empty user question")
            questions.append({
                "split": split,
                "id": record_id,
                "row": row_number,
                "user_turn": sum(m["role"] == "user" for m in messages[:position + 1]),
                "question": question,
                "normalized": normalized,
                "answer_snippet": answer_after(messages, position),
            })
        if not found_user:
            raise ValueError(f"{rows_path}:{row_number}: no user question")
    return questions


def location(left: dict, right: dict) -> str:
    if left["split"] != right["split"]:
        return "train_validation"
    return f"within_{left['split']}"


def pair(kind: str, left: dict, right: dict, score: float) -> dict:
    return {
        "kind": kind,
        "location": location(left, right),
        "similarity": round(score, 4),
        "left_split": left["split"],
        "left_id": left["id"],
        "left_row": left["row"],
        "left_user_turn": left["user_turn"],
        "left_question": left["question"],
        "left_answer_snippet": left["answer_snippet"],
        "right_split": right["split"],
        "right_id": right["id"],
        "right_row": right["row"],
        "right_user_turn": right["user_turn"],
        "right_question": right["question"],
        "right_answer_snippet": right["answer_snippet"],
    }


def find_exact(questions: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for question in questions:
        groups[question["normalized"]].append(question)
    matches = []
    for group in groups.values():
        for i, left in enumerate(group):
            for right in group[i + 1:]:
                matches.append(pair("exact", left, right, 1.0))
    return matches


def find_near(questions: list[dict], threshold: float, min_words: int) -> list[dict]:
    """Find word-set Jaccard matches via an inverted index of earlier rows."""
    postings = defaultdict(list)
    term_sets = []
    matches = []
    for current_index, current in enumerate(questions):
        terms = frozenset(current["normalized"].split())
        overlap = Counter()
        if len(terms) >= min_words:
            for term in terms:
                overlap.update(postings[term])
            for previous_index, intersection in overlap.items():
                previous = questions[previous_index]
                previous_terms = term_sets[previous_index]
                if (len(previous_terms) < min_words or
                        previous["normalized"] == current["normalized"]):
                    continue
                score = intersection / (len(terms) + len(previous_terms) - intersection)
                if score >= threshold:
                    matches.append(pair("near", previous, current, score))
        term_sets.append(terms)
        for term in terms:
            postings[term].append(current_index)
    return matches


def audit(build: Path, threshold: float = 0.85, min_words: int = 8) -> dict:
    if not 0 < threshold <= 1:
        raise ValueError("--threshold must be above 0 and at most 1")
    if min_words < 1:
        raise ValueError("--min-words must be at least 1")
    questions = load_split(build, "train") + load_split(build, "validation")
    train_ids = {q["id"] for q in questions if q["split"] == "train"}
    validation_ids = {q["id"] for q in questions if q["split"] == "validation"}
    if train_ids & validation_ids:
        raise ValueError(f"IDs present in both splits: {sorted(train_ids & validation_ids)[:10]}")

    pairs = find_exact(questions) + find_near(questions, threshold, min_words)
    pairs.sort(key=lambda p: (p["kind"] != "exact", -p["similarity"],
                              p["left_split"], p["left_row"], p["right_row"]))
    by_kind_and_location = Counter((p["kind"], p["location"]) for p in pairs)
    return {
        "build": str(build),
        "method": "case/punctuation/whitespace-normalized exact questions; "
                  "word-set Jaccard for near questions",
        "threshold": threshold,
        "min_words_for_near": min_words,
        "note": "Review each pair in context. Similar questions can teach valid contrastive decisions; no rows were removed.",
        "summary": {
            "train_rows": len(train_ids),
            "validation_rows": len(validation_ids),
            "train_user_questions": sum(q["split"] == "train" for q in questions),
            "validation_user_questions": sum(q["split"] == "validation" for q in questions),
            "exact_within_train_pairs": by_kind_and_location["exact", "within_train"],
            "exact_train_validation_pairs": by_kind_and_location["exact", "train_validation"],
            "exact_within_validation_pairs": by_kind_and_location["exact", "within_validation"],
            "near_within_train_pairs": by_kind_and_location["near", "within_train"],
            "near_train_validation_pairs": by_kind_and_location["near", "train_validation"],
            "near_within_validation_pairs": by_kind_and_location["near", "within_validation"],
        },
        "pairs": pairs,
    }


def write_report(report: dict, output: Path) -> None:
    json_path, csv_path = output / "question_repetition.json", output / "question_repetition.csv"
    existing = [path for path in (json_path, csv_path) if path.exists()]
    if existing:
        raise FileExistsError(f"Choose a new report directory; files exist: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    fields = list(pair("", {"split": "", "id": "", "row": 0, "user_turn": 0,
                            "question": "", "answer_snippet": ""},
                       {"split": "", "id": "", "row": 0, "user_turn": 0,
                        "question": "", "answer_snippet": ""}, 0))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["pairs"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path,
                        help="Assembled build directory with train/validation JSONL and ID files")
    parser.add_argument("--output", type=Path,
                        help="Optional new report directory; without it print a summary only")
    parser.add_argument("--threshold", type=float, default=0.85,
                        help="Minimum Jaccard similarity for near pairs (default: 0.85)")
    parser.add_argument("--min-words", type=int, default=8,
                        help="Minimum distinct words in each near-pair question (default: 8)")
    args = parser.parse_args()
    build = args.build.resolve()
    report = audit(build, args.threshold, args.min_words)
    if args.output:
        output = args.output.resolve()
        if output == build or build in output.parents:
            raise ValueError("Report output must be outside the input build directory")
        write_report(report, output)
        print(f"Wrote {output / 'question_repetition.json'} and {output / 'question_repetition.csv'}")
    print(json.dumps(report["summary"], indent=2))
    print("These are review candidates, not automatic deletions.")


if __name__ == "__main__":
    main()
