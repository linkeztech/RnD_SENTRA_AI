"""Compare two saved prompt-first runs against draft held-out decision labels.

Prints a terminal review table. This is a polarity and route regression check,
not an evidence-grounded accuracy score; inspect raw answers and passages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


FOCUS = {"COV-016", "COV-038", "COV-046", "COV-048", "COV-055",
         "COV-072", "COV-085", "COV-089", "COV-096"}
OPENING = re.compile(r"(?i)^\s*(?:(?:decision|answer):\s*)?"
                     r"(approve|accept|yes|reject|no|insufficient|conditional)\b")


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    result = {}
    for row in rows:
        row_id = row.get("test_id") or row.get("id")
        if not isinstance(row_id, str) or row_id in result:
            raise ValueError(f"Missing or duplicate ID in {path}: {row_id!r}")
        result[row_id] = row
    return result


def observed_decision(case: dict) -> str | None:
    mode = case.get("answer_mode")
    output = (case.get("outputs") or {}).get(mode) or {}
    inspection = output.get("inspection") or {}
    value = inspection.get("decision") or inspection.get("inferred_decision")
    if not value:
        raw = output.get("raw_draft") or output.get("displayed_answer") or ""
        match = OPENING.match(raw)
        value = match.group(1) if match else None
    if not value:
        return None
    value = value.casefold()
    return ("approve" if value in {"approve", "accept", "yes"} else
            "reject" if value in {"reject", "no"} else value)


def comparison(expected: str, observed: str | None) -> str:
    if expected not in {"approve", "reject"} or observed not in {"approve", "reject"}:
        return "review"
    return "match" if expected == observed else "mismatch"


def review_signal(case: dict) -> str:
    output = (case.get("outputs") or {}).get(case.get("answer_mode")) or {}
    review = output.get("semantic_review") or {}
    if review.get("status") != "PROVISIONAL_MODEL_REVIEW":
        return "unavailable"
    statuses = {check.get("status") for check in
                (review.get("checks") or {}).values() if isinstance(check, dict)}
    return ("concern" if "concern" in statuses else
            "unclear" if "unclear" in statuses else "pass")


def run(baseline_path: Path, candidate_path: Path, questions_path: Path) -> int:
    baseline = load_jsonl(baseline_path)
    candidate = load_jsonl(candidate_path)
    questions = load_jsonl(questions_path)
    if not candidate or not set(candidate) <= set(baseline) or not set(candidate) <= set(questions):
        raise ValueError("Candidate IDs must be a nonempty subset of baseline and question IDs")
    rows = []
    regressions = []
    for row_id, question in questions.items():
        if row_id not in candidate:
            continue
        expected = question.get("expected_decision") or ""
        before = observed_decision(baseline[row_id])
        after = observed_decision(candidate[row_id])
        before_check = comparison(expected, before)
        after_check = comparison(expected, after)
        if before_check == "match" and after_check == "mismatch":
            regressions.append(row_id)
        mode_before = baseline[row_id].get("answer_mode") or "error"
        mode_after = candidate[row_id].get("answer_mode") or "error"
        if row_id in FOCUS or before_check != after_check or mode_before != mode_after:
            rows.append((row_id, expected, before or "?", after or "?",
                         mode_before + ">" + mode_after,
                         before_check + ">" + after_check,
                         review_signal(candidate[row_id])))
    print("Decision and route regression review (draft labels; semantic review required)")
    print("ID       expected    before       after        route                check              audit")
    for row in rows:
        print(f"{row[0]:<8} {row[1]:<11} {row[2]:<12} {row[3]:<12} "
              f"{row[4]:<20} {row[5]:<18} {row[6]}")
    print(f"Cases: {len(candidate)}; explicit decision regressions: {len(regressions)}")
    if regressions:
        print("Regressions: " + ", ".join(regressions))
    print("Read each changed raw answer with prompt_context; this table does not verify claim support.")
    return 1 if regressions else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args.baseline, args.candidate, args.questions)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
