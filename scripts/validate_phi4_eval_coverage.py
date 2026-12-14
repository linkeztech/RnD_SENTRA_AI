"""Validate a source-grounded Phi-4 evaluation candidate before generation.

This is a structural and leakage check. It does not certify that every target
answer is substantively correct; a subject-matter reviewer must do that.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


DECISIONS = {"approve", "reject", "conditional", "needs_info", "explain", "escalate"}


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def normalize(text):
    if not isinstance(text, str):
        return ""
    # Rendered training rows prepend retrieved passages to the first user turn.
    return " ".join(text.rsplit("</retrieved_context>", 1)[-1].split()).casefold()


def questions_in(row):
    if isinstance(row.get("question"), str):
        yield row["question"]
    for key in ("turns", "messages"):
        for turn in row.get(key, []):
            if isinstance(turn, dict) and turn.get("role") == "user":
                yield turn.get("content", "")


def word_set(text):
    return set(re.findall(r"[a-z0-9]+", normalize(text)))


def validate(rows, corpus_rows, comparisons):
    errors = []
    corpus = {}
    for chunk in corpus_rows:
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in corpus:
            errors.append(f"missing or repeated corpus chunk ID: {chunk_id!r}")
        else:
            corpus[chunk_id] = chunk
    ids = []
    questions = []
    pair_groups = defaultdict(list)
    used_chunks = set()
    decisions = Counter()
    areas = Counter()
    variants = Counter()
    for number, row in enumerate(rows, 1):
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            errors.append(f"row {number}: missing ID")
            row_id = f"ROW-{number}"
        ids.append(row_id)
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{row_id}: missing question")
            question = ""
        questions.append(normalize(question))
        decision = row.get("expected_decision")
        if decision not in DECISIONS:
            errors.append(f"{row_id}: invalid expected_decision {decision!r}")
        decisions[decision] += 1
        area = row.get("coverage_area")
        if not isinstance(area, str) or not area.strip():
            errors.append(f"{row_id}: missing coverage_area")
        areas[area] += 1
        context = row.get("context_ids")
        distractors = row.get("distractor_ids")
        if not isinstance(context, list) or not context or any(
                not isinstance(value, str) or not value for value in context):
            errors.append(f"{row_id}: context_ids must contain source IDs")
            context = []
        if not isinstance(distractors, list) or any(
                not isinstance(value, str) or not value for value in distractors):
            errors.append(f"{row_id}: distractor_ids must be a list of IDs")
            distractors = []
        if len(context + distractors) != len(set(context + distractors)):
            errors.append(f"{row_id}: repeated or overlapping passage IDs")
        for chunk_id in context + distractors:
            if chunk_id not in corpus:
                errors.append(f"{row_id}: unknown corpus passage {chunk_id}")
        used_chunks.update(context)
        for chunk_id in context:
            chunk = corpus.get(chunk_id)
            if chunk and chunk.get("status") in {"conflict", "defect"}:
                points = row.get("must_cover")
                joined = " ".join([question] + (
                    points if isinstance(points, list) and all(
                        isinstance(point, str) for point in points) else []))
                if not any(word in joined.casefold() for word in (
                        "conflict", "missing", "not resolved", "inference")):
                    errors.append(f"{row_id}: conflict/defect passage {chunk_id} "
                                  "needs explicit source-status handling")
        for key in ("must_cover", "must_not"):
            value = row.get(key)
            if not isinstance(value, list) or not value or any(
                    not isinstance(point, str) or not point.strip()
                    for point in value):
                errors.append(f"{row_id}: {key} must be nonempty text list")
        if row.get("review_status") != "draft-needs-SME":
            errors.append(f"{row_id}: review_status must remain draft-needs-SME")
        if row.get("evaluation_set") != "coverage-candidate-not-training":
            errors.append(f"{row_id}: incorrect evaluation_set label")
        if row.get("evaluation_role") != "fresh_candidate":
            errors.append(f"{row_id}: incorrect evaluation_role label")
        if not isinstance(row.get("critical"), bool):
            errors.append(f"{row_id}: critical must be boolean")
        variant = row.get("system_variant")
        if variant is not None and (not isinstance(variant, int) or
                                    isinstance(variant, bool) or
                                    variant not in range(4)):
            errors.append(f"{row_id}: invalid system_variant {variant!r}")
        variants[str(variant)] += 1
        pair_id = row.get("pair_id")
        if pair_id is not None:
            if not isinstance(pair_id, str) or not pair_id.strip():
                errors.append(f"{row_id}: invalid pair_id")
            else:
                pair_groups[pair_id].append(row)

    if len(ids) != len(set(ids)):
        errors.append("duplicate evaluation IDs")
    if len(questions) != len(set(questions)):
        errors.append("duplicate evaluation questions")
    for pair_id, pair in pair_groups.items():
        if len(pair) != 2:
            errors.append(f"{pair_id}: expected exactly two paired cases")
            continue
        if {item["expected_decision"] for item in pair} != {"approve", "reject"}:
            errors.append(f"{pair_id}: decisions must be approve and reject")
        if pair[0].get("context_ids") != pair[1].get("context_ids") or (
                pair[0].get("system_variant") != pair[1].get("system_variant")):
            errors.append(f"{pair_id}: paired passages and prompt variant differ")

    prior_ids = set()
    prior_questions = {}
    for label, comparison_rows in comparisons:
        for row in comparison_rows:
            if isinstance(row.get("id"), str):
                prior_ids.add(row["id"])
            if isinstance(row.get("test_id"), str):
                prior_ids.add(row["test_id"])
            for question in questions_in(row):
                normalized = normalize(question)
                if normalized:
                    prior_questions.setdefault(normalized, label)
    for row_id, question in zip(ids, questions):
        if row_id in prior_ids:
            errors.append(f"{row_id}: ID overlaps comparison data")
        if question in prior_questions:
            errors.append(f"{row_id}: exact question overlaps {prior_questions[question]}")

    corpus_docs = {chunk.get("doc") for chunk in corpus_rows}
    covered_docs = {corpus[chunk_id].get("doc") for chunk_id in used_chunks
                    if chunk_id in corpus}
    missing_docs = sorted(corpus_docs - covered_docs)
    if missing_docs:
        errors.append(f"missing corpus documents: {missing_docs}")
    prd_chapters = {str(chunk.get("section", "")).split(".", 1)[0]
                    for chunk in corpus_rows if chunk.get("doc") == "PRD"}
    covered_chapters = {str(corpus[chunk_id].get("section", "")).split(".", 1)[0]
                        for chunk_id in used_chunks
                        if chunk_id in corpus and corpus[chunk_id].get("doc") == "PRD"}
    missing_chapters = sorted(prd_chapters - covered_chapters, key=lambda x: int(x))
    if missing_chapters:
        errors.append(f"missing PRD chapters: {missing_chapters}")

    prior_words = [(label, question, word_set(question))
                   for question, label in prior_questions.items()]
    closest = []
    for row in rows:
        query_words = word_set(row.get("question", ""))
        best = (0.0, None)
        for label, _, candidate_words in prior_words:
            union = query_words | candidate_words
            score = len(query_words & candidate_words) / len(union) if union else 0.0
            if score > best[0]:
                best = (score, label)
        closest.append({"id": row.get("id"), "max_word_jaccard": round(best[0], 3),
                        "comparison_source": best[1]})
    closest.sort(key=lambda item: item["max_word_jaccard"], reverse=True)
    return {
        "valid": not errors, "errors": errors,
        "evaluation_questions": len(rows),
        "decision_counts": dict(decisions),
        "contrastive_pairs": len(pair_groups),
        "focused_unpaired": len(rows) - 2 * len(pair_groups),
        "coverage_areas": len(areas),
        "corpus_documents_covered": sorted(covered_docs),
        "prd_chapters_covered": sorted(covered_chapters, key=lambda x: int(x)),
        "unique_context_passages": len(used_chunks),
        "prompt_variant_counts": dict(variants),
        "comparison_questions": len(prior_questions),
        "closest_word_overlap": closest[:10],
        "scope": ("Structural checks and exact-question leakage only. Passage support, "
                  "decision correctness, and semantic novelty need human review."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--compare", action="append", type=Path, default=[],
                        help="Prior evaluation, spec, train, or validation JSONL; repeat")
    parser.add_argument("--report", type=Path,
                        help="New JSON report path; existing files are not overwritten")
    args = parser.parse_args()
    comparisons = [(str(path), read_jsonl(path)) for path in args.compare]
    report = validate(read_jsonl(args.eval), read_jsonl(args.corpus), comparisons)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    print(serialized)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
