"""Audit citation links in an assembled Phi-4 training build.

Run this on Linux after the final train/validation JSONL files are built::

    python scripts/audit_phi4_citations.py \
      --build data/build/combined_clean_v1 \
      --corpus corpus/chunks.jsonl \
      --source-specs data/seed/seed_sft.jsonl \
      --source-specs generation/candidates/combined_without_longest.jsonl \
      --output reports/citation_audit_combined_clean_v1

Pass later source-spec override files in build order so their metadata takes
precedence. The tool checks citation IDs and retrieval, not whether prose is
logically supported by the cited passage. It never changes training files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")
CONTEXT_RE = re.compile(r"<retrieved_context>\s*\n?(.*?)\n?</retrieved_context>", re.DOTALL)
CHUNK_HEADER_RE = re.compile(
    r"(?m)^\[([A-Za-z0-9][A-Za-z0-9._-]*)\] [^\n]*\| type: [^\n]*\| status: [^\n]+$"
)
STRUCTURAL = {
    "unknown_citation_id", "citation_not_retrieved", "distractor_cited",
    "unknown_retrieved_id", "source_context_mismatch", "malformed_retrieved_context",
}


def read_jsonl(path: Path) -> list[dict]:
    try:
        stream = path.open(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError(f"Missing input file: {path}") from exc
    rows = []
    with stream:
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
    return rows


def checked_id(value: object, where: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{where}: missing or invalid ID")
    return value


def load_corpus(path: Path) -> dict[str, dict]:
    corpus = {}
    for number, row in enumerate(read_jsonl(path), 1):
        chunk_id = checked_id(row.get("chunk_id"), f"{path}:{number}")
        if chunk_id in corpus:
            raise ValueError(f"{path}:{number}: duplicate chunk ID {chunk_id}")
        if not isinstance(row.get("status"), str):
            raise ValueError(f"{path}:{number}: missing chunk status")
        corpus[chunk_id] = row
    if not corpus:
        raise ValueError(f"Empty corpus: {path}")
    return corpus


def load_source_specs(paths: list[Path]) -> dict[str, dict]:
    """Later files replace earlier specs, matching the targeted-build overlay."""
    specs = {}
    for path in paths:
        seen_in_file = set()
        for number, row in enumerate(read_jsonl(path), 1):
            spec_id = checked_id(row.get("id"), f"{path}:{number}")
            if spec_id in seen_in_file:
                raise ValueError(f"{path}:{number}: duplicate source-spec ID {spec_id}")
            seen_in_file.add(spec_id)
            for field in ("context_ids", "distractor_ids"):
                ids = row.get(field, [])
                if not isinstance(ids, list) or any(
                    not isinstance(value, str) or not value for value in ids
                ):
                    raise ValueError(f"{path}:{number}: invalid {field}")
            specs[spec_id] = row
    return specs


def load_split(build: Path, split: str) -> list[tuple[str, int, list[dict]]]:
    rows_path = build / f"{split}.jsonl"
    ids_path = build / f"{split}_ids.jsonl"
    rows = read_jsonl(rows_path)
    id_rows = read_jsonl(ids_path)
    if not rows or len(rows) != len(id_rows):
        raise ValueError(f"{split}: empty split or row/ID count mismatch "
                         f"({len(rows)} rows, {len(id_rows)} IDs)")
    result = []
    seen = set()
    for number, (row, id_row) in enumerate(zip(rows, id_rows), 1):
        spec_id = checked_id(id_row.get("id"), f"{ids_path}:{number}")
        if spec_id in seen:
            raise ValueError(f"{ids_path}:{number}: duplicate ID {spec_id}")
        seen.add(spec_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{rows_path}:{number}: missing messages")
        for message in messages:
            if (not isinstance(message, dict) or
                message.get("role") not in {"system", "user", "assistant"} or
                not isinstance(message.get("content"), str)):
                raise ValueError(f"{rows_path}:{number}: invalid message")
        if (not any(m["role"] == "user" for m in messages) or
                not any(m["role"] == "assistant" for m in messages)):
            raise ValueError(f"{rows_path}:{number}: expected user and assistant messages")
        result.append((spec_id, number, messages))
    return result


def context_ids(content: str) -> tuple[set[str], bool]:
    """Return rendered chunk IDs and whether context markup is well formed."""
    opens = content.count("<retrieved_context>")
    closes = content.count("</retrieved_context>")
    blocks = CONTEXT_RE.findall(content)
    if opens != closes or len(blocks) != opens:
        return set(), False
    ids = set()
    for block in blocks:
        found = CHUNK_HEADER_RE.findall(block)
        if not found:
            return ids, False
        if len(found) != len(set(found)):
            return ids, False
        ids.update(found)
    return ids, True


def issue(kind: str, **details: object) -> dict:
    return {"kind": kind, "severity": "structural" if kind in STRUCTURAL else "review", **details}


def audit(build: Path, corpus_path: Path,
          source_spec_paths: list[Path] | None = None) -> dict:
    corpus = load_corpus(corpus_path)
    spec_paths = source_spec_paths or []
    specs = load_source_specs(spec_paths)
    train = load_split(build, "train")
    validation = load_split(build, "validation")
    overlap = {item[0] for item in train} & {item[0] for item in validation}
    if overlap:
        raise ValueError(f"IDs present in both splits: {sorted(overlap)[:12]}")

    flagged = []
    counts = Counter()
    for split, entries in (("train", train), ("validation", validation)):
        for spec_id, number, messages in entries:
            counts[split + "_rows"] += 1
            row_issues = []
            retrieved = set()
            all_cited = []
            first_question = ""
            first_answer = ""
            for message in messages:
                content = message["content"]
                if message["role"] == "user":
                    current_ids, valid = context_ids(content)
                    if not valid:
                        row_issues.append(issue("malformed_retrieved_context"))
                    unknown_context = current_ids - corpus.keys()
                    if unknown_context:
                        row_issues.append(issue("unknown_retrieved_id", ids=sorted(unknown_context)))
                    retrieved.update(current_ids)
                    if not first_question:
                        first_question = content.rsplit("</retrieved_context>", 1)[-1].strip()
                elif message["role"] == "assistant":
                    if not first_answer:
                        first_answer = content
                    cited = CITATION_RE.findall(content)
                    all_cited.extend(cited)
                    unknown = set(cited) - corpus.keys()
                    if unknown:
                        row_issues.append(issue("unknown_citation_id", ids=sorted(unknown)))
                    not_retrieved = set(cited) - retrieved
                    if not_retrieved:
                        row_issues.append(issue("citation_not_retrieved", ids=sorted(not_retrieved)))
            counts["citation_occurrences"] += len(all_cited)
            spec = specs.get(spec_id)
            if spec is not None:
                counts["source_spec_matched_rows"] += 1
                declared = set(spec.get("context_ids", [])) | set(spec.get("distractor_ids", []))
                if declared != retrieved:
                    row_issues.append(issue("source_context_mismatch",
                                            declared_ids=sorted(declared),
                                            rendered_ids=sorted(retrieved)))
                distractors = set(all_cited) & set(spec.get("distractor_ids", []))
                if distractors:
                    row_issues.append(issue("distractor_cited", ids=sorted(distractors)))
            elif spec_paths:
                counts["source_spec_missing_rows"] += 1

            if not retrieved and not all_cited:
                row_issues.append(issue("no_context_no_citation"))
            nonapproved = {c: corpus[c]["status"] for c in all_cited
                           if c in corpus and corpus[c]["status"] in {"conflict", "defect"}}
            if nonapproved:
                row_issues.append(issue("cited_conflict_or_defect", chunks=nonapproved))

            if row_issues:
                # Multiple turns can raise the same issue; aggregate ID sets.
                merged = {}
                for item in row_issues:
                    key = item["kind"]
                    if key not in merged:
                        merged[key] = item
                    elif "ids" in item:
                        merged[key]["ids"] = sorted(set(merged[key]["ids"]) | set(item["ids"]))
                row_issues = list(merged.values())
                for item in row_issues:
                    counts["issue:" + item["kind"]] += 1
                if any(item["severity"] == "structural" for item in row_issues):
                    counts["structural_issue_rows"] += 1
                if any(item["severity"] == "review" for item in row_issues):
                    counts["review_flag_rows"] += 1
                flagged.append({
                    "split": split, "id": spec_id, "row": number,
                    "question": first_question, "answer": first_answer,
                    "cited_ids": sorted(set(all_cited)),
                    "retrieved_ids": sorted(retrieved), "issues": row_issues,
                })

    summary = {
        "method": "Citation ID and rendered-context integrity only; no semantic entailment judgment",
        "build": str(build), "corpus": str(corpus_path),
        "source_spec_paths": [str(path) for path in spec_paths],
        "train_rows": counts["train_rows"],
        "validation_rows": counts["validation_rows"],
        "citation_occurrences": counts["citation_occurrences"],
        "source_spec_matched_rows": counts["source_spec_matched_rows"],
        "source_spec_missing_rows": counts["source_spec_missing_rows"],
        "structural_issue_rows": counts["structural_issue_rows"],
        "review_flag_rows": counts["review_flag_rows"],
        "flagged_rows": len(flagged),
        "issue_counts": {key.removeprefix("issue:"): value for key, value in sorted(counts.items())
                         if key.startswith("issue:")},
        "exit_code": 2 if counts["structural_issue_rows"] else 0,
    }
    return {"summary": summary, "flagged": flagged}


def write_report(report: dict, output: Path) -> None:
    summary_path = output / "citation_audit_summary.json"
    flagged_path = output / "citation_audit_flagged.jsonl"
    existing = [path for path in (summary_path, flagged_path) if path.exists()]
    if existing:
        raise FileExistsError(f"Choose a new output directory; report files exist: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    with flagged_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in report["flagged"]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path,
                        help="Directory containing train/validation JSONL and aligned *_ids.jsonl files")
    parser.add_argument("--corpus", required=True, type=Path,
                        help="The exact corpus/chunks.jsonl used to render this build")
    parser.add_argument("--source-specs", action="append", type=Path, default=[],
                        help="Optional full source-spec JSONL; repeat in override order for distractor checks")
    parser.add_argument("--output", required=True, type=Path,
                        help="New report directory outside the input build")
    args = parser.parse_args(argv)
    build, corpus_path, output = args.build.resolve(), args.corpus.resolve(), args.output.resolve()
    if output == build or build in output.parents:
        parser.error("Report output must be outside the input build directory")
    try:
        report = audit(build, corpus_path, [path.resolve() for path in args.source_specs])
        write_report(report, output)
    except (ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report["summary"], indent=2))
    return report["summary"]["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
