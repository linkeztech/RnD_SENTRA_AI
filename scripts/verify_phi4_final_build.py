"""Independently verify the final Phi-4 training build on the Linux host.

Run after the Step 5 build. This is read-only for the dataset and does not
load the model or start training. It uses the pinned tokenizer and the V3
bundle's common.encode, exactly as train_phi4_qlora.py does for labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_phi4_citations import audit as citation_audit
from audit_phi4_training_repetition import (audit as repetition_audit,
                                             load_split as load_questions,
                                             normalize_question)
from build_phi4_validation_embargo import load_pair_groups


class VerificationError(ValueError):
    """A final-build safety check failed."""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise VerificationError(f"Missing file: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise VerificationError(f"{path}:{number}: invalid JSON: {error}") from error
        require(isinstance(row, dict), f"{path}:{number}: expected JSON object")
        rows.append(row)
    return rows


def read_manifest(path: Path) -> dict:
    require(path.is_file(), f"Missing manifest: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise VerificationError(f"Invalid manifest: {path}: {error}") from error
    require(isinstance(data, dict), f"Manifest is not an object: {path}")
    return data


def verify_recorded_inputs(manifest: dict, *, label: str, required: list[Path]) -> None:
    """Check every source hash recorded by a builder, plus required files."""
    recorded = manifest.get("input_sha256")
    require(isinstance(recorded, dict) and recorded,
            f"{label} manifest has no input SHA256 records")
    resolved = {}
    for name, expected in recorded.items():
        require(isinstance(name, str) and isinstance(expected, str) and expected,
                f"{label} manifest has an invalid input SHA256 record")
        path = Path(name).resolve()
        require(path not in resolved, f"{label} manifest repeats input {path}")
        require(path.is_file(), f"{label} source file is missing: {path}")
        require(sha(path) == expected,
                f"{label} source file differs from manifest: {path}")
        resolved[path] = expected
    for path in required:
        require(path.resolve() in resolved,
                f"{label} manifest does not record required source: {path}")


def verify_base_files(base_build: Path, parent_manifest: dict) -> None:
    for name, key in (("train.jsonl", "base_train_sha256"),
                      ("train_ids.jsonl", "base_train_ids_sha256"),
                      ("validation.jsonl", "base_validation_sha256"),
                      ("validation_ids.jsonl", "base_validation_ids_sha256"),
                      ("removed_ids.jsonl", "base_removed_ids_sha256")):
        path = base_build / name
        require(path.is_file() and parent_manifest.get(key) == sha(path),
                f"Reconstructed base {name} differs from Step 4 provenance")
    prior = parent_manifest.get("base_prior_removed_ids_sha256")
    if prior is not None:
        path = base_build / "prior_removed_ids.jsonl"
        require(path.is_file() and prior == sha(path),
                "Reconstructed base prior_removed_ids.jsonl differs from Step 4 provenance")


def checked_split(build: Path, split: str, manifest: dict) -> tuple[list[str], list[dict]]:
    data_path = build / f"{split}.jsonl"
    ids_path = build / f"{split}_ids.jsonl"
    for path, key in ((data_path, f"{split}_sha256"),
                      (ids_path, f"{split}_ids_sha256")):
        require(path.is_file(), f"Missing file: {path}")
        require(manifest.get(key) == sha(path), f"{path} differs from its manifest SHA256")
    data, id_rows = read_jsonl(data_path), read_jsonl(ids_path)
    require(data and len(data) == len(id_rows), f"{split}: empty data or row/ID count mismatch")
    ids = [item.get("id") for item in id_rows]
    require(all(isinstance(item, str) and item and item == item.strip() for item in ids),
            f"{split}: invalid ID")
    require(len(ids) == len(set(ids)), f"{split}: duplicate IDs")
    require(manifest.get(f"{split}_rows") == len(ids),
            f"{split}: manifest row count disagrees with files")
    for number, row in enumerate(data, 1):
        messages = row.get("messages")
        require(isinstance(messages, list) and messages,
                f"{split}:{number}: missing messages")
        require(all(isinstance(message, dict) and
                    message.get("role") in {"system", "user", "assistant"} and
                    isinstance(message.get("content"), str) for message in messages),
                f"{split}:{number}: invalid message")
        require(messages[-1].get("role") == "assistant",
                f"{split}:{number}: last message must be assistant")
        require(any(message.get("role") == "user" for message in messages),
                f"{split}:{number}: no user turn")
    return ids, data


def token_stats(rows: list[dict], ids: list[str], tokenizer, encode,
                max_sequence_tokens: int) -> tuple[dict, list[int]]:
    lengths = []
    for spec_id, row in zip(ids, rows):
        try:
            encoded = encode(row["messages"], tokenizer, max_sequence_tokens)
        except (ValueError, KeyError, TypeError) as error:
            raise VerificationError(f"{spec_id}: tokenizer or assistant-label check failed: {error}") from error
        require(isinstance(encoded, dict) and isinstance(encoded.get("input_ids"), list),
                f"{spec_id}: encoder did not return input_ids")
        lengths.append(len(encoded["input_ids"]))
    ordered = sorted(lengths)
    stats = {"min": ordered[0], "p50": ordered[len(ordered) // 2],
             "p95": ordered[int(len(ordered) * 0.95) - 1], "max": ordered[-1]}
    return stats, lengths


def similarity(left: str, right: str) -> float:
    left_words, right_words = set(left.split()), set(right.split())
    union = len(left_words | right_words)
    return len(left_words & right_words) / union if union else 0.0


def verify(build: Path, parent: Path, model: Path, source_paths: list[Path],
           override_paths: list[Path], eval_paths: list[Path], corpus: Path,
           tokenizer, encode, *, threshold: float = 0.80,
           train_cap: int = 1200, sequence_cap: int = 2048,
           common_path: Path | None = None,
           expected_eval_rows: int | None = None) -> tuple[dict, dict]:
    """Return the pass report and review-only details; raise on a hard failure."""
    require(build != parent, "Final and parent builds must be different folders")
    require(source_paths and eval_paths, "Source specs and held-out evaluation files are required")
    require(len(eval_paths) == len(set(path.resolve() for path in eval_paths)),
            "Held-out evaluation file paths repeat")
    require(0 < threshold <= 1 and train_cap > 0 and sequence_cap >= train_cap,
            "Invalid verification thresholds")
    final_manifest = read_manifest(build / "manifest.json")
    parent_manifest = read_manifest(parent / "manifest.json")
    require(final_manifest.get("method") ==
            "pair_safe_train_embargo_against_fixed_validation_questions",
            "Final build is not the Step 5 validation-embargo output")
    require(final_manifest.get("input_integrity_verified") is True,
            "Step 5 was built without verified input integrity")
    require(final_manifest.get("input_token_cap") == train_cap and
            0 < final_manifest.get("input_train_tokens_max", 0) <= train_cap,
            "Step 5 does not record a valid 1,200-token parent cap")
    require(final_manifest.get("threshold_word_jaccard") == threshold,
            "Step 5 overlap threshold differs from verification threshold")
    min_words = final_manifest.get("min_unique_words")
    require(type(min_words) is int and min_words >= 1,
            "Step 5 manifest has an invalid minimum unique-word setting")
    require(final_manifest.get("input_manifest_sha256") == sha(parent / "manifest.json"),
            "Parent manifest differs from Step 5 provenance")
    require(Path(final_manifest.get("input_build", "")).resolve() == parent.resolve(),
            "Step 5 manifest names a different parent build")

    expected_source_hashes = final_manifest.get("source_spec_sha256", {})
    expected_override_hashes = final_manifest.get("metadata_override_sha256", {})
    require({str(path.resolve()): sha(path) for path in source_paths} == expected_source_hashes,
            "Source spec hashes differ from Step 5 provenance")
    require({str(path.resolve()): sha(path) for path in override_paths} == expected_override_hashes,
            "Metadata override hashes differ from Step 5 provenance")
    base_build = Path(parent_manifest.get("base_build", ""))
    base_manifest_path = base_build / "manifest.json"
    require(base_manifest_path.is_file() and
            parent_manifest.get("base_manifest_sha256") == sha(base_manifest_path),
            "Reconstructed base manifest differs from Step 4 provenance")
    base_manifest = read_manifest(base_manifest_path)
    verify_recorded_inputs(base_manifest, label="Base",
                           required=[corpus, *([common_path] if common_path else [])])
    verify_recorded_inputs(parent_manifest, label="Step 4",
                           required=[corpus, *eval_paths])
    expected_eval_counts = parent_manifest.get("heldout_eval_rows")
    require(isinstance(expected_eval_counts, dict) and
            set(expected_eval_counts) == {str(path.resolve()) for path in eval_paths},
            "Held-out evaluation files differ from Step 4 provenance")
    verify_base_files(base_build, parent_manifest)

    final_train_ids, final_train = checked_split(build, "train", final_manifest)
    final_val_ids, final_val = checked_split(build, "validation", final_manifest)
    parent_train_ids, parent_train = checked_split(parent, "train", parent_manifest)
    parent_val_ids, parent_val = checked_split(parent, "validation", parent_manifest)
    require(not set(final_train_ids) & set(final_val_ids), "Train and validation IDs overlap")
    require(final_val_ids == parent_val_ids and final_val == parent_val and
            sha(build / "validation.jsonl") == sha(parent / "validation.jsonl") and
            sha(build / "validation_ids.jsonl") == sha(parent / "validation_ids.jsonl"),
            "Validation changed after Step 4")
    parent_by_id = dict(zip(parent_train_ids, parent_train))
    expected_kept_ids = [spec_id for spec_id in parent_train_ids if spec_id in set(final_train_ids)]
    require(final_train_ids == expected_kept_ids and
            all(row == parent_by_id[spec_id]
                for spec_id, row in zip(final_train_ids, final_train)),
            "Final training rows are not an ordered, unchanged subset of Step 4")
    removed_ids = [spec_id for spec_id in parent_train_ids if spec_id not in set(final_train_ids)]
    removal_path = build / "validation_overlap_removed_ids.jsonl"
    require(final_manifest.get("removed_ids_sha256") == sha(removal_path),
            "Removal record differs from its manifest SHA256")
    removal_records = read_jsonl(removal_path)
    require([item.get("id") for item in removal_records] == removed_ids ==
            final_manifest.get("removed_train_ids"),
            "Final removal IDs disagree with parent membership or removal records")
    require(final_manifest.get("input_train_rows") == len(parent_train_ids),
            "Parent training count disagrees with Step 5 manifest")
    require(final_manifest.get("initial_exact_cross_split_pairs", 0) >= 0 and
            final_manifest.get("initial_near_cross_split_pairs", 0) >= 0,
            "Missing Step 5 overlap counts")
    for name in ("train.jsonl", "train_ids.jsonl", "validation.jsonl", "validation_ids.jsonl"):
        require(final_manifest.get("input_file_sha256", {}).get(name) == sha(parent / name),
                f"Step 4 input {name} differs from Step 5 provenance")

    groups, source_by_id = load_pair_groups(source_paths,
                                             set(parent_train_ids) | set(parent_val_ids),
                                             override_paths)
    parent_train_set = set(parent_train_ids)
    final_train_set, validation_set = set(final_train_ids), set(final_val_ids)
    removed_set = set(removed_ids)
    for spec_id in parent_train_ids:
        require(not groups[spec_id] & validation_set,
                f"Contrastive pair crosses training and validation: {spec_id}")
        if spec_id in removed_set:
            require(not groups[spec_id] & final_train_set,
                    f"Only part of a contrastive pair was removed: {spec_id}")
    require(final_manifest.get("train_category_coverage") == {
        "rules": sorted({rule for spec_id in final_train_ids
                         for rule in source_by_id[spec_id]["rule_ids"]}),
        "decisions": sorted({source_by_id[spec_id]["decision_class"]
                             for spec_id in final_train_ids}),
        "types": sorted({source_by_id[spec_id]["type"]
                         for spec_id in final_train_ids}),
    }, "Source category coverage differs from Step 5 manifest")

    parent_overlap = repetition_audit(parent, threshold=threshold, min_words=min_words)
    final_overlap = repetition_audit(build, threshold=threshold, min_words=min_words)
    parent_cross = [item for item in parent_overlap["pairs"]
                    if item["location"] == "train_validation"]
    final_cross = [item for item in final_overlap["pairs"]
                   if item["location"] == "train_validation"]
    require(not final_cross, "Training and validation still have close question matches")
    require(Counter(item["kind"] for item in parent_cross)["exact"] ==
            final_manifest["initial_exact_cross_split_pairs"] and
            Counter(item["kind"] for item in parent_cross)["near"] ==
            final_manifest["initial_near_cross_split_pairs"],
            "Parent overlap counts differ from Step 5 manifest")
    direct = {item["left_id"] for item in parent_cross}
    expected_removed = set().union(*(groups[item] & parent_train_set for item in direct)) if direct else set()
    require(removed_set == expected_removed and
            final_manifest.get("direct_overlap_train_ids") == sorted(direct) and
            final_manifest.get("pair_expansion_ids") == sorted(expected_removed - direct),
            "Removed rows do not match pair-safe overlap screen")

    train_questions = load_questions(build, "train")
    val_questions = load_questions(build, "validation")
    all_questions = train_questions + val_questions
    seen_eval_ids, seen_eval_questions = set(), set()
    eval_scores = []
    eval_counts = {}
    for path in eval_paths:
        eval_rows = read_jsonl(path)
        require(eval_rows, f"Empty evaluation file: {path}")
        eval_counts[str(path)] = len(eval_rows)
        require(expected_eval_counts[str(path)] == len(eval_rows),
                f"Held-out evaluation row count changed: {path}")
        for row in eval_rows:
            eval_id, question = row.get("id"), row.get("question")
            require(isinstance(eval_id, str) and eval_id and
                    isinstance(question, str) and question.strip(),
                    f"Invalid evaluation row in {path}")
            normalized = normalize_question(question)
            require(eval_id not in seen_eval_ids and normalized not in seen_eval_questions,
                    f"Duplicate held-out ID or question in {path}")
            seen_eval_ids.add(eval_id)
            seen_eval_questions.add(normalized)
            for candidate in all_questions:
                score = similarity(normalized, candidate["normalized"])
                eval_scores.append(score)
                require(score < threshold and normalized != candidate["normalized"],
                        f"Held-out {eval_id} resembles {candidate['split']} {candidate['id']} "
                        f"(word similarity {score:.4f})")
    if expected_eval_rows is not None:
        require(sum(eval_counts.values()) == expected_eval_rows,
                f"Expected {expected_eval_rows} held-out questions; found {sum(eval_counts.values())}")

    tokenizer_path = model / "tokenizer.json"
    require(tokenizer_path.is_file(), f"Pinned tokenizer file is missing: {tokenizer_path}")
    tokenizer_sha = sha(tokenizer_path)
    require(base_manifest.get("old_run_hashes_match") is True and
            base_manifest.get("tokenizer_json_sha256") == tokenizer_sha,
            "Tokenizer differs from the pinned reconstructed base")
    require(getattr(tokenizer, "is_fast", False), "Phi-4 tokenizer must be fast")
    train_stats, train_lengths = token_stats(final_train, final_train_ids,
                                             tokenizer, encode, sequence_cap)
    val_stats, val_lengths = token_stats(final_val, final_val_ids,
                                         tokenizer, encode, sequence_cap)
    require(train_stats["max"] <= train_cap,
            f"Final training row exceeds {train_cap} tokens: maximum {train_stats['max']}")
    val_over_train_cap = [{"id": spec_id, "tokens": length}
                          for spec_id, length in zip(final_val_ids, val_lengths)
                          if length > train_cap]

    citations = citation_audit(build, corpus, source_paths + override_paths)
    citation_summary = citations["summary"]
    require(citation_summary["structural_issue_rows"] == 0 and
            citation_summary["source_spec_missing_rows"] == 0,
            "Final citation/context audit has structural errors or missing source specs")
    residual = repetition_audit(build, threshold=0.75, min_words=min_words)
    residual_cross = [item for item in residual["pairs"]
                      if item["location"] == "train_validation"]
    statuses = Counter(source_by_id[spec_id].get("review_status", "missing")
                       for spec_id in final_train_ids + final_val_ids)
    report = {
        "status": "pass",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Final Step 5 build integrity and tokenization; no model training or answer-quality score",
        "build": str(build), "parent_build": str(parent),
        "model_snapshot": str(model),
        "tokenizer_json_sha256": tokenizer_sha,
        "train_rows": len(final_train_ids), "validation_rows": len(final_val_ids),
        "train_tokens": train_stats, "validation_tokens": val_stats,
        "training_token_cap": train_cap, "trainer_sequence_cap": sequence_cap,
        "validation_rows_above_training_cap": val_over_train_cap,
        "removed_for_validation_overlap": len(removed_ids),
        "removed_train_ids": removed_ids,
        "word_similarity_threshold": threshold,
        "min_unique_words": min_words,
        "train_validation_pairs_at_threshold": len(final_cross),
        "train_validation_pairs_at_0_75": len(residual_cross),
        "heldout_eval_rows": eval_counts,
        "heldout_max_word_similarity": round(max(eval_scores, default=0), 4),
        "citation_audit": citation_summary,
        "review_status_counts": dict(statuses),
        "source_category_coverage": final_manifest["train_category_coverage"],
        "final_file_sha256": {name: sha(build / name) for name in (
            "train.jsonl", "train_ids.jsonl", "validation.jsonl",
            "validation_ids.jsonl", "validation_overlap_removed_ids.jsonl", "manifest.json")},
        "note": "A pass does not certify semantic correctness of answers or review approval.",
    }
    details = {"citation_review_flags": citations["flagged"],
               "residual_overlap_at_0_75": residual_cross}
    return report, details


def write_report(output: Path, report: dict, details: dict | None = None) -> None:
    require(not output.exists(), f"Report directory already exists: {output}")
    output.mkdir(parents=True)
    (output / "final_build_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Final Phi-4 dataset verification", "",
             f"Result: **{report['status'].upper()}**", ""]
    if report["status"] == "pass":
        lines.extend([
            f"Training: {report['train_rows']} rows; longest {report['train_tokens']['max']} tokens "
            f"(limit {report['training_token_cap']}).",
            f"Validation: {report['validation_rows']} rows; longest "
            f"{report['validation_tokens']['max']} tokens "
            f"(trainer limit {report['trainer_sequence_cap']}).",
            f"Train/validation question pairs at the 0.80 wording cutoff: "
            f"{report['train_validation_pairs_at_threshold']}.",
            f"Structural citation errors: {report['citation_audit']['structural_issue_rows']}.",
            "", "This verifies the data file. It does not train or evaluate the model.", "",
        ])
    else:
        lines.extend([f"Stopped at: {report['error']}", "",
                      "Fix the reported issue, then run verification into a new report directory.", ""])
    (output / "final_build_verification.md").write_text("\n".join(lines), encoding="utf-8")
    if details:
        for filename, key in (("citation_review_flags.jsonl", "citation_review_flags"),
                              ("residual_overlap_at_0_75.jsonl", "residual_overlap_at_0_75")):
            with (output / filename).open("w", encoding="utf-8", newline="\n") as stream:
                for row in details[key]:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True)
    parser.add_argument("--parent-build", required=True)
    parser.add_argument("--bundle-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-specs", action="append", required=True)
    parser.add_argument("--metadata-overrides", action="append", default=[])
    parser.add_argument("--eval", action="append", required=True)
    parser.add_argument("--corpus", default="corpus/chunks.jsonl")
    parser.add_argument("--expected-eval-rows", type=int, default=45)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.bundle_root).resolve()
    model = Path(args.model).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error(f"Report directory already exists: {output}")
    common_path = root / "scripts" / "common.py"
    if not common_path.is_file():
        parser.error(f"Bundle helper missing: {common_path}")
    sys.path.insert(0, str(common_path.parent))
    try:
        from common import encode  # pylint: disable=import-outside-toplevel
        from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
        report, details = verify(
            Path(args.build).resolve(), Path(args.parent_build).resolve(), model,
            [Path(value).resolve() for value in args.source_specs],
            [Path(value).resolve() for value in args.metadata_overrides],
            [Path(value).resolve() for value in args.eval],
            (root / args.corpus).resolve() if not Path(args.corpus).is_absolute()
            else Path(args.corpus).resolve(), tokenizer, encode,
            common_path=common_path,
            expected_eval_rows=args.expected_eval_rows)
        write_report(output, report, details)
    except (VerificationError, ValueError, KeyError, OSError, RuntimeError,
            ImportError) as error:
        fail = {"status": "fail", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                "build": str(Path(args.build).resolve()), "error": str(error)}
        write_report(output, fail)
        raise SystemExit(f"Final build verification FAILED: {error}") from error
    print(json.dumps({"status": report["status"], "train_rows": report["train_rows"],
                      "validation_rows": report["validation_rows"],
                      "train_tokens_max": report["train_tokens"]["max"],
                      "validation_tokens_max": report["validation_tokens"]["max"],
                      "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
