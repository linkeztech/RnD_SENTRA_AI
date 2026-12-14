"""Remove training questions that closely repeat the fixed validation questions.

Run this *after* build_phi4_targeted_v1.py. Validation stays byte-for-byte
unchanged. The output is a new build directory; the input is never modified.
Similarity uses the same normalized word-set Jaccard check as
audit_phi4_training_repetition.py. This is a conservative wording screen, not
a claim that every remaining validation question is conceptually novel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_phi4_training_repetition import audit, read_jsonl


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_build(build: Path, allow_unverified: bool) -> tuple[dict, dict[str, list[dict]]]:
    paths = {name: build / name for name in (
        "train.jsonl", "train_ids.jsonl", "validation.jsonl", "validation_ids.jsonl")}
    rows = {name: read_jsonl(path) for name, path in paths.items()}
    for split in ("train", "validation"):
        if not rows[f"{split}.jsonl"] or len(rows[f"{split}.jsonl"]) != len(rows[f"{split}_ids.jsonl"]):
            raise ValueError(f"{split}: empty data or row/ID count mismatch")
    ids = [row.get("id") for split in ("train", "validation")
           for row in rows[f"{split}_ids.jsonl"]]
    if any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in ids):
        raise ValueError("Training or validation has an invalid ID")
    if len(ids) != len(set(ids)):
        raise ValueError("Training and validation IDs are not unique")

    manifest_path = build / "manifest.json"
    if not manifest_path.is_file():
        if not allow_unverified:
            raise ValueError("Input manifest is missing; use --allow-unverified-input only for a local rehearsal")
        return {}, rows
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Input manifest must be an object")
    for name, key in (("train.jsonl", "train_sha256"),
                      ("train_ids.jsonl", "train_ids_sha256"),
                      ("validation.jsonl", "validation_sha256"),
                      ("validation_ids.jsonl", "validation_ids_sha256")):
        recorded = manifest.get(key)
        if not recorded:
            if not allow_unverified:
                raise ValueError(f"Input manifest lacks {key}")
        elif recorded != sha(paths[name]):
            raise ValueError(f"Input file differs from manifest: {name}")
    for split in ("train", "validation"):
        recorded = manifest.get(f"{split}_rows")
        if recorded is not None and recorded != len(rows[f"{split}.jsonl"]):
            raise ValueError(f"Input manifest {split}_rows disagrees with data")
    return manifest, rows


def load_pair_groups(paths: list[Path], required_ids: set[str],
                     override_paths: list[Path]) -> tuple[dict[str, set[str]], dict[str, dict]]:
    if not paths:
        raise ValueError("At least one --source-specs file is required for pair safety")
    by_id: dict[str, dict] = {}
    by_pair: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        for spec in read_jsonl(path):
            spec_id = spec.get("id")
            if not isinstance(spec_id, str) or not spec_id.strip():
                raise ValueError(f"Invalid source ID in {path}")
            if spec_id in by_id:
                raise ValueError(f"Duplicate source ID: {spec_id}")
            by_id[spec_id] = spec
            pair_id = spec.get("pair_id")
            if pair_id is not None:
                if not isinstance(pair_id, str) or not pair_id.strip():
                    raise ValueError(f"Invalid pair_id for {spec_id}")
                by_pair[pair_id].add(spec_id)
    overridden_ids = set()
    for path in override_paths:
        for spec in read_jsonl(path):
            spec_id = spec.get("id")
            if spec_id not in by_id or spec_id in overridden_ids:
                raise ValueError(f"Unknown or repeated metadata override ID: {spec_id}")
            original = by_id[spec_id]
            for key in ("pair_id", "rule_ids", "type"):
                if original.get(key) != spec.get(key):
                    raise ValueError(f"Metadata override changes {key} for {spec_id}")
            by_id[spec_id] = spec
            overridden_ids.add(spec_id)
    missing = sorted(required_ids - set(by_id))
    if missing:
        raise ValueError(f"IDs missing from source specs: {missing[:12]}")
    for spec_id in required_ids:
        spec = by_id[spec_id]
        if (not isinstance(spec.get("rule_ids"), list) or
                not spec["rule_ids"] or
                any(not isinstance(rule, str) or not rule for rule in spec["rule_ids"]) or
                not isinstance(spec.get("decision_class"), str) or
                not spec["decision_class"] or
                not isinstance(spec.get("type"), str) or not spec["type"]):
            raise ValueError(f"Source metadata is incomplete: {spec_id}")
    groups = {spec_id: by_pair[spec["pair_id"]] if spec.get("pair_id") else {spec_id}
              for spec_id, spec in by_id.items()}
    return groups, by_id


def prepare(build: Path, output: Path, source_paths: list[Path], *,
            metadata_override_paths: list[Path] | None = None,
            threshold: float = 0.85, min_words: int = 8,
            max_removal_fraction: float = 0.05, allow_unverified: bool = False,
            expected_validation_rows: int | None = None) -> dict:
    if output.exists() or build == output or build in output.parents:
        raise ValueError("Output must be a new directory outside the input build")
    if not 0 <= max_removal_fraction <= 1:
        raise ValueError("--max-removal-fraction must be between 0 and 1")
    input_manifest, rows = load_build(build, allow_unverified)
    if not allow_unverified and (input_manifest.get("token_cap") != 1200 or
                                 not 0 < input_manifest.get("train_tokens_max", 0) <= 1200):
        raise ValueError("Input is not a verified 1,200-token capped build")
    train = rows["train.jsonl"]
    train_ids = [item["id"] for item in rows["train_ids.jsonl"]]
    validation = rows["validation.jsonl"]
    validation_ids = [item["id"] for item in rows["validation_ids.jsonl"]]
    if expected_validation_rows is not None and len(validation) != expected_validation_rows:
        raise ValueError(f"Expected {expected_validation_rows} validation rows, found {len(validation)}")
    train_set, validation_set = set(train_ids), set(validation_ids)
    override_paths = metadata_override_paths or []
    pair_groups, source_by_id = load_pair_groups(source_paths, train_set | validation_set,
                                                override_paths)
    for spec_id in train_ids:
        crossed = pair_groups[spec_id] & validation_set
        if crossed:
            raise ValueError(f"Pair crosses training/validation: {spec_id} with {sorted(crossed)}")

    result = audit(build, threshold=threshold, min_words=min_words)
    overlaps = [item for item in result["pairs"] if item["location"] == "train_validation"]
    direct_ids: set[str] = set()
    matched_validation: set[str] = set()
    by_train: dict[str, list[dict]] = defaultdict(list)
    for item in overlaps:
        if item["left_split"] != "train" or item["right_split"] != "validation":
            raise AssertionError("Unexpected train/validation pair order")
        left = source_by_id[item["left_id"]]
        right = source_by_id[item["right_id"]]
        left_rules, right_rules = left.get("rule_ids"), right.get("rule_ids")
        if (not isinstance(left_rules, list) or not isinstance(right_rules, list) or
                not set(left_rules) & set(right_rules) or
                not isinstance(left.get("decision_class"), str) or
                left.get("decision_class") != right.get("decision_class")):
            raise ValueError(f"Overlap has a different rule or decision; review before removal: "
                             f"{item['left_id']} / {item['right_id']}")
        direct_ids.add(item["left_id"])
        matched_validation.add(item["right_id"])
        by_train[item["left_id"]].append({
            "validation_id": item["right_id"], "kind": item["kind"],
            "similarity": item["similarity"],
        })
    removed_ids = set().union(*(pair_groups[item] & train_set for item in direct_ids)) if direct_ids else set()
    if len(removed_ids) / len(train) > max_removal_fraction:
        raise ValueError(f"Overlap screen would remove {len(removed_ids)}/{len(train)} training rows; "
                         "raise --max-removal-fraction only after reviewing the matches")
    kept = [(spec_id, row) for spec_id, row in zip(train_ids, train) if spec_id not in removed_ids]
    if not kept:
        raise ValueError("Overlap screen would leave no training rows")
    def coverage(ids: list[str]) -> dict[str, set[str]]:
        return {
            "rules": {rule for spec_id in ids for rule in source_by_id[spec_id].get("rule_ids", [])},
            "decisions": {source_by_id[spec_id].get("decision_class") for spec_id in ids},
            "types": {source_by_id[spec_id].get("type") for spec_id in ids},
        }

    before_coverage = coverage(train_ids)
    after_coverage = coverage([spec_id for spec_id, _ in kept])
    lost = {kind: sorted(before_coverage[kind] - after_coverage[kind])
            for kind in before_coverage if before_coverage[kind] - after_coverage[kind]}
    if lost:
        raise ValueError(f"Overlap screen would remove whole rule/decision/type categories: {lost}")
    removed_records = []
    for spec_id in train_ids:
        if spec_id not in removed_ids:
            continue
        matched = by_train.get(spec_id, [])
        removed_records.append({
            "id": spec_id,
            "reason": "near_or_exact_validation_question" if matched else "paired_with_overlapping_training_row",
            "matches": matched,
            "pair_member_ids": sorted(pair_groups[spec_id] & train_set),
        })
    input_paths = {name: build / name for name in rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        write_jsonl(staging / "train.jsonl", [row for _, row in kept])
        write_jsonl(staging / "train_ids.jsonl", [{"id": spec_id} for spec_id, _ in kept])
        shutil.copy2(input_paths["validation.jsonl"], staging / "validation.jsonl")
        shutil.copy2(input_paths["validation_ids.jsonl"], staging / "validation_ids.jsonl")
        write_jsonl(staging / "validation_overlap_removed_ids.jsonl", removed_records)
        if sha(staging / "validation.jsonl") != sha(input_paths["validation.jsonl"]) or \
                sha(staging / "validation_ids.jsonl") != sha(input_paths["validation_ids.jsonl"]):
            raise AssertionError("Validation changed during copy")
        after = audit(staging, threshold=threshold, min_words=min_words)
        if any(item["location"] == "train_validation" for item in after["pairs"]):
            raise AssertionError("Cross-split overlap remains after embargo")
        manifest = {
            "name": output.name,
            "method": "pair_safe_train_embargo_against_fixed_validation_questions",
            "experimental_unreviewed_data": input_manifest.get("experimental_unreviewed_data", True),
            "input_build": str(build),
            "input_manifest_sha256": sha(build / "manifest.json") if (build / "manifest.json").is_file() else None,
            "input_integrity_verified": bool(input_manifest) and not allow_unverified,
            "input_file_sha256": {name: sha(path) for name, path in input_paths.items()},
            "source_spec_sha256": {str(path): sha(path) for path in source_paths},
            "metadata_override_sha256": {str(path): sha(path) for path in override_paths},
            "threshold_word_jaccard": threshold,
            "min_unique_words": min_words,
            "max_removal_fraction": max_removal_fraction,
            "initial_exact_cross_split_pairs": Counter(item["kind"] for item in overlaps)["exact"],
            "initial_near_cross_split_pairs": Counter(item["kind"] for item in overlaps)["near"],
            "initial_matched_validation_ids": sorted(matched_validation),
            "direct_overlap_train_ids": sorted(direct_ids),
            "removed_train_ids": [item["id"] for item in removed_records],
            "pair_expansion_ids": sorted(removed_ids - direct_ids),
            "input_train_rows": len(train),
            "train_rows": len(kept),
            "validation_rows": len(validation),
            "train_category_coverage": {kind: sorted(values) for kind, values in after_coverage.items()},
            "remaining_exact_cross_split_pairs": 0,
            "remaining_near_cross_split_pairs": 0,
            "input_token_cap": input_manifest.get("token_cap"),
            "input_train_tokens_max": input_manifest.get("train_tokens_max"),
            "note": "This screens wording overlap at one threshold. It does not certify semantic novelty or answer quality.",
            "train_sha256": sha(staging / "train.jsonl"),
            "train_ids_sha256": sha(staging / "train_ids.jsonl"),
            "validation_sha256": sha(staging / "validation.jsonl"),
            "validation_ids_sha256": sha(staging / "validation_ids.jsonl"),
            "removed_ids_sha256": sha(staging / "validation_overlap_removed_ids.jsonl"),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output appeared during build: {output}")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-specs", action="append", required=True,
                        help="Source JSONL with IDs and pair_id; repeat to cover both splits")
    parser.add_argument("--metadata-overrides", action="append", default=[],
                        help="Full Step 4 answer overrides with current decision labels")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--max-removal-fraction", type=float, default=0.05)
    parser.add_argument("--expected-validation-rows", type=int, default=66)
    parser.add_argument("--allow-unverified-input", action="store_true",
                        help="Local pre-cap rehearsal only, when input manifest is unavailable")
    args = parser.parse_args()
    manifest = prepare(Path(args.build).resolve(), Path(args.output).resolve(),
                       [Path(value).resolve() for value in args.source_specs],
                       metadata_override_paths=[Path(value).resolve()
                                                for value in args.metadata_overrides],
                       threshold=args.threshold, min_words=args.min_words,
                       max_removal_fraction=args.max_removal_fraction,
                       allow_unverified=args.allow_unverified_input,
                       expected_validation_rows=args.expected_validation_rows)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Validation overlap build failed: {error}") from error
