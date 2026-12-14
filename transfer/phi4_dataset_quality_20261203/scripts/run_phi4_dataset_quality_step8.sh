#!/usr/bin/env bash
# Build and verify a targeted Phi-4 dataset from the verified Step 7 split.
# Usage: bash KIT/scripts/run_phi4_dataset_quality_step8.sh BUNDLE_ROOT MODEL [RUN_NAME]
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash KIT/scripts/run_phi4_dataset_quality_step8.sh BUNDLE_ROOT MODEL [RUN_NAME]" >&2
  exit 2
fi

bundle_root=$(cd -- "$1" && pwd -P)
model_root=$(cd -- "$2" && pwd -P)
kit_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
run_name=${3:-combined_quality_step8_20261203}
if [[ ! $run_name =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "RUN_NAME may contain only letters, numbers, underscores, and hyphens." >&2
  exit 2
fi

cd -- "$bundle_root"
command -v python >/dev/null || {
  echo "Activate the V3 Python environment first." >&2
  exit 2
}

base_build="$bundle_root/data/build/combined_cleaned_step7_20261202"
new_build="$bundle_root/data/build/$run_name"
trainer_output="$bundle_root/runs/${run_name}_r8"
report_dir="$bundle_root/reports/${run_name}_verification"
overrides="$kit_root/generation/candidates/quality_overrides_20261203.jsonl"
additions="$kit_root/generation/candidates/quality_additions_20261203.jsonl"
drops="$kit_root/generation/candidates/quality_drop_ids_20261203.jsonl"
heldout="$kit_root/eval/eval_all_45_20261202.jsonl"
corpus="$bundle_root/corpus/chunks.jsonl"

for input in \
  "$model_root/tokenizer.json" \
  "$bundle_root/scripts/common.py" \
  "$bundle_root/scripts/train_phi4_qlora.py" \
  "$corpus" \
  "$base_build/manifest.json" \
  "$base_build/train.jsonl" \
  "$base_build/train_ids.jsonl" \
  "$base_build/validation.jsonl" \
  "$base_build/validation_ids.jsonl" \
  "$additions" "$drops" "$heldout" "$kit_root/package_manifest.json" \
  "$kit_root/scripts/build_phi4_targeted_retrain.py" \
  "$kit_root/scripts/verify_phi4_dataset_quality.py"; do
  if [[ ! -s $input ]]; then
    echo "Required input is missing or empty: $input" >&2
    exit 2
  fi
done
if [[ ! -f $overrides ]]; then
  echo "Missing overrides file (it may be empty): $overrides" >&2
  exit 2
fi

# Check every transferred file, including the empty-overrides case, before
# creating a build. The package manifest itself is checked by the ZIP hash.
python - "$kit_root" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest = json.loads((root / "package_manifest.json").read_text(encoding="utf-8"))
files = manifest.get("files")
if not isinstance(files, dict):
    raise SystemExit("Transfer package has no file-hash map")
required = {
    "generation/candidates/quality_overrides_20261203.jsonl",
    "generation/candidates/quality_additions_20261203.jsonl",
    "generation/candidates/quality_drop_ids_20261203.jsonl",
    "eval/eval_all_45_20261202.jsonl",
    "scripts/build_phi4_targeted_retrain.py",
    "scripts/verify_phi4_dataset_quality.py",
    "scripts/run_phi4_dataset_quality_step8.sh",
}
if not required <= set(files):
    raise SystemExit(f"Transfer package is missing hashes for: {sorted(required - set(files))}")
for name, expected in files.items():
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise SystemExit(f"Transfer package path is missing or invalid: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Transfer package hash mismatch: {name}")
print(f"Transfer package OK: {len(files)} files")
PY

for output in \
  "$new_build" "$trainer_output" "$report_dir" \
  "reports/${run_name}_build.log" \
  "reports/${run_name}_verify.log" \
  "reports/${run_name}_trainer_check.log"; do
  if [[ -e $output ]]; then
    echo "Output already exists; choose another RUN_NAME: $output" >&2
    exit 2
  fi
done
mkdir -p reports

run_stage() {
  local label=$1 log_path=$2
  shift 2
  echo "$label..."
  if "$@" > "$log_path" 2>&1; then
    echo "  OK; log: $log_path"
  else
    echo "  FAILED; last log lines:" >&2
    tail -n 40 "$log_path" >&2
    exit 1
  fi
}

run_stage "1/3 Build from verified Step 7 data" "reports/${run_name}_build.log" \
  python "$kit_root/scripts/build_phi4_targeted_retrain.py" \
    --bundle-root "$bundle_root" --model "$model_root" \
    --base-build "$base_build" --overrides "$overrides" \
    --additions "$additions" --drop-ids "$drops" --eval "$heldout" \
    --corpus "$corpus" --output "$new_build" --max-tokens 1200

# Re-encode every final training and validation row with the pinned tokenizer.
# The builder checked changed rows; this confirms the cap for the entire set
# before the verifier writes a PASS report.
run_stage "2/3 Check all rows against the 1,200-token training cap" \
  "reports/${run_name}_trainer_check.log" \
  python "$bundle_root/scripts/train_phi4_qlora.py" \
    --model "$model_root" --train "$new_build/train.jsonl" \
    --validation "$new_build/validation.jsonl" \
    --output "$trainer_output" --lora-r 8 --lora-alpha 16 \
    --max-length 1200 --gradient-accumulation-steps 16 --check-only

run_stage "3/3 Verify changes, validation, citations, and 45 held-outs" \
  "reports/${run_name}_verify.log" \
  python "$kit_root/scripts/verify_phi4_dataset_quality.py" \
    --base-build "$base_build" --build "$new_build" \
    --overrides "$overrides" --additions "$additions" --drop-ids "$drops" \
    --eval "$heldout" --corpus "$corpus" --output "$report_dir"

echo "Data checks complete. Read: reports/${run_name}_verification/quality_dataset_verification.md"
echo "No model training or answer-quality evaluation was run."
