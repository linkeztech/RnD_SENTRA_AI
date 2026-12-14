#!/usr/bin/env bash
# Add a small, checked Step 7 training delta to the verified Step 6 dataset.
# Usage: bash KIT/scripts/run_phi4_targeted_repair_step7.sh BUNDLE_ROOT PHI4_MODEL [RUN_NAME]
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash KIT/scripts/run_phi4_targeted_repair_step7.sh BUNDLE_ROOT PHI4_MODEL [RUN_NAME]" >&2
  exit 2
fi

bundle_root=$(cd -- "$1" && pwd -P)
model_root=$(cd -- "$2" && pwd -P)
kit_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
run_name=${3:-combined_cleaned_step7_20261202}
if [[ ! $run_name =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "RUN_NAME may contain only letters, numbers, underscore, and hyphen." >&2
  exit 2
fi

cd -- "$bundle_root"
command -v python >/dev/null || { echo "Activate the V3 Python environment first." >&2; exit 2; }

base_build="$bundle_root/data/build/combined_cleaned_step6_20261201"
new_build="$bundle_root/data/build/$run_name"
trainer_output="$bundle_root/runs/${run_name}_r8"
report_dir="$bundle_root/reports/${run_name}_verification"
additions="$kit_root/generation/candidates/targeted_additions_step7.jsonl"
heldout="$kit_root/eval/eval_all_45_20261202.jsonl"

for input in \
  "$model_root/tokenizer.json" \
  "$bundle_root/scripts/common.py" \
  "$bundle_root/scripts/train_phi4_qlora.py" \
  "$bundle_root/corpus/chunks.jsonl" \
  "$base_build/manifest.json" \
  "$base_build/train.jsonl" \
  "$base_build/train_ids.jsonl" \
  "$base_build/validation.jsonl" \
  "$base_build/validation_ids.jsonl" \
  "$additions" "$heldout" "$kit_root/package_manifest.json"; do
  if [[ ! -s $input ]]; then
    echo "Required input is missing or empty: $input" >&2
    exit 2
  fi
done

# Verify every packaged file before creating any build directory.
python - "$kit_root" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "package_manifest.json").read_text(encoding="utf-8"))
for name, expected in manifest["files"].items():
    path = root / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Transfer package check failed: {name}")
print(f"Transfer package OK: {len(manifest['files'])} files")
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

run_stage "1/3 Build Step 7 dataset from verified Step 6 files" "reports/${run_name}_build.log" \
  python "$kit_root/scripts/build_phi4_targeted_retrain.py" \
    --bundle-root "$bundle_root" --model "$model_root" \
    --base-build "$base_build" --additions "$additions" \
    --eval "$heldout" --output "$new_build" --max-tokens 1200

run_stage "2/3 Check splits, citations, and held-out wording" "reports/${run_name}_verify.log" \
  python "$kit_root/scripts/verify_phi4_targeted_repair_step7.py" \
    --base-build "$base_build" --build "$new_build" \
    --additions "$additions" --eval "$heldout" --output "$report_dir"

run_stage "3/3 Check trainer format without training" "reports/${run_name}_trainer_check.log" \
  python "$bundle_root/scripts/train_phi4_qlora.py" \
    --model "$model_root" \
    --train "$new_build/train.jsonl" \
    --validation "$new_build/validation.jsonl" \
    --output "$trainer_output" \
    --lora-r 8 --lora-alpha 16 \
    --max-length 2048 --gradient-accumulation-steps 16 \
    --check-only

echo "Step 7 data checks complete. Read: reports/${run_name}_verification/targeted_repair_verification.md"
echo "No model training or answer-quality evaluation was run."
