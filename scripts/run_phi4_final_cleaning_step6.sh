#!/usr/bin/env bash
# Build and verify the cleaned Phi-4 dataset on the original Linux V3 bundle.
# Usage: bash KIT/scripts/run_phi4_final_cleaning_step6.sh BUNDLE_ROOT PHI4_MODEL [RUN_NAME]
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash KIT/scripts/run_phi4_final_cleaning_step6.sh BUNDLE_ROOT PHI4_MODEL [RUN_NAME]" >&2
  exit 2
fi

bundle_root=$(cd -- "$1" && pwd -P)
model_root=$(cd -- "$2" && pwd -P)
kit_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
run_name=${3:-combined_cleaned_step6_20261201}
if [[ ! $run_name =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "RUN_NAME may contain only letters, numbers, underscore, and hyphen." >&2
  exit 2
fi

cd -- "$bundle_root"
command -v python >/dev/null || { echo "Activate the V3 Python environment first." >&2; exit 2; }

for input in \
  "$model_root/tokenizer.json" \
  "$bundle_root/scripts/common.py" \
  "$bundle_root/scripts/train_phi4_qlora.py" \
  "$bundle_root/data/seed/seed_sft.jsonl" \
  "$bundle_root/corpus/chunks.jsonl" \
  "$bundle_root/eval/eval_core.jsonl" \
  "$kit_root/package_manifest.json" \
  "$kit_root/generation/candidates/combined_without_longest_reconstructed.jsonl" \
  "$kit_root/generation/candidates/targeted_additions_step4.jsonl" \
  "$kit_root/generation/candidates/targeted_additions_emergency_step4.jsonl" \
  "$kit_root/generation/candidates/all_overrides_step4.jsonl" \
  "$kit_root/generation/candidates/duplicate_pair_removals.jsonl" \
  "$kit_root/generation/candidates/duplicate_question_removals_step2.jsonl" \
  "$kit_root/eval/targeted_holdout_v1.jsonl"; do
  if [[ ! -s $input ]]; then
    echo "Required input is missing or empty: $input" >&2
    exit 2
  fi
done

# Check the transfer before creating output directories.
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

base_build="data/build/${run_name}_base"
parent_build="data/build/${run_name}_edited"
final_build="data/build/${run_name}"
report_dir="reports/${run_name}_verification"
trainer_output="runs/${run_name}_r8"
for output in \
  "$base_build" "$parent_build" "$final_build" "$report_dir" "$trainer_output" \
  "reports/${run_name}_base.log" "reports/${run_name}_edited.log" \
  "reports/${run_name}_embargo.log" "reports/${run_name}_verify.log" \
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
  if [[ -e $log_path ]]; then
    echo "Log already exists; choose another RUN_NAME: $log_path" >&2
    exit 2
  fi
  echo "$label..."
  if "$@" > "$log_path" 2>&1; then
    echo "  OK; log: $log_path"
  else
    echo "  FAILED; last log lines:" >&2
    tail -n 40 "$log_path" >&2
    exit 1
  fi
}

run_stage "1/5 Reconstruct original capped dataset" "reports/${run_name}_base.log" \
  python "$kit_root/scripts/build_phi4_from_sources_v1.py" \
    --bundle-root "$bundle_root" --model "$model_root" \
    --combined-specs "$kit_root/generation/candidates/combined_without_longest_reconstructed.jsonl" \
    --extra-eval "$kit_root/eval/targeted_holdout_v1.jsonl" \
    --output "$base_build"

run_stage "2/5 Apply cleaned answers and paired additions" "reports/${run_name}_edited.log" \
  python "$kit_root/scripts/build_phi4_targeted_v1.py" \
    --bundle-root "$bundle_root" --model "$model_root" \
    --base-build "$base_build" \
    --new-specs "$kit_root/generation/candidates/targeted_additions_step4.jsonl" \
    --new-specs "$kit_root/generation/candidates/targeted_additions_emergency_step4.jsonl" \
    --replacements "$kit_root/generation/candidates/all_overrides_step4.jsonl" \
    --remove-specs "$kit_root/generation/candidates/duplicate_pair_removals.jsonl" \
    --remove-specs "$kit_root/generation/candidates/duplicate_question_removals_step2.jsonl" \
    --pair-source "$kit_root/generation/candidates/combined_without_longest_reconstructed.jsonl" \
    --strip-redundant-restatements \
    --consolidate-repeated-wording \
    --extra-eval "$kit_root/eval/targeted_holdout_v1.jsonl" \
    --output "$parent_build"

run_stage "3/5 Remove validation-like training questions" "reports/${run_name}_embargo.log" \
  python "$kit_root/scripts/build_phi4_validation_embargo.py" \
    --build "$parent_build" \
    --source-specs "$bundle_root/data/seed/seed_sft.jsonl" \
    --source-specs "$kit_root/generation/candidates/combined_without_longest_reconstructed.jsonl" \
    --source-specs "$kit_root/generation/candidates/targeted_additions_step4.jsonl" \
    --source-specs "$kit_root/generation/candidates/targeted_additions_emergency_step4.jsonl" \
    --metadata-overrides "$kit_root/generation/candidates/all_overrides_step4.jsonl" \
    --threshold 0.80 --max-removal-fraction 0.05 \
    --expected-validation-rows 66 \
    --output "$final_build"

run_stage "4/5 Verify final files with pinned tokenizer" "reports/${run_name}_verify.log" \
  python "$kit_root/scripts/verify_phi4_final_build.py" \
    --build "$final_build" --parent-build "$parent_build" \
    --bundle-root "$bundle_root" --model "$model_root" \
    --source-specs "$bundle_root/data/seed/seed_sft.jsonl" \
    --source-specs "$kit_root/generation/candidates/combined_without_longest_reconstructed.jsonl" \
    --source-specs "$kit_root/generation/candidates/targeted_additions_step4.jsonl" \
    --source-specs "$kit_root/generation/candidates/targeted_additions_emergency_step4.jsonl" \
    --metadata-overrides "$kit_root/generation/candidates/all_overrides_step4.jsonl" \
    --eval "$bundle_root/eval/eval_core.jsonl" \
    --eval "$kit_root/eval/targeted_holdout_v1.jsonl" \
    --expected-eval-rows 45 \
    --corpus "$bundle_root/corpus/chunks.jsonl" \
    --output "$report_dir"

run_stage "5/5 Check trainer format without training" "reports/${run_name}_trainer_check.log" \
  python "$bundle_root/scripts/train_phi4_qlora.py" \
    --model "$model_root" \
    --train "$final_build/train.jsonl" \
    --validation "$final_build/validation.jsonl" \
    --output "$trainer_output" \
    --lora-r 8 --lora-alpha 16 \
    --max-length 2048 --gradient-accumulation-steps 16 \
    --check-only

echo "Step 6 complete. Read: $report_dir/final_build_verification.md"
echo "Trainer check: reports/${run_name}_trainer_check.log"
echo "No training or answer-quality evaluation was run."
