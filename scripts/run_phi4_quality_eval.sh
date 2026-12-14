#!/usr/bin/env bash
# Evaluate a trained Step 8 adapter on the 45 development regressions, the
# 16-question candidate set, and an optional broad coverage set.
# This does not train a model.
# Usage:
#   bash scripts/run_phi4_quality_eval.sh \
#     BUNDLE_ROOT MODEL_ROOT ADAPTER_DIR STEP8_BUILD_DIR EVAL_DIR OUTPUT_DIR \
#     [--additional-eval COVERAGE_JSONL] [--prepare-only] [--max-new-tokens 512]
set -euo pipefail

if (($# < 6)); then
  echo "Usage: $0 BUNDLE_ROOT MODEL_ROOT ADAPTER_DIR STEP8_BUILD_DIR EVAL_DIR OUTPUT_DIR [--additional-eval COVERAGE_JSONL] [--prepare-only] [--max-new-tokens N]" >&2
  exit 2
fi

bundle_root=$(cd -- "$1" && pwd -P)
model_root=$2
adapter_dir=$3
build_dir=$(cd -- "$4" && pwd -P)
eval_dir=$(cd -- "$5" && pwd -P)
output_dir=$6
shift 6
prepare_only=0
max_new_tokens=512
additional_eval=
while (($#)); do
  case "$1" in
    --prepare-only) prepare_only=1; shift ;;
    --additional-eval)
      if (($# < 2)); then echo "Missing --additional-eval path" >&2; exit 2; fi
      additional_eval=$2; shift 2 ;;
    --max-new-tokens)
      if (($# < 2)); then echo "Missing --max-new-tokens value" >&2; exit 2; fi
      max_new_tokens=$2; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ ! $max_new_tokens =~ ^[1-9][0-9]*$ ]]; then
  echo "--max-new-tokens must be a positive integer" >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
eval45="$eval_dir/eval_all_45_20261202.jsonl"
fresh="$eval_dir/eval_fresh_16_20261204.jsonl"
for required in \
  "$script_dir/evaluate_phi4_qlora.py" \
  "$script_dir/audit_phi4_paired_eval.py" \
  "$bundle_root/scripts/common.py" "$bundle_root/corpus/chunks.jsonl" \
  "$build_dir/train.jsonl" "$build_dir/validation.jsonl" \
  "$eval45" "$fresh"; do
  if [[ ! -s $required ]]; then
    echo "Missing or empty input: $required" >&2
    exit 2
  fi
done
if [[ -n $additional_eval ]]; then
  if [[ ! -s $additional_eval || ! -s $script_dir/validate_phi4_eval_coverage.py ]]; then
    echo "Coverage evaluation or validator is missing: $additional_eval" >&2
    exit 2
  fi
fi
if (( ! prepare_only )); then
  for required in "$model_root/tokenizer.json" \
                  "$adapter_dir/adapter_config.json" \
                  "$adapter_dir/adapter_model.safetensors"; do
    if [[ ! -s $required ]]; then
      echo "Missing or empty model input: $required" >&2
      exit 2
    fi
  done
fi
command -v python >/dev/null || {
  echo "Activate the Phi-4 Python environment first" >&2
  exit 2
}
if [[ -e $output_dir ]]; then
  echo "Output already exists; choose a new directory: $output_dir" >&2
  exit 2
fi
mkdir -p -- "$output_dir"
output_dir=$(cd -- "$output_dir" && pwd -P)

if [[ -n $additional_eval ]]; then
  if python "$script_dir/validate_phi4_eval_coverage.py" \
    --eval "$additional_eval" --corpus "$bundle_root/corpus/chunks.jsonl" \
    --compare "$eval45" --compare "$fresh" \
    --compare "$build_dir/train.jsonl" \
    --compare "$build_dir/validation.jsonl" \
    --report "$output_dir/coverage_validation.json" \
    > "$output_dir/coverage_validation.log" 2>&1; then
    :
  else
    tail -n 40 "$output_dir/coverage_validation.log" >&2
    exit 1
  fi
  echo "Coverage evaluation validation passed: $output_dir/coverage_validation.json"
fi

prepare_set() {
  local label=$1 target=$2 role=$3
  python "$script_dir/evaluate_phi4_qlora.py" \
    --test "$target" --bundle-root "$bundle_root" \
    --train "$build_dir/train.jsonl" \
    --validation "$build_dir/validation.jsonl" \
    --evaluation-role "$role" --prepare-only \
    --output "$output_dir/prepared_$label.jsonl"
}
generate_set() {
  local label=$1 target=$2 role=$3
  python "$script_dir/evaluate_phi4_qlora.py" \
    --model "$model_root" --adapter "$adapter_dir" \
    --test "$target" --bundle-root "$bundle_root" \
    --train "$build_dir/train.jsonl" \
    --validation "$build_dir/validation.jsonl" \
    --evaluation-role "$role" --versions baseline adapter \
    --max-new-tokens "$max_new_tokens" \
    --output "$output_dir/answers_$label.jsonl"
  python "$script_dir/audit_phi4_paired_eval.py" \
    --answers "$output_dir/answers_$label.jsonl" \
    --eval "$target" --corpus "$bundle_root/corpus/chunks.jsonl" \
    --max-new-tokens "$max_new_tokens" \
    --versions baseline adapter --evaluation-role "$role" \
    --output-dir "$output_dir/audit_$label"
  # Keep the audit artifacts for review, but stop if this is not a complete,
  # prompt-matched pair. Citation relevance remains a human judgment.
  python - "$output_dir/audit_$label/audit.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
structural_flags = {
    "missing", "duplicate_pairs", "empty_answer", "question_mismatch",
    "invalid_generated_tokens", "generated_tokens_exceed_budget",
    "missing_token_limit_flag", "token_limit_flag_mismatch",
    "generation_budget_mismatch", "prompt_passage_ids_mismatch",
    "question_not_in_prompt", "prompt_passage_text_mismatch",
    "prompt_hash_mismatch", "prompt_not_recorded",
    "recorded_passage_ids_mismatch", "recorded_vs_prompt_passage_ids_mismatch",
    "context_ids_mismatch", "distractor_ids_mismatch",
    "system_variant_mismatch", "paired_prompt_mismatch",
}
issues = []
if report["paired_prompt_comparability"] != "matching_recorded_prompts":
    issues.append("paired prompts are not verified as identical")
if report["unexpected_outputs"]:
    issues.append("unexpected output rows")
for version, counts in report["per_version"].items():
    if counts.get("present", 0) != report["evaluation_questions"]:
        issues.append(f"{version}: incomplete output")
    issues.extend(f"{version}: {name}={counts[name]}" for name in structural_flags
                  if counts.get(name, 0))
if issues:
    raise SystemExit("Evaluation structure failed: " + "; ".join(sorted(set(issues))))
print("Evaluation structure passed; inspect citation flags and review sheet.")
PY
}

prepare_set regression45 "$eval45" development_regression
prepare_set fresh16 "$fresh" fresh_candidate
if [[ -n $additional_eval ]]; then
  prepare_set coverage "$additional_eval" fresh_candidate
fi
if (( prepare_only )); then
  echo "Prompt and exact-question overlap checks passed; no model loaded."
  echo "Prepared prompts: $output_dir"
  exit 0
fi
generate_set regression45 "$eval45" development_regression
generate_set fresh16 "$fresh" fresh_candidate
if [[ -n $additional_eval ]]; then
  generate_set coverage "$additional_eval" fresh_candidate
fi
echo "Generated answers and mechanical audits: $output_dir"
echo "Human review is required. Freshness and correctness are not certified by this script."
