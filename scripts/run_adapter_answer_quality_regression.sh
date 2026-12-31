#!/usr/bin/env bash
# Run on the Linux Phi-4 host from the repository root.
# Usage: bash scripts/run_adapter_answer_quality_regression.sh [index_run_summary.json] [new_output_dir]
# Runs nine targeted cases by default. Set SENTRA_CASE_IDS=ALL for all 122.
# Optional: SENTRA_CASE_IDS=COV-016,COV-055 for a smaller set.
# Optional: SENTRA_ADAPTER_DIR=/path/to/new/adapter
# Optional: SENTRA_BASELINE_CASES=/path/to/comparison/cases.jsonl
set -euo pipefail

if [[ $# -gt 2 ]]; then
  echo "Usage: bash scripts/run_adapter_answer_quality_regression.sh [index_run_summary.json] [new_output_dir]" >&2
  exit 2
fi

run_summary=${1:-}
if [[ -z "$run_summary" ]]; then
  run_summary=$(python - <<'PY'
import json
import hashlib
from pathlib import Path

matches = []
question_path = Path("transfer/phi4_eval_coverage_20261204/eval_coverage_122_20261204.jsonl")
question_bytes = question_path.read_bytes()
question_hash = hashlib.sha256(question_bytes).hexdigest()
question_count = sum(bool(line.strip()) for line in question_bytes.splitlines())
for path in Path("evaluation/runs").rglob("summary.json"):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not all(data.get(key) for key in ("model", "adapter", "chroma_dir")):
            continue
        if data.get("questions_sha256") not in (None, question_hash):
            continue
        if data.get("questions_requested") not in (None, question_count):
            continue
        if not (Path(data["chroma_dir"]) / "chroma.sqlite3").is_file():
            continue
        if not (Path(data["model"]) / "tokenizer.json").is_file():
            continue
        if not (Path(data["adapter"]) / "adapter_config.json").is_file():
            continue
        matches.append(path)
    except (OSError, ValueError, TypeError, KeyError):
        continue
if matches:
    print(max(matches, key=lambda path: path.stat().st_mtime))
PY
)
fi
new_output=${2:-evaluation/runs/rag/$(date -u +%Y%m%d_%H%M%S)_answer_quality_regression/raw}
baseline=${SENTRA_BASELINE_CASES:-evaluation/runs/rag/20260728_020118_updated_chat_122/raw/cases.jsonl}
adapter_override=${SENTRA_ADAPTER_DIR:-}
questions=transfer/phi4_eval_coverage_20261204/eval_coverage_122_20261204.jsonl
case_ids=${SENTRA_CASE_IDS:-COV-016,COV-038,COV-046,COV-048,COV-055,COV-072,COV-085,COV-089,COV-096}

if [[ -z "$run_summary" || ! -f "$run_summary" ]]; then
  echo "No usable index-run summary found. Pass its summary.json as the first argument." >&2
  exit 2
fi
if [[ ! -f "$baseline" ]]; then
  echo "Missing baseline cases: $baseline" >&2
  exit 2
fi
if [[ -n "$adapter_override" && ! -f "$adapter_override/adapter_config.json" ]]; then
  echo "Adapter override has no adapter_config.json: $adapter_override" >&2
  exit 2
fi
if [[ -e "$new_output" ]]; then
  echo "Output already exists: $new_output" >&2
  exit 2
fi

printf 'Using index summary: %s\n' "$run_summary"
command=(python scripts/prompt_first_chat.py
  --run-summary "$run_summary"
  --batch
  --questions-jsonl "$questions"
  --output-dir "$new_output"
  --semantic-review)
if [[ "$case_ids" != ALL ]]; then
  IFS=',' read -r -a focus_ids <<< "$case_ids"
  if [[ ${#focus_ids[@]} -eq 0 ]]; then
    echo "SENTRA_CASE_IDS is empty" >&2
    exit 2
  fi
  for case_id in "${focus_ids[@]}"; do
    if [[ ! $case_id =~ ^COV-[0-9]{3}$ ]]; then
      echo "Invalid case ID: $case_id" >&2
      exit 2
    fi
    command+=(--case-id "$case_id")
  done
  printf 'Running %s selected cases: %s\n' "${#focus_ids[@]}" "$case_ids"
else
  printf 'Running all 122 cases by explicit request\n'
fi
if [[ -n "$adapter_override" ]]; then
  command+=(--adapter "$adapter_override")
  printf 'Using adapter override: %s\n' "$adapter_override"
fi
"${command[@]}"

printf '\nAnswers from %s:\n\n' "$new_output/answers.txt"
cat "$new_output/answers.txt"
printf '\nRegression comparison:\n'
python scripts/compare_answer_quality_runs.py \
  --baseline "$baseline" \
  --candidate "$new_output/cases.jsonl" \
  --questions "$questions"
