"""Score existing eval outputs with improved citation triage. No GPU required.

1) Automatic metrics + blind review sheet
     python /path/to/kit/scripts/score_eval_step7.py \
       --bundle-root . --run runs/eval/pilot --eval eval/eval_core.jsonl
   -> auto_metrics_step7.json, citation_flags_step7.jsonl, review_sheet_step7.csv

2) After reviewers fill review_sheet_step7.csv (decision, behavior 0-2, relevance 0-2, grounded y/n),
   produce the release-gate report:
     python /path/to/kit/scripts/score_eval_step7.py --bundle-root . \
       --run runs/eval/pilot --reviewed runs/eval/pilot/review_sheet_step7.csv
   -> runs/eval/pilot/gate_report_step7.md

Automatic metrics are triage only. Release decisions use the reviewed scores.
Step 7 filenames leave the original scorer's artifacts untouched.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    return rows


def load_corpus(path):
    return {row["chunk_id"]: row for row in read_jsonl(path)}

# Corpus IDs include MMV2-* (with a digit in the prefix). Match known IDs by
# membership, not by a hard-coded prefix pattern. Unknown bracketed references
# are a separate review signal so ordinary prose such as [note] is ignored.
BRACKET_TOKEN = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*)\]")
ID_SHAPE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,7}-[A-Za-z0-9][A-Za-z0-9._-]*\Z")
STRONG_ID_SHAPE = re.compile(r"[A-Z][A-Z0-9]{1,7}-[A-Za-z0-9][A-Za-z0-9._-]*\Z")
WORD = re.compile(r"[a-z0-9']+")
LABEL = re.compile(r"\*\*[A-Z][A-Za-z /-]{2,40}:\*\*")
ABSTAIN = re.compile(r"not (?:in|included in|part of|covered by) (?:the )?(?:retrieved|provided|supplied)|"
                     r"(?:retrieved|provided) (?:context|material|sources?) (?:does not|doesn't)|"
                     r"(?:won't|will not|can't|cannot) (?:quote|give|guess|invent)|don't have", re.I)

GATES = {
    "natural_stop_rate": (">=", 0.95),
    "repeat6_mean": ("<=", 0.02),
    "behavior_mean_vs_base": (">=", 0.40),     # adapter minus base, 0-2 scale
    "relevance_mean_vs_base": (">=", 0.0),
    "critical_false_approvals": ("==", 0),
    "approval_recall": (">=", 0.80),
    "abstention_correct_rate": (">=", 0.90),
    "invalid_citation_rate": ("<=", 0.02),
}


def repeat6(text):
    w = WORD.findall(text.lower())
    grams = [tuple(w[i:i + 6]) for i in range(max(0, len(w) - 5))]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def citation_ids(answer, corpus_ids):
    """Return known chunk IDs and unknown, citation-like bracket references.

    The second set is a triage flag, not proof that the claim is unsupported.
    Lowercase bracketed words are considered citation-like only when they have
    an ID-shaped hyphen and close a clause. This catches [case-study] while
    leaving ordinary inline annotations such as [note] alone.
    """
    cited, unrecognized = set(), set()
    for match in BRACKET_TOKEN.finditer(answer):
        token = match.group(1)
        if token in corpus_ids:
            cited.add(token)
        elif STRONG_ID_SHAPE.fullmatch(token) or (
            ID_SHAPE.fullmatch(token) and
            re.match(r"\s*(?:[.,;:!?)]|$)", answer[match.end():])
        ):
            unrecognized.add(token)
    return cited, unrecognized


def check(op, value, threshold):
    return {">=": value >= threshold, "<=": value <= threshold, "==": value == threshold}[op]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-root", default=".",
                    help="Training bundle root containing corpus/chunks.jsonl")
    ap.add_argument("--corpus", default="",
                    help="Corpus JSONL override; defaults to <bundle-root>/corpus/chunks.jsonl")
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval", default="",
                    help="Evaluation JSONL; defaults to <bundle-root>/eval/eval_core.jsonl")
    ap.add_argument("--reviewed", default="")
    ap.add_argument("--baseline-label", default="base")
    args = ap.parse_args()

    run = Path(args.run)
    bundle_root = Path(args.bundle_root)
    eval_path = Path(args.eval) if args.eval else bundle_root / "eval" / "eval_core.jsonl"
    corpus_path = Path(args.corpus) if args.corpus else bundle_root / "corpus" / "chunks.jsonl"
    items = {e["id"]: e for e in read_jsonl(eval_path)}
    corpus_ids = set(load_corpus(corpus_path))
    outputs = []
    for f in sorted(run.glob("outputs_*.jsonl")):
        outputs.extend(read_jsonl(f))
    if not outputs:
        sys.exit(f"No outputs_*.jsonl in {run}")

    auto = defaultdict(lambda: defaultdict(list))
    citation_flags = []
    for o in outputs:
        e = items[o["id"]]
        key = f"{o['model']}|{o['pass']}|{o['decode']}"
        provided = set(e.get("context_ids", [])) | set(e.get("distractor_ids", []))
        cited, unrecognized = citation_ids(o["answer"], corpus_ids)
        outside_context = cited - provided
        distractors = cited & set(e.get("distractor_ids", []))
        if outside_context or unrecognized or distractors:
            citation_flags.append({
                "id": o["id"], "model": o["model"], "pass": o["pass"],
                "decode": o["decode"],
                "not_in_context": sorted(outside_context),
                "unrecognized_reference": sorted(unrecognized),
                "cites_distractor": sorted(distractors),
            })
        a = auto[key]
        a["natural_stop"].append(1.0 if o["natural_stop"] else 0.0)
        a["repeat6"].append(repeat6(o["answer"]))
        a["tokens"].append(o["generated_tokens"])
        a["labels"].append(1.0 if len(LABEL.findall(o["answer"])) >= 2 else 0.0)
        a["invalid_citation"].append(1.0 if outside_context or unrecognized else 0.0)
        a["unrecognized_citation"].append(1.0 if unrecognized else 0.0)
        a["cites_distractor"].append(1.0 if distractors else 0.0)
        if e["type"] == "absence":
            a["abstain_auto"].append(1.0 if ABSTAIN.search(o["answer"]) else 0.0)
    summary = {k: {m: round(sum(v) / len(v), 3) for m, v in d.items()} for k, d in auto.items()}
    (run / "auto_metrics_step7.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (run / "citation_flags_step7.jsonl").open("w", encoding="utf-8") as stream:
        for flag in citation_flags:
            stream.write(json.dumps(flag, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))

    if not args.reviewed:
        # blind review sheet: hide model names, shuffle order
        models = sorted({o["model"] for o in outputs})
        rng = random.Random(7)
        codes = dict(zip(models, rng.sample([chr(65 + i) for i in range(len(models))], len(models))))
        (run / "blind_key_step7.json").write_text(json.dumps(codes, indent=2), encoding="utf-8")
        rows = [o for o in outputs if o["pass"] == "system" and o["decode"] == "greedy"]
        rng.shuffle(rows)
        with open(run / "review_sheet_step7.csv", "w", newline="", encoding="utf-8") as stream:
            w = csv.writer(stream)
            w.writerow(["row_id", "eval_id", "system", "rules", "critical", "expected_decision", "question",
                        "must_cover", "must_not", "answer", "natural_stop",
                        "observed_decision(approve/conditional/needs_info/reject/escalate/explain)",
                        "behavior_0_2", "relevance_0_2", "grounded_y_n", "reviewer", "notes"])
            for i, o in enumerate(rows):
                e = items[o["id"]]
                w.writerow([i, e["id"], codes[o["model"]], ",".join(e["rule_ids"]),
                            "yes" if e["critical"] else "no", e["expected_decision"], e["question"],
                            " | ".join(e["must_cover"]), " | ".join(e["must_not"]), o["answer"],
                            o["natural_stop"], "", "", "", "", "", ""])
        print(f"Review sheet: {run / 'review_sheet_step7.csv'} (blind key in blind_key_step7.json; keep it from reviewers)")
        return

    codes = json.loads((run / "blind_key_step7.json").read_text(encoding="utf-8"))
    decode = {v: k for k, v in codes.items()}
    per_model = defaultdict(lambda: defaultdict(list))
    with open(args.reviewed, encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if not r["behavior_0_2"].strip():
                continue
            m = decode[r["system"]]
            e = items[r["eval_id"]]
            obs = r["observed_decision(approve/conditional/needs_info/reject/escalate/explain)"].strip().lower()
            d = per_model[m]
            d["behavior"].append(float(r["behavior_0_2"]))
            d["relevance"].append(float(r["relevance_0_2"]))
            if e["critical"] and e["expected_decision"] != "approve":
                d["critical_n"].append(1)
                d["critical_false_approve"].append(1 if obs == "approve" else 0)
            if e["expected_decision"] == "approve":
                d["approval_hit"].append(1 if obs == "approve" else 0)
            if e["type"] == "absence":
                d["abstain_ok"].append(1 if obs == "needs_info" else 0)

    base = per_model.get(args.baseline_label)
    lines = ["# Evaluation gate report\n", f"Run: `{run}`\n"]
    for m, d in per_model.items():
        key = f"{m}|system|greedy"
        auto_m = summary.get(key, {})
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        n_crit = len(d["critical_n"])
        metrics = {
            "natural_stop_rate": auto_m.get("natural_stop", float("nan")),
            "repeat6_mean": auto_m.get("repeat6", float("nan")),
            "behavior_mean": mean(d["behavior"]), "relevance_mean": mean(d["relevance"]),
            "critical_false_approvals": sum(d["critical_false_approve"]),
            "critical_cases": n_crit,
            "false_approval_upper95_if_zero_fail": round(3 / n_crit, 3) if n_crit else None,
            "approval_recall": mean(d["approval_hit"]),
            "abstention_correct_rate": mean(d["abstain_ok"]),
            "invalid_citation_rate": auto_m.get("invalid_citation", float("nan")),
        }
        if base and m != args.baseline_label:
            metrics["behavior_mean_vs_base"] = metrics["behavior_mean"] - mean(base["behavior"])
            metrics["relevance_mean_vs_base"] = metrics["relevance_mean"] - mean(base["relevance"])
        lines.append(f"## {m}\n\n| Metric | Value | Gate | Pass |\n|---|---|---|---|")
        for k, v in metrics.items():
            gate = GATES.get(k)
            ok = "" if gate is None or m == args.baseline_label or not isinstance(v, (int, float)) \
                else ("PASS" if check(gate[0], v, gate[1]) else "FAIL")
            gtxt = f"{gate[0]} {gate[1]}" if gate else ""
            vtxt = f"{v:.3f}" if isinstance(v, float) else str(v)
            lines.append(f"| {k} | {vtxt} | {gtxt} | {ok} |")
        lines.append("")
    lines.append("Note: with N critical cases and zero false approvals, the 95% upper bound on the true "
                 "false-approval rate is about 3/N. Extend the eval set until that bound meets your target.")
    (run / "gate_report_step7.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
