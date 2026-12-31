"""Guard candidate examples against malformed rows and held-out question reuse."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from build_phi4_targeted_retrain import normalize_question


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "training/candidates/answer_quality_repair_20261231.jsonl"
EVALUATION = ROOT / "transfer/phi4_eval_coverage_20261204/eval_coverage_122_20261204.jsonl"


class CandidateTests(unittest.TestCase):
    def test_candidate_shape_citations_and_holdout_separation(self):
        rows = [json.loads(line) for line in CANDIDATES.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        heldout = {normalize_question(json.loads(line)["question"])
                   for line in EVALUATION.read_text(encoding="utf-8").splitlines()
                   if line.strip()}
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        for row in rows:
            with self.subTest(row=row["id"]):
                self.assertEqual(row["review_status"], "candidate")
                self.assertEqual([turn["role"] for turn in row["turns"]],
                                 ["user", "assistant"])
                self.assertNotIn(normalize_question(row["turns"][0]["content"]),
                                 heldout)
                cited = set(re.findall(r"\[([A-Za-z0-9_.-]+)\]",
                                       row["turns"][1]["content"]))
                self.assertTrue(cited)
                self.assertLessEqual(cited, set(row["context_ids"]))


if __name__ == "__main__":
    unittest.main()
