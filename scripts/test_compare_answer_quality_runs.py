"""Offline checks for explicit decision and route comparisons."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import compare_answer_quality_runs as compare


class CompareRunsTests(unittest.TestCase):
    def test_focused_candidate_compares_against_full_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            questions = root / "questions.jsonl"
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            questions.write_text("".join(json.dumps({"id": case_id,
                "expected_decision": "reject"}) + "\n" for case_id in
                ("COV-001", "COV-002")), encoding="utf-8")
            baseline.write_text("".join(json.dumps({"test_id": case_id,
                "answer_mode": "adapter", "outputs": {"adapter": {
                    "raw_draft": "Reject the change."}}}) + "\n" for case_id in
                ("COV-001", "COV-002")), encoding="utf-8")
            candidate.write_text(json.dumps({"test_id": "COV-002",
                "answer_mode": "adapter", "outputs": {"adapter": {
                    "raw_draft": "Reject the change."}}}) + "\n", encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                status = compare.run(baseline, candidate, questions)
            self.assertEqual(status, 0)
            self.assertIn("Cases: 1", out.getvalue())
            self.assertNotIn("COV-001", out.getvalue())

    def test_detects_regression_and_prints_it_in_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            question = {"id": "COV-001", "expected_decision": "reject"}
            before = {"test_id": "COV-001", "answer_mode": "adapter",
                      "outputs": {"adapter": {"raw_draft": "Reject the change."}}}
            after = {"test_id": "COV-001", "answer_mode": "adapter",
                     "outputs": {"adapter": {"raw_draft": "Approve the change."}}}
            paths = []
            for name, row in (("questions", question), ("baseline", before),
                              ("candidate", after)):
                path = root / f"{name}.jsonl"
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                paths.append(path)
            out = io.StringIO()
            with redirect_stdout(out):
                status = compare.run(paths[1], paths[2], paths[0])
            self.assertEqual(status, 1)
            self.assertIn("COV-001", out.getvalue())
            self.assertIn("match>mismatch", out.getvalue())


if __name__ == "__main__":
    unittest.main()
