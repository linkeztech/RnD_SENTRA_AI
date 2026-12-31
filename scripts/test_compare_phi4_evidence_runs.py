"""Offline checks for the Chroma versus curated-evidence review export."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_phi4_evidence_runs import make_review_rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class EvidenceRunComparisonTests(unittest.TestCase):
    def test_pairs_answers_and_checks_curated_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chroma, curated = root / "chroma", root / "curated"
            chroma.mkdir()
            curated.mkdir()
            shared = {"model": "pinned", "adapter": "saved", "max_input_tokens": 8192,
                      "max_new_tokens": 512, "max_context_chars": 16000,
                      "answer_format": "decision_evidence", "questions_sha256": "same",
                      "questions_requested": 1}
            for path, mode, ids in ((chroma, "chroma", ["PRD-1"]),
                                    (curated, "curated_corpus", ["PRD-1", "PRD-2"])):
                (path / "summary.json").write_text(json.dumps({
                    **shared, "evidence_mode": mode}), encoding="utf-8")
                write_jsonl(path / "cases.jsonl", [{
                    "test_id": "COV-001", "question": "Approve?",
                    "expected_context_ids": ["PRD-1", "PRD-2"],
                    "selected_passages": [{"source_file": f"corpus/chunks.jsonl#{item}"}
                                          for item in ids],
                    "context_sha256": mode,
                }])
                write_jsonl(path / "answers.jsonl", [
                    {"test_id": "COV-001", "version": version,
                     "question": "Approve?", "raw_answer": f"{mode} {version}",
                     "answer_checks": {"flags": []}}
                    for version in ("base", "adapter")
                ])
            rows = make_review_rows(chroma, curated)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["chroma_missing_expected_ids"], "PRD-2")
            self.assertEqual(rows[0]["curated_selected_ids"], "PRD-1, PRD-2")
            self.assertEqual(rows[0]["chroma_raw_answer"], "chroma base")
            self.assertEqual(rows[0]["curated_decision_0_to_2"], "")

            summary = json.loads((curated / "summary.json").read_text(encoding="utf-8"))
            summary["max_new_tokens"] = 256
            (curated / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                make_review_rows(chroma, curated)


if __name__ == "__main__":
    unittest.main()
