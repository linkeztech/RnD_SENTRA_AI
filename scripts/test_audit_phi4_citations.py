"""Meaningful structural checks for the citation audit gate."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_phi4_citations import audit, write_report


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class CitationAuditTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.build = self.root / "build"
        self.build.mkdir()
        self.corpus = self.root / "chunks.jsonl"
        self.specs = self.root / "specs.jsonl"
        write_jsonl(self.corpus, [
            {"chunk_id": "A", "status": "approved"},
            {"chunk_id": "B", "status": "approved"},
            {"chunk_id": "C", "status": "conflict"},
        ])

    def tearDown(self):
        self.temp.cleanup()

    def make_build(self, train_user: str, train_answer: str,
                   context_ids=None, distractor_ids=None):
        write_jsonl(self.build / "train.jsonl", [{"messages": [
            {"role": "system", "content": "Answer with evidence."},
            {"role": "user", "content": train_user},
            {"role": "assistant", "content": train_answer},
        ]}])
        write_jsonl(self.build / "train_ids.jsonl", [{"id": "T-1"}])
        write_jsonl(self.build / "validation.jsonl", [{"messages": [
            {"role": "user", "content": "Why does this matter?"},
            {"role": "assistant", "content": "Because the result must be explainable."},
        ]}])
        write_jsonl(self.build / "validation_ids.jsonl", [{"id": "V-1"}])
        write_jsonl(self.specs, [{"id": "T-1", "context_ids": context_ids or [],
                                  "distractor_ids": distractor_ids or []},
                                 {"id": "V-1", "context_ids": [],
                                  "distractor_ids": []}])

    def test_clean_citation_and_uncited_general_reasoning(self):
        user = ("<retrieved_context>\n[A] Source | type: normative | status: approved\n"
                "The decision needs evidence.\n</retrieved_context>\nShould we proceed?")
        self.make_build(user, "Check the evidence [A].", context_ids=["A"])
        result = audit(self.build, self.corpus, [self.specs])
        self.assertEqual(result["summary"]["structural_issue_rows"], 0)
        self.assertEqual(result["summary"]["issue_counts"],
                         {"no_context_no_citation": 1})
        self.assertEqual(result["summary"]["exit_code"], 0)
        output = self.root / "report"
        write_report(result, output)
        self.assertTrue((output / "citation_audit_flagged.jsonl").is_file())
        with self.assertRaises(FileExistsError):
            write_report(result, output)

    def test_unknown_unretrieved_and_distractor_citations_fail(self):
        user = ("<retrieved_context>\n[A] Source | type: normative | status: approved\n"
                "The decision needs evidence.\n[B] Other | type: normative | status: approved\n"
                "Do something else.\n</retrieved_context>\nShould we proceed?")
        self.make_build(user, "Incorrect [B] [C] [UNKNOWN].",
                        context_ids=["A"], distractor_ids=["B"])
        result = audit(self.build, self.corpus, [self.specs])
        counts = result["summary"]["issue_counts"]
        self.assertEqual(result["summary"]["exit_code"], 2)
        self.assertEqual(result["summary"]["structural_issue_rows"], 1)
        self.assertEqual(counts["unknown_citation_id"], 1)
        self.assertEqual(counts["citation_not_retrieved"], 1)
        self.assertEqual(counts["distractor_cited"], 1)

    def test_conflict_status_is_review_flag(self):
        user = ("<retrieved_context>\n[C] Disputed | type: normative | status: conflict\n"
                "This source reports a count.\n</retrieved_context>\nWhat does it say?")
        self.make_build(user, "This source reports a count [C].", context_ids=["C"])
        result = audit(self.build, self.corpus, [self.specs])
        self.assertEqual(result["summary"]["exit_code"], 0)
        self.assertEqual(result["summary"]["issue_counts"],
                         {"cited_conflict_or_defect": 1,
                          "no_context_no_citation": 1})


if __name__ == "__main__":
    unittest.main()
