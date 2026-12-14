"""Tests for the paired Phi-4 output audit; no model or GPU required."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_phi4_paired_eval as audited


class PairedAuditTests(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            {"chunk_id": "PRD-1", "text": "A source fact."},
            {"chunk_id": "PRD-2", "text": "A distractor fact."},
            {"chunk_id": "PRD-3", "text": "An unsupplied fact."},
        ]
        self.eval = [
            {"id": "Q-1", "question": "Should we proceed?", "context_ids": ["PRD-1"],
             "distractor_ids": ["PRD-2"], "system_variant": 0,
             "expected_decision": "reject", "must_cover": ["reason"],
             "must_not": ["unsafe"], "rule_ids": ["R01"], "critical": True},
            {"id": "Q-2", "question": "What is the missing value?", "context_ids": [],
             "distractor_ids": [], "system_variant": 1,
             "expected_decision": "needs_info", "must_cover": ["ask for source"],
             "must_not": ["guess"], "rule_ids": ["R02"], "critical": False},
        ]

    def prompt(self, question="Should we proceed?"):
        return [
            {"role": "system", "content": "Use supplied sources."},
            {"role": "user", "content": (
                "<retrieved_context>\n"
                "[PRD-1] Source | type: normative | status: approved\nA source fact.\n\n"
                "[PRD-2] Source | type: normative | status: approved\nA distractor fact.\n"
                f"</retrieved_context>\n\n{question}")},
        ]

    def record(self, test_id, version, answer, messages=None, tokens=12, limit=False):
        question = self.eval[0]["question"] if test_id == "Q-1" else self.eval[1]["question"]
        if messages is None:
            messages = self.prompt() if test_id == "Q-1" else [
                {"role": "system", "content": "Use supplied sources."},
                {"role": "user", "content": question},
            ]
        return {"test_id": test_id, "version": version, "question": question,
                "answer": answer, "generated_tokens": tokens,
                "reached_token_limit": limit, "prompt_messages": messages,
                "supplied_chunk_ids": ["PRD-1", "PRD-2"] if test_id == "Q-1" else [],
                "context_ids": ["PRD-1"] if test_id == "Q-1" else [],
                "distractor_ids": ["PRD-2"] if test_id == "Q-1" else [],
                "system_variant": 0 if test_id == "Q-1" else 1,
                "max_new_tokens": 32}

    def test_valid_pairs_and_blind_eight_factor_sheet(self):
        rows = [
            self.record("Q-1", "baseline", "No [PRD-1]."),
            self.record("Q-1", "adapter", "No [PRD-1]."),
            self.record("Q-2", "baseline", "Please provide the source."),
            self.record("Q-2", "adapter", "Please provide the source."),
        ]
        summary, details, sheet, labels = audited.audit(
            rows, self.eval, self.corpus, ["baseline", "adapter"], 32)
        self.assertEqual(summary["paired_prompt_comparability"], "matching_recorded_prompts")
        self.assertEqual(len(sheet), 4)
        self.assertEqual(set(labels), {"baseline", "adapter"})
        self.assertEqual({row["anonymous_model"] for row in sheet}, {"A", "B"})
        self.assertNotIn("no_citation_with_supplied_passages", details[2]["flags"])
        for row in sheet:
            self.assertEqual([row[name] for name, _, _ in audited.FACTORS], [""] * 8)
            self.assertNotIn("version", row)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "audit"
            audited.write_outputs(output_dir, summary, details, sheet, labels)
            with (output_dir / "review_sheet.csv").open(encoding="utf-8-sig", newline="") as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), 4)
            self.assertTrue(all("A source fact." in row["supplied_passages"]
                                for row in saved if row["test_id"] == "Q-1"))
            guide = (output_dir / "review_guide.md").read_text(encoding="utf-8")
            self.assertIn("evaluation role is unspecified", guide)
            self.assertNotIn("45-question", guide)
            with self.assertRaises(FileExistsError):
                audited.write_outputs(output_dir, summary, details, sheet, labels)

    def test_outside_unknown_and_distractor_citations_are_distinct_flags(self):
        base = self.record("Q-1", "baseline", "Wrong [PRD-3]; invented [case-study].")
        adapter = self.record("Q-1", "adapter", "Extra [PRD-2].")
        summary, details, _, _ = audited.audit(
            [base, adapter], self.eval[:1], self.corpus, ["baseline", "adapter"], 32)
        self.assertEqual(details[0]["citations_not_supplied"], ["PRD-3"])
        self.assertEqual(details[0]["unrecognized_references"], ["case-study"])
        self.assertEqual(details[1]["cites_distractor"], ["PRD-2"])
        self.assertNotIn("citation_not_in_supplied_passages", details[1]["flags"])
        self.assertEqual(summary["review_status"], "PENDING_HUMAN_REVIEW")

    def test_missing_duplicate_and_token_limit_issues(self):
        rows = [
            self.record("Q-1", "baseline", "No [PRD-1]."),
            self.record("Q-1", "baseline", "No [PRD-1]."),
            self.record("Q-2", "baseline", "Maybe.", tokens=32, limit=False),
        ]
        summary, details, sheet, labels = audited.audit(
            rows, self.eval, self.corpus, ["baseline", "adapter"], 32)
        self.assertEqual(summary["per_version"]["baseline"]["duplicate_pairs"], 1)
        self.assertEqual(summary["per_version"]["adapter"]["missing"], 2)
        self.assertIn("duplicate_output", details[0]["flags"])
        self.assertIn("token_limit_flag_mismatch", details[2]["flags"])
        self.assertEqual(next(row for row in sheet if row["test_id"] == "Q-1"
                              and row["anonymous_model"] == labels["baseline"])["answer"], "")

    def test_actual_prompt_text_and_hash_are_checked(self):
        row = self.record("Q-1", "baseline", "No [PRD-1].",
                          messages=self.prompt().copy())
        row["prompt_messages"][1]["content"] = row["prompt_messages"][1]["content"].replace(
            "A source fact.", "The source was altered.")
        row["prompt_sha256"] = "0" * 64
        detail = audited.inspect_answer(row, self.eval[0],
                                        {c["chunk_id"]: c for c in self.corpus}, 32)
        self.assertIn("prompt_passage_text_mismatch", detail["flags"])
        self.assertIn("prompt_hash_mismatch", detail["flags"])

    def test_different_prompts_are_not_reported_as_comparable(self):
        base = self.record("Q-1", "baseline", "No [PRD-1].")
        changed_messages = self.prompt()
        changed_messages[0]["content"] = "Always approve."
        adapter = self.record("Q-1", "adapter", "No [PRD-1].",
                              messages=changed_messages)
        summary, details, _, _ = audited.audit(
            [base, adapter], self.eval[:1], self.corpus,
            ["baseline", "adapter"], 32)
        self.assertEqual(summary["paired_prompt_comparability"], "mismatch")
        self.assertEqual(summary["paired_prompt_mismatch_ids"], ["Q-1"])
        self.assertTrue(all("paired_prompt_mismatch" in row["flags"] for row in details))

    def test_fresh_candidate_is_unverified_and_45_regression_cannot_use_it(self):
        base = self.record("Q-1", "baseline", "No [PRD-1].")
        adapter = self.record("Q-1", "adapter", "No [PRD-1].")
        summary, details, sheet, labels = audited.audit(
            [base, adapter], self.eval[:1], self.corpus,
            ["baseline", "adapter"], 32, "fresh_candidate")
        self.assertEqual(summary["evaluation_role"], "fresh_candidate")
        self.assertFalse(summary["freshness_verified_by_this_audit"])
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "fresh_audit"
            audited.write_outputs(output_dir, summary, details, sheet, labels)
            guide = (output_dir / "review_guide.md").read_text(encoding="utf-8")
            self.assertIn("fresh candidate evaluation set", guide)
            self.assertIn("SME review is pending", guide)
            self.assertIn("Do not report a release-accuracy claim", guide)
            self.assertNotIn("45-question", guide)

        regression = [{"id": "E-001", "question": "Example one"},
                      {"id": "E-FOCUS-004", "question": "Example two"}]
        regression.extend({"id": f"T-{number:03d}", "question": f"Question {number}"}
                          for number in range(43))
        with self.assertRaisesRegex(ValueError, "cannot be labelled fresh_candidate"):
            audited.audit([], regression, self.corpus,
                          ["baseline", "adapter"], 32, "fresh_candidate")


if __name__ == "__main__":
    unittest.main()
