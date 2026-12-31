"""Offline contract tests for the optional semantic answer review."""

from __future__ import annotations

import json
import unittest

import semantic_answer_review


CONTEXT = ("SOURCE 1 [ID: KPIC-3.3] | KPI Canon\n"
           "Content:\nAliases are not used for different formulas.\n")


class SemanticReviewTests(unittest.TestCase):
    def test_review_flags_a_cited_but_contradicted_alias_answer(self):
        checks = {name: {"status": "pass", "reason": "Matches the scenario.",
                         "source_ids": ["KPIC-3.3"]}
                  for name in ("scenario_fidelity", "evidence_support",
                               "decision_alignment", "completeness", "next_action")}
        checks["evidence_support"] = {
            "status": "concern", "reason": "The passage excludes formula variants.",
            "source_ids": ["KPIC-3.3"]}
        checks["decision_alignment"] = {
            "status": "concern", "reason": "The answer approves a different formula as an alias.",
            "source_ids": ["KPIC-3.3"]}

        class Backend:
            def generate(self, prompt, mode):
                self.prompt = prompt
                self.mode = mode
                return {"answer": json.dumps(checks)}

        backend = Backend()
        result = semantic_answer_review.review_answer(
            "Can two formulas share an alias?",
            "Yes. They can share an alias. [ID: KPIC-3.3]", CONTEXT, backend)
        self.assertEqual(backend.mode, "base")
        self.assertIn("An ID existing in the context is insufficient", backend.prompt)
        self.assertEqual(result["status"], "PROVISIONAL_MODEL_REVIEW")
        self.assertTrue(result["needs_human_review"])
        self.assertTrue(result["human_verification_required"])

    def test_unknown_audit_source_id_fails_closed_without_changing_answer(self):
        checks = {name: {"status": "pass", "reason": "OK", "source_ids": ["WRONG-1"]}
                  for name in ("scenario_fidelity", "evidence_support",
                               "decision_alignment", "completeness", "next_action")}

        class Backend:
            def generate(self, _prompt, _mode):
                return {"answer": json.dumps(checks)}

        result = semantic_answer_review.review_answer("Question", "Answer",
                                                      CONTEXT, Backend())
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertIn("unknown source ID", result["error"])


if __name__ == "__main__":
    unittest.main()
