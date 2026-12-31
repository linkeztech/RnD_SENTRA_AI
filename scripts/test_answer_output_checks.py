"""Offline checks for basic interactive answer flags."""

import sys
import unittest
from pathlib import Path

# Exercise the checker shipped beside this test, including when the directory
# is copied under transfer/ on Linux and the project has an older scripts/ copy.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_output_checks import check_answer_output


class AnswerOutputChecksTests(unittest.TestCase):
    selected = [{"source_number": 1}, {"source_number": 3}]

    def test_empty_and_basis_only_outputs_are_missing(self):
        for answer in ("", "   ", "ANSWER_BASIS: DOCUMENTED\n",
                       "**ANSWER_BASIS: GENERAL**\nFinal Answer:"):
            with self.subTest(answer=answer):
                checks = check_answer_output(answer, self.selected)
                self.assertIn("missing_answer", checks["flags"])

    def test_token_limit_and_ollama_length_are_possible_cutoffs(self):
        for metadata in ({"reached_token_limit": True},
                         {"done_reason": "length"},
                         {"generated_tokens": 256, "max_new_tokens": 256}):
            with self.subTest(metadata=metadata):
                checks = check_answer_output("A partial answer", self.selected,
                                             metadata)
                self.assertIn("possible_cutoff", checks["flags"])
                self.assertEqual(checks["cutoff_check"], "possible_cutoff")
        self.assertEqual(check_answer_output(
            "A complete answer.", self.selected,
            {"reached_token_limit": False})["cutoff_check"], "not_indicated")

    def test_unknown_cutoff_status_is_not_reported_as_verified(self):
        checks = check_answer_output("A complete answer.", self.selected)
        self.assertEqual(checks["cutoff_check"], "unavailable")
        self.assertNotIn("possible_cutoff", checks["flags"])

    def test_citation_to_retrieved_but_not_supplied_passage_is_flagged(self):
        checks = check_answer_output(
            "See SOURCE 1 and Sources 3, 8 and 9. [SOURCE 12]",
            self.selected, {"reached_token_limit": False})
        self.assertEqual(checks["cited_source_numbers"], [1, 3, 8, 9, 12])
        self.assertEqual(checks["not_supplied_source_numbers"], [8, 9, 12])
        self.assertIn("citation_not_in_supplied_passages", checks["flags"])
        self.assertEqual(checks["claim_support"], "not_checked")

    def test_valid_references_and_no_references_do_not_raise_citation_flag(self):
        for answer in ("The rule applies. SOURCE 1.",
                       "This is a general explanation with no document claim."):
            with self.subTest(answer=answer):
                checks = check_answer_output(answer, self.selected)
                self.assertNotIn("citation_not_in_supplied_passages",
                                 checks["flags"])

    def test_documented_answer_needs_a_reference_to_a_supplied_passage(self):
        missing = check_answer_output(
            "ANSWER_BASIS: DOCUMENTED\nApprove the change.", self.selected)
        self.assertIn("documented_answer_without_supplied_citation",
                      missing["flags"])
        self.assertEqual(missing["cited_supplied_source_numbers"], [])

        wrong = check_answer_output(
            "Approve the change. SOURCE 99", self.selected,
            {"answer_basis": "MIXED"})
        self.assertIn("citation_not_in_supplied_passages", wrong["flags"])
        self.assertIn("documented_answer_without_supplied_citation",
                      wrong["flags"])

        present = check_answer_output(
            "ANSWER_BASIS: DOCUMENTED\nReject it. SOURCE 1", self.selected)
        self.assertEqual(present["cited_supplied_source_numbers"], [1])
        self.assertNotIn("documented_answer_without_supplied_citation",
                         present["flags"])
        self.assertEqual(present["claim_support"], "not_checked")

    def test_valid_passage_id_counts_as_a_supplied_citation(self):
        selected = [{"source_number": 1, "parent_id": "PRD-2.4"}]
        checks = check_answer_output(
            "ANSWER_BASIS: DOCUMENTED\nISM needs a declared contract [ID: PRD-2.4].",
            selected)
        self.assertEqual(checks["cited_supplied_passage_ids"], ["PRD-2.4"])
        self.assertNotIn("documented_answer_without_supplied_citation",
                         checks["flags"])
        self.assertNotIn("citation_not_in_supplied_passages", checks["flags"])

    def test_unknown_passage_id_is_not_a_supplied_citation(self):
        selected = [{"source_number": 1, "parent_id": "PRD-2.4"}]
        checks = check_answer_output(
            "ANSWER_BASIS: DOCUMENTED\nISM needs a declared contract [ID: PRD-9].",
            selected)
        self.assertEqual(checks["not_supplied_passage_ids"], ["PRD-9"])
        self.assertIn("citation_not_in_supplied_passages", checks["flags"])
        self.assertIn("documented_answer_without_supplied_citation",
                      checks["flags"])

    def test_no_source_demand_for_general_or_insufficient_answers(self):
        for basis in ("GENERAL", "INSUFFICIENT"):
            with self.subTest(basis=basis):
                checks = check_answer_output(
                    f"ANSWER_BASIS: {basis}\nHere is the limited answer.",
                    self.selected)
                self.assertNotIn("documented_answer_without_supplied_citation",
                                 checks["flags"])

    def test_documented_answer_cannot_claim_unsupplied_evidence(self):
        checks = check_answer_output(
            "ANSWER_BASIS: DOCUMENTED\nThe rule allows this. SOURCE 1", [])
        self.assertIn("documented_answer_without_supplied_passages",
                      checks["flags"])
        self.assertIn("citation_not_in_supplied_passages", checks["flags"])

    def test_empty_documented_answer_is_flagged_as_missing_only(self):
        checks = check_answer_output("ANSWER_BASIS: DOCUMENTED\n", self.selected)
        self.assertIn("missing_answer", checks["flags"])
        self.assertNotIn("documented_answer_without_supplied_citation",
                         checks["flags"])

    def test_generation_error_is_not_treated_as_an_answer(self):
        checks = check_answer_output("Local LLM error: unavailable", self.selected)
        self.assertIn("answer_generation_error", checks["flags"])


if __name__ == "__main__":
    unittest.main()
