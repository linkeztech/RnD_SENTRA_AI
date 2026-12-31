"""Regression tests for the guarded citation-edit helper."""

import unittest

from create_phi4_citation_edits_step4 import edit_answer, replace_once


class CitationEditTest(unittest.TestCase):
    def test_updates_every_matching_assistant_turn_without_touching_question(self):
        source = {"id": "X", "source": "teacher:example", "review_status": "candidate",
                  "turns": [
                      {"role": "user", "content": "Why did the source say old?"},
                      {"role": "assistant", "content": "The old claim."},
                      {"role": "user", "content": "Show me again."},
                      {"role": "assistant", "content": "The old claim."},
                  ]}
        changed = edit_answer(source, "The old claim.", "The qualified claim.")
        self.assertEqual([turn["content"] for turn in changed["turns"]], [
            "Why did the source say old?", "The qualified claim.",
            "Show me again.", "The qualified claim.",
        ])
        self.assertEqual(source["turns"][1]["content"], "The old claim.")
        self.assertEqual(changed["original_source"], "teacher:example")

    def test_refuses_drift_or_ambiguous_span(self):
        source = {"id": "X", "turns": [{"role": "user", "content": "Q?"},
                                        {"role": "assistant", "content": "The old claim."}]}
        with self.assertRaises(ValueError):
            edit_answer(source, "Missing claim.", "New claim.")
        with self.assertRaises(ValueError):
            replace_once("The old claim. The old claim.", "The old claim.",
                         "New claim.", "X")


if __name__ == "__main__":
    unittest.main()
