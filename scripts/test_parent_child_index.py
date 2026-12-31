"""Checks the search/answer passage mapping without loading model weights."""

import unittest

from scripts.parent_child_index import (child_spans, children_for_parent,
                                        short_parent_id, source_header,
                                        validate_links)


class ParentChildIndexTests(unittest.TestCase):
    def test_children_share_a_complete_parent_and_have_contextual_headers(self):
        parent = {"parent_id": "PRD-2.2", "section": "2.2",
                  "text": ("This rule requires approval before release. " * 45).strip()}
        children = children_for_parent(parent)
        self.assertGreater(len(children), 1)
        self.assertTrue(all(len(child["text"]) <= 600 for child in children))
        self.assertTrue(all(child["parent_id"] == "PRD-2.2" for child in children))
        validate_links(children, {"PRD-2.2": parent})
        self.assertEqual(source_header(1, "PRD-2.2", "MATS PRD", "2.2"),
                         "SOURCE 1 [ID: PRD-2.2] | MATS PRD | 2.2")

    def test_missing_parent_is_rejected_and_ids_are_stable(self):
        parent_id = short_parent_id("docs_rule_md", "a" * 64, 3)
        self.assertEqual(parent_id, short_parent_id("docs_rule_md", "a" * 64, 3))
        self.assertNotEqual(parent_id, short_parent_id("docs_rule_md", "a" * 64, 4))
        children = children_for_parent({"parent_id": parent_id,
                                        "section": "Release", "text": "A rule."})
        with self.assertRaisesRegex(ValueError, "missing parent"):
            validate_links(children, {})
        self.assertEqual(child_spans("Short rule."), ["Short rule."])


if __name__ == "__main__":
    unittest.main()
