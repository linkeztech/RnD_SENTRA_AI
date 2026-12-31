"""Focused checks for exact IDs, BM25, and RRF ordering."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid_child_search import BM25Index, explicit_parent_ids, fuse, tokens


class HybridSearchTests(unittest.TestCase):
    def test_exact_id_requires_parent_in_index(self):
        self.assertEqual(explicit_parent_ids(
            "What does MARQ-42 say about COV-007?", ["MARQ-42", "MARC-1"]),
            ["MARQ-42"])
        self.assertEqual(explicit_parent_ids("Apply PRD-11.7?", ["PRD-11.7"]),
                         ["PRD-11.7"])

    def test_bm25_preserves_codes_and_finds_sparse_match(self):
        rows = [{"id": "a", "document": "MARQ-42 press start rule", "metadata": {}},
                {"id": "b", "document": "nightly analytics report", "metadata": {}}]
        self.assertIn("marq-42", tokens("MARQ-42"))
        self.assertEqual(BM25Index(rows).search("MARQ-42 press start")[0]["id"], "a")

    def test_metadata_priority_and_rrf(self):
        a, b = {"id": "a"}, {"id": "b", "distance": 0.2}
        fused = fuse([a], [b], [b])
        self.assertEqual([row["id"] for row in fused], ["a", "b"])
        self.assertGreater(fused[0]["rrf_score"], fused[1]["rrf_score"])


if __name__ == "__main__":
    unittest.main()
