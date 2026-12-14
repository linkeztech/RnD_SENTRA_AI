"""Meaningful checks for the new held-out coverage dataset."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_phi4_eval_coverage as coverage


ROOT = Path(__file__).resolve().parents[1]
DATASET = (ROOT / "transfer" / "phi4_eval_coverage_20261204" /
           "eval_coverage_122_20261204.jsonl")
CORPUS = (ROOT / "tmp" / "MARC_MARQ_V3_inspection" /
          "MARC_MARQ_V3_Phi4_Training_Bundle" / "corpus" / "chunks.jsonl")
PRIOR = (ROOT / "transfer" / "phi4_dataset_quality_20261203" / "eval" /
         "eval_all_45_20261202.jsonl")
FRESH = (ROOT / "transfer" / "phi4_dataset_quality_20261203" / "eval" /
         "eval_fresh_16_20261204.jsonl")
SPECS = ROOT / "tmp" / "point3_effective_specs.jsonl"
ADDITIONS = (ROOT / "transfer" / "phi4_dataset_quality_20261203" /
             "generation" / "candidates" / "quality_additions_20261203.jsonl")


class CoverageDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = coverage.read_jsonl(DATASET)
        cls.corpus = coverage.read_jsonl(CORPUS)
        cls.comparisons = [(str(path), coverage.read_jsonl(path))
                           for path in (PRIOR, FRESH, SPECS, ADDITIONS)]

    def test_real_set_covers_every_corpus_document_and_prd_chapter(self):
        result = coverage.validate(self.rows, self.corpus, self.comparisons)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["evaluation_questions"], 122)
        self.assertEqual(result["contrastive_pairs"], 43)
        self.assertEqual(result["unique_context_passages"], 159)
        self.assertEqual(result["corpus_documents_covered"],
                         ["KPIC", "MMV2", "PHIL", "PRD", "RTC"])
        self.assertEqual(len(result["prd_chapters_covered"]), 23)

    def test_exact_leakage_and_unknown_citation_source_fail(self):
        rows = deepcopy(self.rows)
        rows[0]["question"] = self.comparisons[0][1][0]["question"]
        rows[1]["context_ids"] = ["PRD-NOT-IN-CORPUS"]
        result = coverage.validate(rows, self.corpus, self.comparisons)
        self.assertFalse(result["valid"])
        self.assertTrue(any("exact question overlaps" in error
                            for error in result["errors"]))
        self.assertTrue(any("unknown corpus passage" in error
                            for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
