"""Offline integration checks for corpus-backed Phi-4 evaluation prompts."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_phi4_qlora as evaluator


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = (ROOT / "tmp" / "MARC_MARQ_V3_inspection" /
          "MARC_MARQ_V3_Phi4_Training_Bundle")
EVAL45 = (ROOT / "transfer" / "phi4_dataset_quality_20261203" /
          "eval" / "eval_all_45_20261202.jsonl")


class PromptPreparationTests(unittest.TestCase):
    def test_45_regression_prompts_match_training_renderer(self):
        common = evaluator.load_common(BUNDLE / "scripts" / "common.py")
        corpus = evaluator.load_corpus(BUNDLE / "corpus" / "chunks.jsonl")
        specs = evaluator.read_jsonl(EVAL45)
        prepared = evaluator.prepare_tests(specs, common, corpus, None,
                                           "development_regression")
        self.assertEqual(len(prepared), 45)
        by_id = {row["test_id"]: row for row in prepared}
        for test_id in ("E-001", "E-019", "E-039", "E-FOCUS-004"):
            spec = next(row for row in specs if row["id"] == test_id)
            record = by_id[test_id]
            self.assertEqual(record["prompt_messages"],
                             common.eval_messages(spec, corpus))
            self.assertEqual(record["prompt_sha256"],
                             evaluator.prompt_hash(record["prompt_messages"]))
            self.assertEqual(record["supplied_chunk_ids"],
                             spec["context_ids"] + spec["distractor_ids"])
            self.assertEqual(record["evaluation_role"], "development_regression")
        self.assertEqual(by_id["E-039"]["prompt_messages"][0]["role"], "user")
        self.assertIn("[PRD-15.5]", by_id["E-001"]["prompt_messages"][-1]["content"])
        self.assertNotIn("must_cover", by_id["E-001"]["prompt_messages"][-1]["content"])

    def test_prepare_only_cli_needs_no_gpu_or_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prompts.jsonl"
            old_argv = sys.argv
            try:
                sys.argv = ["evaluate_phi4_qlora.py", "--test", str(EVAL45),
                            "--bundle-root", str(BUNDLE), "--output", str(output),
                            "--evaluation-role", "development_regression",
                            "--prepare-only", "--limit", "2"]
                evaluator.main()
            finally:
                sys.argv = old_argv
            rows = evaluator.read_jsonl(output)
            self.assertEqual([row["test_id"] for row in rows], ["E-001", "E-002"])
            self.assertTrue(all(row["prompt_messages"] for row in rows))
            self.assertTrue(all(row["evaluation_role"] == "development_regression"
                                for row in rows))

    def test_reject_unknown_passage_before_model_load(self):
        common = evaluator.load_common(BUNDLE / "scripts" / "common.py")
        corpus = evaluator.load_corpus(BUNDLE / "corpus" / "chunks.jsonl")
        row = {"id": "X-001", "question": "What is the rule?",
               "context_ids": ["PRD-DOES-NOT-EXIST"], "distractor_ids": [],
               "system_variant": 0}
        with self.assertRaisesRegex(ValueError, "missing corpus chunks"):
            evaluator.prepare_tests([row], common, corpus, None, "unspecified")

    def test_reject_ambiguous_prompt_without_renderer(self):
        row = {"test_id": "X-002", "question": "What is the rule?"}
        with self.assertRaisesRegex(ValueError, "no unambiguous system prompt"):
            evaluator.prepare_tests([row], None, None, None, "unspecified")

    def test_exact_training_question_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                '{"messages":[{"role":"user","content":"<retrieved_context>\\n'
                '[PRD-20.7] source\\n</retrieved_context>\\n\\nMay we approve?"},'
                '{"role":"assistant","content":"No."}]}\n', encoding="utf-8")
            test = {"test_id": "X-003", "question": "May we approve?",
                    "in_sample": False}
            with self.assertRaisesRegex(ValueError, "overlap train/validation"):
                evaluator.check_exact_training_overlap([test], [path])


if __name__ == "__main__":
    unittest.main()
