"""Offline checks for retrieval ranking and saved prompt integrity."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import run_phi4_retrieval_adapter as rag


class FakeCommon:
    SYSTEM_PROMPTS = ["system 0", "system 1"]

    @staticmethod
    def read_jsonl(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    @staticmethod
    def eval_messages(item, corpus):
        context = "".join(f"[{cid}] {corpus[cid]['text']}\n"
                          for cid in item["context_ids"])
        return [{"role": "system", "content": FakeCommon.SYSTEM_PROMPTS[item["system_variant"]]},
                {"role": "user", "content": context + item["question"]}]


class RetrievalAdapterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.corpus_path = Path(self.directory.name) / "chunks.jsonl"
        self.rows = [
            {"chunk_id": "A", "text": "KPI integrity and sensor quality"},
            {"chunk_id": "B", "text": "Change approval and rollback"},
        ]
        self.corpus_path.write_text("\n".join(json.dumps(row) for row in self.rows) + "\n",
                                    encoding="utf-8")
        self.corpus = rag.load_corpus(FakeCommon, self.corpus_path)

    def test_retrieval_ranks_passages_without_loading_answer_model(self):
        class FakeEmbedder:
            def __init__(self, model_name, local_files_only):
                self.model_name = model_name
                self.local_files_only = local_files_only

            def encode(self, texts, **_kwargs):
                if len(texts) == 1 and texts[0] == "How accurate is this KPI?":
                    return np.array([[1.0, 0.0]])
                return np.array([[1.0, 0.0] if "KPI" in text else [0.0, 1.0]
                                 for text in texts])

        module = SimpleNamespace(SentenceTransformer=FakeEmbedder)
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            ranked = rag.retrieve_passages("How accurate is this KPI?", self.corpus,
                                           "local-embedder", 2)
        self.assertEqual([row["chunk_id"] for row in ranked], ["A", "B"])

    def test_plan_detects_prompt_or_corpus_change_before_generation(self):
        ranked = [{"chunk_id": "A", "cosine_similarity": 0.8}]
        plan = rag.make_plan(FakeCommon, self.corpus, self.corpus_path,
                             "Check this KPI", "RAG-001", 1, "local-embedder", ranked)
        self.assertEqual(rag.verify_plan(plan, FakeCommon, self.corpus,
                                         self.corpus_path), plan["prompt_messages"])
        changed = dict(plan, prompt_messages=[{"role": "user", "content": "different"}])
        with self.assertRaisesRegex(ValueError, "Saved prompt differs"):
            rag.verify_plan(changed, FakeCommon, self.corpus, self.corpus_path)
        self.corpus_path.write_text(self.corpus_path.read_text(encoding="utf-8") + "\n",
                                    encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Corpus changed"):
            rag.verify_plan(plan, FakeCommon, self.corpus, self.corpus_path)

    def test_duplicate_chunk_id_is_rejected(self):
        with self.corpus_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(self.rows[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate chunk ID"):
            rag.load_corpus(FakeCommon, self.corpus_path)

    def test_citations_are_triaged_without_claiming_support(self):
        check = rag.citation_triage("See [A], [B], [B], and [case-study].",
                                    ["A"], {"A", "B"})
        self.assertEqual(check["citation_occurrences"], 4)
        self.assertEqual(check["recognized_supplied_ids"], ["A"])
        self.assertEqual(check["recognized_not_supplied_ids"], ["B"])
        self.assertEqual(check["unknown_citation_like_refs"], ["case-study"])
        self.assertFalse(check["no_citation_with_passages"])
        self.assertTrue(rag.citation_triage("No reference.", ["A"], {"A"})
                        ["no_citation_with_passages"])


if __name__ == "__main__":
    unittest.main()
