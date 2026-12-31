"""Offline parent expansion and SOURCE header checks for the RAG runtime."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["SENTRA_SKIP_EMBEDDER"] = "1"
import rag_answer_mvp_trace as rag


class Vector(list):
    def tolist(self):
        return list(self)


class Embedder:
    def encode(self, *_args, **_kwargs):
        return Vector([0.1, 0.2])


class Collection:
    name = "sentra_docs"
    metadata = {"chunking_strategy": "parent_child_contextual_v1"}

    def count(self):
        return 3

    def get(self, **kwargs):
        if "where" in kwargs:
            ids = ["PRD-2:child:000", "PRD-2:child:001"]
        else:
            ids = ["PRD-2:child:000", "PRD-2:child:001", "PRD-3:child:000"]
        documents = {"PRD-2:child:000": "checks needed for approval",
                     "PRD-2:child:001": "checks before release",
                     "PRD-3:child:000": "other unrelated rule"}
        return {"ids": ids, "documents": [documents[item] for item in ids],
                "metadatas": [{"parent_id": item.split(":")[0],
                               "chunk_id": item.split(":")[0]} for item in ids]}

    def query(self, **_kwargs):
        return {
            "ids": [["PRD-2:child:000", "PRD-2:child:001", "PRD-3:child:000"]],
            "documents": [["child one", "child two", "other child"]],
            "metadatas": [[
                {"parent_id": "PRD-2", "chunk_id": "PRD-2"},
                {"parent_id": "PRD-2", "chunk_id": "PRD-2"},
                {"parent_id": "PRD-3", "chunk_id": "PRD-3"},
            ]],
            "distances": [[0.3, 0.1, 0.4]],
        }


class RetrievalTests(unittest.TestCase):
    def test_two_child_hits_expand_to_one_parent_and_source_id(self):
        parents = {
            "PRD-2": {"parent_id": "PRD-2", "chunk_id": "PRD-2",
                      "doc_title": "Canon", "section": "2", "source_file": "canon#PRD-2",
                      "text": "Approval requires two checks before release."},
            "PRD-3": {"parent_id": "PRD-3", "chunk_id": "PRD-3",
                      "doc_title": "Canon", "section": "3", "source_file": "canon#PRD-3",
                      "text": "Other unrelated rule."},
        }
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "index_manifest.json").write_text("{}", encoding="utf-8")
            with patch.object(rag, "get_collection", return_value=Collection()), patch.object(
                rag, "parent_store_for_collection", return_value=parents
            ), patch.object(rag, "EMBEDDER", Embedder()), patch.object(
                rag, "CHROMA_DIR", Path(directory)):
                retrieved = rag.retrieve_chunks("What checks are needed?")
        self.assertEqual(len(retrieved), 2)
        self.assertEqual(retrieved[0][0], parents["PRD-2"]["text"])
        self.assertEqual(retrieved[0][2], 0.1)
        self.assertEqual(retrieved[0][1]["matched_child_ids"],
                         ["PRD-2:child:000", "PRD-2:child:001"])
        trace = {}
        context = rag.build_context(retrieved, trace=trace,
                                    question="What checks are needed?",
                                    max_context_chars=1000)
        self.assertIn("SOURCE 1 [ID: PRD-2] | Canon | 2", context)
        self.assertIn("PRD-2", trace["selected_parent_ids"])


if __name__ == "__main__":
    unittest.main()
