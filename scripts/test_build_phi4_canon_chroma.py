"""Source-validation checks for the separate canon Chroma index builder."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_phi4_canon_chroma import build_records, document_and_metadata, read_corpus


class CanonIndexTests(unittest.TestCase):
    def test_corpus_ids_and_source_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.jsonl"
            row = {"chunk_id": "PRD-2.2", "doc": "PRD",
                   "doc_title": "MATS PRD", "heading": "API Versioning",
                   "section": "2.2", "status": "approved",
                   "text": "Version breaking API changes."}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = read_corpus(path)
            self.assertEqual(loaded, [row])
            document, metadata = document_and_metadata(loaded[0])
            self.assertIn("[Passage ID: PRD-2.2 | Document: MATS PRD", document)
            self.assertIn("Section: 2.2 | Heading: API Versioning]", document)
            self.assertEqual(metadata["chunk_id"], "PRD-2.2")
            self.assertEqual(metadata["parent_id"], "PRD-2.2")
            self.assertEqual(metadata["source_file"],
                             "corpus/chunks.jsonl#PRD-2.2")
            parents, children = build_records(loaded)
            self.assertEqual(len(parents), 1)
            self.assertEqual(children[0]["parent_id"], "PRD-2.2")
            self.assertTrue(children[0]["embedding_text"].startswith(
                "[Passage ID: PRD-2.2 | Section: 2.2]"))
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_corpus(path)


if __name__ == "__main__":
    unittest.main()
