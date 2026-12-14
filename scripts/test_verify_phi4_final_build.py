"""Small synthetic tests for the final Phi-4 dataset verifier.

The fake encoder lets these tests exercise cap decisions without a local
Phi-4 tokenizer. The Linux handoff still must run the real tokenizer check.
"""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from build_phi4_validation_embargo import prepare, write_jsonl
from verify_phi4_final_build import VerificationError, verify


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rendered_row(question: str) -> dict:
    context = "<retrieved_context>\n[R1] Approved policy | type: paragraph | status: approved\n\nA source passage.\n</retrieved_context>"
    return {"messages": [
        {"role": "user", "content": f"{context}\n{question}"},
        {"role": "assistant", "content": "Use the policy and record the result [R1]."},
    ]}


def fake_encode(messages: list[dict], _tokenizer: object, max_length: int) -> dict:
    assert max_length == 2048
    question = messages[0]["content"]
    length = 1201 if "production dashboard" in question and fake_encode.too_long else 300
    return {"input_ids": [1] * length, "labels": [-100] * (length - 1) + [2]}


fake_encode.too_long = False


class FakeTokenizer:
    is_fast = True


class FinalBuildVerificationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fake_encode.too_long = False
        self.addCleanup(lambda: setattr(fake_encode, "too_long", False))

        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "tokenizer.json").write_text('{"fake": true}', encoding="utf-8")
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "manifest.json").write_text(json.dumps({
            "old_run_hashes_match": True,
            "tokenizer_json_sha256": sha(self.model / "tokenizer.json"),
        }), encoding="utf-8")

        self.parent = self.root / "parent"
        self.parent.mkdir()
        train_questions = [
            "Can the maintenance lead approve this repair order before it is issued?",
            "How should the production dashboard display delayed event totals for operators?",
        ]
        validation_questions = [train_questions[0]]
        for split, questions, ids in (
            ("train", train_questions, ["T1", "T2"]),
            ("validation", validation_questions, ["V1"]),
        ):
            write_jsonl(self.parent / f"{split}.jsonl",
                        [rendered_row(question) for question in questions])
            write_jsonl(self.parent / f"{split}_ids.jsonl",
                        [{"id": spec_id} for spec_id in ids])
        parent_manifest = {
            "base_build": str(self.base),
            "base_manifest_sha256": sha(self.base / "manifest.json"),
            "token_cap": 1200,
            "train_tokens_max": 900,
            "train_rows": 2,
            "validation_rows": 1,
        }
        for name, key in (
            ("train.jsonl", "train_sha256"),
            ("train_ids.jsonl", "train_ids_sha256"),
            ("validation.jsonl", "validation_sha256"),
            ("validation_ids.jsonl", "validation_ids_sha256"),
        ):
            parent_manifest[key] = sha(self.parent / name)
        (self.parent / "manifest.json").write_text(json.dumps(parent_manifest), encoding="utf-8")

        self.source = self.root / "source.jsonl"
        write_jsonl(self.source, [{
            "id": spec_id, "pair_id": None, "rule_ids": ["R1"],
            "decision_class": "conditional", "type": "grounded",
            "context_ids": ["R1"], "distractor_ids": [],
            "review_status": "approved",
        } for spec_id in ("T1", "T2", "V1")])
        self.corpus = self.root / "corpus.jsonl"
        write_jsonl(self.corpus, [{"chunk_id": "R1", "status": "approved",
                                   "text": "A source passage."}])
        self.eval = self.root / "eval.jsonl"
        write_jsonl(self.eval, [{"id": "E1", "question":
                                 "What evidence should an independent auditor request after an outage?"}])
        for name in ("train.jsonl", "train_ids.jsonl", "validation.jsonl",
                     "validation_ids.jsonl"):
            shutil.copy2(self.parent / name, self.base / name)
        write_jsonl(self.base / "removed_ids.jsonl", [])
        base_manifest_path = self.base / "manifest.json"
        base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        base_manifest["input_sha256"] = {str(self.corpus): sha(self.corpus)}
        base_manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
        parent_manifest_path = self.parent / "manifest.json"
        parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
        parent_manifest["base_manifest_sha256"] = sha(base_manifest_path)
        parent_manifest["input_sha256"] = {
            str(self.corpus): sha(self.corpus), str(self.source): sha(self.source),
            str(self.eval): sha(self.eval),
        }
        parent_manifest["heldout_eval_rows"] = {str(self.eval): 1}
        for name, key in (("train.jsonl", "base_train_sha256"),
                          ("train_ids.jsonl", "base_train_ids_sha256"),
                          ("validation.jsonl", "base_validation_sha256"),
                          ("validation_ids.jsonl", "base_validation_ids_sha256"),
                          ("removed_ids.jsonl", "base_removed_ids_sha256")):
            parent_manifest[key] = sha(self.base / name)
        parent_manifest_path.write_text(json.dumps(parent_manifest), encoding="utf-8")
        self.build = self.root / "final"
        prepare(self.parent, self.build, [self.source], threshold=0.80,
                max_removal_fraction=0.8, expected_validation_rows=1)

    def verify(self) -> tuple[dict, dict]:
        return verify(self.build, self.parent, self.model, [self.source], [],
                      [self.eval], self.corpus, FakeTokenizer(), fake_encode)

    def test_passes_intact_build_and_reports_real_scope(self) -> None:
        report, details = self.verify()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["train_rows"], 1)
        self.assertEqual(report["validation_rows"], 1)
        self.assertEqual(report["removed_train_ids"], ["T1"])
        self.assertEqual(report["train_tokens"]["max"], 300)
        self.assertEqual(report["train_validation_pairs_at_threshold"], 0)
        self.assertEqual(report["citation_audit"]["structural_issue_rows"], 0)
        self.assertEqual(details["citation_review_flags"], [])
        self.assertIn("no model training", report["scope"])

    def test_rejects_tampered_final_training_file(self) -> None:
        with (self.build / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(VerificationError, "train.jsonl differs from its manifest"):
            self.verify()

    def test_rejects_changed_parent_manifest(self) -> None:
        with (self.parent / "manifest.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(VerificationError, "Parent manifest differs"):
            self.verify()

    def test_rejects_training_row_over_1200_tokens(self) -> None:
        fake_encode.too_long = True
        with self.assertRaisesRegex(VerificationError, "Final training row exceeds 1200 tokens"):
            self.verify()

    def test_rejects_heldout_question_leak(self) -> None:
        write_jsonl(self.eval, [{"id": "E1", "question":
                                 "How should the production dashboard display delayed event totals for operators?"}])
        parent_path = self.parent / "manifest.json"
        parent_manifest = json.loads(parent_path.read_text(encoding="utf-8"))
        parent_manifest["input_sha256"][str(self.eval)] = sha(self.eval)
        parent_path.write_text(json.dumps(parent_manifest), encoding="utf-8")
        final_path = self.build / "manifest.json"
        final_manifest = json.loads(final_path.read_text(encoding="utf-8"))
        final_manifest["input_manifest_sha256"] = sha(parent_path)
        final_path.write_text(json.dumps(final_manifest), encoding="utf-8")
        with self.assertRaisesRegex(VerificationError, "Held-out E1 resembles train T2"):
            self.verify()

    def test_rejects_changed_source_file(self) -> None:
        with self.corpus.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(VerificationError, "Base source file differs"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
