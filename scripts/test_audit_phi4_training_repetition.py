"""Small fixture for the read-only Phi-4 question repetition audit."""

import json
import tempfile
import unittest
from pathlib import Path

from audit_phi4_training_repetition import audit, write_report


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class RepetitionAuditTest(unittest.TestCase):
    def test_exact_near_and_split_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp) / "build"
            build.mkdir()
            train_questions = [
                "<retrieved_context>Unrelated policy text</retrieved_context>\n"
                "Can a camera approve a reject?",
                "Can a camera approve a reject!",
                "Can a camera approve a rejection?",
            ]
            write_jsonl(build / "train.jsonl", [
                {"messages": [{"role": "user", "content": question},
                              {"role": "assistant", "content": f"Answer {index}."}]}
                for index, question in enumerate(train_questions)])
            write_jsonl(build / "train_ids.jsonl", [
                {"id": f"T{index}"} for index in range(3)])
            write_jsonl(build / "validation.jsonl", [
                {"messages": [{"role": "user", "content": "Can a camera approve a reject?"},
                              {"role": "assistant", "content": "Validation answer."}]}])
            write_jsonl(build / "validation_ids.jsonl", [{"id": "V1"}])

            result = audit(build, threshold=0.65, min_words=4)
            self.assertEqual(result["summary"]["exact_within_train_pairs"], 1)
            self.assertEqual(result["summary"]["exact_train_validation_pairs"], 2)
            self.assertEqual(result["summary"]["near_within_train_pairs"], 2)
            self.assertEqual(result["summary"]["near_train_validation_pairs"], 1)
            self.assertEqual(result["summary"]["train_rows"], 3)
            self.assertEqual(result["summary"]["validation_rows"], 1)
            report_dir = Path(tmp) / "report"
            write_report(result, report_dir)
            self.assertTrue((report_dir / "question_repetition.json").is_file())
            self.assertTrue((report_dir / "question_repetition.csv").is_file())
            with self.assertRaises(FileExistsError):
                write_report(result, report_dir)

    def test_rejects_misaligned_id_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            write_jsonl(build / "train.jsonl", [
                {"messages": [{"role": "user", "content": "Question?"}]}])
            write_jsonl(build / "train_ids.jsonl", [])
            write_jsonl(build / "validation.jsonl", [
                {"messages": [{"role": "user", "content": "Other question?"}]}])
            write_jsonl(build / "validation_ids.jsonl", [{"id": "V1"}])
            with self.assertRaisesRegex(ValueError, "row/ID count mismatch"):
                audit(build)


if __name__ == "__main__":
    unittest.main()
