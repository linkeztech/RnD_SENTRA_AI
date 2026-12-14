"""Focused checks for the lost-build reconstruction safeguards."""

import json
import tempfile
import unittest
from pathlib import Path

from build_phi4_from_sources_v1 import (
    assemble_original,
    cap_original_training,
    check_spec,
    leakage_report,
)


def spec(spec_id: str, pair_id=None) -> dict:
    return {
        "id": spec_id,
        "rule_ids": ["R01"],
        "type": "grounded",
        "decision_class": "approve",
        "context_ids": ["C1"],
        "distractor_ids": [],
        "pair_id": pair_id,
        "turns": [
            {"role": "user", "content": f"Question {spec_id}?"},
            {"role": "assistant", "content": "Answer [C1]."},
        ],
        "review_status": "candidate",
    }


class SourceReconstructionTests(unittest.TestCase):
    def test_original_split_keeps_contrastive_pair_together(self) -> None:
        specs = [spec(f"T{i:02d}") for i in range(30)]
        specs.extend([spec("P1", "PAIR"), spec("P2", "PAIR")])

        def render(item, _corpus, _vertical, _canon):
            return item["turns"]

        train, validation, dropped = assemble_original([], specs, {}, render)
        train_ids = {row["id"] for row in train}
        validation_ids = {row["id"] for row in validation}
        self.assertEqual(len(train) + len(validation), len(specs))
        self.assertEqual("P1" in train_ids, "P2" in train_ids)
        self.assertEqual("P1" in validation_ids, "P2" in validation_ids)
        self.assertEqual(dropped, {})
        repeated_train, repeated_validation, _ = assemble_original([], specs, {}, render)
        self.assertEqual([row["id"] for row in train], [row["id"] for row in repeated_train])
        self.assertEqual([row["id"] for row in validation],
                         [row["id"] for row in repeated_validation])

    def test_two_stage_cap_does_not_count_first_removal_twice(self) -> None:
        rows = [{"id": f"T{i:04d}"} for i in range(1535)]
        lengths = [500] * 1535
        lengths[0] = 1405
        lengths[1:7] = [1373, 1300, 1250, 1240, 1220, 1201]
        lengths[7] = 1197
        kept, first_removed, cap_removed = cap_original_training(rows, lengths)
        self.assertEqual(first_removed["id"], "T0000")
        self.assertEqual(len(cap_removed), 6)
        self.assertEqual(len(kept), 1528)
        self.assertNotIn(first_removed["id"], {row["id"] for row in cap_removed})
        self.assertEqual(max(length for _, length in kept), 1197)

    def test_citation_and_exact_question_leakage_checks(self) -> None:
        bad_spec = spec("B1")
        bad_spec["turns"][-1]["content"] = "Unsupported [C2]."
        with self.assertRaisesRegex(ValueError, "citations without supplied passages"):
            check_spec(bad_spec, Path("fixture.jsonl"), 1, {"C1": {}})

        train = [{"id": "T1", "messages": [
            {"role": "user", "content": "<retrieved_context>Policy</retrieved_context>\nCan we stop?"},
            {"role": "assistant", "content": "Yes."},
        ]}]
        validation = [{"id": "V1", "messages": [
            {"role": "user", "content": "Can we stop!"},
            {"role": "assistant", "content": "No."},
        ]}]
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "eval.jsonl"
            eval_path.write_text(json.dumps({"id": "E1", "question": "Can we stop?"}) + "\n",
                                 encoding="utf-8")
            result = leakage_report(train, validation, [eval_path])
        self.assertEqual(result["train_validation_overlap_count"], 1)
        self.assertEqual(result["heldout_eval_overlap_count"], 1)
        self.assertEqual(result["heldout_eval_exact_question_overlap"][0]["train_ids"], ["T1"])


if __name__ == "__main__":
    unittest.main()
