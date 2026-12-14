"""Focused checks for the versioned validation-overlap build."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_phi4_validation_embargo import prepare, write_jsonl


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(question: str) -> dict:
    return {"messages": [{"role": "user", "content":
                           f"<retrieved_context>[R1] A source passage</retrieved_context>\n{question}"},
                          {"role": "assistant", "content": "Decision with evidence [R1]."}]}


class EmbargoTest(unittest.TestCase):
    def fixture(self, root: Path) -> tuple[Path, Path]:
        build = root / "input"
        build.mkdir()
        train = [
            row("Can the maintenance lead approve this repair order before it is issued?"),
            row("Can this repair order be issued automatically without the lead?"),
            row("How should a production dashboard display delayed event totals?"),
        ]
        validation = [
            row("Can the maintenance lead approve this repair order before it is issued?"),
            row("What evidence is required before a supplier policy change is activated?"),
        ]
        for split, data, ids in (("train", train, ["T1", "T2", "T3"]),
                                 ("validation", validation, ["V1", "V2"])):
            write_jsonl(build / f"{split}.jsonl", data)
            write_jsonl(build / f"{split}_ids.jsonl", [{"id": item} for item in ids])
        manifest = {"train_rows": 3, "validation_rows": 2,
                    "token_cap": 1200, "train_tokens_max": 900}
        for name, key in (("train.jsonl", "train_sha256"),
                          ("train_ids.jsonl", "train_ids_sha256"),
                          ("validation.jsonl", "validation_sha256"),
                          ("validation_ids.jsonl", "validation_ids_sha256")):
            manifest[key] = sha(build / name)
        (build / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        specs = root / "source.jsonl"
        write_jsonl(specs, [{"id": spec_id, "pair_id": pair_id,
                             "rule_ids": ["R1"], "decision_class": "conditional",
                             "type": "grounded"}
                            for spec_id, pair_id in (("T1", "P1"), ("T2", "P1"),
                                                     ("T3", None), ("V1", None),
                                                     ("V2", None))])
        return build, specs

    def test_removes_overlap_and_its_pair_without_changing_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            output = root / "out"
            result = prepare(build, output, [specs], min_words=1,
                             max_removal_fraction=0.8, expected_validation_rows=2)
            self.assertEqual(result["input_train_rows"], 3)
            self.assertEqual(result["train_rows"], 1)
            self.assertEqual(result["validation_rows"], 2)
            self.assertEqual(result["direct_overlap_train_ids"], ["T1"])
            self.assertEqual(result["pair_expansion_ids"], ["T2"])
            self.assertEqual((output / "validation.jsonl").read_bytes(),
                             (build / "validation.jsonl").read_bytes())
            self.assertEqual([json.loads(line)["id"] for line in
                              (output / "train_ids.jsonl").read_text().splitlines()], ["T3"])
            self.assertEqual(len((output / "validation_overlap_removed_ids.jsonl").read_text().splitlines()), 2)
            with self.assertRaisesRegex(ValueError, "new directory"):
                prepare(build, output, [specs], min_words=1,
                        max_removal_fraction=0.8, expected_validation_rows=2)

    def test_rejects_tampered_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            with (build / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "differs from manifest"):
                prepare(build, root / "out", [specs], min_words=1,
                        max_removal_fraction=0.8, expected_validation_rows=2)

    def test_rejects_pair_crossing_the_split(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            source = [json.loads(line) for line in specs.read_text().splitlines()]
            source[-2]["pair_id"] = "P1"
            write_jsonl(specs, source)
            with self.assertRaisesRegex(ValueError, "Pair crosses"):
                prepare(build, root / "out", [specs], min_words=1,
                        max_removal_fraction=0.8, expected_validation_rows=2)

    def test_stops_on_large_removal(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "would remove"):
                prepare(build, root / "out", [specs], min_words=1,
                        max_removal_fraction=0.05, expected_validation_rows=2)

    def test_rejects_conflicting_decision(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            source = [json.loads(line) for line in specs.read_text().splitlines()]
            source[3]["decision_class"] = "reject"
            write_jsonl(specs, source)
            with self.assertRaisesRegex(ValueError, "different rule or decision"):
                prepare(build, root / "out", [specs], min_words=1,
                        max_removal_fraction=0.8, expected_validation_rows=2)

    def test_uses_overridden_decision_label(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build, specs = self.fixture(root)
            source = [json.loads(line) for line in specs.read_text().splitlines()]
            changed = dict(source[0], decision_class="approve")
            overrides = root / "overrides.jsonl"
            write_jsonl(overrides, [changed])
            with self.assertRaisesRegex(ValueError, "different rule or decision"):
                prepare(build, root / "out", [specs],
                        metadata_override_paths=[overrides], min_words=1,
                        max_removal_fraction=0.8, expected_validation_rows=2)


if __name__ == "__main__":
    unittest.main()
