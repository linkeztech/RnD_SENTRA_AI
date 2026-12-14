"""Regression checks for the optional Phi-4 Step 7 evaluation scorer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_eval_step7 as score_eval


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {"MMV2-feedbot", "PRD-15.5", "PRD-19.7"}

    def test_known_id_with_digit_in_prefix(self):
        self.assertEqual(
            score_eval.citation_ids("Use the rule [MMV2-feedbot].", self.corpus),
            ({"MMV2-feedbot"}, set()),
        )

    def test_invented_case_study_label(self):
        self.assertEqual(
            score_eval.citation_ids("The guarantee is not established [case-study].", self.corpus),
            (set(), {"case-study"}),
        )

    def test_ordinary_bracketed_prose(self):
        self.assertEqual(
            score_eval.citation_ids("The [note] applies to [1] item; a [long-term] plan may help.", self.corpus),
            (set(), set()),
        )

    def test_unknown_code_like_id_even_mid_sentence(self):
        self.assertEqual(
            score_eval.citation_ids("See [PRD-999] for details.", self.corpus),
            (set(), {"PRD-999"}),
        )

    def test_scorer_keeps_outside_context_and_distractor_meanings(self):
        samples = [
            ("A", "Known [MMV2-feedbot].", ["MMV2-feedbot"], []),
            ("B", "False evidence [case-study].", [], []),
            ("C", "A [note] and [1] are ordinary prose.", [], []),
            ("D", "Known but unsupplied [PRD-15.5].", [], []),
            ("E", "Cites a distractor [PRD-19.7].", [], ["PRD-19.7"]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            (root / "eval").mkdir()
            (root / "corpus").mkdir()
            eval_path = root / "eval" / "eval_core.jsonl"
            with (root / "corpus" / "chunks.jsonl").open("w", encoding="utf-8") as stream:
                for chunk_id in self.corpus:
                    stream.write(json.dumps({"chunk_id": chunk_id}) + "\n")
            with eval_path.open("w", encoding="utf-8") as stream:
                for name, _, context, distractors in samples:
                    stream.write(json.dumps({
                        "id": name, "type": "grounded", "rule_ids": ["R01"],
                        "critical": False, "expected_decision": "explain",
                        "question": "What is the evidence?", "must_cover": [], "must_not": [],
                        "context_ids": context, "distractor_ids": distractors,
                    }) + "\n")
            with (run / "outputs_example.jsonl").open("w", encoding="utf-8") as stream:
                for name, answer, _, _ in samples:
                    stream.write(json.dumps({
                        "id": name, "model": "example", "pass": "system", "decode": "greedy",
                        "answer": answer, "generated_tokens": 12, "natural_stop": True,
                    }) + "\n")
            with patch.object(sys, "argv", ["score_eval_step7.py", "--bundle-root", str(root),
                                            "--run", str(run)]):
                score_eval.main()
            scored = json.loads((run / "auto_metrics_step7.json").read_text(encoding="utf-8"))
            metrics = scored["example|system|greedy"]
            self.assertEqual(metrics["invalid_citation"], 0.4)
            self.assertEqual(metrics["unrecognized_citation"], 0.2)
            self.assertEqual(metrics["cites_distractor"], 0.2)
            flags = [json.loads(line) for line in
                     (run / "citation_flags_step7.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([flag["id"] for flag in flags], ["B", "D", "E"])
            self.assertEqual(flags[0]["unrecognized_reference"], ["case-study"])
            self.assertEqual(flags[1]["not_in_context"], ["PRD-15.5"])
            self.assertEqual(flags[2]["cites_distractor"], ["PRD-19.7"])


if __name__ == "__main__":
    unittest.main()
