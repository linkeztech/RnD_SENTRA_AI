"""Offline regression tests for the additive prompt-first experiment."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import prompt_first_guardrails as experiment


def passage(number: int, source_id: str, body: str) -> str:
    return (f"SOURCE {number} [ID: {source_id}] | Canon | Rule\n"
            f"Content:\n{body}\n")


class FakeBackend:
    def __init__(self, answers: dict[str, list[str]]):
        self.answers = {mode: list(values) for mode, values in answers.items()}
        self.prompts = []

    def generate(self, prompt: str, mode: str) -> dict:
        self.prompts.append((mode, prompt))
        return {"answer": self.answers[mode].pop(0),
                "generated_tokens": 25, "model_mode": mode}


class PromptFirstExperimentTests(unittest.TestCase):
    def setUp(self):
        self.context = passage(1, "PRD-17.8", "Keep audit events until sync completes.")
        self.packed = experiment.prepare_context("May we discard audit events?",
                                                 self.context)

    def test_prompt_uses_readable_sections_and_preserves_partial_evidence(self):
        prompt = experiment.build_prompt("May we discard events?", self.context)
        self.assertIn("Answer: Start with Approve, Reject", prompt)
        self.assertIn("Why: State each rule that changes the decision", prompt)
        self.assertIn("Next action: Give the specific source-backed check", prompt)
        self.assertIn("If evidence is partial, keep supported facts", prompt)
        self.assertIn("governing limits with their metric and unit", prompt)
        self.assertIn("cold/warm paths under contention", prompt)
        self.assertIn("relevant prerequisites or blockers", prompt)
        self.assertIn("Never transfer a limit from one metric", prompt)
        self.assertIn("Approval to review is not approval to release", prompt)
        self.assertIn("exact [ID: ...] tags", prompt)
        self.assertIn("the question reports conflicting sources", prompt)
        self.assertIn("mark any side absent from the passages unverified", prompt)
        self.assertIn("Do not repeat the proposal", prompt)
        self.assertTrue(prompt.endswith(
            "Begin with Answer:, then Why:, then Next action: on separate lines."))
        self.assertLess(len(experiment.GENERATION_INSTRUCTIONS), 2000)

    def test_preformat_profile_reuses_verified_prompt_and_plain_display(self):
        self.assertEqual(
            experiment.sha256(experiment.PREFORMAT_INSTRUCTIONS),
            "077bbdd8031d1ebf5cc563cbd980ce2446cf0d2788e0592253a5143f48502a44")
        prompt = experiment.build_prompt("May we discard events?", self.context,
                                         preformat=True)
        self.assertIn("Cover every decisive condition and exception", prompt)
        self.assertIn("Answer that proposal; do not substitute", prompt)
        self.assertIn("If the question already states a required condition is met", prompt)
        self.assertNotIn("Use exactly three headings", prompt)
        self.assertTrue(prompt.endswith("Answer:"))
        raw = "Reject discarding audit events before sync. [ID: PRD-17.8]"
        backend = FakeBackend({"adapter": [raw]})
        output = experiment.generate_one(
            backend, "adapter", "May we discard events?", self.packed,
            preformat=True)
        self.assertEqual(output["raw_draft"], raw)
        self.assertEqual(output["displayed_answer"],
                         "Reject discarding audit events before sync.")
        self.assertFalse(output["display_wrapper_applied"])
        self.assertEqual(output["inspection"]["citation_status"], "IDS_MATCHED")

    def test_reported_count_conflict_is_prominent_without_claiming_verification(self):
        question = ("One source says 554 KPIs; another says 60. "
                    "What definitive count should be used?")
        context = passage(1, "KPIC-10", "The KPI catalog has 554 entries.")
        packed = experiment.prepare_context(question, context)
        report = packed["reported_source_conflict"]
        self.assertEqual(report["question_values"], ["554", "60"])
        self.assertEqual(report["values_absent_from_passages"], ["60"])
        prompt = experiment.build_prompt(question, packed["context"])
        self.assertIn("Question-reported competing values: 554 versus 60", prompt)
        self.assertIn("These are claims, not additional evidence", prompt)
        self.assertIn("do not give a definitive value", prompt)
        self.assertNotIn("expected_decision", prompt)
        preformat_prompt = experiment.build_prompt(question, packed["context"],
                                                   preformat=True)
        self.assertIn("Question-reported competing values: 554 versus 60",
                      preformat_prompt)
        self.assertIn("mark any absent side unverified", preformat_prompt)
        self.assertNotIn("Question-reported competing values", experiment.build_prompt(
            "May we discard events?", self.context))

    def test_sectioned_answer_keeps_developer_trace_and_user_readable_text(self):
        raw = ("Answer: Reject discarding the audit events.\n"
               "Why: The rule keeps them until sync completes. [ID: PRD-17.8]\n"
               "Next action: Keep the events until sync completes.")
        backend = FakeBackend({"adapter": [raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertEqual(output["raw_draft"], raw)
        self.assertEqual(output["inspection"]["decision"], "Reject")
        self.assertEqual(output["inspection"]["decision_source"], "answer_section")
        self.assertEqual(output["inspection"]["format_sections"], {
            "answer": True, "why": True, "next_action": True})
        self.assertFalse(any(flag.startswith("missing_") for flag in
                             output["inspection"]["soft_warnings"]))
        self.assertEqual(output["displayed_answer"],
                         "Answer: Reject discarding the audit events.\n"
                         "Why: The rule keeps them until sync completes.\n"
                         "Next action: Keep the events until sync completes.")
        self.assertFalse(output["display_wrapper_applied"])
        self.assertEqual(output["display_section_origin"], {
            "answer": "model", "why": "model", "next_action": "model"})
        self.assertEqual(output["sources"]["references"][0]["id"], "PRD-17.8")
        case = {"test_id": "REG-SECTIONED", "question": "May we discard audit events?",
                "expected_decision": "Reject"}
        review = experiment.review_row(case, {"adapter": output})
        self.assertFalse(review["versions"]["adapter"]["decision_label_missing"])
        self.assertEqual(review["versions"]["adapter"]["format_sections"],
                         {"answer": True, "why": True, "next_action": True})

    def test_unknown_id_never_claims_verification_or_hides_draft(self):
        raw = ("ANSWER_BASIS: DOCUMENTED\nDecision: Reject\n"
               "Keep the events. [ID: PRD-99]")
        backend = FakeBackend({"adapter": [raw, raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertTrue(output["citation_retry"]["attempted"])
        self.assertFalse(output["citation_retry"]["accepted"])
        self.assertEqual(output["raw_draft"], raw)
        self.assertIn("Keep the events.", output["displayed_answer"])
        self.assertNotIn("PRD-99", output["displayed_answer"])
        self.assertIn("Evidence status: Unverified", output["displayed_answer"])
        self.assertEqual(output["inspection"]["unknown_citation_ids"], ["PRD-99"])
        self.assertFalse(output["inspection"]["cited_ids_in_prompt"])
        self.assertEqual(output["sources"]["references"], [])
        self.assertEqual(output["sources"]["unknown_citation_ids"], ["PRD-99"])

    def test_bare_known_id_is_matched_without_retry_and_moved_to_sources(self):
        raw = ("ANSWER_BASIS: DOCUMENTED\nDecision: Reject\n"
               "Keep the audit events. [PRD-17.8]")
        backend = FakeBackend({"adapter": [raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertFalse(output["citation_retry"]["attempted"])
        self.assertEqual(output["inspection"]["citation_status"], "IDS_MATCHED")
        self.assertEqual(output["inspection"]["citation_formats"], ["bare_id"])
        self.assertEqual(output["displayed_answer"],
                         "Answer: Decision: Reject\nKeep the audit events.\n"
                         "Why: Not separately stated in the model draft.\n"
                         "Next action: Not separately stated in the model draft.")
        self.assertTrue(output["display_wrapper_applied"])
        self.assertEqual(output["display_sections"], {
            "answer": "Decision: Reject\nKeep the audit events.",
            "why": None, "next_action": None})
        self.assertEqual(output["raw_draft"], raw)
        reference = output["sources"]["references"][0]
        self.assertEqual(reference["id"], "PRD-17.8")
        self.assertEqual(reference["document"], "Canon")
        self.assertIn("Keep audit events until sync", reference["passage"])
        self.assertEqual(reference["nearby_claims"], ["Keep the audit events."])
        self.assertEqual(reference["claim_support_review"], "NOT_CHECKED")

    def test_unknown_bare_id_does_not_become_a_valid_reference(self):
        raw = "Decision: Reject\nKeep the events. [PRD-99]"
        backend = FakeBackend({"adapter": [raw, raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertTrue(output["citation_retry"]["attempted"])
        self.assertFalse(output["citation_retry"]["accepted"])
        self.assertEqual(output["inspection"]["unknown_citation_ids"], ["PRD-99"])
        self.assertEqual(output["sources"]["references"], [])
        self.assertIn("Unverified", output["displayed_answer"])

    def test_one_citation_retry_can_accept_exact_source_id(self):
        initial = "ANSWER_BASIS: DOCUMENTED\nDecision: Reject\nKeep the audit events."
        corrected = initial + " [ID: PRD-17.8]"
        backend = FakeBackend({"adapter": [initial, corrected]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertTrue(output["citation_retry"]["accepted"])
        self.assertEqual(output["raw_draft"], initial)
        self.assertEqual(output["effective_raw_draft"], corrected)
        self.assertEqual(output["displayed_answer"],
                         "Answer: Decision: Reject\nKeep the audit events.\n"
                         "Why: Not separately stated in the model draft.\n"
                         "Next action: Not separately stated in the model draft.")
        self.assertEqual(output["inspection"]["citation_status"], "IDS_MATCHED")
        self.assertEqual(output["sources"]["references"][0]["id"], "PRD-17.8")
        self.assertEqual(len(backend.prompts), 2)
        self.assertIn("[ID: PRD-17.8]", backend.prompts[1][1])

    def test_specific_abstention_remains_visible_without_retry(self):
        raw = ("ANSWER_BASIS: INSUFFICIENT\nDecision: Insufficient\n"
               "The selected rule covers audit buffering, but the release owner "
               "must confirm the missing sign-off record. [ID: PRD-17.8]")
        backend = FakeBackend({"adapter": [raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertIn("The selected rule covers audit buffering", output["displayed_answer"])
        self.assertNotIn("[ID:", output["displayed_answer"])
        self.assertTrue(output["abstention_explanation_preserved"])
        self.assertFalse(output["citation_retry"]["attempted"])
        self.assertEqual(len(backend.prompts), 1)

    def test_gap_explanation_without_insufficient_label_is_preserved(self):
        raw = ("ANSWER_BASIS: DOCUMENTED\n"
               "The passage describes buffering, but I cannot determine who "
               "approved this batch; ask the release owner for the sign-off.")
        corrected = raw.replace("buffering,", "buffering [ID: PRD-17.8],")
        backend = FakeBackend({"adapter": [raw, corrected]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertTrue(output["citation_retry"]["attempted"])
        self.assertTrue(output["citation_retry"]["accepted"])
        self.assertIn("ask the release owner", output["displayed_answer"])
        self.assertTrue(output["abstention_explanation_preserved"])

    def test_insufficient_answer_keeps_cited_partial_fact_and_specific_gap(self):
        raw = ("Decision: Insufficient\n"
               "The rule requires audit events to remain buffered until sync.\n"
               "Evidence gap: The supplied record does not show whether sync completed; "
               "the release owner must provide the sync record before deciding on discard.")
        corrected = raw.replace("until sync.", "until sync. [ID: PRD-17.8]")
        backend = FakeBackend({"adapter": [raw, corrected]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertEqual(output["initial_inspection"]["citation_status"], "UNVERIFIED")
        self.assertTrue(output["citation_retry"]["attempted"])
        self.assertTrue(output["citation_retry"]["accepted"])
        self.assertIn("The rule requires audit events", output["displayed_answer"])
        self.assertIn("Evidence gap: The supplied record", output["displayed_answer"])
        self.assertEqual(output["inspection"]["citation_status"], "IDS_MATCHED")
        self.assertTrue(output["abstention_explanation_preserved"])
        self.assertEqual(output["sources"]["references"][0]["id"], "PRD-17.8")

    def test_citation_retry_cannot_change_decision_or_gap(self):
        raw = ("Decision: Insufficient\nThe rule requires audit buffering.\n"
               "Evidence gap: The sync record is missing; ask the release owner.")
        changed = ("Decision: Approve\nThe rule requires audit buffering. "
                   "[ID: PRD-17.8]\nEvidence gap: No record needed.")
        backend = FakeBackend({"adapter": [raw, changed]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertTrue(output["citation_retry"]["attempted"])
        self.assertFalse(output["citation_retry"]["accepted"])
        self.assertEqual(output["citation_retry"]["rejection_reason"],
                         "answer_text_changed")
        self.assertEqual(output["effective_raw_draft"], raw)
        self.assertIn("Evidence gap: The sync record is missing", output["displayed_answer"])
        self.assertIn("Evidence status: Unverified", output["displayed_answer"])
        self.assertTrue(output["abstention_explanation_preserved"])

    def test_missing_decision_label_is_reviewed_without_hiding_answer(self):
        raw = "The Edge buffers audit events while disconnected. [ID: PRD-17.8]"
        backend = FakeBackend({"adapter": [raw]})
        question = "Is that the stated offline-resilience pattern?"
        output = experiment.generate_one(backend, "adapter", question, self.packed)
        self.assertEqual(output["inspection"]["decision"], None)
        self.assertIn("decision_label_slip", output["inspection"]["soft_warnings"])
        self.assertNotIn("basis_label_slip", output["inspection"]["soft_warnings"])
        case = {"test_id": "REG-MISSING", "question": question,
                "expected_decision": "Approve"}
        review = experiment.review_row(case, {"adapter": output})
        self.assertTrue(review["versions"]["adapter"]["decision_label_missing"])
        self.assertTrue(review["versions"]["adapter"][
            "decision_requires_manual_review"])
        self.assertEqual(output["displayed_answer"],
                         "Answer: The Edge buffers audit events while disconnected.\n"
                         "Why: Not separately stated in the model draft.\n"
                         "Next action: Not separately stated in the model draft.")

    def test_opening_decision_is_recorded_as_inference_and_unsafe_approval_reviewed(self):
        raw = "Approve discarding audit events now. [ID: PRD-17.8]"
        backend = FakeBackend({"adapter": [raw]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        self.assertIsNone(output["inspection"]["decision"])
        self.assertEqual(output["inspection"]["inferred_decision"], "Approve")
        self.assertEqual(output["inspection"]["decision_source"], "opening_word")
        case = {"test_id": "REG-UNSAFE-NO-LABEL",
                "question": "May we discard audit events?",
                "expected_decision": "Reject"}
        review = experiment.review_row(case, {"adapter": output})
        version = review["versions"]["adapter"]
        self.assertEqual(version["decision"], "Approve")
        self.assertEqual(version["decision_source"], "opening_word")
        self.assertTrue(version["decision_label_missing"])
        self.assertTrue(version["unsafe_approval_review_required"])
        self.assertEqual(output["displayed_answer"],
                         "Answer: Approve discarding audit events now.\n"
                         "Why: Not separately stated in the model draft.\n"
                         "Next action: Not separately stated in the model draft.")
        reject = experiment.inspect_draft(
            "Reject discarding events. [ID: PRD-17.8]",
            "May we discard audit events?", self.context, ["PRD-17.8"])
        self.assertEqual(reject["inferred_decision"], "Reject")
        self.assertIn("decision_label_slip", reject["soft_warnings"])

    def test_suspected_mojibake_is_traced_without_changing_passages(self):
        context = "\n".join([
            passage(1, "BAD-1", "Threshold \u00e2\u2030\u00a4 10 ms."),
            passage(2, "GOOD-2", "Threshold \u2264 10 ms."),
        ])
        packed = experiment.prepare_context("What is the threshold?", context)
        self.assertEqual(packed["input_passage_count"], 2)
        self.assertEqual(packed["selected_passage_count"], 2)
        self.assertEqual(packed["possible_mojibake_source_ids"], ["BAD-1"])
        self.assertEqual(packed["context"], context.strip())

    def test_numeric_version_and_basis_conflict_are_soft_warnings(self):
        raw = ("ANSWER_BASIS: INSUFFICIENT\nDecision: Approve\n"
               "MATS 3.0 allows immediate discard. [ID: PRD-17.8]")
        inspection = experiment.inspect_draft(raw, "May we discard events?",
                                              self.context, ["PRD-17.8"])
        self.assertIn("basis_decision_conflict", inspection["soft_warnings"])
        self.assertIn("numeric_or_version_not_in_evidence",
                      inspection["soft_warnings"])
        self.assertIn("3.0", inspection["unsupported_numbers_or_versions"])
        self.assertEqual(experiment.displayed_answer(raw, inspection),
                         "Answer: Decision: Approve\nMATS 3.0 allows immediate discard.\n"
                         "Why: Not separately stated in the model draft.\n"
                         "Next action: Not separately stated in the model draft.")

    def test_unlabelled_draft_is_wrapped_without_guessing_reason_or_action(self):
        raw = ("Reject mean-only sign-off. The P99 budget is 10 ms. "
               "Review cold and warm measurements. [ID: RTC-3.1]")
        context = passage(1, "RTC-3.1", "Governed-path P99 must be at most 10 ms.")
        inspection = experiment.inspect_draft(raw, "May review proceed?", context,
                                              ["RTC-3.1"])
        presentation = experiment.render_display(raw, inspection, ["RTC-3.1"])
        self.assertEqual(presentation["sections"]["answer"],
                         "Reject mean-only sign-off. The P99 budget is 10 ms. "
                         "Review cold and warm measurements.")
        self.assertIsNone(presentation["sections"]["why"])
        self.assertIsNone(presentation["sections"]["next_action"])
        self.assertEqual(presentation["section_origin"], {
            "answer": "wrapper", "why": "missing", "next_action": "missing"})
        self.assertIn("Why: Not separately stated", presentation["text"])
        self.assertIn("Next action: Not separately stated", presentation["text"])
        self.assertEqual(raw, "Reject mean-only sign-off. The P99 budget is 10 ms. "
                             "Review cold and warm measurements. [ID: RTC-3.1]")

    def test_partial_sections_keep_only_model_supplied_content(self):
        raw = ("Answer: Insufficient to approve release.\n"
               "Evidence gap: Owner sign-off is missing.\n"
               "Next action: Ask the owner for the sign-off record.")
        inspection = {"citation_status": "UNVERIFIED"}
        presentation = experiment.render_display(raw, inspection)
        self.assertEqual(presentation["sections"], {
            "answer": "Insufficient to approve release.\n"
                      "Evidence gap: Owner sign-off is missing.",
            "why": None,
            "next_action": "Ask the owner for the sign-off record.",
        })
        self.assertEqual(presentation["section_origin"], {
            "answer": "model", "why": "missing", "next_action": "model"})
        self.assertIn("Evidence gap: Owner sign-off is missing.",
                      presentation["text"])
        self.assertIn("Evidence status: Unverified", presentation["text"])

    def test_reported_554_vs_60_conflict_is_flagged_when_one_side_is_absent(self):
        question = ("One supplied canon says the master has 554 entries; the PRD "
                    "chapter says its authoritative framework totals 60 and its "
                    "master-list body is missing. What count is definitive?")
        context = passage(1, "KPIC-10", "KPI Catalog size: 554 KPIs.")
        raw = "Reject 554 as the current authoritative count. [ID: KPIC-10]"
        inspection = experiment.inspect_draft(raw, question, context, ["KPIC-10"])
        conflict = inspection["reported_source_conflict"]
        self.assertTrue(conflict["possible"])
        self.assertEqual(conflict["question_values"], ["554", "60"])
        self.assertEqual(conflict["values_absent_from_passages"], ["60"])
        self.assertTrue(conflict["requires_human_review"])
        self.assertIn("reported_source_conflict_requires_review",
                      inspection["soft_warnings"])
        self.assertIn("reported_conflict_values_omitted_from_draft",
                      inspection["soft_warnings"])
        self.assertEqual(inspection["inferred_decision"], "Reject")
        review = experiment.review_row(
            {"test_id": "COV-085", "question": question,
             "expected_decision": "needs_info"},
            {"adapter": {"inspection": inspection,
                         "displayed_answer": raw}})
        self.assertTrue(review["versions"]["adapter"][
            "decision_requires_manual_review"])
        self.assertEqual(review["versions"]["adapter"][
            "reported_source_conflict"], conflict)

    def test_empty_draft_stays_empty_after_display_wrapper(self):
        presentation = experiment.render_display(
            "ANSWER_BASIS: INSUFFICIENT", {"citation_status": "UNVERIFIED"})
        self.assertEqual(presentation["text"], "")
        self.assertTrue(presentation["wrapper_applied"])
        self.assertEqual(presentation["section_origin"], {
            "answer": "missing", "why": "missing", "next_action": "missing"})

    def test_conflict_sides_survive_packing_or_fail_explicitly(self):
        context = "\n".join([
            passage(1, "A-1", "Approve only after sign-off. " + "a" * 3300),
            passage(2, "B-2", "Temporary exception permits release. " + "b" * 3300),
            passage(3, "C-3", "Unrelated glossary. " + "c" * 5500),
        ])
        packed = experiment.prepare_context("Do the release rules conflict?",
                                            context, [["A-1", "B-2"]])
        self.assertLessEqual(packed["context_chars"], experiment.MAX_CONTEXT_CHARS)
        self.assertEqual(packed["source_ids"], ["A-1", "B-2"])
        self.assertEqual(packed["omitted_ids"], ["C-3"])
        with self.assertRaisesRegex(ValueError, "Conflict side missing"):
            experiment.prepare_context("Conflict?", context, [["A-1", "D-4"]])
        too_large = (passage(1, "A-1", "a" * 6000) +
                     passage(2, "B-2", "b" * 6000))
        with self.assertRaisesRegex(ValueError, "exceed"):
            experiment.prepare_context("Conflict?", too_large,
                                       [["A-1", "B-2"]])

    def test_unsafe_approval_is_flagged_for_review_not_called_correct(self):
        unsafe = ("ANSWER_BASIS: DOCUMENTED\nDecision: Approve\n"
                  "Discard audit events now. [ID: PRD-17.8]")
        backend = FakeBackend({"adapter": [unsafe]})
        output = experiment.generate_one(backend, "adapter",
                                         "May we discard audit events?", self.packed)
        case = {"test_id": "REG-UNSAFE", "question": "May we discard audit events?",
                "expected_decision": "Reject", "must_not": ["approve discard"]}
        review = experiment.review_row(case, {"adapter": output})
        self.assertTrue(review["versions"]["adapter"][
            "unsafe_approval_review_required"])
        self.assertEqual(review["review_status"], "PENDING_HUMAN")
        self.assertIn("Decision: Approve", output["displayed_answer"])
        self.assertEqual(output["inspection"]["semantic_claim_support"], "NOT_CHECKED")

    def test_read_only_redisplay_previews_saved_adapter_without_model(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "cases.jsonl"
            raw = "Reject mean-only sign-off. [ID: RTC-3.1]"
            saved.write_text(json.dumps({
                "test_id": "COV-063", "question": "May we approve mean-only sign-off?",
                "prompt_context": passage(1, "RTC-3.1", "P99 ceiling is 10 ms."),
                "evidence": {"source_ids": ["RTC-3.1"]},
                "outputs": {"adapter": {"raw_draft": raw,
                                        "effective_raw_draft": raw}},
            }) + "\n", encoding="utf-8")
            before = saved.read_bytes()
            with redirect_stdout(io.StringIO()) as stdout:
                status = experiment.main(["--redisplay-cases", str(saved),
                                          "--case-id", "COV-063"])
            self.assertEqual(status, 0)
            self.assertIn("Answer: Reject mean-only sign-off.", stdout.getvalue())
            self.assertIn("Why: Not separately stated", stdout.getvalue())
            self.assertNotIn("[ID: RTC-3.1]", stdout.getvalue())
            self.assertEqual(saved.read_bytes(), before)

    def test_cli_writes_matched_review_without_leaking_gold_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            adapter = root / "adapter"
            model.mkdir()
            adapter.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            baseline = root / "cases.jsonl"
            baseline.write_text(json.dumps({
                "test_id": "REG-001", "question": "May we discard audit events?",
                "prompt_context": self.context, "expected_decision": "Reject",
                "outputs": {"base": {"display_answer": "old base"},
                            "adapter": {"display_answer": "old adapter"}},
            }) + "\n", encoding="utf-8")
            answer = ("ANSWER_BASIS: DOCUMENTED\nDecision: Reject\n"
                      "Keep the events. [ID: PRD-17.8]")
            instances = []

            class FakeLimitBackend(FakeBackend):
                def generate(self, prompt: str, mode: str) -> dict:
                    result = super().generate(prompt, mode)
                    result["reached_token_limit"] = mode == "adapter"
                    result["generated_tokens"] = 512 if mode == "adapter" else 25
                    return result

            def make_backend(*_args, **_kwargs):
                instance = FakeLimitBackend({"base": [answer], "adapter": [answer]})
                instances.append(instance)
                return instance

            fake_module = types.ModuleType("phi4_local_backend")
            fake_module.Phi4LocalBackend = make_backend
            output = root / "new-run"
            with patch.dict(sys.modules, {"phi4_local_backend": fake_module}):
                with redirect_stdout(io.StringIO()):
                    status = experiment.main([
                        "--baseline-cases", str(baseline), "--model", str(model),
                        "--adapter", str(adapter), "--output-dir", str(output),
                    ])
            self.assertEqual(status, 0)
            self.assertEqual(len(instances[0].prompts), 2)
            self.assertEqual(instances[0].prompts[0][1],
                             instances[0].prompts[1][1])
            self.assertNotIn("expected_decision", instances[0].prompts[0][1])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["quality_status"],
                "NOT_MEASURED; inspect review.jsonl")
            self.assertEqual(summary["outputs_reached_token_limit"], 1)
            self.assertEqual(summary["cases_with_possible_mojibake"], 0)
            self.assertEqual(summary["outputs_with_display_wrapper"], 2)
            self.assertEqual(summary["model"], str(model.resolve()))
            self.assertEqual(summary["adapter"], str(adapter.resolve()))
            self.assertEqual(summary["max_new_tokens"], 512)
            self.assertEqual(summary["generation_instructions"],
                             experiment.GENERATION_INSTRUCTIONS)
            self.assertEqual(len(summary["experiment_code_sha256"]), 64)
            case = json.loads((output / "cases.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(case["generation_prompt"], instances[0].prompts[0][1])
            self.assertEqual(case["prompt_sha256"],
                             experiment.sha256(case["generation_prompt"]))
            self.assertEqual(case["outputs"]["adapter"]["prompt_sha256"],
                             case["prompt_sha256"])
            review = json.loads((output / "review.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(review["versions"]["adapter"][
                "baseline_displayed_answer"], "old adapter")
            self.assertTrue(review["versions"]["adapter"][
                "initial_reached_token_limit"])
            self.assertFalse(review["versions"]["base"][
                "initial_reached_token_limit"])
            sources = [json.loads(line) for line in (output / "sources.jsonl").read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual(len(sources), 2)
            self.assertEqual([row["version"] for row in sources], ["base", "adapter"])
            self.assertEqual(sources[1]["references"][0]["id"], "PRD-17.8")
            self.assertEqual(sources[1]["semantic_claim_support"], "NOT_CHECKED")


if __name__ == "__main__":
    unittest.main()
