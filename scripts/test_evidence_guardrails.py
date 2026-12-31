"""Focused missing-evidence and citation repair checks without a model."""

import hashlib
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["SENTRA_SKIP_EMBEDDER"] = "1"
import rag_answer_mvp_trace as rag
from evidence_guardrails import (INSUFFICIENT_RESOURCES,
                                 retrieval_sufficiency, verify_answer)


def search_fixture(body: str, distance: float = 0.3) -> dict:
    context = f"SOURCE 1 [ID: PRD-1] | Rules | Release\nContent:\n{body}\n"
    selected = [{"source_number": 1, "parent_id": "PRD-1",
                 "source_file": "rules", "location": "Release",
                 "distance": distance}]
    return {"context": context, "context_sha256": hashlib.sha256(
                context.encode()).hexdigest(), "selected_passages": selected,
            "retrieval_info": {"confidence": "HIGH"},
            "retrieval_confidence_metrics": {"sufficient": True}}


class FakeBackend:
    def __init__(self, answer: str):
        self.answer = answer
        self.calls = []

    def generate(self, prompt, mode):
        self.calls.append(mode)
        return {"answer": self.answer, "model_mode": mode}


class SequencedBackend:
    def __init__(self, answers: dict[str, list[str]]):
        self.answers = {mode: list(values) for mode, values in answers.items()}
        self.calls = []

    def generate(self, prompt, mode):
        self.calls.append((mode, prompt))
        return {"answer": self.answers[mode].pop(0), "model_mode": mode}


class EvidenceGuardTests(unittest.TestCase):
    @staticmethod
    def two_source_case() -> dict:
        search = search_fixture(
            "A held batch cannot be released until approval. "
            "The assistant explains the reason to a learning operator.")
        search["context"] += (
            "SOURCE 2 [ID: PRD-2] | Rules | Storage\n"
            "Content:\nStorage records are kept for review.\n")
        search["selected_passages"].append(
            {"source_number": 2, "parent_id": "PRD-2", "distance": 0.3,
             "source_file": "rules", "location": "Storage"})
        search["context_sha256"] = hashlib.sha256(
            search["context"].encode()).hexdigest()
        return search

    def test_missing_citation_gets_one_grounded_retry(self):
        search = self.two_source_case()
        uncited = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                   "the held batch cannot be released to the learning operator.")
        cited = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                 "the held batch cannot be released to the learning operator "
                 "[ID: PRD-1].")
        backend = SequencedBackend({"base": [cited],
                                    "adapter": [uncited, cited]})
        with patch.object(rag, "write_audit_log"), redirect_stdout(io.StringIO()):
            pair = rag.handle_paired_question(
                "Should the assistant explain the held batch to a learning operator?",
                search, backend)
        self.assertEqual([mode for mode, _ in backend.calls],
                         ["base", "adapter", "adapter"])
        adapter = pair["outputs"]["adapter"]
        self.assertTrue(adapter["citation_retry"]["accepted"])
        self.assertTrue(adapter["citation_verified"])
        self.assertEqual(adapter["citation_retry"]["initial_raw_answer"], uncited)
        self.assertIn("[ID: PRD-1]", adapter["display_answer"])
        self.assertIn(search["context"], backend.calls[2][1])
        self.assertEqual(pair["outputs"]["base"]["prompt_sha256"],
                         adapter["prompt_sha256"])
        self.assertNotEqual(adapter["effective_generation_prompt_sha256"],
                            adapter["prompt_sha256"])

    def test_single_source_missing_citation_requires_retry(self):
        search = search_fixture("Release requires signed approval from owner.")
        uncited = ("ANSWER_BASIS: DOCUMENTED\n"
                   "Release requires signed approval from owner.")
        cited = uncited.rstrip(".") + " [ID: PRD-1]."
        backend = SequencedBackend({"base": [uncited, cited],
                                    "adapter": [uncited, cited]})
        with patch.object(rag, "write_audit_log"), redirect_stdout(io.StringIO()):
            pair = rag.handle_paired_question(
                "Does release require signed approval from owner?", search, backend)
        self.assertEqual([mode for mode, _ in backend.calls],
                         ["base", "base", "adapter", "adapter"])
        for result in pair["outputs"].values():
            self.assertTrue(result["citation_retry"]["attempted"])
            self.assertTrue(result["citation_retry"]["accepted"])
            self.assertEqual(result["citation_retry"]["initial_grounding_checks"],
                             {"missing_id_citation": True})
            self.assertEqual(result["display_answer"],
                             "Release requires signed approval from owner [ID: PRD-1].")

    def test_uncited_retry_still_abstains_and_keeps_both_raw_answers(self):
        search = self.two_source_case()
        uncited = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                   "the held batch cannot be released to the learning operator.")
        backend = SequencedBackend({"base": [uncited, uncited],
                                    "adapter": [uncited, uncited]})
        with patch.object(rag, "write_audit_log"), redirect_stdout(io.StringIO()):
            pair = rag.handle_paired_question(
                "Should the assistant explain the held batch to a learning operator?",
                search, backend)
        self.assertEqual(len(backend.calls), 4)
        for result in pair["outputs"].values():
            self.assertEqual(result["answer"], INSUFFICIENT_RESOURCES)
            self.assertEqual(result["abstention_reason"], "failed_post_grounding")
            self.assertEqual(result["citation_retry"]["initial_raw_answer"],
                             uncited)
            self.assertEqual(result["citation_retry"]["retry_raw_answer"],
                             uncited)
            self.assertFalse(result["citation_retry"]["accepted"])

    def test_retry_cannot_accept_an_id_outside_selected_evidence(self):
        search = self.two_source_case()
        uncited = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                   "the held batch cannot be released to the learning operator.")
        invented_id = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                       "the held batch cannot be released to the learning operator "
                       "[ID: PRD-9].")
        backend = SequencedBackend({"base": [uncited, invented_id],
                                    "adapter": [uncited, invented_id]})
        with patch.object(rag, "write_audit_log"), redirect_stdout(io.StringIO()):
            pair = rag.handle_paired_question(
                "Should the assistant explain the held batch to a learning operator?",
                search, backend)
        for result in pair["outputs"].values():
            self.assertEqual(result["answer"], INSUFFICIENT_RESOURCES)
            self.assertFalse(result["citation_retry"]["accepted"])
            self.assertEqual(
                result["citation_retry"]["retry_grounding_checks"]["unknown_citation_ids"],
                ["PRD-9"])

    def test_selected_id_alone_does_not_check_claim_support(self):
        search = self.two_source_case()
        uncited = ("ANSWER_BASIS: DOCUMENTED\nThe assistant explains why "
                   "the held batch cannot be released to the learning operator.")
        supported = uncited.rstrip(".") + " [ID: PRD-1]."
        unrelated = uncited.rstrip(".") + " [ID: PRD-2]."
        backend = SequencedBackend({"base": [supported],
                                    "adapter": [uncited, unrelated]})
        with patch.object(rag, "write_audit_log"), redirect_stdout(io.StringIO()):
            pair = rag.handle_paired_question(
                "Should the assistant explain the held batch to a learning operator?",
                search, backend)
        adapter = pair["outputs"]["adapter"]
        self.assertTrue(adapter["citation_retry"]["accepted"])
        self.assertFalse(adapter["abstention_triggered"])
        self.assertEqual(
            adapter["citation_retry"]["retry_grounding_checks"],
            {"id_membership_verified": True,
             "codes_and_numbers_in_sources_or_question": True,
             "citation_repaired": False,
             "citation_relevance": "not_checked",
             "semantic_claim_support": "not_checked"})

    @staticmethod
    def sparse_case(paths, body="Release requires signed approval from owner.",
                    parent_id="PRD-1", bm25_score=4.0):
        context = f"SOURCE 1 [ID: {parent_id}] | Rules | Release\nContent:\n{body}\n"
        selected = [{"source_number": 1, "parent_id": parent_id,
                     "distance": rag.NO_HIT_DISTANCE,
                     "dense_distance": None,
                     "retrieval_paths": paths,
                     "child_hits": [{"retrieval_details": {
                         "bm25": {"score": bm25_score}}}]
                     if "bm25" in paths else []}]
        return selected, context

    def test_relevant_bm25_only_source_passes_without_fake_dense_distance(self):
        selected, context = self.sparse_case(["bm25"])
        result = retrieval_sufficiency(
            "Does release require signed approval from owner?", selected,
            context, max_distance=1.55, min_similarity=0.2,
            min_overlap=0.1)
        self.assertTrue(result["sufficient"])
        source = result["selected_sources"][0]
        self.assertEqual(source["sufficiency_rule"], "bm25_lexical")
        self.assertIsNone(source["dense_distance"])
        self.assertIsNone(source["dense_similarity_proxy"])

    def test_relevant_exact_id_only_source_needs_matching_text(self):
        selected, context = self.sparse_case(["metadata"])
        result = retrieval_sufficiency(
            "Under PRD-1, does release require signed approval from owner?",
            selected, context, max_distance=1.55,
            min_similarity=0.2, min_overlap=0.1)
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["selected_sources"][0]["sufficiency_rule"],
                         "exact_id_lexical")

    def test_sparse_only_unrelated_and_wrong_id_sources_fail(self):
        for paths, body, question in (
            (["bm25"], "The cafeteria serves lunch.",
             "Does release require signed approval from owner?"),
            (["metadata"], "The cafeteria serves lunch.",
             "Under PRD-1, does release require signed approval from owner?"),
            (["metadata"], "Release requires signed approval from owner.",
             "Under PRD-2, does release require signed approval from owner?"),
        ):
            with self.subTest(paths=paths, question=question):
                selected, context = self.sparse_case(paths, body)
                result = retrieval_sufficiency(
                    question, selected, context, max_distance=1.55,
                    min_similarity=0.2, min_overlap=0.1)
                self.assertFalse(result["sufficient"])

    def test_sparse_only_requested_number_still_requires_a_number(self):
        selected, context = self.sparse_case(["bm25"])
        result = retrieval_sufficiency(
            "What is the release approval threshold?", selected, context,
            max_distance=1.55, min_similarity=0.2, min_overlap=0.1)
        self.assertFalse(result["sufficient"])
        self.assertTrue(result["selected_sources"][0]["requested_numeric_value_missing"])

    def test_real_dense_distance_overrides_legacy_fallback(self):
        selected, context = self.sparse_case(["bm25", "dense"])
        selected[0]["dense_distance"] = 1.1
        result = retrieval_sufficiency(
            "Does release require signed approval from owner?", selected,
            context, max_distance=1.55, min_similarity=0.2,
            min_overlap=0.1)
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["selected_sources"][0]["sufficiency_rule"],
                         "dense_distance")

    def test_interactive_hard_miss_bypasses_all_generation_routes(self):
        search = search_fixture("Unrelated cafeteria note.", distance=1.8)
        search["retrieval_confidence_metrics"] = {"sufficient": False,
                                                   "selected_sources": []}
        search["retrieved"] = []
        search["selection_trace"] = {"selection_order": [],
                                     "matched_child_ids": [],
                                     "selected_parent_ids": []}
        with patch.object(rag, "search_document_context", return_value=search), \
             patch.object(rag, "ask_local_llm") as local, \
             patch.object(rag, "ask_openai_fallback") as remote, \
             patch.object(rag, "write_audit_log") as audit, \
             patch.object(rag, "print_sources"), \
             patch.object(rag, "print_answer_checks"), \
             patch.object(rag, "update_session_memory") as memory, \
             redirect_stdout(io.StringIO()) as output:
            rag.handle_question("What is the release approval threshold?",
                                model_mode="adapter")
        local.assert_not_called()
        remote.assert_not_called()
        memory.assert_not_called()
        self.assertIn(INSUFFICIENT_RESOURCES, output.getvalue())
        self.assertTrue(audit.call_args.args[0]["abstention_triggered"])

    def test_unrelated_query_skips_both_models(self):
        search = search_fixture("The cafeteria closes at six.", distance=1.8)
        question = "What is the deployment approval threshold?"
        search["retrieval_confidence_metrics"] = retrieval_sufficiency(
            question, search["selected_passages"], search["context"],
            max_distance=1.55, min_similarity=0.20, min_overlap=0.15)
        self.assertFalse(search["retrieval_confidence_metrics"]["sufficient"])
        backend = FakeBackend("An unsupported answer")
        with patch.object(rag, "write_audit_log"):
            pair = rag.handle_paired_question(question, search, backend)
        self.assertEqual(backend.calls, [])
        for result in pair["outputs"].values():
            self.assertEqual(result["answer"], INSUFFICIENT_RESOURCES)
            self.assertEqual(result["abstention_reason"], "low_retrieval_confidence")

    def test_topical_source_missing_deciding_fact_model_abstains(self):
        search = search_fixture("The release procedure includes owner review.")
        backend = FakeBackend("ANSWER_BASIS: INSUFFICIENT\nThe required approval threshold is not stated.")
        with patch.object(rag, "write_audit_log"):
            pair = rag.handle_paired_question(
                "What is the release approval threshold?", search, backend)
        self.assertEqual(backend.calls, ["base", "adapter"])
        self.assertTrue(all(row["answer"] == INSUFFICIENT_RESOURCES
                            and row["abstention_reason"] == "model_evidence_gap"
                            for row in pair["outputs"].values()))
        self.assertIn("deciding rule, value, threshold", rag.build_local_prompt(
            "What is the release approval threshold?", search["context"],
            include_memory=False))

    def test_topical_source_without_requested_number_fails_gate(self):
        search = search_fixture("The release approval procedure includes owner review.")
        result = retrieval_sufficiency(
            "What is the release approval threshold?", search["selected_passages"],
            search["context"], max_distance=1.55,
            min_similarity=0.20, min_overlap=0.10)
        self.assertFalse(result["sufficient"])
        self.assertTrue(result["selected_sources"][0]["requested_numeric_value_missing"])

    def test_missing_id_requires_citation_even_with_one_source(self):
        search = search_fixture("Release requires signed approval from owner.")
        result = verify_answer("Release requires signed approval from owner.",
                               "Release requires signed approval from owner.",
                               "DOCUMENTED", search["selected_passages"],
                               search["context"])
        self.assertFalse(result["citation_verified"])
        self.assertEqual(result["abstention_reason"], "failed_post_grounding")
        self.assertTrue(result["grounding_checks"]["missing_id_citation"])

    def test_existing_source_number_maps_to_selected_id(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = "Release requires signed approval from owner (SOURCE 1)."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertTrue(result["citation_verified"])
        self.assertIn("SOURCE 1 [ID: PRD-1]", result["answer"])

    def test_bare_selected_id_is_normalized_with_multiple_sources(self):
        search = search_fixture("Release requires signed approval from owner.")
        search["context"] += ("SOURCE 2 [ID: PRD-2] | Rules | Other\n"
                              "Content:\nUnrelated storage rule.\n")
        search["selected_passages"].append(
            {"source_number": 2, "parent_id": "PRD-2", "distance": 0.3})
        answer = "Release requires signed approval from owner [PRD-1]."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertTrue(result["citation_verified"])
        self.assertEqual(result["answer"],
                         "Release requires signed approval from owner [ID: PRD-1].")

    def test_bare_id_outside_selected_sources_is_rejected(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = "Release requires signed approval from owner [PRD-9]."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertEqual(result["answer"], INSUFFICIENT_RESOURCES)
        self.assertEqual(result["grounding_checks"]["unknown_citation_ids"],
                         ["PRD-9"])

    def test_bare_selected_id_does_not_allow_unsupported_number(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = "Release is allowed after 30 days [PRD-1]."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertEqual(result["answer"], INSUFFICIENT_RESOURCES)
        self.assertEqual(result["grounding_checks"]["unsupported_codes_or_numbers"],
                         ["30"])

    def test_unsupported_number_abstains_even_with_valid_id(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = "Release is allowed after 30 days [ID: PRD-1]."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertEqual(result["abstention_reason"], "failed_post_grounding")

    def test_numbered_answer_sections_are_not_unsupported_values(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = (
            "1. **Answer**: Release requires signed approval from owner "
            "[ID: PRD-1].\n"
            "2. **Operational Guidance**: Confirm the owner's signed approval.\n"
            "3. **Sources Used**: SOURCE 1 [ID: PRD-1]."
        )
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertTrue(result["citation_verified"])
        self.assertFalse(result["abstention_triggered"])

    def test_numbered_section_does_not_hide_unsupported_value(self):
        search = search_fixture("Release requires signed approval from owner.")
        answer = "1. **Answer**: Release is allowed after 30 days [ID: PRD-1]."
        result = verify_answer(answer, answer, "DOCUMENTED",
                               search["selected_passages"], search["context"])
        self.assertEqual(result["abstention_reason"], "failed_post_grounding")
        self.assertEqual(result["grounding_checks"]["unsupported_codes_or_numbers"],
                         ["30"])


if __name__ == "__main__":
    unittest.main()
