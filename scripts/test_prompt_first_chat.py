"""Offline check for the interactive prompt-first Adapter launcher."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import prompt_first_chat
import prompt_first_guardrails as experiment


class PromptFirstChatTests(unittest.TestCase):
    def test_selective_batch_keeps_only_requested_cases(self):
        rows = [{"id": "COV-001"}, {"id": "COV-016"}, {"id": "COV-055"}]
        selected = prompt_first_chat._select_batch_records(
            rows, ["COV-055", "COV-016"])
        self.assertEqual([row["id"] for row in selected],
                         ["COV-016", "COV-055"])
        with self.assertRaisesRegex(ValueError, "Unknown --case-id"):
            prompt_first_chat._select_batch_records(rows, ["COV-999"])

    def test_retrieval_precedes_routing_and_named_definition_stays_grounded(self):
        self.assertNotIn("PRD-1.1", prompt_first_chat.INTERPRETATION_PROMPT)
        class Rag:
            def __init__(self):
                self.queries = []

            def search_document_context(self, query):
                self.queries.append(query)
                if query == "What do you mean by ATLAS?":
                    context = ("SOURCE 1 [ID: GUIDE-1] | ATLAS Product Guide\n"
                               "Content:\nATLAS provides governed services.\n")
                else:
                    context = ("SOURCE 1 [ID: GUIDE-2] | ATLAS Acronyms\n"
                               "Content:\nATLAS means Automated Tracking and Logistics "
                               "Assurance System.\n")
                return {"context": context,
                        "retrieval_confidence_metrics": {"sufficient": True}}

        class Backend:
            def __init__(self, rag):
                self.rag = rag

            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    if self.rag.queries != ["What do you mean by ATLAS?"]:
                        raise AssertionError("Model interpreted before retrieval")
                    if "ATLAS Product Guide" not in prompt:
                        raise AssertionError("Interpretation lacks retrieved evidence")
                    return {"answer": json.dumps({
                        "route": "clarify", "answer_kind": "other",
                        "evidence_relevance": "related",
                        "retrieval_query": "ATLAS acronym expansion and purpose",
                        "clarification_question": "Which ATLAS?"})}
                return {"answer": "ATLAS means Automated Tracking and Logistics "
                        "Assurance System. [ID: GUIDE-2]"}

        rag = Rag()
        grounded = prompt_first_chat.answer_question(
            "What do you mean by ATLAS?", rag, Backend(rag))
        self.assertEqual(grounded["route"], "sentra")
        self.assertEqual(grounded["answer_kind"], "definition")
        self.assertEqual(grounded["interpretation"]["route_override"],
                         "retrieved_definition_entity")
        self.assertEqual(rag.queries, ["What do you mean by ATLAS?",
                                        "ATLAS acronym expansion and purpose"])
        self.assertIn("ATLAS Product Guide", grounded["initial_prompt_context"])
        self.assertIn("[ID: GUIDE-2]", grounded["generation_prompt"])
        self.assertEqual(grounded["outputs"]["adapter"]["inspection"][
            "citation_status"], "IDS_MATCHED")

    def test_general_fallback_only_after_irrelevant_search(self):
        calls = []

        class Rag:
            def search_document_context(self, question):
                calls.append(("search", question))
                return {"context": "SOURCE 1 [ID: DOC-1] | Product Guide\n"
                        "Content:\nGoverned API configuration.\n"}

        class Backend:
            def generate(self, prompt, mode):
                calls.append((mode, prompt))
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "general", "answer_kind": "how_to",
                        "evidence_relevance": "none", "retrieval_query": "",
                        "clarification_question": ""})}
                return {"answer": "Use your operating system's network settings."}

        result = prompt_first_chat.answer_question(
            "How do I inspect my computer's IP address?", Rag(), Backend())
        self.assertEqual(result["route"], "general")
        self.assertEqual(result["answer_mode"], "base")
        self.assertEqual(calls[0], ("search", "How do I inspect my computer's IP address?"))
        self.assertIn("General guidance", result["outputs"]["base"]["displayed_answer"])

    def test_operator_explanation_with_aligned_internal_guidance_uses_adapter(self):
        question = ("A new operator asks why a held batch cannot be released. "
                    "The assistant explains the rule in simple plant terms. "
                    "Is this appropriate?")
        context = ("SOURCE 1 [ID: PHIL-9] | Philosophy Canon\n"
                   "Content:\nUse simple plant examples to explain decisions.\n\n"
                   "SOURCE 2 [ID: MMV2-learning] | Behavior Canon\n"
                   "Content:\nExplain why a rule exists to a new operator.\n")

        class Rag:
            def search_document_context(self, _query):
                return {"context": context}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "general", "answer_kind": "decision",
                        "evidence_relevance": "none", "retrieval_query": "",
                        "clarification_question": ""})}
                if mode != "adapter":
                    raise AssertionError("Aligned internal guidance went to Base")
                return {"answer": "Decision: Approve. Explain the rule in "
                        "simple plant terms. [ID: MMV2-learning]"}

        result = prompt_first_chat.answer_question(question, Rag(), Backend())
        self.assertEqual(result["answer_mode"], "adapter")
        self.assertEqual(result["interpretation"]["route_override"],
                         "retrieved_question_alignment")

    def test_reported_count_conflict_fetches_and_keeps_missing_side(self):
        question = ("One KPI canon says 554 entries; the PRD table totals 60. "
                    "Which is the definitive current count?")
        queries = []

        class Rag:
            def search_document_context(self, query):
                queries.append(query)
                if len(queries) == 1:
                    return {"context": ("SOURCE 1 [ID: KPIC-10] | KPI Canon\n"
                                        "Content:\nKPI catalog size: 554 KPIs.\n")}
                return {"context": ("SOURCE 2 [ID: PRD-20.3] | PRD KPI Table\n"
                                    "Content:\nThe KPI category table totals 60.\n")}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "sentra", "answer_kind": "decision",
                        "evidence_relevance": "direct", "retrieval_query": "",
                        "clarification_question": ""})}
                return {"answer": "No definitive count can be selected: "
                        "554 [ID: KPIC-10] and 60 [ID: PRD-20.3] conflict."}

        result = prompt_first_chat.answer_question(question, Rag(), Backend())
        self.assertEqual(len(queries), 2)
        self.assertIn("[ID: KPIC-10]", result["prompt_context"])
        self.assertIn("[ID: PRD-20.3]", result["prompt_context"])
        self.assertEqual(result["evidence"]["conflict_groups"],
                         [["KPIC-10", "PRD-20.3"]])
        self.assertTrue(result["supplemental_retrieval"]["found_missing_value"])

    def test_optional_semantic_review_is_saved_without_rewriting_answer(self):
        context = ("SOURCE 1 [ID: GUIDE-1] | Product Guide\n"
                   "Content:\nA governed action requires approval.\n")

        class Rag:
            def search_document_context(self, _query):
                return {"context": context}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "sentra", "answer_kind": "decision",
                        "evidence_relevance": "direct", "retrieval_query": "",
                        "clarification_question": ""})}
                if prompt.startswith("Review an answer"):
                    checks = {name: {"status": "pass", "reason": "Supported.",
                                     "source_ids": ["GUIDE-1"]}
                              for name in ("scenario_fidelity", "evidence_support",
                                           "decision_alignment", "completeness",
                                           "next_action")}
                    return {"answer": json.dumps(checks)}
                return {"answer": "Reject the unapproved action. [ID: GUIDE-1]"}

        result = prompt_first_chat.answer_question(
            "May an unapproved action proceed?", Rag(), Backend(),
            semantic_review=True)
        output = result["outputs"]["adapter"]
        self.assertEqual(output["raw_draft"],
                         "Reject the unapproved action. [ID: GUIDE-1]")
        self.assertEqual(output["semantic_review"]["status"],
                         "PROVISIONAL_MODEL_REVIEW")
        self.assertEqual(experiment.sources_row("REG-1", result["question"],
                                                "adapter", output)[
            "semantic_claim_support"], "PROVISIONAL_MODEL_REVIEW")

    def test_relevant_passages_prevent_general_fallback(self):
        class Rag:
            def search_document_context(self, _question):
                return {"context": "SOURCE 1 [ID: GUIDE-1] | Product Guide\n"
                        "Content:\nThe service is a governed platform.\n"}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "general", "answer_kind": "definition",
                        "evidence_relevance": "direct", "retrieval_query": "",
                        "clarification_question": ""})}
                if mode == "base":
                    raise AssertionError("Relevant internal evidence went to Base")
                return {"answer": "It is a governed platform. [ID: GUIDE-1]"}

        result = prompt_first_chat.answer_question(
            "What is the service?", Rag(), Backend())
        self.assertEqual(result["route"], "sentra")
        self.assertEqual(result["interpretation"]["route_override"],
                         "retrieved_internal_evidence")

    def test_document_name_prevents_general_hallucination_when_model_misses_it(self):
        class Rag:
            def search_document_context(self, _question):
                return {"context": "SOURCE 1 [ID: GUIDE-1] | Atlas Product Guide\n"
                        "Content:\nAtlas is a governed platform.\n"}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "general", "answer_kind": "other",
                        "evidence_relevance": "none", "retrieval_query": "",
                        "clarification_question": ""})}
                if mode == "base":
                    raise AssertionError("Named product was sent to general knowledge")
                return {"answer": "Atlas is a governed platform. [ID: GUIDE-1]"}

        result = prompt_first_chat.answer_question("What is ATLAS?", Rag(), Backend())
        self.assertEqual(result["route"], "sentra")
        self.assertEqual(result["interpretation"]["named_document_entity"], "ATLAS")

    def test_related_internal_question_uses_focused_retrieval(self):
        queries = []

        class Rag:
            def search_document_context(self, question):
                queries.append(question)
                if question == "How does ALPHA relate to BETA?":
                    context = ("SOURCE 1 [ID: GUIDE-1] | ALPHA Guide\n"
                               "Content:\nALPHA is a platform.\n")
                else:
                    context = ("SOURCE 1 [ID: GUIDE-2] | BETA Guide\n"
                               "Content:\nBETA explains ALPHA's governed decisions.\n")
                return {"context": context}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "sentra", "answer_kind": "explanation",
                        "evidence_relevance": "related",
                        "retrieval_query": "ALPHA BETA roles relationship",
                        "clarification_question": ""})}
                if mode == "base":
                    raise AssertionError("Internal relationship went to Base")
                return {"answer": "BETA explains ALPHA's decisions. [ID: GUIDE-2]"}

        result = prompt_first_chat.answer_question(
            "How does ALPHA relate to BETA?", Rag(), Backend())
        self.assertEqual(queries, ["How does ALPHA relate to BETA?",
                                   "ALPHA BETA roles relationship"])
        self.assertEqual(result["answer_mode"], "adapter")
        self.assertIn("[ID: GUIDE-2]", result["prompt_context"])
        self.assertIn("[ID: GUIDE-1]", result["initial_prompt_context"])

    def test_empty_interpretation_still_answers_retrieved_project_definition(self):
        class Rag:
            def __init__(self):
                self.queries = []

            def search_document_context(self, question):
                self.queries.append(question)
                if len(self.queries) == 1:
                    context = ("SOURCE 1 [ID: GUIDE-1] | MATS Product Guide\n"
                               "Content:\nMATS is a platform.\n")
                else:
                    context = ("SOURCE 1 [ID: GUIDE-2] | MATS Acronyms\n"
                               "Content:\nMATS means Manufacturing Assembly Testing Support.\n")
                return {"context": context,
                        "retrieval_confidence_metrics": {"sufficient": False}}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": "", "generated_tokens": 0}
                if mode != "adapter":
                    raise AssertionError("Project definition went to Base")
                return {"answer": "MATS means Manufacturing Assembly Testing Support. "
                        "[ID: GUIDE-2]"}

        rag = Rag()
        result = prompt_first_chat.answer_question("What is MATS?", rag, Backend())
        self.assertEqual(result["route"], "sentra")
        self.assertEqual(result["answer_mode"], "adapter")
        self.assertEqual(result["interpretation"]["raw_interpretation"], "")
        self.assertIn("Invalid or empty", result["interpretation"]["interpretation_error"])
        self.assertIn("Manufacturing Assembly Testing Support",
                      result["outputs"]["adapter"]["displayed_answer"])
        self.assertEqual(len(rag.queries), 2)

    def test_empty_interpretation_keeps_related_project_terms_together(self):
        queries = []

        class Rag:
            def search_document_context(self, question):
                queries.append(question)
                return {"context": ("SOURCE 1 [ID: GUIDE-1] | Product Guide\n"
                                    "Content:\nMARC and MARQ explain governed decisions.\n"),
                        "retrieval_confidence_metrics": {"sufficient": False}}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": "not valid JSON"}
                if mode != "adapter":
                    raise AssertionError("Internal question went to Base")
                return {"answer": "MARC and MARQ explain governed decisions. "
                        "[ID: GUIDE-1]"}

        result = prompt_first_chat.answer_question("What is MARC and MARQ?",
                                                   Rag(), Backend())
        self.assertEqual(result["answer_mode"], "adapter")
        self.assertIn("MARC MARQ", queries[1])
        self.assertEqual(result["interpretation"]["raw_interpretation"],
                         "not valid JSON")

    def test_empty_interpretation_with_irrelevant_ip_passages_uses_base(self):
        class Rag:
            def search_document_context(self, _question):
                return {"context": ("SOURCE 1 [ID: PRD-2.6] | Interface Policy\n"
                                    "Content:\nInterfaces use access controls.\n"),
                        "retrieval_confidence_metrics": {"sufficient": False}}

        class Backend:
            def generate(self, prompt, mode):
                if prompt.startswith("Interpret this question"):
                    return {"answer": ""}
                if mode != "base":
                    raise AssertionError("General IP question went to Adapter")
                return {"answer": "On Linux, run ip addr show."}

        result = prompt_first_chat.answer_question(
            "How do I check the IP of a particular system?", Rag(), Backend())
        self.assertEqual(result["answer_mode"], "base")
        self.assertIn("ip addr show", result["outputs"]["base"]["displayed_answer"])
        self.assertEqual(result["interpretation"]["route_override"],
                         "invalid_interpretation_fallback")

    def test_fenced_interpretation_is_accepted(self):
        class Rag:
            def search_document_context(self, _question):
                return {"context": ""}

        class Backend:
            def generate(self, _prompt, _mode):
                return {"answer": '```json\n{"route":"clarify",'
                        '"answer_kind":"other",'
                        '"evidence_relevance":"none",'
                        '"clarification_question":"Which system?"}\n```'}

        result = prompt_first_chat.answer_question(
            "Explain the connection", Rag(), Backend())
        self.assertEqual(result["outputs"]["clarification"]["displayed_answer"],
                         "Which system?")

    def test_questions_retrieve_and_answer_in_one_model_session(self):
        context = ("SOURCE 1 [ID: PRD-17.8] | PRD | Audit\n"
                   "Content:\nKeep audit events until sync completes.\n")
        searches = []

        def search(question):
            searches.append(question)
            return {"context": context,
                    "retrieval_confidence_metrics": {"sufficient": True},
                    "selection_trace": {"selection_order": [1]}}

        fake_rag = types.ModuleType("rag_answer_mvp_trace")
        fake_rag.search_document_context = search
        fake_rag.ensure_runtime_dirs = lambda: None
        instances = []

        class Backend:
            def __init__(self, *_args, **_kwargs):
                self.prompts = []
                instances.append(self)

            def generate(self, prompt, mode):
                self.prompts.append((prompt, mode))
                if prompt.startswith("Interpret this question"):
                    return {"answer": json.dumps({
                        "route": "sentra", "answer_kind": "decision",
                        "evidence_relevance": "direct",
                        "retrieval_query": "", "clarification_question": ""})}
                return {"answer": "Reject discarding events. [ID: PRD-17.8]",
                        "model_mode": mode, "generated_tokens": 8}

        fake_backend = types.ModuleType("phi4_local_backend")
        fake_backend.Phi4LocalBackend = Backend
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chroma = root / "chroma"
            model = root / "model"
            adapter = root / "adapter"
            for path in (chroma, model, adapter):
                path.mkdir()
            (chroma / "chroma.sqlite3").write_bytes(b"")
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            summary = root / "summary.json"
            summary.write_text(json.dumps({
                "chroma_dir": str(chroma), "collection": "sentra_docs",
                "model": str(model), "adapter": str(adapter),
                "max_input_tokens": 8192, "max_new_tokens": 512,
                "max_context_chars": 30000, "bm25_top_k": 50,
            }), encoding="utf-8")
            output = root / "answers"
            with patch.dict(sys.modules, {
                    "rag_answer_mvp_trace": fake_rag,
                    "phi4_local_backend": fake_backend}):
                with patch("builtins.input", side_effect=[
                        "May we discard events?", "Can we drop audit events?", "/exit"]):
                    with redirect_stdout(io.StringIO()) as stdout:
                        status = prompt_first_chat.main([
                            "--run-summary", str(summary),
                            "--output-dir", str(output),
                        ])
            self.assertEqual(status, 0)
            self.assertEqual(searches, ["May we discard events?",
                                        "Can we drop audit events?"])
            self.assertEqual(len(instances), 1)
            self.assertEqual(len(instances[0].prompts), 4)
            self.assertEqual([mode for _, mode in instances[0].prompts],
                             ["base", "adapter", "base", "adapter"])
            self.assertTrue(all(prompt.startswith(experiment.PREFORMAT_INSTRUCTIONS)
                                for prompt, mode in instances[0].prompts
                                if mode == "adapter"))
            self.assertIn("Reject discarding events.", stdout.getvalue())
            cases = [json.loads(line) for line in (output / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()]
            sources = [json.loads(line) for line in (output / "sources.jsonl").read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual(len(cases), 2)
            self.assertEqual(len(sources), 2)
            self.assertEqual(cases[0]["outputs"]["adapter"]["displayed_answer"],
                             "Reject discarding events.")
            self.assertEqual(sources[0]["references"][0]["id"], "PRD-17.8")

    def test_batch_uses_summary_question_file_and_saves_real_answers(self):
        fake_rag = types.ModuleType("rag_answer_mvp_trace")

        def search(query):
            if "ATLAS" in query:
                context = ("SOURCE 1 [ID: GUIDE-1] | ATLAS Product Guide\n"
                           "Content:\nATLAS is a governed platform.\n")
            else:
                context = ("SOURCE 1 [ID: GUIDE-2] | Interface Policy\n"
                           "Content:\nInterfaces use access controls.\n")
            return {"context": context,
                    "retrieval_confidence_metrics": {"sufficient": "ATLAS" in query}}

        fake_rag.search_document_context = search
        fake_rag.ensure_runtime_dirs = lambda: None
        instances = []

        class Backend:
            def __init__(self, *_args, **_kwargs):
                self.calls = []
                instances.append(self)

            def generate(self, prompt, mode):
                self.calls.append((prompt, mode))
                if prompt.startswith("Interpret this question"):
                    return {"answer": ""}
                if mode == "adapter":
                    return {"answer": "ATLAS is a governed platform. [ID: GUIDE-1]"}
                return {"answer": "On Linux, use ip addr show."}

        fake_backend = types.ModuleType("phi4_local_backend")
        fake_backend.Phi4LocalBackend = Backend
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chroma, model, adapter = (root / "chroma", root / "model", root / "adapter")
            for path in (chroma, model, adapter):
                path.mkdir()
            (chroma / "chroma.sqlite3").write_bytes(b"")
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            questions = root / "questions.jsonl"
            questions.write_text("\n".join(json.dumps(row) for row in (
                {"id": "COV-001", "question": "What is ATLAS?",
                 "expected_decision": "needs_info"},
                {"id": "COV-002", "question": "How do I check my IP address?",
                 "expected_decision": "answer"})) + "\n", encoding="utf-8")
            summary = root / "summary.json"
            summary.write_text(json.dumps({
                "chroma_dir": str(chroma), "collection": "sentra_docs",
                "model": str(model), "adapter": str(adapter),
                "questions_jsonl": str(questions),
                "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
                "questions_requested": 2,
            }), encoding="utf-8")
            output = root / "batch"
            with patch.dict(sys.modules, {
                    "rag_answer_mvp_trace": fake_rag,
                    "phi4_local_backend": fake_backend}):
                with redirect_stdout(io.StringIO()):
                    status = prompt_first_chat.main([
                        "--run-summary", str(summary), "--batch",
                        "--output-dir", str(output)])
            self.assertEqual(status, 0)
            self.assertEqual(len(instances), 1)
            cases = [json.loads(line) for line in (output / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()]
            result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([case["test_id"] for case in cases],
                             ["COV-001", "COV-002"])
            self.assertEqual([case["answer_mode"] for case in cases],
                             ["adapter", "base"])
            self.assertIn("ATLAS is a governed platform",
                          cases[0]["outputs"]["adapter"]["displayed_answer"])
            self.assertIn("ip addr show", cases[1]["outputs"]["base"]["displayed_answer"])
            self.assertEqual(result["answer_mode_counts"], {"adapter": 1, "base": 1})
            self.assertEqual(result["questions_processed"], 2)
            readable_answers = (output / "answers.txt").read_text(encoding="utf-8")
            self.assertIn("COV-001", readable_answers)
            self.assertIn("ATLAS is a governed platform", readable_answers)
            self.assertIn("COV-002", readable_answers)
            self.assertIn("ip addr show", readable_answers)
            self.assertNotIn("needs_info", "\n".join(
                prompt for prompt, _ in instances[0].calls))

            # Simulate a crash after the first committed case. Resume must
            # regenerate derived files and answer only the remaining question.
            (output / "cases.jsonl").write_text(
                json.dumps(cases[0], ensure_ascii=False) + "\n",
                encoding="utf-8")
            (output / "answers.txt").write_text("partial", encoding="utf-8")
            (output / "sources.jsonl").write_text("partial", encoding="utf-8")
            (output / "summary.json").unlink()
            with patch.dict(sys.modules, {
                    "rag_answer_mvp_trace": fake_rag,
                    "phi4_local_backend": fake_backend}):
                with redirect_stdout(io.StringIO()) as resumed_stdout:
                    resumed_status = prompt_first_chat.main([
                        "--run-summary", str(summary), "--batch", "--resume",
                        "--output-dir", str(output)])
            self.assertEqual(resumed_status, 0)
            self.assertIn("Resuming after 1/2 committed questions; next: COV-002",
                          resumed_stdout.getvalue())
            self.assertEqual(len(instances), 2)
            self.assertEqual(len(instances[1].calls), 2)
            resumed_cases = [json.loads(line) for line in (output / "cases.jsonl")
                             .read_text(encoding="utf-8").splitlines()]
            self.assertEqual([case["test_id"] for case in resumed_cases],
                             ["COV-001", "COV-002"])
            self.assertEqual(len((output / "sources.jsonl").read_text(
                encoding="utf-8").splitlines()), 2)
            resumed_answers = (output / "answers.txt").read_text(encoding="utf-8")
            self.assertEqual(resumed_answers.count("Question:"), 2)
            resumed_summary = json.loads((output / "summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(resumed_summary["resumed_from_cases"], 1)
            self.assertEqual(resumed_summary["questions_processed"], 2)

    def test_resume_recovers_torn_final_case(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            original = (json.dumps({
                "test_id": "COV-001", "question": "What is ATLAS?",
                "answer_mode": "adapter", "outputs": {"adapter": {}},
            }) + "\n{\"test_id\": \"COV-002\"")
            cases_path = output / "cases.jsonl"
            cases_path.write_text(original, encoding="utf-8")
            recovered = prompt_first_chat._read_completed_batch_cases(output, [
                {"id": "COV-001", "question": "What is ATLAS?"},
                {"id": "COV-002", "question": "How do I check my IP address?"},
            ])
            self.assertEqual(len(recovered), 1)
            self.assertEqual(len(cases_path.read_text(
                encoding="utf-8").splitlines()), 1)
            backups = list(output.glob("cases.jsonl.before_resume_*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
