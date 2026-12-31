"""Offline tests for the Phi-4 RAG connection smoke runner."""

import json
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scripts.smoke_phi4_rag_connection import (
    answer_failure_stage, answer_rows_for_case, assess_pair, curated_search,
    expected_context_report, main, read_questions_jsonl,
)


def good_pair(answer_format="legacy"):
    return {
        "comparison_complete": True,
        "prompt_sha256": "same-prompt",
        "context_sha256": "same-context",
        "answer_format": answer_format,
        "selected_passages": [{"source_number": 1}],
        "outputs": {
            mode: {"model_mode": mode, "prompt_sha256": "same-prompt",
                   "answer": f"{mode} answer SOURCE 1",
                   "raw_answer": f"ANSWER_BASIS: DOCUMENTED\n{mode} answer SOURCE 1",
                   "answer_basis": "DOCUMENTED",
                   "answer_basis_status": "recognized",
                   "answer_basis_marker_present": True,
                   "pipeline_notice_added": False,
                   "answer_checks": {"flags": []}}
            for mode in ("base", "adapter")
        },
    }


class SmokeConnectionTests(unittest.TestCase):
    def test_answer_export_identifies_where_a_draft_was_lost(self):
        outputs = {
            "base": {"model_mode": "base", "raw_answer": "ANSWER_BASIS: REJECT\nNo.",
                     "answer_basis": "UNCLASSIFIED", "model_answer_basis": "UNCLASSIFIED",
                     "answer_basis_status": "invalid_value", "decision_label": "REJECT",
                     "answer_checks": {"flags": []}},
            "adapter": {"model_mode": "adapter",
                        "raw_answer": "ANSWER_BASIS: INSUFFICIENT\nReject this [PRD-2.4].",
                        "answer_basis": "INSUFFICIENT",
                        "model_answer_basis": "INSUFFICIENT",
                        "basis_retry": {"attempted": True, "accepted": False},
                        "possible_basis_content_conflict": True,
                        "abstention_reason": "model_evidence_gap",
                        "answer_checks": {"flags": []}},
        }
        rows = answer_rows_for_case({"test_id": "COV-003", "question": "Approve?",
                                     "outputs": outputs})
        self.assertIsNone(rows[0]["failure_stage"])
        self.assertEqual(rows[0]["decision_label"], "REJECT")
        self.assertEqual(rows[1]["failure_stage"], "model_abstention")
        self.assertTrue(rows[1]["possible_basis_content_conflict"])
        self.assertEqual(rows[1]["model_answer_basis"], "INSUFFICIENT")
        self.assertEqual(rows[1]["basis_retry"],
                         {"attempted": True, "accepted": False})

    def test_failure_stage_distinguishes_retrieval_and_post_grounding(self):
        self.assertEqual(answer_failure_stage({"generation_skipped": True}),
                         "retrieval_gate")
        self.assertEqual(answer_failure_stage({
            "abstention_reason": "failed_post_grounding",
            "grounding_checks": {"citation_lexical_overlap": 0.0556}}),
            "post_grounding")
        self.assertEqual(answer_failure_stage({"error": "model unavailable"}),
                         "generation_error")
        self.assertEqual(answer_failure_stage({"generation_error": "model unavailable"}),
                         "generation_error")

    def test_curated_corpus_uses_question_ids_and_never_opens_chroma(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, adapter = root / "model", root / "adapter"
            model.mkdir()
            adapter.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            questions = root / "questions.jsonl"
            questions.write_text(json.dumps({
                "id": "COV-001", "question": "Approve this?",
                "context_ids": ["PRD-2", "PRD-1"],
                "expected_decision": "reject",
            }) + "\n", encoding="utf-8")
            corpus = root / "chunks.jsonl"
            corpus.write_text("\n".join(json.dumps(row) for row in (
                {"chunk_id": "PRD-1", "doc_title": "Canon", "section": "1",
                 "heading": "First", "status": "approved", "text": "First rule."},
                {"chunk_id": "PRD-2", "doc_title": "Canon", "section": "2",
                 "heading": "Second", "status": "approved", "text": "Second rule."},
            )) + "\n", encoding="utf-8")
            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(side_effect=AssertionError("Chroma was opened"))
            rag.search_document_context = Mock(side_effect=AssertionError("Chroma was searched"))

            def answer_pair(_question, search, _backend, **_kwargs):
                pair = good_pair("decision_evidence")
                pair["context_sha256"] = search["context_sha256"]
                pair["selected_passages"] = search["selected_passages"]
                return pair

            rag.handle_paired_question = Mock(side_effect=answer_pair)
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock(return_value=object())
            output = root / "out"
            arguments = ["--model", str(model), "--adapter", str(adapter),
                         "--questions-jsonl", str(questions), "--expected-count", "1",
                         "--curated-corpus", str(corpus), "--output-dir", str(output),
                         "--answer-format", "decision_evidence",
                         "--basis-conflict-retry"]
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                self.assertEqual(main(arguments), 0)
            rag.get_collection.assert_not_called()
            rag.search_document_context.assert_not_called()
            self.assertTrue(rag.handle_paired_question.call_args.kwargs[
                "basis_conflict_retry"])
            saved = json.loads((output / "cases.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(saved["evidence_mode"], "curated_corpus")
            self.assertEqual(saved["expected_context"]["selected_expected_ids"],
                             ["PRD-1", "PRD-2"])
            self.assertIn("SOURCE 1 [ID: PRD-2] | Canon | 2", saved["prompt_context"])
            self.assertIn("SOURCE 2 [ID: PRD-1] | Canon | 1", saved["prompt_context"])
            self.assertEqual(saved["selected_passages"][0]["source_file"],
                             "corpus/chunks.jsonl#PRD-2")
            self.assertEqual(json.loads((output / "summary.json").read_text(
                encoding="utf-8"))["chroma_dir"], None)
            self.assertTrue(json.loads((output / "summary.json").read_text(
                encoding="utf-8"))["basis_conflict_retry"])

    def test_curated_context_fails_instead_of_dropping_a_passage(self):
        record = {"test_id": "COV-001", "expected_context_ids": ["PRD-1"]}
        corpus = {"PRD-1": {"text": "A" * 200, "section": "1"}}
        with self.assertRaisesRegex(ValueError, "Increase the cap"):
            curated_search(record, corpus, max_context_chars=100)

    def test_expected_context_report_uses_selected_ranks(self):
        search = {
            "retrieved": [
                ("one", {"chunk_id": "PRD-1"}, 0.1),
                ("two", {"chunk_id": "PRD-2"}, 0.2),
            ],
            "selection_trace": {"selection_order": [2]},
        }
        report = expected_context_report(search, ["PRD-1", "PRD-2"])
        self.assertEqual(report["retrieved_expected_ids"], ["PRD-1", "PRD-2"])
        self.assertEqual(report["selected_expected_ids"], ["PRD-2"])
        self.assertEqual(report["missing_from_prompt"], ["PRD-1"])

    def test_good_pair_passes_and_bad_pair_exposes_problems(self):
        self.assertEqual(assess_pair(good_pair()), [])
        pair = good_pair()
        pair["outputs"]["adapter"]["prompt_sha256"] = "other-prompt"
        pair["outputs"]["adapter"]["answer_checks"]["flags"] = [
            "citation_not_in_supplied_passages", "possible_cutoff"]
        self.assertEqual(set(assess_pair(pair)), {
            "adapter:prompt_mismatch", "adapter:citation_not_in_supplied_passages",
            "adapter:possible_cutoff"})

    def test_runner_searches_each_question_once_and_writes_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            adapter = root / "adapter"
            chroma = root / "chroma"
            for path in (model, adapter, chroma):
                path.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (chroma / "chroma.sqlite3").write_bytes(b"placeholder")
            output = root / "out"

            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(return_value=SimpleNamespace(
                count=lambda: 2,
                get=lambda **_kwargs: {"metadatas": [
                    {"source_file": "docs/rule.md"},
                    {"source_file": "docs/rule.md"},
                ]}))
            search = {"selected_passages": [
                {"source_number": 1, "source_file": "docs/rule.md"}],
                      "retrieval_info": {"confidence": "HIGH"}}
            rag.search_document_context = Mock(return_value=search)
            rag.handle_paired_question = Mock(return_value=good_pair())
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock(return_value=object())
            with patch.dict(sys.modules, {
                "rag_answer_mvp_trace": rag, "phi4_local_backend": backend,
            }), patch.dict(os.environ, {}, clear=False):
                code = main([
                    "--model", str(model), "--adapter", str(adapter),
                    "--chroma-dir", str(chroma), "--output-dir", str(output),
                    "--question", "First question?", "--question", "Second question?",
                    "--expect-source", "rule.md", "--expect-source", "rule.md",
                ])
                mismatch_code = main([
                    "--model", str(model), "--adapter", str(adapter),
                    "--chroma-dir", str(chroma), "--output-dir", str(root / "out_mismatch"),
                    "--bm25-top-k", "100",
                    "--question", "First question?",
                    "--expect-source", "missing.md",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(mismatch_code, 1)
            self.assertEqual(rag.search_document_context.call_count, 3)
            self.assertTrue(all(call.args[1] is search
                                for call in rag.handle_paired_question.call_args_list))
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["passed"], 2)
            self.assertEqual(summary["review_status"], "NOT_MEASURED")
            self.assertEqual(summary["bm25_top_k"], 50)
            self.assertEqual(summary["code_sha256"]["hybrid_child_search.py"],
                             hashlib.sha256((Path(__file__).parent /
                                             "hybrid_child_search.py").read_bytes()).hexdigest())
            self.assertEqual(summary["indexed_source_files_sample"],
                             ["docs/rule.md"])
            self.assertEqual(len((output / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()), 2)
            first_case = json.loads((output / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()[0])
            self.assertGreaterEqual(first_case["timings_ms"]["total_case"], 0)
            self.assertGreaterEqual(first_case["timings_ms"]["paired_generation"], 0)
            self.assertIsNone(first_case["timings_ms"]["retrieval"])
            mismatch = json.loads((root / "out_mismatch" / "summary.json").read_text(
                encoding="utf-8"))
            self.assertIn("expected_source_not_selected", mismatch["cases"][0]["issues"])
            self.assertEqual(mismatch["bm25_top_k"], 100)

    def test_jsonl_preflight_checks_all_questions_and_rejects_wrong_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, adapter, chroma = (root / name for name in
                                      ("model", "adapter", "chroma"))
            for path in (model, adapter, chroma):
                path.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (chroma / "chroma.sqlite3").write_bytes(b"placeholder")
            questions = root / "questions.jsonl"
            rows = [
                {"id": "COV-001", "question": "First?", "context_ids": ["PRD-1"],
                 "expected_decision": "reject"},
                {"id": "COV-002", "question": "Second?", "context_ids": ["PRD-2"],
                 "expected_decision": "approve"},
            ]
            questions.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                                 encoding="utf-8")
            self.assertEqual(len(read_questions_jsonl(questions)), 2)

            collection = SimpleNamespace(
                count=lambda: 2,
                get=lambda **kwargs: ({"metadatas": [
                    {"source_file": "corpus/chunks.jsonl#PRD-1"},
                    {"source_file": "corpus/chunks.jsonl#PRD-2"},
                ]} if "limit" in kwargs else {"ids": ["PRD-1", "PRD-2"]}),
            )
            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(return_value=collection)
            rag.search_document_context = Mock(side_effect=lambda question: {
                "retrieval_info": {"confidence": "HIGH"},
                "retrieved": [("text", {"chunk_id":
                                "PRD-1" if question == "First?" else "PRD-2"}, 0.1)],
                "selection_trace": {"selection_order": [1]},
                "selected_passages": [{"source_number": 1}],
                "context": "SOURCE 1\nContent: text",
                "context_sha256": "context-hash",
            })
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock()
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                code = main([
                    "--model", str(model), "--adapter", str(adapter),
                    "--chroma-dir", str(chroma), "--output-dir", str(root / "out"),
                    "--questions-jsonl", str(questions), "--expected-count", "2",
                    "--preflight-only",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(rag.search_document_context.call_count, 2)
            backend.Phi4LocalBackend.assert_not_called()
            summary = json.loads((root / "out" / "summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(summary["questions_requested"], 2)
            self.assertEqual(summary["expected_context_ids_selected"], 2)
            self.assertEqual(summary["status"], "PASS")

            collection.get = lambda **kwargs: (
                {"metadatas": [{"source_file": "other.md"}]}
                if "limit" in kwargs else {"ids": []})
            rag.search_document_context.reset_mock()
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                bad_code = main([
                    "--model", str(model), "--adapter", str(adapter),
                    "--chroma-dir", str(chroma),
                    "--output-dir", str(root / "wrong_index"),
                    "--questions-jsonl", str(questions), "--preflight-only",
                ])
            self.assertEqual(bad_code, 1)
            rag.search_document_context.assert_not_called()
            failure = json.loads((root / "wrong_index" / "summary.json").read_text(
                encoding="utf-8"))
            self.assertIn("lacks 2 of 2", failure["setup_error"])

    def test_jsonl_generation_uses_only_question_and_shared_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, adapter, chroma = (root / name for name in
                                      ("model", "adapter", "chroma"))
            for path in (model, adapter, chroma):
                path.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (chroma / "chroma.sqlite3").write_bytes(b"placeholder")
            questions = root / "questions.jsonl"
            rows = [
                {"id": "COV-001", "question": "First?", "context_ids": ["PRD-1"],
                 "expected_decision": "reject", "must_cover": ["specific reason"]},
                {"id": "COV-002", "question": "Second?", "context_ids": ["PRD-2"],
                 "expected_decision": "approve", "must_not": ["unsupported claim"]},
            ]
            questions.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                                 encoding="utf-8")
            collection = SimpleNamespace(
                count=lambda: 2,
                get=lambda **kwargs: ({"metadatas": [{"source_file": "corpus"}]}
                                      if "limit" in kwargs else
                                      {"ids": ["PRD-1", "PRD-2"]}),
            )
            searches = {
                row["question"]: {
                    "retrieval_info": {"confidence": "HIGH"},
                    "retrieved": [("passage", {"chunk_id": row["context_ids"][0]}, 0.1)],
                    "selection_trace": {"selection_order": [1]},
                    "selected_passages": [{"source_number": 1}],
                    "context": "SOURCE 1\nContent: passage",
                    "context_sha256": "same-context",
                }
                for row in rows
            }
            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(return_value=collection)
            rag.search_document_context = Mock(side_effect=searches.__getitem__)
            rag.handle_paired_question = Mock(return_value=good_pair("decision_evidence"))
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock(return_value=object())
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                code = main([
                    "--model", str(model), "--adapter", str(adapter),
                    "--chroma-dir", str(chroma), "--output-dir", str(root / "out"),
                    "--questions-jsonl", str(questions), "--expected-count", "2",
                    "--answer-format", "decision_evidence",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(rag.search_document_context.call_count, 2)
            self.assertTrue(all(
                call.kwargs["answer_format"] == "decision_evidence"
                for call in rag.handle_paired_question.call_args_list))
            self.assertEqual(
                [(call.args[0], call.args[1]) for call in
                 rag.handle_paired_question.call_args_list],
                [("First?", searches["First?"]), ("Second?", searches["Second?"])]),
            cases = [json.loads(line) for line in (root / "out" / "cases.jsonl")
                     .read_text(encoding="utf-8").splitlines()]
            self.assertEqual([case["expected_decision"] for case in cases],
                             ["reject", "approve"])
            summary = json.loads((root / "out" / "summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(summary["answers_expected"], 4)
            self.assertEqual(summary["answers_present"], 4)
            self.assertEqual(summary["answer_rows_written"], 4)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["answer_format"], "decision_evidence")
            self.assertEqual(summary["cases"][0]["failure_stages"],
                             {"base": None, "adapter": None})
            answers = [json.loads(line) for line in (root / "out" / "answers.jsonl")
                       .read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(row["test_id"], row["version"]) for row in answers],
                             [("COV-001", "base"), ("COV-001", "adapter"),
                              ("COV-002", "base"), ("COV-002", "adapter")])
            self.assertEqual(answers[0]["raw_answer"],
                             "ANSWER_BASIS: DOCUMENTED\nbase answer SOURCE 1")
            self.assertEqual(answers[0]["display_answer"], answers[0]["answer"])
            self.assertEqual(answers[0]["answer"], "base answer SOURCE 1")
            self.assertEqual(answers[0]["answer_basis_status"], "recognized")
            self.assertFalse(answers[0]["pipeline_notice_added"])
            self.assertEqual(answers[0]["answer_format"], "decision_evidence")
            self.assertIsNone(answers[0]["failure_stage"])
            self.assertIsNone(cases[0]["outputs"]["base"]["failure_stage"])

    def test_frozen_cases_replay_exact_context_without_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, adapter, chroma, source = (root / name for name in
                                               ("model", "adapter", "chroma", "source"))
            for path in (model, adapter, chroma, source):
                path.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (chroma / "chroma.sqlite3").write_bytes(b"placeholder")
            questions = root / "questions.jsonl"
            question = {"id": "COV-001", "question": "Approve?",
                        "context_ids": ["PRD-1"], "expected_decision": "reject"}
            questions.write_text(json.dumps(question) + "\n", encoding="utf-8")
            context = "\nSOURCE 7\nFile: canon.md\nContent:\nDo not approve.\n"
            context_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
            source_case = {
                "case_number": 1, "test_id": "COV-001", "question": "Approve?",
                "expected_context_ids": ["PRD-1"],
                "prompt_context": context, "context_sha256": context_hash,
                "selected_passages": [{"source_number": 7,
                                       "source_file": "canon.md"}],
                "retrieval_confidence": {"confidence": "HIGH"},
                "expected_context": {"expected_ids": ["PRD-1"],
                                     "selected_expected_ids": ["PRD-1"]},
            }
            frozen_cases = source / "cases.jsonl"
            frozen_cases.write_text(json.dumps(source_case) + "\n", encoding="utf-8")
            source_summary = {
                "model": str(model.resolve()), "adapter": str(adapter.resolve()),
                "chroma_dir": str(chroma.resolve()), "collection": "sentra_docs",
                "max_input_tokens": 8192, "max_new_tokens": 512,
                "max_context_chars": 30000, "questions_requested": 1,
                "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
                "mode": "paired_generation",
            }
            (source / "summary.json").write_text(json.dumps(source_summary),
                                                 encoding="utf-8")
            collection = SimpleNamespace(
                count=lambda: 1,
                get=lambda **kwargs: ({"metadatas": [{"source_file": "canon.md"}]}
                                      if "limit" in kwargs else {"ids": ["PRD-1"]}),
            )
            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(return_value=collection)
            rag.search_document_context = Mock(side_effect=AssertionError(
                "Search must not run when passages are frozen"))
            def answer_pair(_question, search, _backend, **_kwargs):
                pair = good_pair("decision_evidence")
                pair["context_sha256"] = search["context_sha256"]
                pair["selected_passages"] = search["selected_passages"]
                return pair
            rag.handle_paired_question = Mock(side_effect=answer_pair)
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock(return_value=object())
            output = root / "out"
            arguments = ["--model", str(model), "--adapter", str(adapter),
                         "--chroma-dir", str(chroma), "--output-dir", str(output),
                         "--questions-jsonl", str(questions), "--expected-count", "1",
                         "--answer-format", "decision_evidence",
                         "--frozen-cases", str(frozen_cases)]
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                self.assertEqual(main(arguments), 0)
            rag.search_document_context.assert_not_called()
            self.assertEqual(rag.handle_paired_question.call_args.args[1]["context"],
                             context)
            saved = json.loads((output / "cases.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(saved["context_sha256"], context_hash)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["frozen_cases"], str(frozen_cases.resolve()))

            source_case["prompt_context"] = context + "changed"
            frozen_cases.write_text(json.dumps(source_case) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(arguments[:arguments.index("--output-dir") + 1]
                     + [str(root / "tampered")]
                     + arguments[arguments.index("--questions-jsonl"):])
            self.assertFalse((root / "tampered").exists())

    def test_resume_rebuilds_export_and_skips_completed_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, adapter, chroma = (root / name for name in
                                      ("model", "adapter", "chroma"))
            for path in (model, adapter, chroma):
                path.mkdir()
            (model / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (chroma / "chroma.sqlite3").write_bytes(b"placeholder")
            questions = root / "questions.jsonl"
            rows = [{"id": f"COV-{n:03d}", "question": f"Question {n}?",
                     "context_ids": [f"PRD-{n}"]} for n in range(1, 4)]
            questions.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                                 encoding="utf-8")
            collection = SimpleNamespace(
                count=lambda: 3,
                get=lambda **kwargs: ({"metadatas": [{"source_file": "corpus"}]}
                                      if "limit" in kwargs else
                                      {"ids": ["PRD-1", "PRD-2", "PRD-3"]}),
            )
            rag = ModuleType("rag_answer_mvp_trace")
            rag.ensure_runtime_dirs = Mock()
            rag.get_collection = Mock(return_value=collection)
            rag.search_document_context = Mock(side_effect=lambda question: {
                "retrieval_info": {"confidence": "HIGH"},
                "retrieved": [("text", {"chunk_id": "PRD-" + question.split()[1][0]},
                               0.1)],
                "selection_trace": {"selection_order": [1]},
                "selected_passages": [{"source_number": 1}],
                "context": "SOURCE 1\nContent: text",
                "context_sha256": "same-context",
            })
            rag.handle_paired_question = Mock(return_value=good_pair())
            backend = ModuleType("phi4_local_backend")
            backend.Phi4LocalBackend = Mock(return_value=object())
            output = root / "out"
            arguments = ["--model", str(model), "--adapter", str(adapter),
                         "--chroma-dir", str(chroma), "--output-dir", str(output),
                         "--questions-jsonl", str(questions), "--expected-count", "3"]
            with patch.dict(sys.modules, {"rag_answer_mvp_trace": rag,
                                          "phi4_local_backend": backend}):
                self.assertEqual(main(arguments), 0)
                saved_cases = (output / "cases.jsonl").read_text(
                    encoding="utf-8").splitlines()
                (output / "cases.jsonl").write_text(
                    "\n".join(saved_cases[:2]) + "\n", encoding="utf-8")
                (output / "answers.jsonl").write_text(
                    "partial export\n", encoding="utf-8")
                rag.search_document_context.reset_mock()
                with self.assertRaises(SystemExit) as changed_prompt:
                    main(arguments + ["--resume", "--answer-format",
                                      "decision_evidence"])
                self.assertEqual(changed_prompt.exception.code, 2)
                self.assertEqual(main(arguments + ["--resume"]), 0)
            self.assertEqual(rag.search_document_context.call_count, 1)
            self.assertEqual(rag.search_document_context.call_args.args[0],
                             "Question 3?")
            final_cases = (output / "cases.jsonl").read_text(
                encoding="utf-8").splitlines()
            final_answers = [json.loads(line) for line in
                             (output / "answers.jsonl").read_text(
                                 encoding="utf-8").splitlines()]
            self.assertEqual(len(final_cases), 3)
            self.assertEqual(len(final_answers), 6)
            self.assertEqual([row["test_id"] for row in final_answers],
                             ["COV-001", "COV-001", "COV-002", "COV-002",
                              "COV-003", "COV-003"])
            summary = json.loads((output / "summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(summary["completed"], 3)
            self.assertEqual(summary["answer_rows_written"], 6)
            self.assertIn("resumed_utc", summary)


if __name__ == "__main__":
    unittest.main()
