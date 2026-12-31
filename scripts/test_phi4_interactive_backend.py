"""Offline checks for the interactive base/adapter model switch."""

import importlib.util
import hashlib
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scripts.phi4_local_backend import Phi4LocalBackend


class FakeTensor:
    ndim = 2

    def __init__(self, length):
        self.shape = (1, length)

    def to(self, device):
        assert device == "cuda"
        return self


class FakeTokenizer:
    eos_token_id = 1
    unk_token_id = 0

    def __init__(self, length=3):
        self.length = length
        self.messages = None

    def apply_chat_template(self, messages, **_kwargs):
        self.messages = messages
        return FakeTensor(self.length)

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 2

    def decode(self, tokens, **_kwargs):
        assert tokens == [21, 22]
        return "Adapter test answer"


class FakeOutput:
    def __init__(self, input_length):
        self.shape = (1, input_length + 2)

    def __getitem__(self, index):
        assert isinstance(index, tuple)
        return [21, 22]


class FakeModel:
    def __init__(self):
        self.disabled = False
        self.calls = []

    def eval(self):
        return self

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def generate(self, inputs, **kwargs):
        self.calls.append({"disabled": self.disabled, "kwargs": kwargs})
        return FakeOutput(inputs.shape[-1])


class BackendTests(unittest.TestCase):
    def test_lazy_loads_pinned_base_and_adapter_from_local_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model"
            adapter_path = root / "adapter"
            model_path.mkdir()
            adapter_path.mkdir()
            (model_path / "tokenizer.json").write_text("{}", encoding="utf-8")
            (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            backend = Phi4LocalBackend(model_path, adapter_path)
            base = FakeModel()
            adapted = FakeModel()
            tokenizer_loader = Mock(return_value=FakeTokenizer())
            base_loader = Mock(return_value=base)
            adapter_loader = Mock(return_value=adapted)
            transformers = ModuleType("transformers")
            transformers.AutoTokenizer = SimpleNamespace(from_pretrained=tokenizer_loader)
            transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=base_loader)
            transformers.BitsAndBytesConfig = lambda **kwargs: kwargs
            torch = ModuleType("torch")
            torch.cuda = SimpleNamespace(is_available=lambda: True,
                                         is_bf16_supported=lambda: True)
            torch.bfloat16 = "bfloat16"
            torch.float16 = "float16"
            torch.inference_mode = nullcontext
            peft = ModuleType("peft")
            peft.PeftModel = SimpleNamespace(from_pretrained=adapter_loader)
            with patch.dict(sys.modules, {"transformers": transformers,
                                          "torch": torch, "peft": peft}):
                backend.generate("prompt", "base")
                backend.generate("prompt", "adapter")
                backend.generate("prompt", "base")
            tokenizer_loader.assert_called_once_with(str(model_path), local_files_only=True)
            self.assertEqual(base_loader.call_count, 1)
            self.assertEqual(base_loader.call_args.kwargs["device_map"], {"": 0})
            adapter_loader.assert_called_once_with(
                base, str(adapter_path), is_trainable=False, local_files_only=True)
            self.assertEqual(len(base.calls), 1)
            self.assertEqual([call["disabled"] for call in adapted.calls], [False, True])

    def test_adapter_then_base_uses_one_loaded_model_and_disables_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter_path = Path(directory)
            (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            backend = Phi4LocalBackend(None, adapter_path)
            backend._tokenizer = FakeTokenizer()
            backend._base_model = FakeModel()
            backend._torch = SimpleNamespace(inference_mode=nullcontext)
            backend._stop_ids = [1, 2]
            backend._end_id = 2
            adapted = FakeModel()
            loader = Mock(return_value=adapted)
            fake_peft = ModuleType("peft")
            fake_peft.PeftModel = SimpleNamespace(from_pretrained=loader)
            with patch.dict(sys.modules, {"peft": fake_peft}):
                adapter_answer = backend.generate("same prompt", "adapter")
                base_answer = backend.generate("same prompt", "base")
                backend.generate("same prompt", "adapter")
            self.assertEqual(loader.call_count, 1)
            self.assertEqual([call["disabled"] for call in adapted.calls],
                             [False, True, False])
            self.assertEqual(adapter_answer["model_mode"], "adapter")
            self.assertEqual(base_answer["model_mode"], "base")
            self.assertIsNone(base_answer["adapter_path"])
            self.assertEqual(adapter_answer["generated_tokens"], 2)
            self.assertEqual(backend._tokenizer.messages,
                             [{"role": "user", "content": "same prompt"}])

    def test_input_limit_rejects_before_loading_gpu_model(self):
        backend = Phi4LocalBackend(None, None, max_input_tokens=2)
        backend._tokenizer = FakeTokenizer(length=3)
        backend._load_base = Mock()
        with self.assertRaisesRegex(ValueError, "above the 2-token input limit"):
            backend.generate("question", "base")
        backend._load_base.assert_not_called()

    def test_adapter_requires_saved_configuration(self):
        backend = Phi4LocalBackend(None, None)
        with self.assertRaisesRegex(FileNotFoundError, "--phi4-adapter"):
            backend.generate("question", "adapter")


def load_console_with_stubs():
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    chromadb = ModuleType("chromadb")
    ollama = ModuleType("ollama")
    ollama.chat = Mock(side_effect=AssertionError("Ollama must not answer Phi-4 modes"))
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = lambda *_args, **_kwargs: object()
    source = scripts_dir / "rag_answer_mvp_trace.py"
    spec = importlib.util.spec_from_file_location("test_rag_answer_mvp_trace", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"chromadb": chromadb, "ollama": ollama,
                                  "sentence_transformers": sentence_transformers}):
        spec.loader.exec_module(module)
    return module


def load_classified_console_with_stubs():
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    stubs = {}
    gap = ModuleType("evidence_gap")
    gap.finish = lambda *_args, **_kwargs: {}
    gap.notice = lambda *_args, **_kwargs: ""
    gap.precheck = lambda *_args, **_kwargs: {}
    stubs["evidence_gap"] = gap
    notice = ModuleType("evidence_notice")
    notice.add_notice = lambda answer, *_args, **_kwargs: (answer, "GENERAL", "")
    stubs["evidence_notice"] = notice
    request = ModuleType("evidence_request_report")
    request.render_evidence_request = lambda *_args: None
    stubs["evidence_request_report"] = request
    runtime = ModuleType("qclass_phi4_runtime")
    runtime.answer_one = Mock(return_value={"status": "ANSWERED", "answer": "OK",
                                            "answer_basis": "GENERAL"})
    runtime.cited_sources = lambda *_args: []
    runtime.extract_record = Mock()
    runtime.read_rows = Mock()
    runtime.validate_input = Mock()
    stubs["qclass_phi4_runtime"] = runtime
    source = scripts_dir / "qclass_phi4_interactive.py"
    spec = importlib.util.spec_from_file_location("test_qclass_phi4_interactive", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.console = load_console_with_stubs()

    def test_adapter_answer_uses_backend_and_records_model_mode(self):
        class StubBackend:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, mode, max_new_tokens=None):
                self.calls.append((prompt, mode, max_new_tokens))
                return {"answer": "ANSWER_BASIS: DOCUMENTED\nSupported answer.",
                        "model_backend": "transformers_peft", "model_mode": mode,
                        "generated_tokens": 10}

        backend = StubBackend()
        info = {}
        answer = self.console.ask_local_llm(
            "What is the rule?", "SOURCE 1: Rule text", include_memory=False,
            generation_info=info, phi4_mode="adapter", phi4_backend=backend)
        self.assertEqual(backend.calls[0][1], "adapter")
        self.assertIn("SOURCE 1: Rule text", backend.calls[0][0])
        self.assertIn("What is the rule?", backend.calls[0][0])
        self.assertEqual(info["model_mode"], "adapter")
        self.assertEqual(info["answer_basis"], "DOCUMENTED")
        self.assertEqual(info["answer_basis_status"], "recognized")
        self.assertEqual(info["raw_answer"],
                         "ANSWER_BASIS: DOCUMENTED\nSupported answer.")
        self.assertEqual(info["display_answer"], answer)
        self.assertFalse(info["pipeline_notice_added"])
        self.assertIn("Supported answer.", answer)

    def test_decision_evidence_prompt_keeps_reasoning_and_sources_in_scope(self):
        prompt = self.console.build_local_prompt(
            "Approve this change?", "SOURCE 1: A breaking change needs a new version.",
            include_memory=False, answer_format="decision_evidence")
        self.assertIn("Decision: Approve, Reject, Conditional, or Insufficient information", prompt)
        self.assertIn("Keep the answer-basis label and the decision separate", prompt)
        self.assertIn("Never write Approve, Reject, or Conditional as an ANSWER_BASIS value", prompt)
        self.assertIn("begin the visible answer after that first line", prompt)
        self.assertIn("condition that would change the decision", prompt)
        self.assertIn("which facts and rules lead to that decision", prompt)
        self.assertIn("SOURCE number citations immediately beside", prompt)
        self.assertIn("Next action:", prompt)
        self.assertTrue(prompt.rstrip().endswith(
            "Begin with the required ANSWER_BASIS line, then answer directly."))
        self.assertNotIn("expected_decision", prompt)
        self.assertNotIn("must_cover", prompt)
        legacy = self.console.build_local_prompt(
            "Approve this change?", "SOURCE 1: A breaking change needs a new version.",
            include_memory=False)
        self.assertTrue(legacy.rstrip().endswith(
            "Begin with the required ANSWER_BASIS line, then answer directly."))
        self.assertIn("Do not choose INSUFFICIENT merely because the example", legacy)
        self.assertIn("give the supported decision with its citation", legacy)
        self.assertIn("A bare [passage-id]", legacy)
        self.assertNotEqual(prompt, legacy)

    def test_basis_only_output_does_not_claim_a_pipeline_notice(self):
        answer, basis = self.console.format_answer_basis("ANSWER_BASIS: GENERAL\n")
        trace = self.console.answer_format_trace(
            "ANSWER_BASIS: GENERAL\n", answer, basis)
        self.assertEqual(answer, "")
        self.assertEqual(trace["answer_basis_status"], "recognized")
        self.assertFalse(trace["pipeline_notice_added"])

    def test_decision_in_basis_slot_is_traced_without_changing_answer(self):
        raw = "ANSWER_BASIS: REJECT\nThe proposal breaks the rule [PRD-2.4]."
        answer, basis = self.console.format_answer_basis(raw)
        trace = self.console.answer_format_trace(raw, answer, basis)
        self.assertEqual(basis, "UNCLASSIFIED")
        self.assertIn("The proposal breaks the rule", answer)
        self.assertEqual(trace["answer_basis_status"], "invalid_value")
        self.assertEqual(trace["answer_basis_marker_value"], "REJECT")
        self.assertEqual(trace["decision_label"], "REJECT")
        self.assertTrue(trace["answer_basis_marker_present"])
        self.assertFalse(trace["possible_basis_content_conflict"])

    def test_insufficient_with_explicit_decision_is_diagnostic_only(self):
        raw = "ANSWER_BASIS: INSUFFICIENT\nReject the proposal [PRD-2.4]."
        answer, basis = self.console.format_answer_basis(raw)
        trace = self.console.answer_format_trace(raw, answer, basis)
        self.assertEqual(basis, "INSUFFICIENT")
        self.assertEqual(trace["decision_label"], "REJECT")
        self.assertTrue(trace["possible_basis_content_conflict"])
        self.assertIn("Reject the proposal", answer)

        ordinary = "ANSWER_BASIS: INSUFFICIENT\nThe required rule is absent."
        answer, basis = self.console.format_answer_basis(ordinary)
        trace = self.console.answer_format_trace(ordinary, answer, basis)
        self.assertIsNone(trace["decision_label"])
        self.assertFalse(trace["possible_basis_content_conflict"])

        documented = "ANSWER_BASIS: DOCUMENTED\nDecision: Reject\nRule [PRD-2.4]."
        answer, basis = self.console.format_answer_basis(documented)
        trace = self.console.answer_format_trace(documented, answer, basis)
        self.assertEqual(trace["decision_label"], "REJECT")
        self.assertFalse(trace["possible_basis_content_conflict"])

    def test_selected_adapter_mode_does_not_auto_route_to_openai(self):
        console = self.console
        backend = object()
        def local_answer(*_args, **kwargs):
            kwargs["generation_info"].update(
                model_backend="transformers_peft", model_mode="adapter",
                model_path="snapshot", adapter_path="saved_adapter")
            return "Adapter answer"

        with patch.object(console, "classify_intent", return_value={"intent": "complex"}), \
             patch.object(console, "retrieve_chunks", return_value=[]), \
             patch.object(console, "evaluate_retrieval",
                          return_value={"should_escalate": True, "confidence": "LOW",
                                        "best_distance": None, "reason": "no hit"}), \
             patch.object(console, "build_context", return_value=""), \
             patch.object(console, "ask_local_llm", side_effect=local_answer) as local, \
             patch.object(console, "ask_openai_fallback") as openai, \
             patch.object(console, "print_sources"), \
             patch.object(console, "update_session_memory"), \
             patch.object(console, "write_audit_log") as audit:
            console.handle_question("A question", model_mode="adapter",
                                    phi4_backend=backend)
        local.assert_called_once()
        self.assertEqual(local.call_args.kwargs["phi4_mode"], "adapter")
        self.assertIs(local.call_args.kwargs["phi4_backend"], backend)
        openai.assert_not_called()
        self.assertEqual(audit.call_args.args[0]["model_mode"], "adapter")
        self.assertEqual(audit.call_args.args[0]["adapter_path"], "saved_adapter")

    def test_one_search_supplies_identical_passages_and_prompt_to_both_models(self):
        console = self.console
        rows = [
            ("The governing rule is explicit.",
             {"source_file": "docs/rule.md", "section": "1"}, 0.4),
            ("Unrelated passage. " + "x" * 1000,
             {"source_file": "docs/other.md", "section": "2"}, 1.4),
        ]

        class StubBackend:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, mode):
                self.calls.append((prompt, mode))
                source = 1 if mode == "base" else 2
                raw = (f"ANSWER_BASIS: DOCUMENTED\n{mode} answer SOURCE {source}"
                       if mode == "base" else f"{mode} answer SOURCE {source}")
                return {"answer": raw,
                        "model_mode": mode, "model_backend": "transformers_peft",
                        "input_tokens": 100, "generated_tokens": 10,
                        "reached_token_limit": mode == "adapter"}

        backend = StubBackend()
        with patch.object(console, "USE_QCLASS_LOCAL", False), \
             patch.object(console, "USE_QCLASS_API", False), \
             patch.object(console, "MAX_CONTEXT_CHARS", 200), \
             patch.object(console, "retrieve_chunks", return_value=rows) as retrieve, \
             patch.object(console, "write_audit_log") as audit, \
             patch.object(console, "update_session_memory") as memory:
            result = console.handle_question("What is the governing rule?",
                                             model_mode="compare",
                                             phi4_backend=backend)
            expected_context = console.build_context(
                rows, question="What is the governing rule?")
        retrieve.assert_called_once_with("What is the governing rule?")
        self.assertEqual([mode for _, mode in backend.calls], ["base", "adapter"])
        self.assertEqual(backend.calls[0][0], backend.calls[1][0])
        self.assertIn("The governing rule is explicit.", backend.calls[0][0])
        self.assertEqual(len(result["selected_passages"]), 1)
        self.assertEqual(result["selected_passages"][0]["source_number"], 1)
        self.assertNotIn("Unrelated passage.", backend.calls[0][0])
        self.assertEqual(result["prompt_sha256"], hashlib.sha256(
            backend.calls[0][0].encode("utf-8")).hexdigest())
        self.assertTrue(result["comparison_complete"])
        memory.assert_not_called()
        logged = audit.call_args.args[0]
        self.assertEqual(logged["event"], "phi4_paired_comparison")
        self.assertEqual(logged["prompt_sha256"], result["prompt_sha256"])
        self.assertEqual(logged["outputs"]["base"]["prompt_sha256"],
                         logged["outputs"]["adapter"]["prompt_sha256"])
        self.assertEqual(logged["prompt_context"], expected_context)
        self.assertEqual(logged["outputs"]["base"]["answer_checks"]["flags"], [])
        self.assertEqual(set(logged["outputs"]["adapter"]["answer_checks"]["flags"]),
                         {"possible_cutoff", "citation_not_in_supplied_passages"})
        adapter_output = logged["outputs"]["adapter"]
        self.assertEqual(adapter_output["raw_answer"], "adapter answer SOURCE 2")
        self.assertEqual(adapter_output["answer_basis_status"], "missing_marker")
        self.assertFalse(adapter_output["answer_basis_marker_present"])
        self.assertTrue(adapter_output["pipeline_notice_added"])
        self.assertTrue(adapter_output["answer"].startswith("Evidence note"))
        self.assertEqual(adapter_output["display_answer"], adapter_output["answer"])

    def test_single_model_search_records_selected_passages(self):
        console = self.console
        rows = [
            ("Rule text.", {"source_file": "docs/rule.md"}, 0.4),
            ("Duplicate text.", {"source_file": "docs/other.md"}, 0.5),
        ]
        with patch.object(console, "retrieve_chunks", return_value=rows) as retrieve:
            snapshot = console.search_document_context("Rule?")
        retrieve.assert_called_once_with("Rule?")
        self.assertEqual(snapshot["context_sha256"], hashlib.sha256(
            snapshot["context"].encode("utf-8")).hexdigest())
        self.assertEqual([p["source_number"] for p in snapshot["selected_passages"]],
                         snapshot["selection_trace"]["selection_order"])

    def test_paired_run_suppresses_documented_draft_without_citation(self):
        class StubBackend:
            def generate(self, _prompt, mode):
                return {"answer": "ANSWER_BASIS: DOCUMENTED\nReject the change.",
                        "model_mode": mode, "reached_token_limit": False}

        search = {
            "context": "SOURCE 1: A breaking change needs a new version.",
            "context_sha256": "shared-context",
            "selected_passages": [{"source_number": 1,
                                   "source_file": "docs/contract.md",
                                   "location": "section 2"}],
            "retrieval_backend": "frozen_chroma",
            "retrieval_info": {"confidence": "HIGH"},
        }
        with patch.object(self.console, "write_audit_log"):
            pair = self.console.handle_paired_question(
                "Approve a breaking API change?", search, StubBackend())
        for mode in ("base", "adapter"):
            output = pair["outputs"][mode]
            self.assertEqual(output["model_answer_basis"], "DOCUMENTED")
            self.assertEqual(output["answer_basis"], "INSUFFICIENT")
            self.assertEqual(output["abstention_reason"], "failed_post_grounding")
            self.assertTrue(output["citation_retry"]["attempted"])
            self.assertFalse(output["citation_retry"]["accepted"])
            self.assertEqual(output["answer_checks"]["flags"], [])
            self.assertEqual(output["answer_checks"]["claim_support"],
                             "not_checked")

    def test_basis_conflict_retry_accepts_only_a_checked_answer(self):
        initial = "ANSWER_BASIS: INSUFFICIENT\nReject this breaking API change."
        revised = ("ANSWER_BASIS: DOCUMENTED\nDecision: Reject. A breaking API "
                   "change requires a new version and approval [ID: PRD-2.4].")

        class StubBackend:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, mode):
                self.calls.append((prompt, mode))
                raw = (initial if mode == "adapter" and len(self.calls) == 2
                       else revised)
                return {"answer": raw, "model_mode": mode,
                        "reached_token_limit": False}

        context = ("SOURCE 1 [ID: PRD-2.4] | Canon | 2.4\nContent:\n"
                   "Breaking API changes require a new version and approval.\n")
        search = {
            "context": context,
            "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
            "selected_passages": [{"source_number": 1, "parent_id": "PRD-2.4",
                                   "source_file": "docs/contract.md", "location": "2.4"}],
            "retrieval_backend": "frozen_chroma",
            "retrieval_info": {"confidence": "HIGH"},
        }
        backend = StubBackend()
        with patch.object(self.console, "write_audit_log"):
            pair = self.console.handle_paired_question(
                "Approve a breaking API change?", search, backend,
                answer_format="decision_evidence", basis_conflict_retry=True)
        self.assertEqual([mode for _, mode in backend.calls],
                         ["base", "adapter", "adapter"])
        adapter = pair["outputs"]["adapter"]
        self.assertTrue(adapter["basis_retry"]["attempted"])
        self.assertTrue(adapter["basis_retry"]["accepted"])
        self.assertEqual(adapter["basis_retry"]["initial_raw_answer"], initial)
        self.assertEqual(adapter["raw_answer"], revised)
        self.assertEqual(adapter["answer_basis"], "DOCUMENTED")
        self.assertTrue(adapter["citation_verified"])
        self.assertEqual(adapter["answer_checks"]["flags"], [])
        self.assertEqual(adapter["prompt_sha256"], pair["prompt_sha256"])
        self.assertNotEqual(adapter["effective_generation_prompt_sha256"],
                            pair["prompt_sha256"])
        self.assertFalse(pair["outputs"]["base"]["basis_retry"]["attempted"])
        default_backend = StubBackend()
        with patch.object(self.console, "write_audit_log"):
            default_pair = self.console.handle_paired_question(
                "Approve a breaking API change?", search, default_backend,
                answer_format="decision_evidence")
        self.assertEqual(len(default_backend.calls), 2)
        self.assertFalse(default_pair["outputs"]["adapter"]["basis_retry"]["attempted"])
        self.assertEqual(default_pair["outputs"]["adapter"]["answer_basis"],
                         "INSUFFICIENT")

    def test_basis_conflict_retry_keeps_original_if_retry_fails_grounding(self):
        initial = "ANSWER_BASIS: INSUFFICIENT\nReject this breaking API change."
        valid = ("ANSWER_BASIS: DOCUMENTED\nDecision: Reject. A breaking API "
                 "change requires a new version and approval [ID: PRD-2.4].")
        invalid = ("ANSWER_BASIS: DOCUMENTED\nReject this breaking API change "
                   "[ID: PRD-UNKNOWN].")

        class StubBackend:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, mode):
                self.calls.append((prompt, mode))
                raw = (initial if mode == "adapter" and len(self.calls) == 2
                       else invalid if mode == "adapter" else valid)
                return {"answer": raw, "model_mode": mode,
                        "reached_token_limit": False}

        context = ("SOURCE 1 [ID: PRD-2.4] | Canon | 2.4\nContent:\n"
                   "Breaking API changes require a new version and approval.\n")
        search = {
            "context": context,
            "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
            "selected_passages": [{"source_number": 1, "parent_id": "PRD-2.4",
                                   "source_file": "docs/contract.md", "location": "2.4"}],
            "retrieval_backend": "frozen_chroma",
            "retrieval_info": {"confidence": "HIGH"},
        }
        backend = StubBackend()
        with patch.object(self.console, "write_audit_log"):
            pair = self.console.handle_paired_question(
                "Approve a breaking API change?", search, backend,
                answer_format="decision_evidence", basis_conflict_retry=True)
        adapter = pair["outputs"]["adapter"]
        self.assertEqual(adapter["raw_answer"], initial)
        self.assertEqual(adapter["answer_basis"], "INSUFFICIENT")
        self.assertEqual(adapter["abstention_reason"], "model_evidence_gap")
        self.assertFalse(adapter["basis_retry"]["accepted"])
        self.assertEqual(adapter["basis_retry"]["retry_abstention_reason"],
                         "failed_post_grounding")
        self.assertEqual(adapter["effective_generation_prompt_sha256"],
                         pair["prompt_sha256"])

    def test_missing_single_model_answer_is_flagged_and_not_saved_to_memory(self):
        console = self.console

        def blank_answer(*_args, **kwargs):
            kwargs["generation_info"].update(
                raw_answer="ANSWER_BASIS: DOCUMENTED\n",
                reached_token_limit=False, model_mode="base")
            return ""

        with patch.object(console, "USE_QCLASS_LOCAL", False), \
             patch.object(console, "USE_QCLASS_API", False), \
             patch.object(console, "retrieve_chunks", return_value=[]), \
             patch.object(console, "ask_local_llm", side_effect=blank_answer), \
             patch.object(console, "print_sources"), \
             patch.object(console, "write_audit_log") as audit, \
             patch.object(console, "update_session_memory") as memory:
            console.handle_question("What is the rule?", model_mode="base",
                                    phi4_backend=object())
        checks = audit.call_args.args[0]["answer_checks"]
        self.assertIn("missing_answer", checks["flags"])
        memory.assert_not_called()

    def test_console_commands_select_base_and_adapter(self):
        console = self.console
        with patch.object(console, "ensure_runtime_dirs"), \
             patch.object(console, "handle_question") as handle, \
             patch("builtins.input", side_effect=[
                 "/base first question", "/adapter second question",
                 "/compare third question", "fourth question", "quit"]):
            console.main(["--phi4-mode", "adapter", "--phi4-model", "snapshot",
                          "--phi4-adapter", "saved_adapter",
                          "--answer-format", "decision_evidence"])
        self.assertEqual([call.kwargs["model_mode"] for call in handle.call_args_list],
                         ["base", "adapter", "compare", "adapter"])
        self.assertEqual([call.args[0] for call in handle.call_args_list],
                         ["first question", "second question",
                          "third question", "fourth question"])
        backend = handle.call_args_list[0].kwargs["phi4_backend"]
        self.assertTrue(all(call.kwargs["phi4_backend"] is backend
                            for call in handle.call_args_list))
        self.assertTrue(all(call.kwargs["answer_format"] == "decision_evidence"
                            for call in handle.call_args_list))

    def test_adapter_default_requires_paths(self):
        with self.assertRaises(SystemExit) as captured:
            self.console.main(["--phi4-mode", "adapter"])
        self.assertEqual(captured.exception.code, 2)


class ClassifiedConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.console = load_classified_console_with_stubs()

    def test_classified_output_checks_selected_sources_and_part_cutoffs(self):
        result = {
            "status": "ANSWERED", "answer": "Part answer SOURCE 4.",
            "retrieved_context_sources": [{"rank": 1}],
            "part_generation": [{"answer": "Part answer SOURCE 4.",
                                 "generation_info": {
                                     "raw_answer": "Part answer SOURCE 4.",
                                     "reached_token_limit": True}}],
        }
        self.console.attach_answer_checks(result)
        checks = result["answer_checks"]
        self.assertEqual(checks["not_supplied_source_numbers"], [4])
        self.assertEqual(set(checks["flags"]),
                         {"possible_cutoff", "citation_not_in_supplied_passages"})

    def test_classified_error_is_flagged_as_missing_answer(self):
        result = {"status": "ERROR", "answer": "RuntimeError: model unavailable"}
        self.console.attach_answer_checks(result)
        self.assertEqual(set(result["answer_checks"]["flags"]),
                         {"missing_answer", "answer_generation_error"})

    def test_one_question_runner_passes_adapter_mode_to_both_answer_paths(self):
        console = self.console
        with tempfile.TemporaryDirectory() as directory:
            args = ["qclass_phi4_interactive.py", "--phi4-mode", "adapter",
                    "--phi4-model", "snapshot", "--phi4-adapter", "saved_adapter",
                    "--output-dir", directory]
            with patch.object(sys, "argv", args), \
                 patch("builtins.input", return_value="A question"), \
                 patch.object(console, "saved_classification", return_value=None), \
                 patch.object(console, "answer_typed_question",
                              return_value={"status": "ANSWERED", "answer": "OK",
                                            "answer_basis": "GENERAL"}) as typed:
                self.assertEqual(console.main(), 0)
            self.assertEqual(typed.call_args.kwargs["phi4_mode"], "adapter")
            self.assertIsInstance(typed.call_args.kwargs["phi4_backend"],
                                  console.Phi4LocalBackend)

        with tempfile.TemporaryDirectory() as directory:
            args[-1] = directory
            with patch.object(sys, "argv", args), \
                 patch("builtins.input", return_value="A question"), \
                 patch.object(console, "saved_classification",
                              return_value={"classification": {}}):
                self.assertEqual(console.main(), 0)
            self.assertEqual(console.answer_one.call_args.kwargs["phi4_mode"], "adapter")
            self.assertIsInstance(console.answer_one.call_args.kwargs["phi4_backend"],
                                  console.Phi4LocalBackend)


if __name__ == "__main__":
    unittest.main()
