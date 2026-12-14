"""Generate comparable baseline/adapter answers for Phi-4 evaluation questions.

Corpus-backed prompts use the exact common.py renderer used during dataset
assembly. Expected decisions and review criteria are never model inputs.
Answer generation is not correctness scoring.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def load_common(path):
    if not path.is_file():
        raise FileNotFoundError(f"Training prompt renderer is missing: {path}")
    spec = importlib.util.spec_from_file_location("phi4_training_common", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load training prompt renderer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "eval_messages", None)) or not getattr(
            module, "SYSTEM_PROMPTS", None):
        raise ValueError(f"Renderer lacks eval_messages/SYSTEM_PROMPTS: {path}")
    return module


def load_corpus(path):
    corpus = {}
    for row in read_jsonl(path):
        chunk_id = row.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Corpus row has no chunk_id: {path}")
        if chunk_id in corpus:
            raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")
        corpus[chunk_id] = row
    if not corpus:
        raise ValueError(f"Empty corpus: {path}")
    return corpus


def training_system_prompt(path):
    if not path:
        return None
    systems = {
        message["content"]
        for row in read_jsonl(path)
        for message in row.get("messages", [])
        if message.get("role") == "system"
    }
    if len(systems) == 1:
        return systems.pop()
    if not systems:
        raise ValueError(f"No training system prompt in {path}")
    # Choosing one of several prompts arbitrarily would skew the comparison.
    return None


def valid_messages(messages, test_id):
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{test_id}: prompt messages must be a nonempty list")
    if any(not isinstance(message, dict) or message.get("role") not in
           {"system", "user", "assistant"} or not isinstance(
               message.get("content"), str) for message in messages):
        raise ValueError(f"{test_id}: invalid prompt message")
    if messages[-1]["role"] != "user":
        raise ValueError(f"{test_id}: final prompt message must be a user question")
    return messages


def valid_ids(row, key, test_id):
    values = row.get(key, [])
    if not isinstance(values, list) or any(not isinstance(value, str) or
                                            not value for value in values):
        raise ValueError(f"{test_id}: {key} must be a list of chunk IDs")
    if len(values) != len(set(values)):
        raise ValueError(f"{test_id}: {key} repeats a chunk ID")
    return values


def prompt_hash(messages):
    return hashlib.sha256(json.dumps(
        messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def normalized_question(text):
    # Rendered training rows put retrieved passages before the first question.
    return " ".join(text.rsplit("</retrieved_context>", 1)[-1].split()).casefold()


def check_exact_training_overlap(tests, paths):
    """Reject exact question leakage when train/validation files are available."""
    known = set()
    for path in paths:
        if not path:
            continue
        for row in read_jsonl(path):
            for message in row.get("messages", []):
                if message.get("role") == "user":
                    known.add(normalized_question(message["content"]))
    overlap = [test["test_id"] for test in tests
               if not test["in_sample"] and normalized_question(test["question"]) in known]
    if overlap:
        raise ValueError(f"Evaluation questions overlap train/validation: {overlap}")


def prepare_tests(raw_tests, common, corpus, legacy_system, evaluation_role):
    tests = []
    for index, row in enumerate(raw_tests, 1):
        test_id = row.get("test_id") or row.get("id") or f"TRAIN-{index:03d}"
        if row.get("test_id") and row.get("id") and row["test_id"] != row["id"]:
            raise ValueError(f"Row {index}: id and test_id disagree")
        if not isinstance(test_id, str) or not test_id.strip():
            raise ValueError(f"Row {index}: missing test ID")
        context_ids = valid_ids(row, "context_ids", test_id)
        distractor_ids = valid_ids(row, "distractor_ids", test_id)
        if set(context_ids) & set(distractor_ids):
            raise ValueError(f"{test_id}: context and distractor IDs overlap")
        supplied_ids = list(dict.fromkeys(context_ids + distractor_ids))

        if "messages" in row:
            conversation = row["messages"]
            if not isinstance(conversation, list) or not conversation or \
                    not isinstance(conversation[-1], dict) or \
                    conversation[-1].get("role") != "assistant":
                raise ValueError(f"{test_id}: conversation must end in an assistant answer")
            messages = valid_messages(conversation[:-1], test_id)
            question = messages[-1]["content"]
            reference_answer = conversation[-1].get("content")
            in_sample = row.get("in_sample", True)
        else:
            question = row.get("question")
            reference_answer = row.get("reference_answer")
            in_sample = row.get("in_sample", False)
            if "prompt_messages" in row:
                messages = valid_messages(row["prompt_messages"], test_id)
            elif ("context_ids" in row or "distractor_ids" in row or
                  "system_variant" in row):
                if common is None or corpus is None:
                    raise ValueError(f"{test_id}: corpus-backed question needs "
                                     "--common-script and --corpus (or --bundle-root)")
                variant = row.get("system_variant", 0)
                if variant is not None and (not isinstance(variant, int) or
                                            isinstance(variant, bool) or
                                            not 0 <= variant < len(common.SYSTEM_PROMPTS)):
                    raise ValueError(f"{test_id}: invalid system_variant {variant!r}")
                missing = set(supplied_ids) - set(corpus)
                if missing:
                    raise ValueError(f"{test_id}: missing corpus chunks {sorted(missing)}")
                messages = valid_messages(common.eval_messages(row, corpus), test_id)
            else:
                system = (common.system_prompt(0) if common is not None
                          else legacy_system)
                if system is None:
                    raise ValueError(f"{test_id}: no unambiguous system prompt; "
                                     "supply --common-script or one-prompt --train")
                messages = valid_messages([
                    {"role": "system", "content": system},
                    {"role": "user", "content": question}], test_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{test_id}: missing question")
        if not isinstance(in_sample, bool):
            raise ValueError(f"{test_id}: in_sample must be boolean")
        source_role = row.get("evaluation_role")
        if source_role is None and row.get("evaluation_set") == "fresh-candidate-not-training":
            source_role = "fresh_candidate"
        role = evaluation_role if evaluation_role != "unspecified" else (source_role or "unspecified")
        if role not in {"development_regression", "fresh_candidate",
                        "unspecified", "in_sample"}:
            raise ValueError(f"{test_id}: invalid evaluation_role {role!r}")
        if in_sample and role == "fresh_candidate":
            raise ValueError(f"{test_id}: training conversation cannot be a fresh candidate")
        tests.append({
            "test_id": test_id, "question": question,
            "prompt_messages": messages, "prompt_sha256": prompt_hash(messages),
            "context_ids": context_ids, "distractor_ids": distractor_ids,
            "supplied_chunk_ids": supplied_ids,
            "system_variant": row.get("system_variant"),
            "expected_decision": row.get("expected_decision"),
            "must_cover": row.get("must_cover"), "must_not": row.get("must_not"),
            "expected_behavior": row.get("expected_behavior"),
            "expected_evidence": row.get("expected_evidence"),
            "test_type": row.get("test_type", row.get("type")),
            "critical": row.get("critical"),
            "reference_answer": reference_answer,
            "target_review_status": row.get("review_status"),
            "evaluation_set": row.get("evaluation_set"),
            "evaluation_role": role, "in_sample": in_sample,
        })
    if not tests:
        raise ValueError("Test file is empty")
    ids = [test["test_id"] for test in tests]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate test IDs")
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Pinned local Phi-4 snapshot")
    parser.add_argument("--adapter", help="Saved PEFT adapter directory")
    parser.add_argument("--train", help="Legacy one-prompt training JSONL fallback")
    parser.add_argument("--validation", help="Optional validation JSONL for exact overlap check")
    parser.add_argument("--test", required=True,
                        help="Evaluation JSONL or conversation JSONL")
    parser.add_argument("--output", required=True, help="New output JSONL path")
    parser.add_argument("--bundle-root",
                        help="Bundle with scripts/common.py and corpus/chunks.jsonl")
    parser.add_argument("--common-script", help="Exact common.py used for training")
    parser.add_argument("--corpus", help="Corpus chunks.jsonl for context IDs")
    parser.add_argument("--evaluation-role", choices=("development_regression",
                        "fresh_candidate", "unspecified", "in_sample"),
                        default="unspecified", help="Status of this evaluation set")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Render prompts without loading a GPU model")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Optional trial count")
    parser.add_argument("--versions", nargs="+", choices=("baseline", "adapter"),
                        default=("baseline", "adapter"),
                        help="Versions to generate; default is both")
    args = parser.parse_args()
    if len(set(args.versions)) != len(args.versions):
        parser.error("Do not repeat a version")
    if args.max_new_tokens < 1 or args.limit < 0:
        parser.error("max-new-tokens must be positive and limit cannot be negative")
    if not args.prepare_only and not args.model:
        parser.error("--model is required for generation")
    if not args.prepare_only and "adapter" in args.versions and not args.adapter:
        parser.error("--adapter is required when generating adapter answers")

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    common_path = (Path(args.common_script) if args.common_script else
                   Path(args.bundle_root) / "scripts" / "common.py" if args.bundle_root else
                   Path(__file__).with_name("common.py"))
    common = load_common(common_path) if common_path.is_file() else None
    if args.common_script and common is None:
        raise FileNotFoundError(common_path)
    corpus_path = (Path(args.corpus) if args.corpus else
                   Path(args.bundle_root) / "corpus" / "chunks.jsonl" if args.bundle_root else
                   Path(common.CORPUS_PATH) if common else None)
    corpus = load_corpus(corpus_path) if corpus_path and corpus_path.is_file() else None
    if args.corpus and corpus is None:
        raise FileNotFoundError(corpus_path)
    if args.bundle_root and (common is None or corpus is None):
        raise FileNotFoundError(f"--bundle-root needs scripts/common.py and "
                                f"corpus/chunks.jsonl: {args.bundle_root}")
    raw_tests = read_jsonl(args.test)
    is_known_regression = (len(raw_tests) == 45 and
                           {"E-001", "E-FOCUS-004"} <=
                           {row.get("id", row.get("test_id")) for row in raw_tests})
    if is_known_regression and args.evaluation_role == "fresh_candidate":
        raise ValueError("The 45-question development regression set is not fresh")
    role = ("development_regression" if is_known_regression and
            args.evaluation_role == "unspecified" else args.evaluation_role)
    legacy_system = training_system_prompt(args.train) if args.train else None
    tests = prepare_tests(raw_tests, common, corpus, legacy_system, role)
    check_exact_training_overlap(tests, (args.train, args.validation))
    if args.limit:
        tests = tests[:args.limit]
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        with output.open("x", encoding="utf-8") as stream:
            for record in tests:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Prepared {len(tests)} exact prompts in {output}; no model loaded")
        return

    if "adapter" in args.versions and not Path(args.adapter).is_dir():
        raise FileNotFoundError(args.adapter)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id == tokenizer.unk_token_id:
        raise ValueError("Pinned tokenizer has no <|im_end|> token")
    stop_ids = sorted({token_id for token_id in
                       (tokenizer.eos_token_id, end_id) if token_id is not None})
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else end_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype,
                               bnb_4bit_use_double_quant=True)

    # Reuse the prepared prompt objects unchanged for both versions.
    for version in args.versions:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, quantization_config=quant,
            device_map={"": 0}, dtype=dtype)
        if version == "adapter":
            model = PeftModel.from_pretrained(model, args.adapter,
                                              is_trainable=False,
                                              local_files_only=True)
        model.eval()
        with output.open("a", encoding="utf-8") as stream:
            for index, record in enumerate(tests, 1):
                tokenized = tokenizer.apply_chat_template(
                    record["prompt_messages"], tokenize=True,
                    add_generation_prompt=True, return_tensors="pt").to("cuda")
                inputs = (tokenized["input_ids"] if hasattr(tokenized, "keys")
                          else tokenized)
                if inputs.ndim != 2:
                    raise ValueError(f"Expected 2D input IDs, got shape {inputs.shape}")
                with torch.inference_mode():
                    generated = model.generate(
                        inputs, max_new_tokens=args.max_new_tokens,
                        do_sample=False, eos_token_id=stop_ids,
                        pad_token_id=pad_id)
                new_tokens = generated[0, inputs.shape[-1]:]
                answer = tokenizer.decode(new_tokens,
                                          skip_special_tokens=True).strip()
                generated_tokens = int(new_tokens.shape[-1])
                ended_with_stop = bool(generated_tokens and
                                       int(new_tokens[-1]) in stop_ids)
                # Expected fields exist in record, but are never passed to generate.
                result = {**record,
                          "version": version, "answer": answer,
                          "input_tokens": int(inputs.shape[-1]),
                          "max_new_tokens": args.max_new_tokens,
                          "generated_tokens": generated_tokens,
                          "reached_token_limit": generated_tokens >= args.max_new_tokens,
                          "ended_with_stop_token": ended_with_stop,
                          "review_status": "PENDING_HUMAN_REVIEW"}
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{version}: {index}/{len(tests)} {record['test_id']}",
                      flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Saved {len(tests) * len(args.versions)} answers to {output}")


if __name__ == "__main__":
    main()
