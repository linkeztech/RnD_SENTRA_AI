"""Small, isolated Phi-4 QLoRA pilot for conversational JSONL data."""

import argparse
import inspect
import json
from pathlib import Path


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{number}: missing messages")
            if any(not isinstance(m, dict) or m.get("role") not in
                   {"system", "user", "assistant"} or
                   not isinstance(m.get("content"), str) for m in messages):
                raise ValueError(f"{path}:{number}: invalid message")
            if not any(m["role"] == "assistant" for m in messages):
                raise ValueError(f"{path}:{number}: no assistant response")
            rows.append(messages)
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    return rows


def encode(messages, tokenizer, max_length):
    # This is Phi-4's published chat format. Check it against the pinned tokenizer.
    chunks, spans, cursor = [], [], 0
    for message in messages:
        prefix = f"<|im_start|>{message['role']}<|im_sep|>"
        content = message["content"]
        chunks.extend((prefix, content, "<|im_end|>"))
        start = cursor + len(prefix)
        if message["role"] == "assistant":
            # Teach the model to end its answer as well as produce its text.
            spans.append((start, start + len(content) + len("<|im_end|>")))
        cursor += len(prefix) + len(content) + len("<|im_end|>")
    rendered = "".join(chunks)
    canonical = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=False)
    if rendered != canonical:
        raise ValueError("Pinned tokenizer chat template differs from Phi-4 format")
    encoded = tokenizer(rendered, add_special_tokens=False,
                        return_offsets_mapping=True, truncation=False)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) > max_length:
        raise ValueError(f"Conversation has {len(ids)} tokens; limit is {max_length}")
    # A token crossing an assistant boundary makes masking ambiguous: fail closed.
    labels = []
    for token_id, (start, end) in zip(ids, offsets):
        inside = any(start >= left and end <= right and end > start
                     for left, right in spans)
        crosses = any(start < right and end > left and not inside
                      for left, right in spans)
        if crosses:
            raise ValueError("Token crosses assistant-content boundary")
        labels.append(token_id if inside else -100)
    if not any(value != -100 for value in labels):
        raise ValueError("No assistant tokens were labelled")
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id == tokenizer.unk_token_id or \
            end_id not in [value for value in labels if value != -100]:
        raise ValueError("Assistant end-of-turn token is not labelled")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": labels}


class Examples:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def collate(batch, pad_id):
    import torch
    width = max(len(item["input_ids"]) for item in batch)
    return {key: torch.tensor([item[key] + [pad] *
                                (width - len(item[key])) for item in batch])
            for key, pad in (("input_ids", pad_id),
                             ("attention_mask", 0), ("labels", -100))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Pinned local HF snapshot")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Positive value for a smoke test")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="0 disables early stopping; positive value counts epochs")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None,
                        help="Complete checkpoint directory from this output run")
    args = parser.parse_args()
    if args.epochs <= 0 or args.learning_rate <= 0 or \
            args.gradient_accumulation_steps < 1 or args.lora_r < 1 or \
            args.lora_alpha < 1 or not 0 <= args.lora_dropout < 1 or \
            args.early_stopping_patience < 0 or args.max_length < 1:
        parser.error("Invalid training parameter value")

    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve()
        if checkpoint.parent != Path(args.output).resolve():
            parser.error("Resume checkpoint must be directly inside --output")
        for name in ("adapter_config.json", "adapter_model.safetensors",
                     "trainer_state.json", "optimizer.pt", "scheduler.pt",
                     "rng_state.pth", "training_args.bin"):
            if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
                parser.error(f"Missing or empty checkpoint file: {checkpoint / name}")
        config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
        for key, value in (("r", args.lora_r), ("lora_alpha", args.lora_alpha),
                           ("lora_dropout", args.lora_dropout)):
            if config.get(key) != value:
                parser.error(f"Checkpoint {key}={config.get(key)} differs from requested {value}")
        state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        if state.get("epoch", 0) >= args.epochs and args.max_steps <= 0:
            parser.error("Checkpoint already reached the requested total epochs")
        if (Path(args.output) / "training_results.json").exists():
            parser.error("This run already has final training results; refusing to overwrite")
        print(f"Resume checkpoint verified: {checkpoint}; saved step {state['global_step']}", flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                               use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer is required for offset-based labels")
    train = [encode(row, tokenizer, args.max_length) for row in read_rows(args.train)]
    validation = [encode(row, tokenizer, args.max_length)
                  for row in read_rows(args.validation)]
    print(f"Verified assistant-only labels: {len(train)} train, "
          f"{len(validation)} validation; max train tokens "
          f"{max(len(x['input_ids']) for x in train)}", flush=True)
    if args.check_only:
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True,
                               bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, quantization_config=quant,
        device_map={"": 0}, dtype=dtype)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model,
                                            use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
        raise ValueError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    kwargs = dict(output_dir=str(output), per_device_train_batch_size=1,
                  per_device_eval_batch_size=1,
                  gradient_accumulation_steps=args.gradient_accumulation_steps,
                  num_train_epochs=args.epochs,
                  learning_rate=args.learning_rate, logging_steps=1,
                  save_strategy="epoch", load_best_model_at_end=True,
                  metric_for_best_model="eval_loss", greater_is_better=False,
                  report_to="none", bf16=dtype == torch.bfloat16,
                  fp16=dtype == torch.float16, gradient_checkpointing=True,
                  seed=42)
    if args.max_steps > 0:
        kwargs["max_steps"] = args.max_steps
    eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(
        TrainingArguments).parameters else "evaluation_strategy"
    kwargs[eval_key] = "epoch"
    callbacks = ([EarlyStoppingCallback(
        early_stopping_patience=args.early_stopping_patience)]
        if args.early_stopping_patience else [])
    trainer = Trainer(model=model, args=TrainingArguments(**kwargs),
                      train_dataset=Examples(train),
                      eval_dataset=Examples(validation),
                      callbacks=callbacks,
                      data_collator=lambda batch: collate(batch, tokenizer.pad_token_id
                                                         or tokenizer.eos_token_id))
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_metrics = trainer.evaluate()
    model.save_pretrained(output / "adapter")
    tokenizer.save_pretrained(output / "adapter")
    results = {"best_checkpoint": trainer.state.best_model_checkpoint,
               "best_validation_loss": trainer.state.best_metric,
               "final_validation_metrics": final_metrics,
               "log_history": trainer.state.log_history}
    (output / "training_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    (output / "run_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best validation loss: {trainer.state.best_metric}")
    print(f"Saved best adapter: {output / 'adapter'}")


if __name__ == "__main__":
    main()
