from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from .config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_HF_HUB_DOWNLOAD_TIMEOUT,
    DEFAULT_NO_PROXY,
    DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
    apply_network_env,
    build_base_training_config,
)
from .presets import get_preset, list_presets


DEFAULT_LORA_TARGET_MODULES = [
    "in_proj_qkv",
    "in_proj_z",
    "k_proj",
    "down_proj",
    "q_proj",
    "out_proj",
    "up_proj",
    "v_proj",
    "in_proj_a",
    "o_proj",
    "in_proj_b",
    "gate_proj",
]


def prepare_dataset_config(data_path: str) -> dict:
    """
    保留 dataset_info.json 产物，兼容现有脚本和测试。
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found: {data_path}")

    dataset_name = Path(data_path).stem
    dataset_dir = os.path.dirname(os.path.abspath(data_path))
    dataset_info_path = Path(dataset_dir) / "dataset_info.json"

    dataset_info = {}
    if dataset_info_path.exists():
        with open(dataset_info_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            dataset_info = loaded

    dataset_info[dataset_name] = {
        "file_name": os.path.basename(data_path),
        "formatting": "alpaca",
        "columns": {
            "prompt": "prompt",
            "response": "response",
        },
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }

    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    return {
        "dataset": dataset_name,
        "dataset_dir": dataset_dir,
    }


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def normalize_training_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    raw_messages = sample.get("messages")
    messages: list[dict[str, str]] = []
    if isinstance(raw_messages, list):
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if isinstance(role, str) and isinstance(content, str) and content:
                messages.append({"role": role, "content": content})

    if messages:
        return messages

    prompt = sample.get("prompt")
    response = sample.get("response")
    if isinstance(prompt, str) and prompt:
        messages.append({"role": "user", "content": prompt})
    if isinstance(response, str) and response:
        messages.append({"role": "assistant", "content": response})
    return messages


def build_length_measurement_text(sample: dict, tokenizer) -> str:
    messages = normalize_training_messages(sample)
    if not messages:
        raise ValueError("Training sample must contain message text for cutoff measurement.")

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False)

    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def measure_dataset_token_stats(
    data_path: str,
    model_name_or_path: str,
    cutoff_len: int | None = None,
) -> dict[str, int | str | None]:
    tokenizer = load_tokenizer(model_name_or_path)
    sample_count = 0
    min_tokens: int | None = None
    max_tokens = 0
    over_cutoff_count = 0
    longest_sample_id: str | None = None

    with open(data_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            sample = json.loads(payload)
            if not isinstance(sample, dict):
                continue
            measurement_text = build_length_measurement_text(sample, tokenizer)
            encoded = tokenizer(measurement_text, add_special_tokens=True)
            input_ids = encoded.get("input_ids")
            if not isinstance(input_ids, list):
                raise ValueError("Tokenizer did not return token ids for cutoff measurement.")
            token_count = len(input_ids)
            sample_count += 1

            if min_tokens is None or token_count < min_tokens:
                min_tokens = token_count
            if token_count > max_tokens:
                max_tokens = token_count
                longest_sample_id = str(sample.get("sample_id") or f"line_{line_number}")
            if cutoff_len is not None and token_count > cutoff_len:
                over_cutoff_count += 1

    if sample_count == 0:
        raise ValueError(f"Training data is empty: {data_path}")

    return {
        "sample_count": sample_count,
        "min_tokens": min_tokens if min_tokens is not None else 0,
        "max_tokens": max_tokens,
        "over_cutoff_count": over_cutoff_count,
        "cutoff_len": cutoff_len,
        "longest_sample_id": longest_sample_id,
    }


def resolve_cutoff_len(
    args: argparse.Namespace,
    *,
    data_path: str,
    model_name_or_path: str,
) -> tuple[int, dict[str, int | str | None]]:
    stats = measure_dataset_token_stats(
        data_path=data_path,
        model_name_or_path=model_name_or_path,
        cutoff_len=args.cutoff_len,
    )
    max_tokens = stats["max_tokens"]
    over_cutoff_count = stats["over_cutoff_count"]
    if not isinstance(max_tokens, int) or not isinstance(over_cutoff_count, int):
        raise ValueError("Cutoff measurement did not return integer token statistics.")
    if args.cutoff_len is None:
        return max_tokens, stats

    if over_cutoff_count > 0 and not args.allow_truncation:
        raise ValueError(
            "Requested cutoff_len would truncate training samples. "
            f"cutoff_len={args.cutoff_len}, over_cutoff_count={stats['over_cutoff_count']}, "
            f"max_tokens={stats['max_tokens']}, longest_sample_id={stats['longest_sample_id']}. "
            "Use a larger --cutoff_len or pass --allow_truncation to override."
        )

    return args.cutoff_len, stats


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="LoRA Training Script for Air-Reading Model")

    parser.add_argument(
        "--preset",
        type=str,
        choices=list_presets(),
        help="Named training preset with built-in data path, output dir, and stage chaining defaults.",
    )
    parser.add_argument("--data_path", type=str, help="Path to training data JSONL file")
    parser.add_argument("--output_dir", type=str, help="Output directory for trained model")
    parser.add_argument("--model_name_or_path", type=str, help="Base model path or HuggingFace model ID")
    parser.add_argument(
        "--proxy-url",
        type=str,
        default=os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy"),
        help="Optional HTTP proxy URL for model and dependency downloads.",
    )
    parser.add_argument(
        "--no-proxy",
        type=str,
        default=os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or DEFAULT_NO_PROXY,
        help="Comma-separated host list to bypass proxy.",
    )
    parser.add_argument(
        "--hf-hub-download-timeout",
        type=str,
        default=os.environ.get("HF_HUB_DOWNLOAD_TIMEOUT") or DEFAULT_HF_HUB_DOWNLOAD_TIMEOUT,
        help="Download timeout passed to HuggingFace Hub environment.",
    )
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
        help="Batch size per device",
    )
    parser.add_argument("--bf16", action="store_true", help="Use BF16 precision")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 precision (overrides BF16)")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to an interrupted training checkpoint to resume optimizer/trainer state from",
    )
    parser.add_argument(
        "--adapter_name_or_path",
        type=str,
        default=None,
        help="Path to an existing LoRA adapter to continue training from as the stage handoff input.",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to use from dataset")
    parser.add_argument(
        "--cutoff_len",
        type=int,
        default=None,
        help="Maximum sequence length. Defaults to the longest tokenized sample so prompts are not truncated.",
    )
    parser.add_argument(
        "--allow_truncation",
        action="store_true",
        help="Allow an explicit cutoff_len that truncates training samples.",
    )
    return parser.parse_args(argv)


def resolve_training_paths(args: argparse.Namespace) -> dict[str, str | None]:
    preset = get_preset(args.preset) if args.preset else None

    data_path = args.data_path or (str(preset.data_path) if preset else None)
    output_dir = args.output_dir or (str(preset.output_dir) if preset else None)
    model_name_or_path = args.model_name_or_path or (preset.model_name_or_path if preset else DEFAULT_BASE_MODEL)
    resume_from_checkpoint = args.resume_from_checkpoint
    adapter_name_or_path = args.adapter_name_or_path
    if adapter_name_or_path is None and preset and preset.adapter_name_or_path is not None:
        adapter_name_or_path = str(preset.adapter_name_or_path)

    if not data_path:
        raise ValueError("Training data path is required. Pass --data_path or choose --preset.")
    if not output_dir:
        raise ValueError("Training output dir is required. Pass --output_dir or choose --preset.")

    return {
        "data_path": data_path,
        "output_dir": output_dir,
        "model_name_or_path": model_name_or_path,
        "resume_from_checkpoint": resume_from_checkpoint,
        "adapter_name_or_path": adapter_name_or_path,
    }


def _normalize_ids(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, list):
        return list(value)
    raise ValueError("Tokenized output did not return a list of ids.")


def _tokenize_chat_messages(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> dict[str, list[int]]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=True,
            )
            if isinstance(encoded, dict):
                input_ids = _normalize_ids(encoded["input_ids"])
                attention_mask = encoded.get("attention_mask")
                if attention_mask is None:
                    attention_mask = [1] * len(input_ids)
                else:
                    attention_mask = _normalize_ids(attention_mask)
                return {"input_ids": input_ids, "attention_mask": attention_mask}
            if isinstance(encoded, list):
                return {"input_ids": list(encoded), "attention_mask": [1] * len(encoded)}
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            encoded = tokenizer(rendered, add_special_tokens=False)
            input_ids = _normalize_ids(encoded["input_ids"])
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                attention_mask = [1] * len(input_ids)
            else:
                attention_mask = _normalize_ids(attention_mask)
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    rendered_text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
    encoded = tokenizer(rendered_text, add_special_tokens=True)
    input_ids = _normalize_ids(encoded["input_ids"])
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = [1] * len(input_ids)
    else:
        attention_mask = _normalize_ids(attention_mask)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_supervised_training_example(sample: dict[str, Any], tokenizer, cutoff_len: int) -> dict[str, Any]:
    messages = normalize_training_messages(sample)
    if len(messages) < 2:
        raise ValueError("Training sample must contain at least one user turn and one assistant turn.")
    if messages[-1]["role"] != "assistant":
        raise ValueError("Training sample must end with an assistant target message.")

    prompt_messages = messages[:-1]
    full_encoded = _tokenize_chat_messages(tokenizer, messages, add_generation_prompt=False)
    prompt_encoded = _tokenize_chat_messages(tokenizer, prompt_messages, add_generation_prompt=True)

    input_ids = list(full_encoded["input_ids"])
    attention_mask = list(full_encoded["attention_mask"])
    labels = list(input_ids)
    prompt_length = min(len(prompt_encoded["input_ids"]), len(labels))
    labels[:prompt_length] = [-100] * prompt_length

    if len(input_ids) > cutoff_len:
        trim = len(input_ids) - cutoff_len
        input_ids = input_ids[trim:]
        attention_mask = attention_mask[trim:]
        labels = labels[trim:]

    if not any(label != -100 for label in labels):
        raise ValueError("Training sample lost all assistant supervision after truncation.")

    return {
        "sample_id": str(sample.get("sample_id") or ""),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class SupervisedJsonlDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self._examples = examples

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._examples[index]


class AirReadingDataCollator:
    def __init__(self, tokenizer):
        self._pad_token_id = tokenizer.pad_token_id
        if self._pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id for training.")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature["attention_mask"])
            labels = list(feature["labels"])
            pad_length = max_length - len(input_ids)

            batch_input_ids.append(input_ids + [self._pad_token_id] * pad_length)
            batch_attention_mask.append(attention_mask + [0] * pad_length)
            batch_labels.append(labels + [-100] * pad_length)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def load_training_examples(
    data_path: str,
    *,
    tokenizer,
    cutoff_len: int,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            sample = json.loads(payload)
            if not isinstance(sample, dict):
                continue
            examples.append(build_supervised_training_example(sample, tokenizer, cutoff_len))
            if max_samples is not None and len(examples) >= max_samples:
                break

    if not examples:
        raise ValueError(f"Training data is empty after preprocessing: {data_path}")
    return examples


def _select_training_dtype(*, fp16: bool, bf16: bool) -> torch.dtype:
    if fp16:
        return torch.float16
    if bf16:
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _load_model_for_training(
    *,
    model_name_or_path: str,
    adapter_name_or_path: str | None,
    lora_rank: int,
    lora_alpha: int,
    fp16: bool,
    bf16: bool,
):
    torch_dtype = _select_training_dtype(fp16=fp16, bf16=bf16)
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch_dtype,
    }
    if not torch.cuda.is_available():
        model_kwargs["device_map"] = "cpu"

    base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)

    if adapter_name_or_path:
        model = PeftModel.from_pretrained(base_model, adapter_name_or_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=DEFAULT_LORA_TARGET_MODULES,
            base_model_name_or_path=model_name_or_path,
        )
        model = get_peft_model(base_model, lora_config)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    return model


def _serialize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, bool)) or value is None:
            serialized[key] = value
        elif isinstance(value, float):
            serialized[key] = float(value)
        elif hasattr(value, "item"):
            serialized[key] = value.item()
        else:
            serialized[key] = str(value)
    return serialized


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    resolved = resolve_training_paths(args)

    applied_env = apply_network_env(
        proxy_url=args.proxy_url,
        no_proxy=args.no_proxy,
        hf_hub_download_timeout=args.hf_hub_download_timeout,
    )
    base_config = build_base_training_config()

    resolved_cutoff_len, cutoff_stats = resolve_cutoff_len(
        args,
        data_path=str(resolved["data_path"]),
        model_name_or_path=str(resolved["model_name_or_path"]),
    )

    prepare_dataset_config(str(resolved["data_path"]))

    tokenizer = load_tokenizer(str(resolved["model_name_or_path"]))
    examples = load_training_examples(
        str(resolved["data_path"]),
        tokenizer=tokenizer,
        cutoff_len=resolved_cutoff_len,
        max_samples=args.max_samples,
    )
    dataset = SupervisedJsonlDataset(examples)
    data_collator = AirReadingDataCollator(tokenizer)

    output_dir = Path(str(resolved["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model_for_training(
        model_name_or_path=str(resolved["model_name_or_path"]),
        adapter_name_or_path=str(resolved["adapter_name_or_path"]) if resolved["adapter_name_or_path"] else None,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        fp16=args.fp16,
        bf16=args.bf16,
    )

    gradient_accumulation_steps = int(base_config.get("gradient_accumulation_steps", DEFAULT_GRADIENT_ACCUMULATION_STEPS))
    logging_steps = int(base_config.get("logging_steps", 10))
    warmup_ratio = float(base_config.get("warmup_ratio", 0.1))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=str(base_config.get("lr_scheduler_type", "cosine")),
        warmup_ratio=warmup_ratio,
        logging_strategy="steps",
        logging_steps=logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=bool(args.fp16 or (not args.bf16 and bool(base_config.get("fp16", True)) and torch.cuda.is_available())),
        bf16=bool(args.bf16),
        remove_unused_columns=False,
        report_to=[],
        dataloader_pin_memory=torch.cuda.is_available(),
        gradient_checkpointing=True,
        seed=42,
        data_seed=42,
        ddp_find_unused_parameters=False if torch.cuda.is_available() else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    print("=" * 60)
    print("LoRA Training Configuration")
    print("=" * 60)
    if args.preset:
        print(f"  preset: {args.preset}")
    if applied_env:
        print("  network_env:")
        for key, value in applied_env.items():
            print(f"    {key}: {value}")
    print("  cutoff_measurement:")
    for key, value in cutoff_stats.items():
        print(f"    {key}: {value}")
    print(f"  dataset_examples: {len(examples)}")
    print(f"  model_name_or_path: {resolved['model_name_or_path']}")
    print(f"  output_dir: {output_dir}")
    print(f"  adapter_name_or_path: {resolved['adapter_name_or_path']}")
    print(f"  cutoff_len: {resolved_cutoff_len}")
    print(f"  per_device_train_batch_size: {args.per_device_train_batch_size}")
    print(f"  gradient_accumulation_steps: {gradient_accumulation_steps}")
    print(f"  learning_rate: {args.learning_rate}")
    print(f"  num_train_epochs: {args.num_train_epochs}")
    print("=" * 60)

    set_seed(42)

    try:
        train_result = trainer.train(resume_from_checkpoint=resolved["resume_from_checkpoint"])
        metrics = _serialize_metrics(train_result.metrics)
        metrics["cutoff_len"] = resolved_cutoff_len
        metrics["dataset_examples"] = len(examples)

        trainer.save_model(str(output_dir))
        trainer.save_state()
        tokenizer.save_pretrained(str(output_dir))

        all_results = {
            **metrics,
            "output_dir": str(output_dir.resolve()),
            "model_name_or_path": str(resolved["model_name_or_path"]),
            "adapter_name_or_path": resolved["adapter_name_or_path"],
        }
        _write_json(output_dir / "all_results.json", all_results)
        _write_json(output_dir / "train_results.json", metrics)

        print(f"\nTraining completed! Model saved to: {output_dir}")
        return 0
    except Exception as exc:
        print(f"\nTraining failed with error: {exc}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
