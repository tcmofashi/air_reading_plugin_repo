import argparse
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from plugins.air_reading_plugin.core.air_reading_prompt import (
    AIR_READING_PROMPT_STYLES,
    extract_air_reading_constraint,
    normalize_air_reading_constraint,
    validate_air_reading_constraint,
)
from plugins.air_reading_plugin.training.export_data import DataExporter


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    prompt: str
    target: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Air-Reading base model and LoRA adapter on teacher-labeled holdout data."
    )
    parser.add_argument("--teacher-output-path", required=True, help="Path to teacher_output.jsonl holdout labels.")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B", help="Base model path or HuggingFace model ID.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path for the finetuned run.")
    parser.add_argument(
        "--base-prompt-style",
        default="default",
        choices=AIR_READING_PROMPT_STYLES,
        help="Prompt style used for the untrained base model.",
    )
    parser.add_argument(
        "--adapter-prompt-style",
        default="default",
        choices=AIR_READING_PROMPT_STYLES,
        help="Prompt style used for the finetuned adapter model.",
    )
    parser.add_argument("--output-path", required=True, help="Path to write evaluation report JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on evaluation samples.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation length cap.")
    return parser.parse_args()


def load_teacher_records(teacher_output_path: Path, limit: int | None = None) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with open(teacher_output_path, "r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            record = json.loads(payload)
            if isinstance(record, dict):
                records.append(record)
            if limit is not None and len(records) >= limit:
                break
    return records


def build_eval_samples(records: list[dict[str, object]], *, prompt_style: str = "default") -> list[EvalSample]:
    samples: list[EvalSample] = []
    for record in records:
        sample = DataExporter.build_teacher_pre_reply_train_sample(record, prompt_style=prompt_style)
        raw_target = record.get("target")
        target = validate_air_reading_constraint(extract_air_reading_constraint(raw_target))
        sample_id = str(sample.get("sample_id") or record.get("sample_id") or "sample")
        prompt = str(sample.get("prompt") or "")
        samples.append(EvalSample(sample_id=sample_id, prompt=prompt, target=target))
    return samples


def parse_prediction_constraint(response_text: str) -> str | None:
    try:
        return validate_air_reading_constraint(response_text)
    except ValueError:
        return None


def compute_metrics(predictions: list[dict[str, object]]) -> dict[str, object]:
    total = len(predictions)
    if total == 0:
        return {
            "sample_count": 0,
            "valid_constraint_rate": 0.0,
            "exact_match_rate": 0.0,
            "avg_prediction_length": 0.0,
            "avg_target_length": 0.0,
        }

    valid_count = 0
    exact_match_count = 0
    prediction_length_sum = 0
    target_length_sum = 0

    for item in predictions:
        normalized_target = normalize_air_reading_constraint(str(item.get("target") or ""))
        target_length_sum += len(normalized_target)

        raw_parsed = item.get("parsed")
        parsed = raw_parsed if isinstance(raw_parsed, str) else None
        if parsed is None:
            continue

        normalized_prediction = normalize_air_reading_constraint(parsed)
        valid_count += 1
        prediction_length_sum += len(normalized_prediction)
        if normalized_prediction == normalized_target:
            exact_match_count += 1

    return {
        "sample_count": total,
        "valid_constraint_rate": valid_count / total,
        "exact_match_rate": exact_match_count / total,
        "avg_prediction_length": prediction_length_sum / valid_count if valid_count else 0.0,
        "avg_target_length": target_length_sum / total,
    }


def evaluate_samples(
    samples: list[EvalSample],
    predictor: Callable[[str], str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sample in samples:
        raw_text = predictor(sample.prompt)
        parsed = parse_prediction_constraint(raw_text)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "target": sample.target,
                "raw_prediction": raw_text,
                "parsed": parsed,
            }
        )
    return rows


def load_base_model(transformers, model_name_or_path: str, model_kwargs: dict[str, object]):
    loaders = []
    auto_image_text = getattr(transformers, "AutoModelForImageTextToText", None)
    if auto_image_text is not None:
        loaders.append(auto_image_text)
    loaders.append(transformers.AutoModelForCausalLM)

    last_error: Exception | None = None
    for loader in loaders:
        try:
            return loader.from_pretrained(model_name_or_path, **model_kwargs)
        except Exception as exc:
            last_error = exc

    if last_error is None:
        raise RuntimeError(f"No compatible loader found for model: {model_name_or_path}")
    raise last_error


def build_predictor(model_name_or_path: str, adapter_path: str | None, max_new_tokens: int) -> Callable[[str], str]:
    torch = importlib.import_module("torch")
    peft = importlib.import_module("peft")
    transformers = importlib.import_module("transformers")
    PeftModel = peft.PeftModel
    AutoTokenizer = transformers.AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, object] = {"trust_remote_code": True}
    target_device = None
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16
        if adapter_path:
            target_device = torch.device("cuda")
        else:
            model_kwargs["device_map"] = "auto"
    base_model = load_base_model(transformers, model_name_or_path, model_kwargs)
    if adapter_path:
        model = PeftModel.from_pretrained(base_model, adapter_path)
        if target_device is not None:
            model = model.to(target_device)
    else:
        model = base_model
    model.eval()

    def _predict(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        rendered_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered_prompt, return_tensors="pt")
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated_tokens = generated[0][encoded["input_ids"].shape[1] :]
        return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    return _predict


def main() -> int:
    args = parse_args()
    teacher_output_path = Path(args.teacher_output_path)
    output_path = Path(args.output_path)

    records = load_teacher_records(teacher_output_path, limit=args.limit)
    base_samples = build_eval_samples(records, prompt_style=args.base_prompt_style)

    base_predictor = build_predictor(args.base_model, adapter_path=None, max_new_tokens=args.max_new_tokens)
    base_rows = evaluate_samples(base_samples, base_predictor)
    report: dict[str, object] = {
        "teacher_output_path": str(teacher_output_path),
        "base_model": {
            "model_name_or_path": args.base_model,
            "prompt_style": args.base_prompt_style,
            "metrics": compute_metrics(base_rows),
            "rows": base_rows,
        },
    }

    if args.adapter_path:
        finetuned_samples = build_eval_samples(records, prompt_style=args.adapter_prompt_style)
        finetuned_predictor = build_predictor(
            args.base_model, adapter_path=args.adapter_path, max_new_tokens=args.max_new_tokens
        )
        finetuned_rows = evaluate_samples(finetuned_samples, finetuned_predictor)
        report["finetuned_model"] = {
            "model_name_or_path": args.base_model,
            "adapter_path": args.adapter_path,
            "prompt_style": args.adapter_prompt_style,
            "metrics": compute_metrics(finetuned_rows),
            "rows": finetuned_rows,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    summary = {
        "output_path": str(output_path),
        "sample_count": len(base_samples),
        "base_prompt_style": args.base_prompt_style,
        "adapter_prompt_style": args.adapter_prompt_style if args.adapter_path else None,
        "has_finetuned_model": bool(args.adapter_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
