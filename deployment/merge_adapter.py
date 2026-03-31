from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    shutil.rmtree(path)


def _rewrite_qwen35_serving_config(*, base_model: str, output_dir: Path) -> None:
    config_path = output_dir / "config.json"
    if not config_path.exists():
        return

    merged_cfg = json.loads(config_path.read_text())
    if merged_cfg.get("model_type") != "qwen3_5_text":
        return

    from transformers import AutoConfig

    base_cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    if getattr(base_cfg, "model_type", None) != "qwen3_5":
        return

    base_cfg_dict = base_cfg.to_dict()
    text_cfg = dict(merged_cfg)
    text_cfg["model_type"] = "qwen3_5_text"

    serving_cfg = {
        "architectures": base_cfg_dict.get(
            "architectures",
            ["Qwen3_5ForConditionalGeneration"],
        ),
        "image_token_id": base_cfg_dict.get("image_token_id"),
        "model_type": "qwen3_5",
        "text_config": text_cfg,
        "tie_word_embeddings": text_cfg.get(
            "tie_word_embeddings",
            base_cfg_dict.get("tie_word_embeddings", True),
        ),
        "transformers_version": base_cfg_dict.get(
            "transformers_version",
            merged_cfg.get("transformers_version"),
        ),
        "video_token_id": base_cfg_dict.get("video_token_id"),
        "vision_config": base_cfg_dict.get("vision_config"),
        "vision_end_token_id": base_cfg_dict.get("vision_end_token_id"),
        "vision_start_token_id": base_cfg_dict.get("vision_start_token_id"),
    }

    serving_cfg = {
        key: value
        for key, value in serving_cfg.items()
        if value is not None
    }

    config_path.write_text(json.dumps(serving_cfg, ensure_ascii=False, indent=2))


def merge_adapter(
    *,
    base_model: str,
    adapter_path: str | Path,
    output_dir: str | Path,
    force: bool = False,
) -> dict[str, object]:
    adapter = Path(adapter_path)
    if not adapter.exists():
        raise FileNotFoundError(f"adapter path does not exist: {adapter}")

    final_output_dir = Path(output_dir)
    final_output_present = final_output_dir.exists() or final_output_dir.is_symlink()
    if final_output_present and not force:
        raise FileExistsError(f"output dir already exists: {final_output_dir}")

    staging_dir = final_output_dir.parent / f".{final_output_dir.name}.merge_tmp_{int(time.time() * 1000)}"
    backup_dir = final_output_dir.parent / f".{final_output_dir.name}.merge_backup"
    _remove_path(staging_dir)
    _remove_path(backup_dir)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model from: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print(f"Loading adapter from: {adapter}")
    peft_model = PeftModel.from_pretrained(base, str(adapter))
    print("Merging adapter into base model")
    merged_model = peft_model.merge_and_unload()

    staging_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to staging dir: {staging_dir}")
    merged_model.save_pretrained(staging_dir, safe_serialization=True)

    print("Saving tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.save_pretrained(staging_dir)

    _rewrite_qwen35_serving_config(base_model=base_model, output_dir=staging_dir)

    replaced_existing = False
    try:
        if final_output_dir.exists() or final_output_dir.is_symlink():
            print(f"Backing up existing output dir: {final_output_dir} -> {backup_dir}")
            final_output_dir.rename(backup_dir)
            replaced_existing = True
        print(f"Promoting staging dir to final output dir: {final_output_dir}")
        shutil.move(str(staging_dir), str(final_output_dir))
        if replaced_existing and backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if replaced_existing and backup_dir.exists() and not (final_output_dir.exists() or final_output_dir.is_symlink()):
            backup_dir.rename(final_output_dir)
        raise
    finally:
        if staging_dir.exists():
            _remove_path(staging_dir)
        if (backup_dir.exists() or backup_dir.is_symlink()) and (final_output_dir.exists() or final_output_dir.is_symlink()):
            _remove_path(backup_dir)

    print("Merge complete")
    return {
        "base_model": base_model,
        "adapter_path": str(adapter.resolve()),
        "output_dir": str(final_output_dir.resolve()),
        "replaced_existing": replaced_existing,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge an Air-Reading LoRA adapter into a static model.")
    parser.add_argument("--base-model", required=True, help="Base Qwen3.5-0.8B model path or model id.")
    parser.add_argument("--adapter-path", required=True, help="LoRA adapter directory.")
    parser.add_argument("--output-dir", required=True, help="Directory to write merged model.")
    parser.add_argument("--force", action="store_true", help="Overwrite output dir if it already exists.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = merge_adapter(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
