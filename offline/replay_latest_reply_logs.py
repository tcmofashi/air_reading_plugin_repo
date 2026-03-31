from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from plugins.air_reading_plugin.core.air_reading_prompt import (
    AIR_READING_PROMPT_STYLES,
    build_air_reading_strategy_prompt,
    normalize_air_reading_constraint,
    validate_air_reading_constraint,
)
from plugins.air_reading_plugin.core.replyer_replay_pipeline import (
    ReplyLogSample,
    ReplyReplayOutput,
    ReplyerReplayPipeline,
    scan_data_root_for_sample_ids,
    select_latest_reply_logs,
)
from plugins.air_reading_plugin.core.replyer_replay_prompt import inject_constraint_into_reply_prompt
from plugins.air_reading_plugin.offline.evaluate_air_reading_model import build_predictor


@dataclass(frozen=True)
class ReplayReportConfig:
    reply_log_dir: Path
    data_root: Path
    base_model: str
    previous_best_adapter_path: Path | None
    new_model_adapter_path: Path | None
    base_prompt_style: str
    previous_best_prompt_style: str
    new_model_prompt_style: str
    limit: int
    reply_concurrency: int
    constraint_max_new_tokens: int
    output_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay the newest reply logs with four Air-Reading ablation variants."
    )
    parser.add_argument("--reply-log-dir", default="logs/reply", help="Path to logs/reply.")
    parser.add_argument(
        "--data-root",
        default="plugins/air_reading_plugin/data",
        help="Plugin data root used to verify sample ids are not already in training data.",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-0.8B",
        help="Base small model used to generate Air-Reading constraints.",
    )
    parser.add_argument(
        "--adapter-path",
        default="plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_lora",
        help="Deprecated alias for --new-model-adapter-path.",
    )
    parser.add_argument(
        "--previous-best-adapter-path",
        default=None,
        help="LoRA adapter path for the previous promoted best Air-Reading model.",
    )
    parser.add_argument(
        "--new-model-adapter-path",
        default=None,
        help="LoRA adapter path for the newly trained Air-Reading model.",
    )
    parser.add_argument(
        "--base-prompt-style",
        default="default",
        choices=AIR_READING_PROMPT_STYLES,
        help="Prompt style used for the untrained base 0.8B model.",
    )
    parser.add_argument(
        "--previous-best-prompt-style",
        default="default",
        choices=AIR_READING_PROMPT_STYLES,
        help="Prompt style used for the previous best finetuned model.",
    )
    parser.add_argument(
        "--new-model-prompt-style",
        default="default",
        choices=AIR_READING_PROMPT_STYLES,
        help="Prompt style used for the new finetuned model.",
    )
    parser.add_argument("--limit", type=int, default=10, help="How many newest reply logs to replay.")
    parser.add_argument(
        "--reply-concurrency",
        type=int,
        default=3,
        help="Concurrency for remote main-model reply replay calls.",
    )
    parser.add_argument(
        "--constraint-max-new-tokens",
        type=int,
        default=128,
        help="Generation cap for the small constraint model.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. Defaults to a timestamped directory under plugin data.",
    )
    return parser.parse_args()


def build_default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("plugins/air_reading_plugin/data/replyer_replay_reports") / timestamp


def build_report_config(args: argparse.Namespace) -> ReplayReportConfig:
    new_model_adapter = args.new_model_adapter_path or args.adapter_path
    previous_best_adapter = args.previous_best_adapter_path
    output_dir = Path(args.output_dir) if args.output_dir else build_default_output_dir()
    return ReplayReportConfig(
        reply_log_dir=Path(args.reply_log_dir),
        data_root=Path(args.data_root),
        base_model=args.base_model,
        previous_best_adapter_path=Path(previous_best_adapter) if previous_best_adapter else None,
        new_model_adapter_path=Path(new_model_adapter) if new_model_adapter else None,
        base_prompt_style=args.base_prompt_style,
        previous_best_prompt_style=args.previous_best_prompt_style,
        new_model_prompt_style=args.new_model_prompt_style,
        limit=max(1, int(args.limit)),
        reply_concurrency=max(1, int(args.reply_concurrency)),
        constraint_max_new_tokens=max(1, int(args.constraint_max_new_tokens)),
        output_dir=output_dir,
    )


def _truncate(text: str, limit: int = 220) -> str:
    rendered = str(text or "").strip()
    if len(rendered) <= limit:
        return rendered
    return rendered[: limit - 1] + "…"


def parse_constraint(raw_text: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "raw": str(raw_text or "").strip(),
        "constraint": None,
        "error": None,
    }
    try:
        payload["constraint"] = validate_air_reading_constraint(raw_text)
    except ValueError as exc:
        payload["error"] = str(exc)
        normalized = normalize_air_reading_constraint(raw_text)
        payload["constraint"] = normalized or None
    return payload


def build_small_model_input(sample: ReplyLogSample, *, prompt_style: str = "default") -> str:
    return build_air_reading_strategy_prompt(sample.prompt, prompt_style=prompt_style)


async def replay_variants(
    pipeline: ReplyerReplayPipeline,
    work_items: list[tuple[str, str]],
    concurrency: int,
) -> dict[str, ReplyReplayOutput]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    outputs: dict[str, ReplyReplayOutput] = {}

    async def _run(key: str, prompt: str) -> None:
        async with semaphore:
            outputs[key] = await pipeline.generate_reply(prompt)

    await asyncio.gather(*[_run(key, prompt) for key, prompt in work_items])
    return outputs


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Reply Replay Comparison",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- latest_sample_count: {report['sample_count']}",
        f"- data_exclusion_ok: {report['data_exclusion_ok']}",
        f"- reply_log_dir: `{report['reply_log_dir']}`",
        f"- data_root: `{report['data_root']}`",
        f"- base_prompt_style: `{report['base_prompt_style']}`",
        f"- previous_best_prompt_style: `{report['previous_best_prompt_style']}`",
        f"- new_model_prompt_style: `{report['new_model_prompt_style']}`",
        f"- previous_best_adapter_path: `{report['previous_best_adapter_path'] or ''}`",
        f"- new_model_adapter_path: `{report['new_model_adapter_path'] or ''}`",
        "",
    ]
    if report["sample_id_hits"]:
        lines.extend(["## Data Hits", ""])
        for sample_id, paths in report["sample_id_hits"].items():
            lines.append(f"- {sample_id}: {', '.join(paths)}")
        lines.append("")

    lines.append("## Samples")
    lines.append("")
    for index, row in enumerate(report["rows"], start=1):
        lines.extend(
            [
                f"### {index}. {row['sample_id']}",
                "",
                f"- reply_log: `{row['source_path']}`",
                f"- historical_reply: {_truncate(row['historical_output'])}",
                f"- base_constraint: {_truncate(row['constraints']['base']['constraint'] or row['constraints']['base']['raw'])}",
                f"- previous_best_constraint: {_truncate(row['constraints']['previous_best']['constraint'] or row['constraints']['previous_best']['raw'])}",
                f"- new_model_constraint: {_truncate(row['constraints']['new_model']['constraint'] or row['constraints']['new_model']['raw'])}",
                f"- replay_no_constraint: {_truncate(row['replies']['no_constraint']['content'] or row['replies']['no_constraint']['error'] or '')}",
                f"- replay_with_base_constraint: {_truncate(row['replies']['base_constraint']['content'] or row['replies']['base_constraint']['error'] or '')}",
                f"- replay_with_previous_best_constraint: {_truncate(row['replies']['previous_best_constraint']['content'] or row['replies']['previous_best_constraint']['error'] or '')}",
                f"- replay_with_new_model_constraint: {_truncate(row['replies']['new_model_constraint']['content'] or row['replies']['new_model_constraint']['error'] or '')}",
                "",
            ]
        )
    return "\n".join(lines)


def _build_optional_predictor(
    base_model: str,
    adapter_path: Path | None,
    *,
    max_new_tokens: int,
):
    if adapter_path is None:
        return None
    if not adapter_path.exists():
        return None
    return build_predictor(base_model, adapter_path=str(adapter_path), max_new_tokens=max_new_tokens)


def _predict_constraint(predictor, prompt: str) -> dict[str, Any]:
    if predictor is None:
        return {
            "raw": "",
            "constraint": None,
            "error": "adapter_path not provided",
        }
    return parse_constraint(predictor(prompt))


async def generate_report(config: ReplayReportConfig) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    latest_samples = select_latest_reply_logs(config.reply_log_dir, limit=config.limit)
    sample_ids = {sample.sample_id for sample in latest_samples}
    sample_id_hits = scan_data_root_for_sample_ids(
        config.data_root,
        sample_ids,
        ignored_roots={config.output_dir, config.data_root / "replyer_replay_reports"},
    )

    base_predictor = build_predictor(
        config.base_model,
        adapter_path=None,
        max_new_tokens=config.constraint_max_new_tokens,
    )
    previous_best_predictor = _build_optional_predictor(
        config.base_model,
        config.previous_best_adapter_path,
        max_new_tokens=config.constraint_max_new_tokens,
    )
    new_model_predictor = _build_optional_predictor(
        config.base_model,
        config.new_model_adapter_path,
        max_new_tokens=config.constraint_max_new_tokens,
    )

    rows: list[dict[str, Any]] = []
    work_items: list[tuple[str, str]] = []
    reply_prompts: dict[str, dict[str, str]] = {}

    for sample in latest_samples:
        base_strategy_prompt = build_small_model_input(sample, prompt_style=config.base_prompt_style)
        previous_best_strategy_prompt = build_small_model_input(sample, prompt_style=config.previous_best_prompt_style)
        new_model_strategy_prompt = build_small_model_input(sample, prompt_style=config.new_model_prompt_style)
        base_constraint = parse_constraint(base_predictor(base_strategy_prompt))
        previous_best_constraint = _predict_constraint(previous_best_predictor, previous_best_strategy_prompt)
        new_model_constraint = _predict_constraint(new_model_predictor, new_model_strategy_prompt)

        prompts = {
            "no_constraint": sample.prompt,
            "base_constraint": inject_constraint_into_reply_prompt(sample.prompt, base_constraint["constraint"] or ""),
            "previous_best_constraint": inject_constraint_into_reply_prompt(
                sample.prompt, previous_best_constraint["constraint"] or ""
            ),
            "new_model_constraint": inject_constraint_into_reply_prompt(
                sample.prompt,
                new_model_constraint["constraint"] or "",
            ),
        }
        reply_prompts[sample.sample_id] = prompts
        for variant_name, prompt in prompts.items():
            work_items.append((f"{sample.sample_id}:{variant_name}", prompt))

        rows.append(
            {
                "sample_id": sample.sample_id,
                "chat_id": sample.chat_id,
                "timestamp": sample.timestamp,
                "source_path": sample.source_path,
                "historical_output": sample.historical_output,
                "historical_model": sample.model,
                "constraints": {
                    "base": base_constraint,
                    "previous_best": previous_best_constraint,
                    "new_model": new_model_constraint,
                },
                "constraint_prompt_styles": {
                    "base": config.base_prompt_style,
                    "previous_best": config.previous_best_prompt_style,
                    "new_model": config.new_model_prompt_style,
                },
                "replies": {},
            }
        )

    pipeline = ReplyerReplayPipeline()
    replay_outputs = await replay_variants(
        pipeline=pipeline,
        work_items=work_items,
        concurrency=config.reply_concurrency,
    )

    for row in rows:
        sample_id = row["sample_id"]
        row["reply_prompts"] = reply_prompts[sample_id]
        row["replies"] = {
            "no_constraint": replay_output_to_dict(replay_outputs[f"{sample_id}:no_constraint"]),
            "base_constraint": replay_output_to_dict(replay_outputs[f"{sample_id}:base_constraint"]),
            "previous_best_constraint": replay_output_to_dict(replay_outputs[f"{sample_id}:previous_best_constraint"]),
            "new_model_constraint": replay_output_to_dict(replay_outputs[f"{sample_id}:new_model_constraint"]),
        }

    return {
        "generated_at": datetime.now().isoformat(),
        "reply_log_dir": str(config.reply_log_dir.resolve()),
        "data_root": str(config.data_root.resolve()),
        "base_prompt_style": config.base_prompt_style,
        "previous_best_prompt_style": config.previous_best_prompt_style,
        "new_model_prompt_style": config.new_model_prompt_style,
        "sample_count": len(rows),
        "data_exclusion_ok": not sample_id_hits,
        "sample_id_hits": sample_id_hits,
        "base_model": config.base_model,
        "previous_best_adapter_path": (
            str(config.previous_best_adapter_path.resolve()) if config.previous_best_adapter_path else None
        ),
        "new_model_adapter_path": str(config.new_model_adapter_path.resolve()) if config.new_model_adapter_path else None,
        "reply_concurrency": config.reply_concurrency,
        "rows": rows,
    }


def write_report(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    return {
        "output_dir": str(output_dir.resolve()),
        "report_path": str(report_path.resolve()),
        "markdown_path": str(markdown_path.resolve()),
    }


async def main_async(args: argparse.Namespace) -> int:
    config = build_report_config(args)
    report = await generate_report(config)
    output_info = write_report(report, config.output_dir)

    print(
        json.dumps(
            {
                **output_info,
                "sample_count": report["sample_count"],
                "data_exclusion_ok": report["data_exclusion_ok"],
                "base_prompt_style": config.base_prompt_style,
                "previous_best_prompt_style": config.previous_best_prompt_style,
                "new_model_prompt_style": config.new_model_prompt_style,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def replay_output_to_dict(output: ReplyReplayOutput) -> dict[str, Any]:
    return {
        "success": output.success,
        "content": output.content,
        "model_name": output.model_name,
        "reasoning": output.reasoning,
        "duration_ms": output.duration_ms,
        "error": output.error,
    }


def main() -> int:
    args = parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
