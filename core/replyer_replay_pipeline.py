from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.config import model_config
from src.llm_models.utils_model import LLMRequest

from .replyer_replay_prompt import inject_constraint_into_reply_prompt


@dataclass(frozen=True)
class ReplyLogSample:
    sample_id: str
    chat_id: str
    timestamp: float | None
    prompt: str
    historical_output: str
    model: str | None
    source_path: str


@dataclass(frozen=True)
class ReplyReplayOutput:
    content: str | None
    model_name: str | None
    reasoning: str | None
    duration_ms: int
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.content)


def load_reply_log_sample(reply_log_path: str | Path) -> ReplyLogSample:
    path = Path(reply_log_path)
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    timestamp = payload.get("timestamp")
    parsed_timestamp = float(timestamp) if isinstance(timestamp, (int, float)) else None
    return ReplyLogSample(
        sample_id=path.stem,
        chat_id=str(payload.get("chat_id") or path.parent.name),
        timestamp=parsed_timestamp,
        prompt=str(payload.get("prompt") or ""),
        historical_output=str(payload.get("output") or ""),
        model=str(payload.get("model") or "") or None,
        source_path=str(path),
    )


def select_latest_reply_logs(reply_log_dir: str | Path, limit: int = 10) -> list[ReplyLogSample]:
    samples = [load_reply_log_sample(path) for path in sorted(Path(reply_log_dir).glob("*/*.json"))]
    samples.sort(key=lambda item: ((item.timestamp or 0.0), item.sample_id))
    if limit > 0:
        samples = samples[-limit:]
    return samples


def scan_data_root_for_sample_ids(
    data_root: str | Path,
    sample_ids: set[str],
    *,
    ignored_roots: set[str | Path] | None = None,
) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {sample_id: [] for sample_id in sample_ids}
    root = Path(data_root)
    text_suffixes = {".json", ".jsonl", ".txt", ".md"}
    ignored_paths = {Path(path).resolve() for path in (ignored_roots or set())}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        resolved_path = path.resolve()
        if any(resolved_path.is_relative_to(ignored_root) for ignored_root in ignored_paths):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for sample_id in sample_ids:
            if sample_id in content:
                hits[sample_id].append(str(path))
    return {sample_id: paths for sample_id, paths in hits.items() if paths}


class ReplyerReplayPipeline:
    def __init__(self, request_type: str = "air_reading_reply_replay"):
        self.request_type = request_type

    async def generate_reply(self, prompt: str) -> ReplyReplayOutput:
        started = time.time()
        request = LLMRequest(model_set=model_config.model_task_config.replyer, request_type=self.request_type)
        try:
            content, (reasoning, model_name, _) = await request.generate_response_async(prompt=prompt)
            return ReplyReplayOutput(
                content=content or "",
                model_name=model_name,
                reasoning=reasoning or "",
                duration_ms=int((time.time() - started) * 1000),
            )
        except Exception as exc:
            return ReplyReplayOutput(
                content=None,
                model_name=None,
                reasoning=None,
                duration_ms=int((time.time() - started) * 1000),
                error=str(exc),
            )

    async def replay_without_constraint(self, sample: ReplyLogSample) -> ReplyReplayOutput:
        return await self.generate_reply(sample.prompt)

    async def replay_with_constraint(self, sample: ReplyLogSample, constraint: str) -> ReplyReplayOutput:
        prompt = inject_constraint_into_reply_prompt(sample.prompt, constraint)
        return await self.generate_reply(prompt)
