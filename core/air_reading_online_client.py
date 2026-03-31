from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from src.common.logger import get_logger

from .air_reading_prompt import (
    build_air_reading_strategy_prompt,
    validate_air_reading_constraint,
)


logger = get_logger("air_reading_online")


@dataclass(frozen=True)
class AirReadingInferenceConfig:
    enabled: bool = False
    shadow_mode: bool = False
    base_url: str = "http://127.0.0.1:8101/v1"
    api_key: str = "EMPTY"
    model_name: str = "air_reader_model"
    timeout_seconds: float = 5.0
    max_retries: int = 0
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 96
    log_enabled: bool = True
    log_path: str | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "AirReadingInferenceConfig":
        config = payload or {}
        log_path = config.get("log_path")
        return cls(
            enabled=bool(config.get("enabled", False)),
            shadow_mode=bool(config.get("shadow_mode", False)),
            base_url=str(config.get("base_url") or "http://127.0.0.1:8101/v1"),
            api_key=str(config.get("api_key") or "EMPTY"),
            model_name=str(config.get("model_name") or "air_reader_model"),
            timeout_seconds=float(config.get("timeout_seconds", 5.0)),
            max_retries=int(config.get("max_retries", 0)),
            temperature=float(config.get("temperature", 0.2)),
            top_p=float(config.get("top_p", 0.9)),
            max_tokens=int(config.get("max_tokens", 96)),
            log_enabled=bool(config.get("log_enabled", True)),
            log_path=str(log_path) if log_path else None,
        )


@dataclass(frozen=True)
class AirReadingInferenceResult:
    success: bool
    prompt: str
    raw_output: str | None
    constraint: str | None
    model_name: str | None
    duration_ms: int
    error: str | None = None


class AirReadingOnlineClient:
    def __init__(self, config: AirReadingInferenceConfig):
        self.config = config
        self._client = None

    async def generate_constraint(
        self,
        reply_prompt: str,
        *,
        supplemental_sections: list[tuple[str, str]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AirReadingInferenceResult:
        prompt = build_air_reading_strategy_prompt(
            reply_prompt,
            supplemental_sections=supplemental_sections,
        )
        started_at = time.time()

        try:
            completion = await self._get_client().chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
            )
            choice = completion.choices[0] if completion.choices else None
            message = getattr(choice, "message", None)
            raw_output = str(getattr(message, "content", "") or "").strip()
            constraint = validate_air_reading_constraint(raw_output)
            result = AirReadingInferenceResult(
                success=True,
                prompt=prompt,
                raw_output=raw_output,
                constraint=constraint,
                model_name=str(getattr(completion, "model", None) or self.config.model_name),
                duration_ms=int((time.time() - started_at) * 1000),
            )
        except Exception as exc:
            result = AirReadingInferenceResult(
                success=False,
                prompt=prompt,
                raw_output=None,
                constraint=None,
                model_name=self.config.model_name,
                duration_ms=int((time.time() - started_at) * 1000),
                error=str(exc),
            )

        self._append_log(result=result, metadata=metadata or {})
        return result

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
                max_retries=self.config.max_retries,
                http_client=httpx.AsyncClient(
                    timeout=self.config.timeout_seconds,
                    trust_env=False,
                ),
            )
        return self._client

    def _append_log(self, *, result: AirReadingInferenceResult, metadata: dict[str, Any]) -> None:
        if not self.config.log_enabled or not self.config.log_path:
            return

        output_path = Path(self.config.log_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.time(),
            "config": {
                "model_name": self.config.model_name,
                "shadow_mode": self.config.shadow_mode,
                "base_url": self.config.base_url,
                "timeout_seconds": self.config.timeout_seconds,
                "max_retries": self.config.max_retries,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            },
            "metadata": metadata,
            "result": asdict(result),
            "prompt_sha1": hashlib.sha1(result.prompt.encode("utf-8")).hexdigest(),
        }
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
