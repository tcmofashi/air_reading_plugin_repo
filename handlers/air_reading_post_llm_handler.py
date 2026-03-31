from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

from src.common.logger import get_logger
from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.air_reading_online_client import AirReadingInferenceConfig, AirReadingOnlineClient
from ..core.air_reading_vllm_service import (
    AirReadingManagedVLLMSettings,
    get_air_reading_managed_vllm_service,
)
from ..core.replyer_replay_prompt import inject_constraint_into_reply_prompt


logger = get_logger("air_reading_online")

_CONSTRAINT_HEADER = "【前置 Air-Reading 回复策略约束】"


def _is_recoverable_online_error(error: str | None) -> bool:
    lowered = str(error or "").strip().lower()
    if not lowered:
        return False
    recoverable_markers = (
        "connection error",
        "connection refused",
        "connect error",
        "refused",
        "timed out",
        "timeout",
        "503",
        "service unavailable",
    )
    return any(marker in lowered for marker in recoverable_markers)


class AirReadingPostLLMHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.POST_LLM
    handler_name: str = "air_reading_post_llm_handler"
    handler_description: str = "在 replyer 主模型调用前插入 Air-Reading 策略约束"
    weight: int = 10
    intercept_message: bool = True

    def __init__(self):
        super().__init__()
        self._recoverable_failure_count = 0

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        if message is None or not str(message.llm_prompt or "").strip():
            return (True, True, None, None, None)

        if _CONSTRAINT_HEADER in str(message.llm_prompt):
            return (True, True, None, None, None)

        config = AirReadingInferenceConfig.from_mapping(self.get_config("online_inference", {}))
        if not config.enabled:
            return (True, True, None, None, None)
        managed_settings = AirReadingManagedVLLMSettings.from_mapping(self.get_config("managed_vllm", {}))
        managed_service = get_air_reading_managed_vllm_service()
        if managed_settings.enabled and not managed_service.is_running():
            scheduled = managed_service.ensure_running_soon(
                managed_settings,
                existing_base_url=config.base_url,
            )
            if scheduled:
                logger.warning(
                    f"[AirReading] managed vLLM is offline, scheduled background start. "
                    f"stream_id={message.stream_id}"
                )

        runtime_base_url = managed_service.get_runtime_base_url()
        if runtime_base_url:
            config = replace(config, base_url=runtime_base_url)

        client = AirReadingOnlineClient(config)
        metadata = {
            "stream_id": message.stream_id,
            "message_id": message.message_base_info.get("message_id"),
            "platform": message.message_base_info.get("platform"),
        }
        result = await client.generate_constraint(
            str(message.llm_prompt or ""),
            metadata=metadata,
        )
        if not result.success or not result.constraint:
            recoverable_error = _is_recoverable_online_error(result.error)
            if recoverable_error:
                self._recoverable_failure_count += 1
            else:
                self._recoverable_failure_count = 0

            restart_failure_threshold = max(
                1,
                int(self.get_config("online_inference.restart_after_consecutive_failures", 3)),
            )
            if (
                managed_settings.enabled
                and recoverable_error
                and self._recoverable_failure_count >= restart_failure_threshold
            ):
                scheduled = managed_service.restart_soon(
                    managed_settings,
                    existing_base_url=None,
                )
                self._recoverable_failure_count = 0
                if scheduled:
                    logger.warning(
                        f"[AirReading] scheduled managed vLLM restart after recoverable error. "
                        f"stream_id={message.stream_id}, error={result.error}"
                    )
            elif recoverable_error:
                logger.warning(
                    f"[AirReading] recoverable online error observed, keep service running for now. "
                    f"stream_id={message.stream_id}, count={self._recoverable_failure_count}/"
                    f"{restart_failure_threshold}, error={result.error}"
                )
            logger.warning(
                f"[AirReading] online inference failed, keep original prompt. "
                f"stream_id={message.stream_id}, error={result.error}"
            )
            return (
                True,
                True,
                None,
                CustomEventHandlerResult(
                    message="Air-Reading 推理失败，已回退原始 prompt",
                    timestamp=0.0,
                    extra_info={
                        "duration_ms": result.duration_ms,
                        "error": result.error,
                        "shadow_mode": config.shadow_mode,
                    },
                ),
                None,
            )

        if config.shadow_mode:
            self._recoverable_failure_count = 0
            logger.info(
                f"[AirReading] shadow inference completed without prompt injection. "
                f"stream_id={message.stream_id}, duration_ms={result.duration_ms}"
            )
            return (
                True,
                True,
                None,
                CustomEventHandlerResult(
                    message="Air-Reading shadow 推理完成",
                    timestamp=0.0,
                    extra_info={
                        "duration_ms": result.duration_ms,
                        "constraint": result.constraint,
                        "shadow_mode": True,
                    },
                ),
                None,
            )

        self._recoverable_failure_count = 0
        updated_prompt = inject_constraint_into_reply_prompt(str(message.llm_prompt or ""), result.constraint)
        message.modify_llm_prompt(updated_prompt, suppress_warning=True)
        logger.info(
            f"[AirReading] injected online constraint into reply prompt. "
            f"stream_id={message.stream_id}, duration_ms={result.duration_ms}"
        )
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="已注入 Air-Reading 策略约束",
                timestamp=0.0,
                extra_info={
                    "duration_ms": result.duration_ms,
                    "constraint": result.constraint,
                    "shadow_mode": False,
                },
            ),
            message,
        )
