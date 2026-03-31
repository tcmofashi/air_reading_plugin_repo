from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.air_reading_vllm_service import get_air_reading_managed_vllm_service


class AirReadingVLLMStopHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_STOP
    handler_name: str = "air_reading_vllm_stop_handler"
    handler_description: str = "停止插件托管的 Air-Reading vLLM 服务"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        stopped = await get_air_reading_managed_vllm_service().stop()
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="Air-Reading vLLM 已停止" if stopped else "Air-Reading vLLM 未运行",
                timestamp=0.0,
                extra_info={"stopped": stopped},
            ),
            None,
        )
