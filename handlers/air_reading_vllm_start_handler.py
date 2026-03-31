from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.air_reading_vllm_service import (
    AirReadingManagedVLLMSettings,
    get_air_reading_managed_vllm_service,
)


class AirReadingVLLMStartHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_START
    handler_name: str = "air_reading_vllm_start_handler"
    handler_description: str = "启动或接管插件内 Air-Reading vLLM 服务"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        settings = AirReadingManagedVLLMSettings.from_mapping(self.get_config("managed_vllm", {}))
        online_config = self.get_config("online_inference", {})
        existing_base_url = None
        if isinstance(online_config, dict):
            existing_base_url = str(online_config.get("base_url") or "").strip() or None

        started = await get_air_reading_managed_vllm_service().start(settings, existing_base_url=existing_base_url)
        runtime_base_url = get_air_reading_managed_vllm_service().get_runtime_base_url()
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="Air-Reading vLLM 已就绪" if started else "Air-Reading vLLM 未启用或保持现状",
                timestamp=0.0,
                extra_info={
                    "enabled": settings.enabled,
                    "started": started,
                    "runtime_base_url": runtime_base_url,
                    "reuse_existing": settings.reuse_existing,
                },
            ),
            None,
        )
