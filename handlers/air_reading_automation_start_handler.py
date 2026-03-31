from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.air_reading_automation_service import (
    AirReadingAutomationSettings,
    get_air_reading_automation_service,
)


class AirReadingAutomationStartHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_START
    handler_name: str = "air_reading_automation_start_handler"
    handler_description: str = "启动 Air-Reading 自动离线批处理、训练和上线循环"
    weight: int = 2
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        settings = AirReadingAutomationSettings.from_mapping(self.get_config("automation", {}))
        started = get_air_reading_automation_service().start(settings)
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="Air-Reading 自动循环已启动" if started else "Air-Reading 自动循环未启动",
                timestamp=0.0,
                extra_info={
                    "enabled": settings.enabled,
                    "immediate_run": settings.immediate_run,
                    "interval_seconds": settings.interval_seconds,
                    "promote": settings.promote,
                    "started": started,
                },
            ),
            None,
        )
