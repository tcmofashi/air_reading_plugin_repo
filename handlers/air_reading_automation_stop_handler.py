from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.air_reading_automation_service import get_air_reading_automation_service


class AirReadingAutomationStopHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_STOP
    handler_name: str = "air_reading_automation_stop_handler"
    handler_description: str = "停止 Air-Reading 自动离线批处理、训练和上线循环"
    weight: int = 2
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        stopped = await get_air_reading_automation_service().stop()
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="Air-Reading 自动循环已停止" if stopped else "Air-Reading 自动循环未运行",
                timestamp=0.0,
                extra_info={"stopped": stopped},
            ),
            None,
        )
