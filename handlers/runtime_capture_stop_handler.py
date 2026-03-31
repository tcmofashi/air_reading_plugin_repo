from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.runtime_capture_finalizer import get_runtime_capture_finalizer_service


class RuntimeCaptureStopHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_STOP
    handler_name: str = "runtime_capture_stop_handler"
    handler_description: str = "停止运行时采样后台时间窗结算任务"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        stopped = await get_runtime_capture_finalizer_service().stop()
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="运行时采样后台 finalizer 已停止" if stopped else "运行时采样后台 finalizer 未运行",
                timestamp=0.0,
                extra_info={"stopped": stopped},
            ),
            None,
        )
