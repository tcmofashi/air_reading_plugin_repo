from __future__ import annotations

from typing import Optional, Tuple

from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.runtime_capture_finalizer import get_runtime_capture_finalizer_service


class RuntimeCaptureStartHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_START
    handler_name: str = "runtime_capture_start_handler"
    handler_description: str = "启动运行时采样后台时间窗结算任务"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        enabled = bool(self.get_config("runtime_capture.finalizer_enabled", True))
        interval_seconds = float(self.get_config("runtime_capture.finalizer_interval_seconds", 30))
        started = False
        if enabled:
            started = get_runtime_capture_finalizer_service().start(interval_seconds=interval_seconds)
        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="运行时采样后台 finalizer 已启动" if started else "运行时采样后台 finalizer 未启动",
                timestamp=0.0,
                extra_info={
                    "enabled": enabled,
                    "interval_seconds": interval_seconds,
                    "started": started,
                },
            ),
            None,
        )
