from typing import Optional, Tuple

from src.common.logger import get_logger
from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.runtime_capture_storage import get_runtime_capture_storage


logger = get_logger("runtime_capture")


class RuntimeCaptureOnMessageHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.ON_MESSAGE
    handler_name: str = "runtime_capture_on_message_handler"
    handler_description: str = "在 ON_MESSAGE 时完成运行时证据时间窗采集"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        if message is None:
            logger.warning("[RuntimeCapture] ON_MESSAGE handler received empty message.")
            return (True, True, None, None, None)

        logger.debug(
            "[RuntimeCapture] ON_MESSAGE handler triggered. "
            f"stream_id={message.stream_id}, message_id={message.message_base_info.get('message_id')}"
        )

        touched_paths = get_runtime_capture_storage().append_follow_up(message)
        if not touched_paths:
            logger.debug(
                "[RuntimeCapture] ON_MESSAGE handler matched no capture updates. "
                f"stream_id={message.stream_id}, message_id={message.message_base_info.get('message_id')}"
            )
            return (True, True, None, None, None)

        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="已完成前后3分钟聊天记录采集",
                timestamp=0.0,
                extra_info={"artifact_paths": [str(path) for path in touched_paths]},
            ),
            None,
        )
