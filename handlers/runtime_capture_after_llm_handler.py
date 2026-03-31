from typing import Optional, Tuple

from src.common.logger import get_logger
from src.plugin_system.base.base_events_handler import BaseEventHandler
from src.plugin_system.base.component_types import CustomEventHandlerResult, EventType, MaiMessages

from ..core.runtime_capture_storage import get_runtime_capture_storage


logger = get_logger("runtime_capture")


class RuntimeCaptureAfterLLMHandler(BaseEventHandler):
    event_type: "EventType | str" = EventType.AFTER_LLM
    handler_name: str = "runtime_capture_after_llm_handler"
    handler_description: str = "在 AFTER_LLM 时采集回放评估所需的原始运行时证据"
    weight: int = 1
    intercept_message: bool = False

    async def execute(
        self, message: MaiMessages | None
    ) -> Tuple[bool, bool, Optional[str], Optional[CustomEventHandlerResult], Optional[MaiMessages]]:
        if message is None:
            logger.warning("[RuntimeCapture] AFTER_LLM handler received empty message.")
            return (True, True, None, None, None)

        logger.debug(
            "[RuntimeCapture] AFTER_LLM handler triggered. "
            f"stream_id={message.stream_id}, message_id={message.message_base_info.get('message_id')}"
        )

        output_path = get_runtime_capture_storage().create_capture(message)
        if output_path is None:
            logger.debug(
                "[RuntimeCapture] AFTER_LLM handler produced no capture file. "
                f"stream_id={message.stream_id}, message_id={message.message_base_info.get('message_id')}"
            )
            return (True, True, None, None, None)

        return (
            True,
            True,
            None,
            CustomEventHandlerResult(
                message="已采集 AFTER_LLM 运行时证据",
                timestamp=0.0,
                extra_info={"artifact_path": str(output_path)},
            ),
            None,
        )
