from functools import wraps
from pathlib import Path
from typing import Any, List

import toml

from src.common.logger import get_logger
from src.plugin_system import (
    BasePlugin,
    register_plugin,
    ConfigField,
)
from src.plugin_system.base.component_types import MaiMessages

from .handlers.air_reading_post_llm_handler import AirReadingPostLLMHandler
from .handlers.air_reading_automation_start_handler import AirReadingAutomationStartHandler
from .handlers.air_reading_automation_stop_handler import AirReadingAutomationStopHandler
from .handlers.air_reading_vllm_start_handler import AirReadingVLLMStartHandler
from .handlers.air_reading_vllm_stop_handler import AirReadingVLLMStopHandler
from .handlers.runtime_capture_after_llm_handler import RuntimeCaptureAfterLLMHandler
from .handlers.runtime_capture_on_message_handler import RuntimeCaptureOnMessageHandler
from .handlers.runtime_capture_start_handler import RuntimeCaptureStartHandler
from .handlers.runtime_capture_stop_handler import RuntimeCaptureStopHandler


logger = get_logger("air_reading_plugin")


def _merge_config_dict(target: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_config_dict(target[key], value)
            continue
        target[key] = value
    return target


def _augment_llm_messages(message: Any, llm_response: Any) -> Any:
    if message is None:
        return None

    if not hasattr(message, "llm_messages"):
        setattr(message, "llm_messages", None)

    raw_messages = getattr(llm_response, "messages", None)
    if raw_messages:
        setattr(message, "llm_messages", list(raw_messages))
    return message


def _patch_maimessages() -> None:
    if not hasattr(MaiMessages, "llm_messages"):
        setattr(MaiMessages, "llm_messages", None)


def _patch_events_manager() -> None:
    from src.plugin_system.core.events_manager import EventsManager

    if getattr(EventsManager, "_air_reading_llm_messages_patched", False):
        return

    original_transform_event_message = EventsManager._transform_event_message
    original_transform_event_without_message = EventsManager._transform_event_without_message

    @wraps(original_transform_event_message)
    def _wrapped_transform_event_message(self, message, llm_prompt=None, llm_response=None):
        transformed = original_transform_event_message(self, message, llm_prompt, llm_response)
        return _augment_llm_messages(transformed, llm_response)

    @wraps(original_transform_event_without_message)
    def _wrapped_transform_event_without_message(
        self, stream_id, llm_prompt=None, llm_response=None, action_usage=None
    ):
        transformed = original_transform_event_without_message(self, stream_id, llm_prompt, llm_response, action_usage)
        return _augment_llm_messages(transformed, llm_response)

    EventsManager._transform_event_message = _wrapped_transform_event_message
    EventsManager._transform_event_without_message = _wrapped_transform_event_without_message
    EventsManager._air_reading_llm_messages_patched = True


def _build_rewrite_capture_message(chat_stream: Any, llm_response: Any) -> MaiMessages | None:
    if chat_stream is None or llm_response is None:
        return None

    prompt = getattr(llm_response, "prompt", None)
    content = getattr(llm_response, "content", None)
    raw_messages = getattr(llm_response, "messages", None)
    llm_messages = list(raw_messages) if raw_messages else None
    if not prompt and not content and not llm_messages:
        return None

    base_info: dict[str, Any] = {}
    raw_message = None
    context = getattr(chat_stream, "context", None)
    if context is not None:
        last_message = context.get_last_message()
        raw_message = getattr(last_message, "raw_message", None)
        message_info = getattr(last_message, "message_info", None)
        if message_info is not None:
            base_info["message_id"] = getattr(message_info, "message_id", None)
            base_info["time"] = getattr(message_info, "time", None)
            platform = getattr(message_info, "platform", None)
            if platform is not None:
                base_info["platform"] = platform
            group_info = getattr(message_info, "group_info", None)
            if group_info is not None:
                base_info["group_id"] = getattr(group_info, "group_id", None)
                base_info["group_name"] = getattr(group_info, "group_name", None)
            user_info = getattr(message_info, "user_info", None)
            if user_info is not None:
                base_info["user_id"] = getattr(user_info, "user_id", None)
                base_info["user_cardname"] = getattr(user_info, "user_cardname", None)
                base_info["user_nickname"] = getattr(user_info, "user_nickname", None)

    capture_message = MaiMessages(
        stream_id=getattr(chat_stream, "stream_id", None),
        llm_prompt=prompt,
        llm_response_content=content,
        llm_response_reasoning=getattr(llm_response, "reasoning", None),
        llm_response_model=getattr(llm_response, "model", None),
        llm_response_tool_call=getattr(llm_response, "tool_calls", None),
        raw_message=raw_message,
        is_group_message=bool(getattr(chat_stream, "group_info", None)),
        is_private_message=not bool(getattr(chat_stream, "group_info", None)),
        additional_data={
            "response_is_processed": True,
            "rewrite_reply": True,
            "selected_expressions": getattr(llm_response, "selected_expressions", None),
            "activated_jargons": getattr(llm_response, "activated_jargons", None),
        },
        message_base_info=base_info,
    )
    setattr(capture_message, "llm_messages", llm_messages)
    return capture_message


def _capture_rewrite_reply(chat_stream: Any, llm_response: Any) -> None:
    capture_message = _build_rewrite_capture_message(chat_stream, llm_response)
    if capture_message is None:
        return

    from .core.runtime_capture_storage import get_runtime_capture_storage

    output_path = get_runtime_capture_storage().create_capture(capture_message)
    if output_path is not None:
        logger.info(f"[AirReadingPlugin] rewrite回复已写入runtime capture: {output_path}")


def _patch_generator_api() -> None:
    from src.plugin_system.apis import generator_api

    if getattr(generator_api, "_air_reading_rewrite_capture_patched", False):
        return
    if hasattr(generator_api, "_capture_rewrite_reply"):
        generator_api._air_reading_rewrite_capture_patched = True
        return

    original_rewrite_reply = generator_api.rewrite_reply

    @wraps(original_rewrite_reply)
    async def _wrapped_rewrite_reply(*args, **kwargs):
        success, llm_response = await original_rewrite_reply(*args, **kwargs)
        if success and llm_response is not None and getattr(llm_response, "content", None):
            chat_stream = kwargs.get("chat_stream")
            if chat_stream is None and args:
                chat_stream = args[0]
            _capture_rewrite_reply(chat_stream, llm_response)
        return success, llm_response

    generator_api.rewrite_reply = _wrapped_rewrite_reply
    generator_api._air_reading_rewrite_capture_patched = True


def _install_host_compatibility() -> None:
    _patch_maimessages()
    _patch_events_manager()
    _patch_generator_api()


@register_plugin
class AirReadingPlugin(BasePlugin):
    """Air-Reading 插件 - 负责在线策略约束、运行时采样与离线训练数据准备。"""

    # 插件基本信息
    plugin_name = "air_reading_plugin"
    enable_plugin = False
    dependencies: List[str] = []
    python_dependencies: List[str] = []
    config_file_name = "config.toml"

    config_section_descriptions = {
        "plugin": "插件基本信息",
    }

    config_schema = {
        "plugin": {
            "config_version": ConfigField(type=str, default="1.0.0", description="配置文件版本"),
            "enabled": ConfigField(type=bool, default=False, description="是否启用插件"),
        },
    }

    def __init__(self, plugin_dir: str):
        super().__init__(plugin_dir)
        _install_host_compatibility()
        self._load_local_config_override()

    def _load_local_config_override(self) -> None:
        local_config_path = Path(self.plugin_dir) / "config.local.toml"
        if not local_config_path.exists():
            return

        try:
            local_config = toml.load(local_config_path)
        except Exception:
            logger.exception(f"[AirReadingPlugin] 读取本地配置覆盖失败: {local_config_path}")
            return

        if not isinstance(local_config, dict):
            logger.warning(f"[AirReadingPlugin] 本地配置格式非法，已跳过: {local_config_path}")
            return

        _merge_config_dict(self.config, local_config)
        plugin_config = self.config.get("plugin") or {}
        if "enabled" in plugin_config:
            self.enable_plugin = bool(plugin_config["enabled"])
            self.plugin_info.enabled = self.enable_plugin
        logger.info(f"[AirReadingPlugin] 已加载本地配置覆盖: {local_config_path}")

    def get_plugin_components(self):
        return [
            (AirReadingVLLMStartHandler.get_handler_info(), AirReadingVLLMStartHandler),
            (RuntimeCaptureStartHandler.get_handler_info(), RuntimeCaptureStartHandler),
            (AirReadingAutomationStartHandler.get_handler_info(), AirReadingAutomationStartHandler),
            (AirReadingVLLMStopHandler.get_handler_info(), AirReadingVLLMStopHandler),
            (RuntimeCaptureStopHandler.get_handler_info(), RuntimeCaptureStopHandler),
            (AirReadingAutomationStopHandler.get_handler_info(), AirReadingAutomationStopHandler),
            (RuntimeCaptureOnMessageHandler.get_handler_info(), RuntimeCaptureOnMessageHandler),
            (AirReadingPostLLMHandler.get_handler_info(), AirReadingPostLLMHandler),
            (RuntimeCaptureAfterLLMHandler.get_handler_info(), RuntimeCaptureAfterLLMHandler),
        ]
