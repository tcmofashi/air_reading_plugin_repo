from pathlib import Path
import json
from typing import Any, Dict, List, Optional

from src.config.config import global_config

from .runtime_capture_storage import RuntimeCaptureStorage


class RuntimeCaptureRecovery:
    DEFAULT_SAMPLES_DIR = Path("plugins/air_reading_plugin/data/runtime_captures/samples")

    def __init__(self, samples_dir: str | Path | None = None):
        self.samples_dir = Path(samples_dir) if samples_dir is not None else self.DEFAULT_SAMPLES_DIR
        self.capture_storage = RuntimeCaptureStorage(base_dir=self.samples_dir.parent)

    def get_full_backfill(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for sample_path in self._iter_sample_paths():
            record = self._load_record(sample_path)
            if record is not None:
                records.append(record)
        return records

    def get_incremental(self, pointer: Dict[str, Optional[float | int]]) -> List[Dict[str, Any]]:
        pointer_ts = pointer.get("timestamp")
        pointer_id = self._normalize_pointer_id(pointer.get("id"))
        records: List[Dict[str, Any]] = []
        for sample_path in self._iter_sample_paths():
            record = self._load_record(sample_path)
            if record is None:
                continue
            record_ts = float(record.get("timestamp") or 0.0)
            record_id = self._normalize_pointer_id(record.get("id"))
            if pointer_ts is None:
                records.append(record)
                continue
            if record_ts > pointer_ts or (record_ts == pointer_ts and record_id > pointer_id):
                records.append(record)
        return records

    def _iter_sample_paths(self) -> List[Path]:
        self.capture_storage.finalize_expired_sessions()
        if not self.samples_dir.exists():
            return []
        return sorted(self.samples_dir.glob("*.json"), key=self._sample_sort_key)

    def _sample_sort_key(self, sample_path: Path) -> tuple[float, int, str]:
        payload = self._read_json(sample_path)
        if not isinstance(payload, dict):
            return (0.0, 0, sample_path.name)
        source_message = payload.get("source_message", {})
        timestamp = float(source_message.get("time") or 0.0)
        message_id = self._normalize_pointer_id(source_message.get("message_id"))
        return (timestamp, message_id, sample_path.name)

    def _load_record(self, sample_path: Path) -> Optional[Dict[str, Any]]:
        payload = self._read_json(sample_path)
        if not isinstance(payload, dict):
            return None
        if payload.get("capture_status") != "completed":
            return None

        runtime_evidence = (
            payload.get("runtime_evidence", {}) if isinstance(payload.get("runtime_evidence"), dict) else {}
        )
        response_block = (
            runtime_evidence.get("response", {}) if isinstance(runtime_evidence.get("response"), dict) else {}
        )
        response = str(response_block.get("content") or "").strip()
        prompt = str(runtime_evidence.get("llm_prompt") or "").strip()
        llm_messages = runtime_evidence.get("llm_messages")
        if not response and not prompt and not llm_messages:
            return None

        source_message = payload.get("source_message", {}) if isinstance(payload.get("source_message"), dict) else {}
        timestamp = float(source_message.get("time") or 0.0)
        message_id = source_message.get("message_id")
        pre_reply_messages = self._normalize_follow_ups(payload.get("pre_reply_messages", []))
        follow_up_messages = self._normalize_follow_ups(payload.get("follow_up_messages", []))

        return {
            "id": self._normalize_pointer_id(message_id),
            "sample_id": payload.get("sample_id"),
            "message_id": message_id,
            "timestamp": timestamp,
            "chat_id": payload.get("stream_id"),
            "stream_id": payload.get("stream_id"),
            "bot_response": response,
            "source_message": {
                "id": None,
                "message_id": message_id,
                "timestamp": timestamp,
                "chat_id": payload.get("stream_id"),
                "reply_to": source_message.get("reply_to"),
            },
            "runtime_input": {
                "prompt": prompt or None,
                "messages": self._build_runtime_messages(payload, runtime_evidence, response),
            },
            "annotation_context": {
                "persona": self._get_persona(),
                "follow_up_messages": follow_up_messages,
                "evaluation_request": {
                    "role": "user",
                    "content": "请根据 reply prompt 原文、bot 回复和后续聊天反应评估这次回复。reason 只能依据 reply prompt 原文和 bot 回复本身推断。",
                },
                "evaluation_rules": [
                    "overall.confidence 取值 0 到 1，表示评估置信度，也近似代表用户是否真的在和 bot 互动。",
                    "overall.popularity 取值 -1 到 1，0 为中性，正数代表正向反应，负数代表负向反应。",
                    "overall.reason 只能依据 reply prompt 原文和 bot 回复本身推断，不能从后续反应反推。",
                    "follow_up_messages 仅用于判断 confidence 与 popularity，不可用于反推 reason。",
                ],
            },
            "target": {"overall": {"confidence": 0.0, "popularity": 0.0, "reason": ""}},
            "metadata": {
                "capture_status": payload.get("capture_status"),
                "created_at": payload.get("created_at"),
                "platform": source_message.get("platform"),
                "group_id": source_message.get("group_id"),
                "group_name": source_message.get("group_name"),
                "sender_user_id": source_message.get("user_id"),
                "sender_user_nickname": source_message.get("user_nickname"),
                "sender_user_cardname": source_message.get("user_cardname"),
                "capture_window": payload.get("capture_window"),
                "pre_reply_messages": pre_reply_messages,
                "is_group_message": payload.get("metadata", {}).get("is_group_message")
                if isinstance(payload.get("metadata"), dict)
                else None,
                "is_private_message": payload.get("metadata", {}).get("is_private_message")
                if isinstance(payload.get("metadata"), dict)
                else None,
                "additional_data": payload.get("metadata", {}).get("additional_data", {})
                if isinstance(payload.get("metadata"), dict)
                else {},
            },
        }

    def _build_runtime_messages(
        self, payload: dict[str, Any], runtime_evidence: dict[str, Any], response: str
    ) -> List[Dict[str, str]]:
        pre_reply_messages = self._build_context_messages(payload.get("pre_reply_messages"))
        if pre_reply_messages:
            if response and (
                not pre_reply_messages
                or pre_reply_messages[-1].get("role") != "assistant"
                or pre_reply_messages[-1].get("content") != response
            ):
                pre_reply_messages.append({"role": "assistant", "content": response})
            return pre_reply_messages

        llm_messages = runtime_evidence.get("llm_messages")
        if isinstance(llm_messages, list) and llm_messages:
            messages: List[Dict[str, str]] = []
            for item in llm_messages:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content") or "").strip()
                if not content:
                    continue
                messages.append({"role": str(item.get("role") or "user"), "content": content})
            if response and (
                not messages or messages[-1].get("role") != "assistant" or messages[-1].get("content") != response
            ):
                messages.append({"role": "assistant", "content": response})
            return messages

        prompt = str(runtime_evidence.get("llm_prompt") or "").strip()
        messages: List[Dict[str, str]] = []
        if prompt:
            messages.append({"role": "user", "content": prompt})
        if response:
            messages.append({"role": "assistant", "content": response})
        return messages

    def _build_context_messages(self, raw_messages: Any) -> List[Dict[str, str]]:
        if not isinstance(raw_messages, list):
            return []
        messages: List[Dict[str, str]] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            messages.append({"role": str(item.get("role") or "user"), "content": content})
        return messages

    def _normalize_follow_ups(self, follow_up_messages: Any) -> List[Dict[str, Any]]:
        if not isinstance(follow_up_messages, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in follow_up_messages:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            normalized.append(
                {
                    "id": item.get("message_id"),
                    "message_id": item.get("message_id"),
                    "timestamp": item.get("time"),
                    "role": item.get("role", "user"),
                    "speaker_label": item.get("speaker_label") or item.get("user_nickname") or item.get("role", "user"),
                    "user_id": item.get("user_id"),
                    "user_nickname": item.get("user_nickname"),
                    "reply_to": item.get("reply_to"),
                    "content": content,
                    "raw_message": item.get("raw_message"),
                }
            )
        return normalized

    def _get_persona(self) -> Dict[str, Any]:
        personality = global_config.personality
        return {
            "personality": personality.personality,
            "reply_style": personality.reply_style,
            "states": personality.states,
        }

    def _read_json(self, sample_path: Path) -> Any:
        with open(sample_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _normalize_pointer_id(self, value: Any) -> int:
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return 0
