import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.chat.utils.utils import is_bot_self
from src.common.logger import get_logger
from src.config.config import global_config
from src.plugin_system.apis import message_api
from src.plugin_system.base.component_types import MaiMessages


logger = get_logger("runtime_capture")


class RuntimeCaptureStorage:
    DEFAULT_SCHEMA_VERSION = "1.1"
    DEFAULT_MAX_FOLLOW_UP_MESSAGES = 5
    DEFAULT_CAPTURE_WINDOW_SECONDS = 180
    REPLY_ANCHOR_LOOKAHEAD_SECONDS = 30.0

    def __init__(
        self,
        base_dir: str | Path | None = None,
        max_follow_up_messages: int = DEFAULT_MAX_FOLLOW_UP_MESSAGES,
        capture_window_seconds: int = DEFAULT_CAPTURE_WINDOW_SECONDS,
    ):
        if base_dir is None:
            base_dir = Path(__file__).resolve().parents[1] / "data" / "runtime_captures"
        self.base_dir = Path(base_dir)
        self.samples_dir = self.base_dir / "samples"
        self.active_sessions_path = self.base_dir / "active_sessions.json"
        self.max_follow_up_messages = max_follow_up_messages
        self.capture_window_seconds = max(1, int(capture_window_seconds))
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        if not self.active_sessions_path.exists():
            self._write_json_atomic(self.active_sessions_path, [])

    def create_capture(self, message: MaiMessages) -> Path | None:
        self.finalize_expired_sessions(reference_time=time.time())
        runtime_payload = self._build_runtime_payload(message)
        llm_messages = getattr(message, "llm_messages", None)
        if runtime_payload is None:
            logger.debug(
                "[RuntimeCapture] create_capture skipped - empty runtime payload. "
                f"stream_id={message.stream_id}, message_id={self._message_id(message)}, "
                f"has_response={bool((message.llm_response_content or '').strip())}, "
                f"has_prompt={bool((message.llm_prompt or '').strip())}, "
                f"has_messages={bool(llm_messages)}"
            )
            return None

        sample_id = self._sample_id(message)
        output_path = self.samples_dir / f"{sample_id}.json"
        reference_time = time.time()
        window_start_time, window_end_time = self._build_window_bounds(reference_time)
        payload = {
            "schema_version": self.DEFAULT_SCHEMA_VERSION,
            "sample_id": sample_id,
            "stream_id": message.stream_id,
            "created_at": datetime.now().isoformat(),
            "capture_status": "collecting",
            "source_message": self._copy_dict(message.message_base_info),
            "runtime_evidence": runtime_payload,
            "pre_reply_messages": [],
            "follow_up_messages": [],
            "capture_window": {
                "reference_time": reference_time,
                "reply_anchor_time": None,
                "reply_anchor_message_id": None,
                "start_time": window_start_time,
                "end_time": window_end_time,
                "seconds_before": self.capture_window_seconds,
                "seconds_after": self.capture_window_seconds,
            },
            "metadata": {
                "is_group_message": message.is_group_message,
                "is_private_message": message.is_private_message,
                "additional_data": self._to_jsonable(message.additional_data),
            },
        }
        self._write_json_atomic(output_path, payload)
        self._upsert_active_session(
            {
                "sample_id": sample_id,
                "stream_id": message.stream_id,
                "artifact_path": str(output_path),
                "reference_time": reference_time,
                "window_end_time": window_end_time,
                "capture_window_seconds": self.capture_window_seconds,
                "mode": "time_window",
                "created_at": payload["created_at"],
            }
        )
        logger.info(
            "[RuntimeCapture] create_capture created sample. "
            f"sample_id={sample_id}, stream_id={message.stream_id}, message_id={self._message_id(message)}, "
            f"output_path={output_path}"
        )
        return output_path

    def append_follow_up(self, message: MaiMessages) -> list[Path]:
        reference_time = max(self._message_time(message), time.time())
        touched_paths = self.finalize_expired_sessions(reference_time=reference_time)
        if not touched_paths:
            logger.debug(
                "[RuntimeCapture] append_follow_up found no expired capture to finalize. "
                f"stream_id={message.stream_id}, message_id={self._message_id(message)}"
            )
        return touched_paths

    def finalize_expired_sessions(self, reference_time: float | None = None) -> list[Path]:
        current_time = float(reference_time if reference_time is not None else time.time())
        sessions = self._load_active_sessions()
        if not sessions:
            return []

        updated_sessions: list[dict[str, Any]] = []
        completed_paths: list[Path] = []
        sessions_changed = False

        for session in sessions:
            normalized_session, upgraded = self._normalize_session(session)
            if normalized_session is None:
                sessions_changed = True
                continue
            if upgraded:
                sessions_changed = True

            window_end_time = self._session_window_end_time(normalized_session)
            if window_end_time <= current_time:
                artifact_path = Path(str(normalized_session.get("artifact_path", "")))
                if self._finalize_capture(normalized_session, artifact_path):
                    completed_paths.append(artifact_path)
                sessions_changed = True
                continue

            updated_sessions.append(normalized_session)

        if sessions_changed or len(updated_sessions) != len(sessions):
            self._write_json_atomic(self.active_sessions_path, updated_sessions)

        return self._dedupe_paths(completed_paths)

    def _build_runtime_payload(self, message: MaiMessages) -> dict[str, Any] | None:
        response_content = (message.llm_response_content or "").strip()
        prompt = (message.llm_prompt or "").strip()
        llm_messages = self._to_jsonable(getattr(message, "llm_messages", None))
        if not response_content and not prompt and not llm_messages:
            return None

        return {
            "llm_prompt": prompt or None,
            "llm_messages": llm_messages,
            "response": {
                "content": response_content or None,
                "reasoning": message.llm_response_reasoning or None,
                "model": message.llm_response_model or None,
                "tool_calls": self._to_jsonable(message.llm_response_tool_call),
            },
        }

    def _build_follow_up_payload(self, message: MaiMessages) -> dict[str, Any] | None:
        content = (message.plain_text or "").strip()
        if not content:
            return None
        base_info = self._copy_dict(message.message_base_info)
        return {
            "message_id": base_info.get("message_id"),
            "time": base_info.get("time"),
            "platform": base_info.get("platform"),
            "group_id": base_info.get("group_id"),
            "group_name": base_info.get("group_name"),
            "user_id": base_info.get("user_id"),
            "user_cardname": base_info.get("user_cardname"),
            "user_nickname": base_info.get("user_nickname"),
            "role": "user",
            "speaker_label": base_info.get("user_cardname") or base_info.get("user_nickname") or "user",
            "content": content,
            "raw_message": message.raw_message,
        }

    def _normalize_session(self, session: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        if not isinstance(session, dict):
            return None, False

        artifact_path = Path(str(session.get("artifact_path", "")))
        if not artifact_path.exists():
            logger.warning(
                "[RuntimeCapture] normalize_session dropped missing artifact. "
                f"sample_id={session.get('sample_id')}, artifact_path={artifact_path}"
            )
            return None, False

        payload = self._load_json_file(artifact_path)
        if not isinstance(payload, dict):
            logger.warning(
                "[RuntimeCapture] normalize_session dropped invalid payload. "
                f"sample_id={session.get('sample_id')}, artifact_path={artifact_path}"
            )
            return None, False

        capture_window = payload.get("capture_window")
        if isinstance(capture_window, dict) and capture_window.get("end_time") is not None:
            reference_time = self._coerce_timestamp(
                capture_window.get("reference_time"),
                fallback=self._derive_reference_time(payload, session),
            )
            window_end_time = self._coerce_timestamp(
                capture_window.get("end_time"),
                fallback=reference_time + self.capture_window_seconds,
            )
            capture_window_seconds = self._coerce_int(
                capture_window.get("seconds_after"),
                fallback=self.capture_window_seconds,
            )
            normalized_session = dict(session)
            normalized_session.update(
                {
                    "reference_time": reference_time,
                    "window_end_time": window_end_time,
                    "capture_window_seconds": capture_window_seconds,
                    "mode": "time_window",
                }
            )
            return normalized_session, False

        reference_time = self._derive_reference_time(payload, session)
        window_start_time, window_end_time = self._build_window_bounds(reference_time)
        payload["schema_version"] = self.DEFAULT_SCHEMA_VERSION
        payload["capture_window"] = {
            "reference_time": reference_time,
            "reply_anchor_time": None,
            "reply_anchor_message_id": None,
            "start_time": window_start_time,
            "end_time": window_end_time,
            "seconds_before": self.capture_window_seconds,
            "seconds_after": self.capture_window_seconds,
            "upgraded_from_follow_up_limit": session.get("max_follow_up_messages", self.max_follow_up_messages),
        }
        if not isinstance(payload.get("pre_reply_messages"), list):
            payload["pre_reply_messages"] = []
        if not isinstance(payload.get("follow_up_messages"), list):
            payload["follow_up_messages"] = []
        if payload.get("capture_status") != "completed":
            payload["capture_status"] = "collecting"
        self._write_json_atomic(artifact_path, payload)

        normalized_session = dict(session)
        normalized_session.update(
            {
                "reference_time": reference_time,
                "window_end_time": window_end_time,
                "capture_window_seconds": self.capture_window_seconds,
                "mode": "time_window",
            }
        )
        return normalized_session, True

    def _finalize_capture(self, session: dict[str, Any], artifact_path: Path) -> bool:
        if not artifact_path.exists():
            logger.warning(
                "[RuntimeCapture] finalize_capture skipped - artifact path missing. "
                f"sample_id={session.get('sample_id')}, artifact_path={artifact_path}"
            )
            return False

        payload = self._load_json_file(artifact_path)
        if not isinstance(payload, dict):
            return False
        if payload.get("capture_status") == "completed":
            return False

        capture_window = payload.get("capture_window")
        if not isinstance(capture_window, dict):
            capture_window = {}

        reference_time = self._coerce_timestamp(
            capture_window.get("reference_time"),
            fallback=self._coerce_timestamp(session.get("reference_time"), fallback=time.time()),
        )
        start_time = self._coerce_timestamp(
            capture_window.get("start_time"),
            fallback=reference_time - self.capture_window_seconds,
        )
        end_time = self._coerce_timestamp(
            capture_window.get("end_time"),
            fallback=self._session_window_end_time(session),
        )

        runtime_evidence = payload.get("runtime_evidence", {})
        response_block = runtime_evidence.get("response", {}) if isinstance(runtime_evidence, dict) else {}
        response_content = str(response_block.get("content") or "").strip() if isinstance(response_block, dict) else ""

        stream_id = str(payload.get("stream_id") or session.get("stream_id") or "").strip()
        if stream_id:
            window_messages = self._fetch_window_messages(stream_id=stream_id, start_time=start_time, end_time=end_time)
            reply_anchor_time, reply_anchor_message_id = self._locate_reply_anchor(
                window_messages=window_messages,
                reference_time=reference_time,
                response_content=response_content,
            )
            pre_reply_messages, follow_up_messages = self._split_window_messages(
                window_messages=window_messages,
                reply_anchor_time=reply_anchor_time,
                reply_anchor_message_id=reply_anchor_message_id,
            )
        else:
            logger.warning(
                "[RuntimeCapture] finalize_capture missing stream_id. "
                f"sample_id={session.get('sample_id')}, artifact_path={artifact_path}"
            )
            reply_anchor_time = reference_time
            reply_anchor_message_id = None
            pre_reply_messages = self._sanitize_captured_messages(payload.get("pre_reply_messages"))
            follow_up_messages = self._sanitize_captured_messages(payload.get("follow_up_messages"))

        capture_window.update(
            {
                "reference_time": reference_time,
                "reply_anchor_time": reply_anchor_time,
                "reply_anchor_message_id": reply_anchor_message_id,
                "start_time": start_time,
                "end_time": end_time,
                "seconds_before": self.capture_window_seconds,
                "seconds_after": self.capture_window_seconds,
                "finalized_at": datetime.now().isoformat(),
                "pre_reply_count": len(pre_reply_messages),
                "follow_up_count": len(follow_up_messages),
            }
        )
        payload["schema_version"] = self.DEFAULT_SCHEMA_VERSION
        payload["capture_status"] = "completed"
        payload["capture_window"] = capture_window
        payload["pre_reply_messages"] = pre_reply_messages
        payload["follow_up_messages"] = follow_up_messages
        self._write_json_atomic(artifact_path, payload)

        logger.info(
            "[RuntimeCapture] finalize_capture completed sample. "
            f"sample_id={session.get('sample_id')}, stream_id={stream_id}, "
            f"pre_reply_count={len(pre_reply_messages)}, follow_up_count={len(follow_up_messages)}"
        )
        return True

    def _fetch_window_messages(self, stream_id: str, start_time: float, end_time: float) -> list[Any]:
        try:
            return message_api.get_messages_by_time_in_chat_inclusive(
                chat_id=stream_id,
                start_time=start_time,
                end_time=end_time,
                limit=0,
                limit_mode="latest",
                filter_mai=False,
                filter_command=False,
            )
        except Exception:
            logger.exception(
                "[RuntimeCapture] fetch_window_messages failed. "
                f"stream_id={stream_id}, start_time={start_time}, end_time={end_time}"
            )
            return []

    def _locate_reply_anchor(
        self, window_messages: list[Any], reference_time: float, response_content: str
    ) -> tuple[float, str | None]:
        normalized_response = self._normalize_text(response_content)
        if not normalized_response:
            return reference_time, None

        best_match: tuple[float, str | None] | None = None
        for item in window_messages:
            serialized = self._serialize_window_message(item)
            if serialized is None or serialized.get("role") != "assistant":
                continue
            content = self._normalize_text(str(serialized.get("content") or ""))
            if content != normalized_response:
                continue

            message_time = self._coerce_timestamp(serialized.get("time"), fallback=reference_time)
            if message_time < reference_time - 10.0:
                continue
            if message_time > reference_time + self.REPLY_ANCHOR_LOOKAHEAD_SECONDS:
                continue

            message_id = serialized.get("message_id")
            candidate = (message_time, str(message_id) if message_id is not None else None)
            if best_match is None or abs(candidate[0] - reference_time) < abs(best_match[0] - reference_time):
                best_match = candidate

        if best_match is not None:
            return best_match
        return reference_time, None

    def _split_window_messages(
        self,
        window_messages: list[Any],
        reply_anchor_time: float,
        reply_anchor_message_id: str | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pre_reply_messages: list[dict[str, Any]] = []
        follow_up_messages: list[dict[str, Any]] = []

        for item in window_messages:
            serialized = self._serialize_window_message(item)
            if serialized is None:
                continue

            message_id = serialized.get("message_id")
            normalized_message_id = str(message_id) if message_id is not None else None
            if reply_anchor_message_id and normalized_message_id == reply_anchor_message_id:
                continue

            message_time = self._coerce_timestamp(serialized.get("time"), fallback=reply_anchor_time)
            if message_time < reply_anchor_time:
                pre_reply_messages.append(serialized)
                continue
            if message_time > reply_anchor_time:
                follow_up_messages.append(serialized)
                continue

            if serialized.get("role") == "assistant":
                continue
            pre_reply_messages.append(serialized)

        return pre_reply_messages, follow_up_messages

    def _serialize_window_message(self, message: Any) -> dict[str, Any] | None:
        content = str(getattr(message, "display_message", None) or getattr(message, "processed_plain_text", None) or "").strip()
        if not content:
            return None

        user_info = getattr(message, "user_info", None)
        group_info = getattr(message, "group_info", None)
        platform = str(getattr(user_info, "platform", "") or "")
        user_id = str(getattr(user_info, "user_id", "") or "")
        user_cardname = getattr(user_info, "user_cardname", None)
        user_nickname = getattr(user_info, "user_nickname", None)
        is_bot_message = is_bot_self(platform, user_id)
        speaker_label = (
            str(global_config.bot.nickname or "bot")
            if is_bot_message
            else str(user_cardname or user_nickname or user_id or "user")
        )

        return {
            "message_id": getattr(message, "message_id", None),
            "time": getattr(message, "time", None),
            "platform": platform or None,
            "group_id": getattr(group_info, "group_id", None),
            "group_name": getattr(group_info, "group_name", None),
            "user_id": user_id or None,
            "user_cardname": user_cardname,
            "user_nickname": user_nickname,
            "role": "assistant" if is_bot_message else "user",
            "speaker_label": speaker_label,
            "content": content,
            "reply_to": getattr(message, "reply_to", None),
            "raw_message": content,
        }

    def _sanitize_captured_messages(self, payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, list):
            return []
        sanitized: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            normalized = dict(item)
            normalized["content"] = content
            sanitized.append(normalized)
        return sanitized

    def _build_window_bounds(self, reference_time: float) -> tuple[float, float]:
        return reference_time - self.capture_window_seconds, reference_time + self.capture_window_seconds

    def _derive_reference_time(self, payload: dict[str, Any], session: dict[str, Any]) -> float:
        capture_window = payload.get("capture_window")
        if isinstance(capture_window, dict):
            reference_time = capture_window.get("reference_time")
            if reference_time is not None:
                return self._coerce_timestamp(reference_time, fallback=time.time())

        created_at = payload.get("created_at") or session.get("created_at")
        created_at_ts = self._parse_iso_timestamp(created_at)
        if created_at_ts is not None:
            return created_at_ts

        source_message = payload.get("source_message", {})
        if isinstance(source_message, dict) and source_message.get("time") is not None:
            return self._coerce_timestamp(source_message.get("time"), fallback=time.time())

        return self._coerce_timestamp(session.get("reference_time"), fallback=time.time())

    def _session_window_end_time(self, session: dict[str, Any]) -> float:
        reference_time = self._coerce_timestamp(session.get("reference_time"), fallback=time.time())
        return self._coerce_timestamp(
            session.get("window_end_time"),
            fallback=reference_time + self.capture_window_seconds,
        )

    def _message_time(self, message: MaiMessages) -> float:
        base_info = self._copy_dict(message.message_base_info)
        return self._coerce_timestamp(base_info.get("time"), fallback=time.time())

    def _parse_iso_timestamp(self, value: Any) -> float | None:
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return None

    def _coerce_timestamp(self, value: Any, fallback: float) -> float:
        try:
            numeric = float(value)
            if numeric > 0:
                return numeric
        except (TypeError, ValueError):
            pass
        return float(fallback)

    def _coerce_int(self, value: Any, fallback: int) -> int:
        try:
            numeric = int(value)
            if numeric > 0:
                return numeric
        except (TypeError, ValueError):
            pass
        return int(fallback)

    def _normalize_text(self, value: str) -> str:
        return "".join(str(value).split())

    def _dedupe_paths(self, paths: list[Path]) -> list[Path]:
        unique_paths: list[Path] = []
        seen: set[str] = set()
        for path in paths:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            unique_paths.append(path)
        return unique_paths

    def _sample_id(self, message: MaiMessages) -> str:
        base_info = self._copy_dict(message.message_base_info)
        timestamp = int(float(base_info.get("time") or datetime.now().timestamp()) * 1000)
        message_id = str(base_info.get("message_id") or "msg")
        return f"{timestamp}_{message_id}"

    def _message_id(self, message: MaiMessages) -> Any:
        return self._copy_dict(message.message_base_info).get("message_id")

    def _upsert_active_session(self, session: dict[str, Any]) -> None:
        sessions = self._load_active_sessions()
        sample_id = session.get("sample_id")
        updated_sessions = [item for item in sessions if item.get("sample_id") != sample_id]
        updated_sessions.append(session)
        self._write_json_atomic(self.active_sessions_path, updated_sessions)

    def _load_active_sessions(self) -> list[dict[str, Any]]:
        payload = self._load_json_file(self.active_sessions_path)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return []

    def _load_json_file(self, path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_json_atomic(self, output_path: Path, payload: Any) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        temp_path.replace(output_path)

    def _copy_dict(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {}
        return {str(key): self._to_jsonable(value) for key, value in payload.items()}

    def _to_jsonable(self, value: Any) -> Any:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): self._to_jsonable(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._to_jsonable(item) for item in value]
        if isinstance(value, tuple):
            return [self._to_jsonable(item) for item in value]
        return str(value)


_runtime_capture_storage: RuntimeCaptureStorage | None = None


def get_runtime_capture_storage() -> RuntimeCaptureStorage:
    global _runtime_capture_storage
    if _runtime_capture_storage is None:
        _runtime_capture_storage = RuntimeCaptureStorage()
    return _runtime_capture_storage
