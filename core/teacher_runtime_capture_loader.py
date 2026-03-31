import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .runtime_capture_storage import RuntimeCaptureStorage
from .teacher_sample_loader import TeacherSourceSample


@dataclass(frozen=True)
class RuntimeCaptureSourceStats:
    total_files: int
    yielded_samples: int


class TeacherRuntimeCaptureLoader:
    def __init__(self, samples_dir: str | Path):
        self.samples_dir = Path(samples_dir)
        self.capture_storage = RuntimeCaptureStorage(base_dir=self.samples_dir.parent)

    def iter_samples(self, limit: int | None = None) -> Iterator[TeacherSourceSample]:
        self.capture_storage.finalize_expired_sessions()
        emitted = 0
        for sample_path in sorted(self.samples_dir.glob("*.json")):
            payload = self._load_json_file(sample_path)
            if not isinstance(payload, dict):
                continue
            if payload.get("capture_status") != "completed":
                continue

            runtime_evidence = payload.get("runtime_evidence", {})
            if not isinstance(runtime_evidence, dict):
                continue
            response = runtime_evidence.get("response", {})
            if not isinstance(response, dict):
                continue

            reply = str(response.get("content") or "").strip()
            prompt = self._extract_prompt(payload, runtime_evidence, reply)
            if not prompt or not reply:
                continue

            source_message = payload.get("source_message", {})
            if not isinstance(source_message, dict):
                source_message = {}

            raw_follow_ups = payload.get("follow_up_messages", [])
            follow_up_messages = [item for item in raw_follow_ups if isinstance(item, dict)]

            yield TeacherSourceSample(
                sample_id=str(payload.get("sample_id") or sample_path.stem),
                chat_id=str(
                    payload.get("stream_id") or source_message.get("group_id") or source_message.get("user_id") or ""
                ),
                timestamp=float(source_message.get("time") or 0.0),
                prompt=prompt,
                reply=reply,
                reasoning=str(response.get("reasoning") or ""),
                model=str(response.get("model") or ""),
                source_path=str(sample_path),
                source_kind="feedback_runtime_capture",
                follow_up_messages=follow_up_messages,
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                return

    def _load_json_file(self, path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _extract_prompt(self, payload: dict[str, Any], runtime_evidence: dict[str, Any], reply: str) -> str:
        prompt = str(runtime_evidence.get("llm_prompt") or "").strip()
        if prompt:
            return prompt

        rendered_llm_messages = self._render_messages(runtime_evidence.get("llm_messages"), reply=reply)
        if rendered_llm_messages:
            return rendered_llm_messages

        return self._render_messages(payload.get("pre_reply_messages"))

    def _render_messages(self, messages: Any, reply: str = "") -> str:
        if not isinstance(messages, list):
            return ""

        rendered: list[str] = []
        normalized_reply = reply.strip()
        for index, item in enumerate(messages):
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            role = str(item.get("role") or "user")
            if (
                normalized_reply
                and index == len(messages) - 1
                and role == "assistant"
                and content == normalized_reply
            ):
                continue
            speaker = item.get("speaker_label") or item.get("user_nickname") or role
            rendered.append(f"- {speaker}: {content}")
        return "\n".join(rendered).strip()
