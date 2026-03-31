import json
from pathlib import Path
from typing import Any


class ReplyLogReplayConverter:
    DEFAULT_SCHEMA_VERSION = "1.0"

    def __init__(self, reply_log_dir: str | Path = "logs/reply", output_dir: str | Path | None = None):
        self.reply_log_dir = Path(reply_log_dir)
        if output_dir is None:
            output_dir = Path(__file__).resolve().parents[1] / "data" / "reply_log_replay_evidence"
        self.output_dir = Path(output_dir)
        self.samples_dir = self.output_dir / "samples"
        self.index_path = self.output_dir / "index.json"
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    def convert(self, limit: int | None = None) -> list[Path]:
        converted_paths: list[Path] = []
        for reply_log_path in self._iter_reply_logs(limit=limit):
            payload = self._load_json_file(reply_log_path)
            if not isinstance(payload, dict):
                continue
            artifact = self._build_replay_evidence(payload, reply_log_path)
            output_path = self.samples_dir / f"{artifact['sample_id']}.json"
            self._write_json_atomic(output_path, artifact)
            converted_paths.append(output_path)

        self._write_json_atomic(self.index_path, [str(path) for path in converted_paths])
        return converted_paths

    def _iter_reply_logs(self, limit: int | None = None) -> list[Path]:
        files = sorted(self.reply_log_dir.glob("*/*.json"))
        if limit is not None:
            return files[:limit]
        return files

    def _build_replay_evidence(self, reply_log: dict[str, Any], reply_log_path: Path) -> dict[str, Any]:
        sample_id = self._build_sample_id(reply_log, reply_log_path)
        timestamp = reply_log.get("timestamp")
        stream_id = str(reply_log.get("chat_id") or reply_log_path.parent.name)
        prompt = self._clean_text(reply_log.get("prompt"))
        output = self._clean_text(reply_log.get("output"))
        reasoning = self._clean_text(reply_log.get("reasoning"))

        return {
            "schema_version": self.DEFAULT_SCHEMA_VERSION,
            "sample_id": sample_id,
            "stream_id": stream_id,
            "created_at": self._format_timestamp(timestamp),
            "capture_status": "imported_from_reply_logs",
            "source_message": {
                "message_id": None,
                "time": timestamp,
                "platform": None,
            },
            "runtime_evidence": {
                "llm_prompt": prompt or None,
                "llm_messages": None,
                "response": {
                    "content": output or None,
                    "reasoning": reasoning or None,
                    "model": reply_log.get("model"),
                    "tool_calls": None,
                },
            },
            "follow_up_messages": [],
            "metadata": {
                "is_group_message": None,
                "is_private_message": None,
                "additional_data": {},
                "reply_log": {
                    "source_path": str(reply_log_path),
                    "processed_output": self._to_jsonable(reply_log.get("processed_output")),
                    "timing": self._to_jsonable(reply_log.get("timing")),
                    "think_level": reply_log.get("think_level"),
                    "success": bool(reply_log.get("success", True)),
                    "error": reply_log.get("error"),
                },
            },
        }

    def _build_sample_id(self, reply_log: dict[str, Any], reply_log_path: Path) -> str:
        timestamp = reply_log.get("timestamp")
        timestamp_ms = int(float(timestamp) * 1000) if isinstance(timestamp, (int, float)) else 0
        return f"{timestamp_ms}_{reply_log_path.stem}"

    def _format_timestamp(self, timestamp: Any) -> str | None:
        if not isinstance(timestamp, (int, float)):
            return None
        from datetime import datetime

        return datetime.fromtimestamp(float(timestamp)).isoformat()

    def _clean_text(self, value: Any) -> str:
        return str(value).strip() if value is not None else ""

    def _load_json_file(self, path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_json_atomic(self, output_path: Path, payload: Any) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        temp_path.replace(output_path)

    def _to_jsonable(self, value: Any) -> Any:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(key): self._to_jsonable(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._to_jsonable(item) for item in value]
        if isinstance(value, tuple):
            return [self._to_jsonable(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return str(value)
