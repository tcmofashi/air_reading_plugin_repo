import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class TeacherPipelineStatus:
    task_name: str
    source_archive: str
    total: int = 0
    processed: int = 0
    success: int = 0
    failed: int = 0
    skipped: int = 0
    last_sample_id: str | None = None
    started_at: str | None = None
    updated_at: str | None = None


class TeacherStatusTracker:
    def __init__(self, status_dir: str | Path, task_name: str, source_archive: str | Path):
        self.status_dir = Path(status_dir)
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_path = self.status_dir / "pipeline.json"
        self.done_path = self.status_dir / "done_ids.jsonl"
        self.errors_path = self.status_dir / "errors.jsonl"
        now = datetime.now().isoformat()
        self.status = TeacherPipelineStatus(
            task_name=task_name,
            source_archive=str(source_archive),
            started_at=now,
            updated_at=now,
        )

    def set_total(self, total: int) -> None:
        self.status.total = total
        self._save()

    def mark_success(self, sample_id: str) -> None:
        self.status.processed += 1
        self.status.success += 1
        self.status.last_sample_id = sample_id
        self.status.updated_at = datetime.now().isoformat()
        self._append_jsonl(self.done_path, {"sample_id": sample_id, "disposition": "success"})
        self._save()

    def mark_failure(self, sample_id: str, error: str) -> None:
        self.status.processed += 1
        self.status.failed += 1
        self.status.last_sample_id = sample_id
        self.status.updated_at = datetime.now().isoformat()
        self._append_jsonl(
            self.errors_path,
            {"sample_id": sample_id, "error": error, "kind": "failure", "terminal": False},
        )
        self._save()

    def mark_skipped(self, sample_id: str, error: str, *, reason_code: str) -> None:
        self.status.processed += 1
        self.status.skipped += 1
        self.status.last_sample_id = sample_id
        self.status.updated_at = datetime.now().isoformat()
        self._append_jsonl(
            self.errors_path,
            {
                "sample_id": sample_id,
                "error": error,
                "kind": "skipped",
                "terminal": True,
                "reason_code": reason_code,
            },
        )
        self._append_jsonl(
            self.done_path,
            {"sample_id": sample_id, "disposition": "skipped", "reason_code": reason_code},
        )
        self._save()

    def load_done_ids(self) -> set[str]:
        if not self.done_path.exists():
            return set()
        done_ids: set[str] = set()
        for line in self.done_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            sample_id = payload.get("sample_id")
            if sample_id:
                done_ids.add(str(sample_id))
        return done_ids

    def _save(self) -> None:
        temp_path = self.pipeline_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(asdict(self.status), ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self.pipeline_path)

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
