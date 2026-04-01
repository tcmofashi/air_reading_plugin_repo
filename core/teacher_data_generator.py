import asyncio
import json
from pathlib import Path

from src.common.logger import get_logger
from src.llm_models.exceptions import RespNotOkException

from .teacher_llm import TeacherLLM
from .teacher_runtime_capture_loader import TeacherRuntimeCaptureLoader
from .teacher_sample_loader import TeacherSourceSample
from .teacher_status_tracker import TeacherStatusTracker


logger = get_logger("air_reading_teacher_pipeline")


class TeacherDataGenerator:
    def __init__(
        self,
        source_path: str | Path,
        source_type: str,
        output_dir: str | Path,
        status_dir: str | Path,
        task_name: str,
        teacher_model: str,
        concurrency: int = 3,
    ):
        self.source_path = Path(source_path)
        self.source_type = source_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.status_tracker = TeacherStatusTracker(
            status_dir=status_dir, task_name=task_name, source_archive=source_path
        )
        self.loader = self._build_loader()
        self.teacher_llm = TeacherLLM(teacher_model=teacher_model)
        self.concurrency = max(1, concurrency)
        self.output_path = self.output_dir / "teacher_output.jsonl"

    @staticmethod
    def _stringify_exception(exc: Exception) -> str:
        parts: list[str] = []
        current: Exception | None = exc
        visited: set[int] = set()

        while current is not None and id(current) not in visited:
            visited.add(id(current))
            message = str(current).strip()
            if message:
                parts.append(message)
            next_exc = current.__cause__ if isinstance(current.__cause__, Exception) else current.__context__
            current = next_exc if isinstance(next_exc, Exception) else None

        if not parts:
            return exc.__class__.__name__

        deduped_parts: list[str] = []
        for part in parts:
            if part not in deduped_parts:
                deduped_parts.append(part)
        return " | caused by: ".join(deduped_parts)

    @classmethod
    def _classify_terminal_skip(cls, exc: Exception) -> str | None:
        if not isinstance(exc, RespNotOkException) or exc.status_code != 400:
            return None

        error_text = cls._stringify_exception(exc).lower()
        inspection_markers = (
            "datainspectionfailed",
            "data_inspection_failed",
            "inappropriate content",
            "may contain inappropriate content",
            "输入文本数据可能包含不适宜内容",
            "内容审查",
            "数据审查",
        )
        if any(marker in error_text for marker in inspection_markers):
            return "provider_content_inspection"
        return None

    def _build_loader(self) -> TeacherRuntimeCaptureLoader:
        if self.source_type == "feedback":
            return TeacherRuntimeCaptureLoader(self.source_path)
        raise ValueError(f"Unsupported source type: {self.source_type}")

    async def run(self, limit: int | None = None, resume: bool = True) -> dict[str, int]:
        samples = list(self.loader.iter_samples(limit=limit))
        self.status_tracker.set_total(len(samples))
        done_ids = self.status_tracker.load_done_ids() if resume else set()
        pending_samples = [sample for sample in samples if sample.sample_id not in done_ids]

        semaphore = asyncio.Semaphore(self.concurrency)

        async def worker(sample: TeacherSourceSample) -> None:
            async with semaphore:
                try:
                    result = await self.teacher_llm.generate_label(sample)
                    self._append_output(result.to_record())
                    self.status_tracker.mark_success(sample.sample_id)
                except Exception as exc:
                    error_text = self._stringify_exception(exc)
                    skip_reason = self._classify_terminal_skip(exc)
                    if skip_reason:
                        logger.warning(
                            f"Teacher generation skipped for {sample.sample_id}: "
                            f"{skip_reason} ({error_text})"
                        )
                        self.status_tracker.mark_skipped(sample.sample_id, error_text, reason_code=skip_reason)
                        return
                    logger.error(f"Teacher generation failed for {sample.sample_id}: {error_text}")
                    self.status_tracker.mark_failure(sample.sample_id, error_text)

        await asyncio.gather(*(worker(sample) for sample in pending_samples))
        status = self.status_tracker.status
        return {
            "total": status.total,
            "processed": status.processed,
            "success": status.success,
            "generated": status.success,
            "failed": status.failed,
            "skipped": status.skipped,
        }

    def _append_output(self, payload: dict) -> None:
        with open(self.output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
