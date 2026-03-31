from __future__ import annotations

import asyncio
import contextlib

from src.common.logger import get_logger

from .runtime_capture_storage import get_runtime_capture_storage


logger = get_logger("runtime_capture")


class RuntimeCaptureFinalizerService:
    def __init__(self):
        self._task: asyncio.Task | None = None
        self._interval_seconds: float = 30.0

    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, interval_seconds: float = 30.0) -> bool:
        if self.is_running():
            return False
        self._interval_seconds = max(1.0, float(interval_seconds))
        self._task = asyncio.create_task(self._run_loop(), name="air_reading_runtime_capture_finalizer")
        logger.info(f"[RuntimeCapture] background finalizer started. interval_seconds={self._interval_seconds}")
        return True

    async def stop(self) -> bool:
        if self._task is None:
            return False
        task = self._task
        self._task = None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        logger.info("[RuntimeCapture] background finalizer stopped.")
        return True

    async def _run_loop(self) -> None:
        while True:
            try:
                completed_paths = get_runtime_capture_storage().finalize_expired_sessions()
                if completed_paths:
                    logger.info(f"[RuntimeCapture] background finalizer completed {len(completed_paths)} samples.")
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[RuntimeCapture] background finalizer failed.")
            await asyncio.sleep(self._interval_seconds)


_runtime_capture_finalizer_service: RuntimeCaptureFinalizerService | None = None


def get_runtime_capture_finalizer_service() -> RuntimeCaptureFinalizerService:
    global _runtime_capture_finalizer_service
    if _runtime_capture_finalizer_service is None:
        _runtime_capture_finalizer_service = RuntimeCaptureFinalizerService()
    return _runtime_capture_finalizer_service
