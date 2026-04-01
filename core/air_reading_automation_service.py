from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.common.logger import get_logger

from .config_loader import load_air_reading_config
from .air_reading_vllm_service import AirReadingManagedVLLMSettings, get_air_reading_managed_vllm_service
from .process_lifecycle import build_parent_death_preexec
from ..offline.run_air_reading_batch import DEFAULT_CONFIG_PATH
from ..offline.run_air_reading_cycle import load_training_pipeline_config


logger = get_logger("air_reading_automation")
PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]
_TRAINING_PROCESS_MARKERS = (
    "plugins.air_reading_plugin.training.train_lora",
    "plugins.air_reading_plugin.offline.run_air_reading_cycle",
)


def _parse_cuda_visible_devices(raw_value: str | None) -> set[str] | None:
    if raw_value is None:
        return None
    normalized = raw_value.strip()
    if not normalized or normalized.lower() in {"inherit", "auto"}:
        return None
    devices = {part.strip() for part in normalized.split(",") if part.strip()}
    return devices or None


def _load_managed_vllm_settings(config_path: Path) -> AirReadingManagedVLLMSettings:
    payload = load_air_reading_config(config_path)
    managed_vllm = payload.get("managed_vllm", {})
    if not isinstance(managed_vllm, dict):
        managed_vllm = {}
    return AirReadingManagedVLLMSettings.from_mapping(managed_vllm)


def _should_stop_managed_vllm_for_cycle(config_path: Path) -> bool:
    training_config = load_training_pipeline_config(config_path)
    managed_vllm_settings = _load_managed_vllm_settings(config_path)
    training_devices = _parse_cuda_visible_devices(training_config.cuda_visible_devices)
    serving_devices = _parse_cuda_visible_devices(managed_vllm_settings.cuda_visible_devices)
    if training_devices is None or serving_devices is None:
        return True
    return not training_devices.isdisjoint(serving_devices)


def _find_active_training_processes(*, current_pid: int | None = None) -> list[tuple[int, str]]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid=,args="],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []

    if result.returncode != 0:
        return []

    active_processes: list[tuple[int, str]] = []
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            pid_text, command = line.split(None, 1)
            pid = int(pid_text)
        except ValueError:
            continue
        if current_pid is not None and pid == current_pid:
            continue
        if any(marker in command for marker in _TRAINING_PROCESS_MARKERS):
            active_processes.append((pid, command))
    return active_processes


@dataclass(frozen=True)
class AirReadingAutomationSettings:
    enabled: bool
    immediate_run: bool
    interval_seconds: float
    log_dir: Path
    promote: bool
    config_path: Path

    @classmethod
    def from_mapping(
        cls,
        mapping: dict[str, object] | None,
        *,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> "AirReadingAutomationSettings":
        payload = mapping if isinstance(mapping, dict) else {}
        raw_log_dir = Path(str(payload.get("log_dir") or "plugins/air_reading_plugin/data/offline_runs/automation"))
        if not raw_log_dir.is_absolute():
            raw_log_dir = PROJECT_ROOT / raw_log_dir
        return cls(
            enabled=bool(payload.get("enabled", False)),
            immediate_run=bool(payload.get("immediate_run", False)),
            interval_seconds=max(60.0, float(payload.get("interval_seconds", 43200))),
            log_dir=raw_log_dir,
            promote=bool(payload.get("promote_after_report", True)),
            config_path=config_path,
        )


class AirReadingAutomationService:
    def __init__(self):
        self._task: asyncio.Task | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._settings: AirReadingAutomationSettings | None = None
        self._last_log_path: Path | None = None

    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, settings: AirReadingAutomationSettings) -> bool:
        if self.is_running():
            return False
        if not settings.enabled:
            return False
        self._settings = settings
        self._task = asyncio.create_task(self._run_loop(), name="air_reading_automation_loop")
        logger.info(
            f"[AirReadingAutomation] started. interval_seconds={settings.interval_seconds}, "
            f"immediate_run={settings.immediate_run}, promote={settings.promote}"
        )
        return True

    async def stop(self) -> bool:
        if self._task is None:
            return False
        task = self._task
        self._task = None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        logger.info("[AirReadingAutomation] stopped.")
        return True

    def _build_cycle_command(self) -> list[str]:
        settings = self._require_settings()
        command = [
            sys.executable,
            "-m",
            "plugins.air_reading_plugin.offline.run_air_reading_cycle",
            "--config-path",
            str(settings.config_path),
        ]
        if settings.promote:
            command.append("--promote")
        return command

    async def _run_loop(self) -> None:
        settings = self._require_settings()
        first_iteration = True
        while True:
            try:
                if settings.immediate_run or not first_iteration:
                    await self._run_once()
            except asyncio.CancelledError:
                await self._terminate_process()
                raise
            except Exception:
                logger.exception("[AirReadingAutomation] cycle run failed.")
            first_iteration = False
            await asyncio.sleep(settings.interval_seconds)

    async def _run_once(self) -> None:
        settings = self._require_settings()
        if self._process is not None and self._process.returncode is None:
            logger.warning("[AirReadingAutomation] previous cycle is still running, skip this interval.")
            return
        active_processes = _find_active_training_processes(current_pid=os.getpid())
        if active_processes:
            pid, command = active_processes[0]
            logger.warning(
                f"[AirReadingAutomation] existing training activity detected, skip this interval. "
                f"pid={pid}, command={command}"
            )
            return

        command = self._build_cycle_command()
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = settings.log_dir / f"automation_cycle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self._last_log_path = log_path
        managed_vllm_service = get_air_reading_managed_vllm_service()
        stopped_managed_vllm = False
        should_stop_managed_vllm = _should_stop_managed_vllm_for_cycle(settings.config_path)
        if managed_vllm_service.is_managed_process_running() and should_stop_managed_vllm:
            stopped_managed_vllm = await managed_vllm_service.stop()
            if stopped_managed_vllm:
                logger.info("[AirReadingAutomation] stopped managed Air-Reading vLLM before offline cycle.")
        elif managed_vllm_service.is_managed_process_running():
            logger.info("[AirReadingAutomation] keeping managed Air-Reading vLLM running on a non-training GPU.")

        cycle_env = os.environ.copy()
        cycle_env["AIR_READING_SKIP_DEPLOY_RESTART"] = "1"

        try:
            with open(log_path, "w", encoding="utf-8") as handle:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=str(PROJECT_ROOT),
                    stdout=handle,
                    stderr=asyncio.subprocess.STDOUT,
                    env=cycle_env,
                    preexec_fn=build_parent_death_preexec(),
                )
                self._process = process
                logger.info(f"[AirReadingAutomation] launched cycle. pid={process.pid}, log_path={log_path}")
                return_code = await process.wait()
                self._process = None

            if return_code == 0:
                logger.info(f"[AirReadingAutomation] cycle finished successfully. log_path={log_path}")
            else:
                logger.warning(
                    f"[AirReadingAutomation] cycle finished with failure. "
                    f"return_code={return_code}, log_path={log_path}"
                )
        finally:
            if stopped_managed_vllm:
                restarted = await managed_vllm_service.restart(existing_base_url=None)
                if restarted:
                    logger.info("[AirReadingAutomation] restarted managed Air-Reading vLLM after offline cycle.")
                else:
                    logger.warning("[AirReadingAutomation] failed to restart managed Air-Reading vLLM after offline cycle.")
            else:
                reloaded = await managed_vllm_service.reload_if_needed()
                if reloaded:
                    logger.info("[AirReadingAutomation] reloaded managed Air-Reading vLLM after promotion.")

    async def _terminate_process(self) -> None:
        process = self._process
        self._process = None
        if process is None or process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=15)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
        logger.info("[AirReadingAutomation] terminated running cycle process.")

    def _require_settings(self) -> AirReadingAutomationSettings:
        if self._settings is None:
            raise RuntimeError("Air-Reading automation settings are not initialized.")
        return self._settings


_air_reading_automation_service: AirReadingAutomationService | None = None


def get_air_reading_automation_service() -> AirReadingAutomationService:
    global _air_reading_automation_service
    if _air_reading_automation_service is None:
        _air_reading_automation_service = AirReadingAutomationService()
    return _air_reading_automation_service
