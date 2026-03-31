from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import httpx

from src.common.logger import get_logger

from .process_lifecycle import build_parent_death_preexec


logger = get_logger("air_reading_vllm")
PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]


def _resolve_path(value: str | Path, *, default: Path) -> Path:
    raw = Path(str(value or default))
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


@dataclass(frozen=True)
class AirReadingManagedVLLMSettings:
    enabled: bool
    reuse_existing: bool
    preferred_port: int
    randomize_port: bool
    cuda_visible_devices: str
    host: str
    startup_timeout_seconds: float
    healthcheck_interval_seconds: float
    force_static_model: bool
    start_script: Path
    log_path: Path
    state_path: Path
    pointer_path: Path

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "AirReadingManagedVLLMSettings":
        config = payload or {}
        return cls(
            enabled=bool(config.get("enabled", False)),
            reuse_existing=bool(config.get("reuse_existing", True)),
            preferred_port=max(1, int(config.get("preferred_port", 8101))),
            randomize_port=bool(config.get("randomize_port", True)),
            cuda_visible_devices=str(config.get("cuda_visible_devices") or "inherit"),
            host=str(config.get("host") or "127.0.0.1"),
            startup_timeout_seconds=max(5.0, float(config.get("startup_timeout_seconds", 240.0))),
            healthcheck_interval_seconds=max(0.2, float(config.get("healthcheck_interval_seconds", 1.0))),
            force_static_model=bool(config.get("force_static_model", True)),
            start_script=_resolve_path(
                config.get("start_script") or "plugins/air_reading_plugin/deployment/start_vllm.sh",
                default=PLUGIN_DIR / "deployment" / "start_vllm.sh",
            ),
            log_path=_resolve_path(
                config.get("log_path") or "plugins/air_reading_plugin/data/deployment_logs/air_reading_vllm_managed.log",
                default=PLUGIN_DIR / "data" / "deployment_logs" / "air_reading_vllm_managed.log",
            ),
            state_path=_resolve_path(
                config.get("state_path") or "plugins/air_reading_plugin/data/deployment_logs/managed_vllm_state.json",
                default=PLUGIN_DIR / "data" / "deployment_logs" / "managed_vllm_state.json",
            ),
            pointer_path=_resolve_path(
                config.get("pointer_path") or "plugins/air_reading_plugin/deployment/current_adapter_path.txt",
                default=PLUGIN_DIR / "deployment" / "current_adapter_path.txt",
            ),
        )


class AirReadingManagedVLLMService:
    def __init__(self):
        self._settings: AirReadingManagedVLLMSettings | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._watch_task: asyncio.Task | None = None
        self._health_task: asyncio.Task | None = None
        self._recovery_task: asyncio.Task | None = None
        self._runtime_base_url: str | None = None
        self._runtime_port: int | None = None
        self._reused_external = False
        self._pointer_signature: str | None = None
        self._lock = asyncio.Lock()
        self._log_handle: TextIO | None = None

    def is_running(self) -> bool:
        if self._reused_external and self._runtime_base_url:
            return True
        return self._process is not None and self._process.returncode is None

    def is_managed_process_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def get_runtime_base_url(self) -> str | None:
        return self._runtime_base_url

    def has_pending_recovery(self) -> bool:
        return self._recovery_task is not None and not self._recovery_task.done()

    def ensure_running_soon(
        self,
        settings: AirReadingManagedVLLMSettings,
        *,
        existing_base_url: str | None = None,
    ) -> bool:
        if self.is_running() or self.has_pending_recovery():
            return False
        self._schedule_recovery(
            self.start(settings, existing_base_url=existing_base_url),
            label="ensure_running",
        )
        return True

    def restart_soon(
        self,
        settings: AirReadingManagedVLLMSettings,
        *,
        existing_base_url: str | None = None,
    ) -> bool:
        if self.has_pending_recovery():
            return False
        if self._settings is None:
            self._settings = settings
        if self.is_running() or self._settings is not None:
            coroutine = self.restart(existing_base_url=existing_base_url)
        else:
            coroutine = self.start(settings, existing_base_url=existing_base_url)
        self._schedule_recovery(coroutine, label="restart")
        return True

    async def start(
        self,
        settings: AirReadingManagedVLLMSettings,
        *,
        existing_base_url: str | None = None,
    ) -> bool:
        async with self._lock:
            if self.is_running():
                return False
            self._settings = settings
            if not settings.enabled:
                self._write_state(
                    {
                        "status": "disabled",
                        "base_url": None,
                        "port": None,
                        "pid": None,
                        "reused_external": False,
                    }
                )
                return False

            if settings.reuse_existing and existing_base_url:
                normalized_base_url = self._normalize_base_url(existing_base_url)
                if await self._is_healthy(normalized_base_url):
                    self._runtime_base_url = normalized_base_url
                    self._runtime_port = self._extract_port(normalized_base_url)
                    self._reused_external = True
                    self._pointer_signature = self._read_pointer_signature(settings.pointer_path)
                    logger.info(
                        f"[AirReadingVLLM] reusing existing service. base_url={self._runtime_base_url}"
                    )
                    self._write_state(
                        {
                            "status": "running",
                            "mode": "reused_external",
                            "base_url": self._runtime_base_url,
                            "port": self._runtime_port,
                            "pid": None,
                            "reused_external": True,
                        }
                    )
                    return True

            port = self._choose_port(settings.preferred_port, settings.randomize_port)
            base_url = f"http://{settings.host}:{port}/v1"
            settings.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(settings.log_path, "a", encoding="utf-8")

            env = os.environ.copy()
            env["VLLM_PORT"] = str(port)
            raw_devices = settings.cuda_visible_devices.strip()
            if raw_devices and raw_devices.lower() != "inherit":
                env["AIR_READER_CUDA_VISIBLE_DEVICES"] = raw_devices
            if settings.force_static_model:
                env["AIR_READER_FORCE_STATIC_MODEL"] = "1"
                env["AIR_READER_FORCE_LORA_MODEL"] = "0"

            process = await asyncio.create_subprocess_exec(
                "bash",
                str(settings.start_script),
                cwd=str(PROJECT_ROOT),
                stdout=self._log_handle,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                preexec_fn=build_parent_death_preexec(),
            )
            self._process = process
            self._runtime_base_url = base_url
            self._runtime_port = port
            self._reused_external = False
            self._pointer_signature = self._read_pointer_signature(settings.pointer_path)

            healthy = await self._wait_until_healthy(
                base_url,
                timeout_seconds=settings.startup_timeout_seconds,
                interval_seconds=settings.healthcheck_interval_seconds,
            )
            if not healthy:
                await self._terminate_process_locked()
                logger.warning(f"[AirReadingVLLM] managed service startup failed. base_url={base_url}")
                self._write_state(
                    {
                        "status": "failed",
                        "mode": "managed_child",
                        "base_url": base_url,
                        "port": port,
                        "pid": process.pid,
                        "reused_external": False,
                    }
                )
                return False

            self._watch_task = asyncio.create_task(
                self._watch_process(process),
                name="air_reading_managed_vllm_watch",
            )
            self._health_task = asyncio.create_task(
                self._watch_health(process, base_url, settings),
                name="air_reading_managed_vllm_health",
            )
            logger.info(
                f"[AirReadingVLLM] managed service started. pid={process.pid}, base_url={base_url}"
            )
            self._write_state(
                {
                    "status": "running",
                    "mode": "managed_child",
                    "base_url": base_url,
                    "port": port,
                    "pid": process.pid,
                    "reused_external": False,
                }
            )
            return True

    async def stop(self) -> bool:
        async with self._lock:
            await self._cancel_recovery_task_locked()
            if not self.is_running():
                return False
            if self._reused_external:
                base_url = self._runtime_base_url
                self._clear_runtime_state()
                logger.info(f"[AirReadingVLLM] detached from reused external service. base_url={base_url}")
                self._write_state(
                    {
                        "status": "stopped",
                        "mode": "reused_external",
                        "base_url": base_url,
                        "port": None,
                        "pid": None,
                        "reused_external": True,
                    }
                )
                return True

            await self._terminate_process_locked()
            logger.info("[AirReadingVLLM] managed service stopped.")
            self._write_state(
                {
                    "status": "stopped",
                    "mode": "managed_child",
                    "base_url": None,
                    "port": None,
                    "pid": None,
                    "reused_external": False,
                }
            )
            return True

    async def restart(self, *, existing_base_url: str | None = None) -> bool:
        settings = self._settings
        if settings is None or not settings.enabled:
            return False
        await self.stop()
        return await self.start(settings, existing_base_url=existing_base_url)

    async def reload_if_needed(self) -> bool:
        async with self._lock:
            settings = self._settings
            if settings is None or not self.is_running():
                return False
            current_signature = self._read_pointer_signature(settings.pointer_path)
            if current_signature == self._pointer_signature:
                return False
            if self._reused_external:
                logger.info(
                    "[AirReadingVLLM] promoted adapter changed, but current service is reused external; skip reload."
                )
                self._pointer_signature = current_signature
                return False

            logger.info("[AirReadingVLLM] promoted adapter changed, restarting managed service.")
            await self._terminate_process_locked()
            self._settings = None
        return await self.start(settings, existing_base_url=None)

    async def _watch_process(self, process: asyncio.subprocess.Process) -> None:
        return_code = await process.wait()
        async with self._lock:
            if self._process is process:
                logger.warning(f"[AirReadingVLLM] managed service exited unexpectedly. return_code={return_code}")
                health_task = self._health_task
                self._health_task = None
                if health_task is not None:
                    health_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await health_task
                self._clear_runtime_state()
                self._write_state(
                    {
                        "status": "exited",
                        "mode": "managed_child",
                        "base_url": None,
                        "port": None,
                        "pid": process.pid,
                        "return_code": return_code,
                        "reused_external": False,
                    }
                )

    async def _watch_health(
        self,
        process: asyncio.subprocess.Process,
        base_url: str,
        settings: AirReadingManagedVLLMSettings,
    ) -> None:
        interval_seconds = max(5.0, settings.healthcheck_interval_seconds * 5.0)
        failure_threshold = 3
        grace_seconds = max(30.0, min(settings.startup_timeout_seconds, 120.0))
        start_time = time.monotonic()
        consecutive_failures = 0

        while True:
            await asyncio.sleep(interval_seconds)
            async with self._lock:
                if self._process is not process or process.returncode is not None:
                    return
            if await self._is_healthy(base_url):
                consecutive_failures = 0
                continue
            if (time.monotonic() - start_time) < grace_seconds:
                continue
            consecutive_failures += 1
            if consecutive_failures < failure_threshold:
                continue
            async with self._lock:
                if self._process is not process or process.returncode is not None:
                    return
                self._write_state(
                    {
                        "status": "unhealthy",
                        "mode": "managed_child",
                        "base_url": base_url,
                        "port": self._runtime_port,
                        "pid": process.pid,
                        "reused_external": False,
                    }
                )
            logger.warning(
                f"[AirReadingVLLM] managed service healthcheck failed repeatedly, scheduling restart. "
                f"pid={process.pid}, base_url={base_url}"
            )
            self.restart_soon(settings, existing_base_url=None)
            return

    async def _terminate_process_locked(self) -> None:
        await self._cancel_recovery_task_locked()
        watch_task = self._watch_task
        self._watch_task = None
        if watch_task is not None:
            watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch_task
        health_task = self._health_task
        self._health_task = None
        if health_task is not None:
            health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await health_task

        process = self._process
        self._process = None
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=15)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        self._clear_runtime_state()

    def _clear_runtime_state(self) -> None:
        self._runtime_base_url = None
        self._runtime_port = None
        self._reused_external = False
        self._pointer_signature = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    async def _cancel_recovery_task_locked(self) -> None:
        recovery_task = self._recovery_task
        if recovery_task is None or recovery_task.done():
            self._recovery_task = None
            return
        if recovery_task is asyncio.current_task():
            return
        self._recovery_task = None
        recovery_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await recovery_task

    def _schedule_recovery(self, coroutine: Any, *, label: str) -> None:
        task = asyncio.create_task(coroutine, name=f"air_reading_vllm_{label}")
        self._recovery_task = task

        def _finalize(done_task: asyncio.Task) -> None:
            if self._recovery_task is done_task:
                self._recovery_task = None
            try:
                done_task.result()
            except asyncio.CancelledError:
                logger.info(f"[AirReadingVLLM] background {label} task cancelled.")
            except Exception:
                logger.exception(f"[AirReadingVLLM] background {label} task failed.")

        task.add_done_callback(_finalize)

    async def _wait_until_healthy(self, base_url: str, *, timeout_seconds: float, interval_seconds: float) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self._process is not None and self._process.returncode is not None:
                return False
            if await self._is_healthy(base_url):
                return True
            await asyncio.sleep(interval_seconds)
        return False

    async def _is_healthy(self, base_url: str) -> bool:
        health_url = f"{base_url[:-3]}/health" if base_url.endswith("/v1") else f"{base_url}/health"
        try:
            async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
                response = await client.get(health_url)
            return response.status_code == 200
        except Exception:
            return False

    def _write_state(self, payload: dict[str, Any]) -> None:
        settings = self._settings
        if settings is None:
            return
        settings.state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "timestamp": time.time(),
            "managed_enabled": settings.enabled,
            **payload,
        }
        settings.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _choose_port(self, preferred_port: int, randomize_port: bool) -> int:
        if self._is_port_available(preferred_port):
            return preferred_port
        if not randomize_port:
            return preferred_port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _is_port_available(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        normalized = str(base_url or "").rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = normalized + "/v1"
        return normalized

    @staticmethod
    def _extract_port(base_url: str) -> int | None:
        try:
            return int(base_url.rsplit(":", 1)[-1].split("/", 1)[0])
        except Exception:
            return None

    @staticmethod
    def _read_pointer_signature(pointer_path: Path) -> str | None:
        if not pointer_path.exists():
            return None
        raw_value = pointer_path.read_text(encoding="utf-8").strip()
        return raw_value or None


_air_reading_managed_vllm_service: AirReadingManagedVLLMService | None = None


def get_air_reading_managed_vllm_service() -> AirReadingManagedVLLMService:
    global _air_reading_managed_vllm_service
    if _air_reading_managed_vllm_service is None:
        _air_reading_managed_vllm_service = AirReadingManagedVLLMService()
    return _air_reading_managed_vllm_service
