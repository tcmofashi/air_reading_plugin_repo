from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from plugins.air_reading_plugin.core.air_reading_online_client import (
    AirReadingInferenceConfig,
    AirReadingOnlineClient,
)
from plugins.air_reading_plugin.offline.replay_latest_reply_logs import select_latest_reply_logs


PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]
DEFAULT_CONFIG_PATH = PLUGIN_DIR / "offline" / "offline_agent_config.local.toml"
DEFAULT_TEMPLATE_CONFIG_PATH = PLUGIN_DIR / "offline" / "offline_agent_config.template.toml"
LEGACY_CONFIG_PATH = PLUGIN_DIR / "offline" / "offline_agent_config.toml"
CONFIG_PATH_ENV = "AIR_READING_CONFIG_PATH"


def _resolve_path(value: str, *, default: Path) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute():
        return raw_path
    return PROJECT_ROOT / raw_path if value else default


@dataclass(frozen=True)
class AgentOfflineSettings:
    mode: str
    run_root: Path
    stop_vllm_before_smoke: bool
    restart_vllm_after_smoke: bool
    run_online_smoke_after_restart: bool
    smoke_reply_log_dir: Path
    smoke_sample_limit: int
    smoke_timeout_seconds: float
    start_command: str
    restart_command: str
    stop_command: str
    online_inference: AirReadingInferenceConfig


def resolve_default_config_path(config_path: str | Path | None = None) -> Path:
    if config_path:
        return Path(config_path).resolve()
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH.resolve()
    if LEGACY_CONFIG_PATH.exists():
        return LEGACY_CONFIG_PATH.resolve()
    raise FileNotFoundError(
        "Missing offline agent config. Copy "
        f"{DEFAULT_TEMPLATE_CONFIG_PATH} to {DEFAULT_CONFIG_PATH} and edit the local file."
    )


def load_offline_agent_settings(config_path: str | Path | None = None) -> AgentOfflineSettings:
    resolved_config_path = resolve_default_config_path(config_path)
    with open(resolved_config_path, "rb") as handle:
        payload = tomllib.load(handle)

    agent = payload.get("agent_offline", {})
    if not isinstance(agent, dict):
        agent = {}

    default_run_root = PROJECT_ROOT / "plugins" / "air_reading_plugin" / "data" / "offline_agent_runs"
    online_config = AirReadingInferenceConfig.from_mapping(payload.get("online_inference"))
    return AgentOfflineSettings(
        mode=str(agent.get("mode") or "automation-smoke"),
        run_root=_resolve_path(str(agent.get("run_root") or ""), default=default_run_root),
        stop_vllm_before_smoke=bool(agent.get("stop_vllm_before_smoke", True)),
        restart_vllm_after_smoke=bool(agent.get("restart_vllm_after_smoke", True)),
        run_online_smoke_after_restart=bool(agent.get("run_online_smoke_after_restart", True)),
        smoke_reply_log_dir=_resolve_path(
            str(agent.get("smoke_reply_log_dir") or "logs/reply"),
            default=PROJECT_ROOT / "logs" / "reply",
        ),
        smoke_sample_limit=max(1, int(agent.get("smoke_sample_limit", 1))),
        smoke_timeout_seconds=float(agent.get("smoke_timeout_seconds", 8.0)),
        start_command=str(agent.get("start_command") or "bash plugins/air_reading_plugin/deployment/restart_vllm.sh"),
        restart_command=str(
            agent.get("restart_command") or "bash plugins/air_reading_plugin/deployment/restart_vllm.sh"
        ),
        stop_command=str(agent.get("stop_command") or "bash plugins/air_reading_plugin/deployment/stop_vllm.sh"),
        online_inference=online_config,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _run_logged_subprocess(command: list[str], log_path: Path, *, env: dict[str, str]) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    combined_output = result.stdout or ""
    if result.stderr:
        combined_output += ("\n" if combined_output else "") + result.stderr
    log_path.write_text(combined_output, encoding="utf-8")
    payload: dict[str, Any] | None = None
    stdout = (result.stdout or "").strip()
    if stdout:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = None
    return {
        "command": command,
        "exit_code": result.returncode,
        "log_path": str(log_path.resolve()),
        "payload": payload,
    }


def _run_logged_shell(command: str, log_path: Path, *, env: dict[str, str]) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        shell=True,
        capture_output=True,
        text=True,
    )
    combined_output = result.stdout or ""
    if result.stderr:
        combined_output += ("\n" if combined_output else "") + result.stderr
    log_path.write_text(combined_output, encoding="utf-8")
    return {
        "command": command,
        "exit_code": result.returncode,
        "log_path": str(log_path.resolve()),
    }


def _build_cycle_command(config_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "plugins.air_reading_plugin.offline.run_air_reading_cycle",
        "--config-path",
        str(config_path),
        "--skip-report",
    ]


async def _run_smoke_probe(settings: AgentOfflineSettings) -> dict[str, Any]:
    latest_samples = select_latest_reply_logs(settings.smoke_reply_log_dir, limit=settings.smoke_sample_limit)
    if not latest_samples:
        return {
            "success": False,
            "error": f"No reply logs found under {settings.smoke_reply_log_dir}",
        }

    sample = latest_samples[0]
    inference_config = AirReadingInferenceConfig(
        enabled=True,
        shadow_mode=False,
        base_url=settings.online_inference.base_url,
        api_key=settings.online_inference.api_key,
        model_name=settings.online_inference.model_name,
        timeout_seconds=settings.smoke_timeout_seconds,
        temperature=settings.online_inference.temperature,
        top_p=settings.online_inference.top_p,
        max_tokens=settings.online_inference.max_tokens,
        log_enabled=settings.online_inference.log_enabled,
        log_path=settings.online_inference.log_path,
    )
    client = AirReadingOnlineClient(inference_config)
    result = await client.generate_constraint(
        sample.prompt,
        metadata={
            "source": "offline_agent_smoke",
            "sample_id": sample.sample_id,
            "reply_log_path": str(sample.source_path),
        },
    )
    return {
        "success": result.success,
        "sample_id": sample.sample_id,
        "reply_log_path": str(sample.source_path),
        "base_url": inference_config.base_url,
        "model_name": inference_config.model_name,
        "duration_ms": result.duration_ms,
        "constraint": result.constraint,
        "raw_output": result.raw_output,
        "error": result.error,
    }


def _resolve_mode(cli_mode: str | None, settings: AgentOfflineSettings) -> str:
    mode = str(cli_mode or settings.mode).strip().lower() or "automation-smoke"
    if mode in {"full", "cycle"}:
        return "automation-smoke"
    return mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified offline Air-Reading agent runner aligned with the online stack."
    )
    parser.add_argument(
        "--config-path",
        default=None,
        help=(
            "Path to offline agent TOML. Defaults to offline_agent_config.local.toml "
            "and falls back to the legacy offline_agent_config.toml if present."
        ),
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Optional override for [agent_offline].mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_default_config_path(args.config_path)
    settings = load_offline_agent_settings(config_path)
    mode = _resolve_mode(args.mode, settings)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = settings.run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env[CONFIG_PATH_ENV] = str(config_path)
    env["AIR_READING_SKIP_DEPLOY_RESTART"] = "1"

    result: dict[str, Any] = {
        "created_at": datetime.now().isoformat(),
        "mode": mode,
        "config_path": str(config_path),
        "settings": _jsonable(asdict(settings)),
        "run_dir": str(run_dir.resolve()),
        "steps": [],
    }

    if mode == "stop-vllm":
        step = _run_logged_shell(settings.stop_command, run_dir / "stop_vllm.log", env=env)
        result["steps"].append({"name": "stop_vllm", **step})
        _write_json(run_dir / "result.json", result)
        return 0 if step["exit_code"] == 0 else 1

    if mode == "restart-vllm":
        step = _run_logged_shell(settings.restart_command, run_dir / "restart_vllm.log", env=env)
        result["steps"].append({"name": "restart_vllm", **step})
        _write_json(run_dir / "result.json", result)
        return 0 if step["exit_code"] == 0 else 1

    if mode == "automation-smoke" and settings.stop_vllm_before_smoke:
        result["steps"].append(
            {"name": "stop_vllm", **_run_logged_shell(settings.stop_command, run_dir / "stop_vllm.log", env=env)}
        )

    if mode == "automation-smoke":
        cycle_step = _run_logged_subprocess(
            _build_cycle_command(config_path),
            run_dir / "automation_smoke_cycle.log",
            env=env,
        )
        result["steps"].append({"name": "automation_smoke_cycle", **cycle_step})
        cycle_failed = cycle_step["exit_code"] != 0
        if not cycle_failed and settings.restart_vllm_after_smoke:
            restart_step = _run_logged_shell(settings.restart_command, run_dir / "restart_vllm.log", env=env)
            result["steps"].append({"name": "restart_vllm", **restart_step})
            if restart_step["exit_code"] != 0:
                cycle_failed = True
        if not cycle_failed and settings.run_online_smoke_after_restart:
            smoke_payload = asyncio.run(_run_smoke_probe(settings))
            result["steps"].append({"name": "smoke", **smoke_payload})
            if not smoke_payload.get("success", False):
                cycle_failed = True
        _write_json(run_dir / "result.json", result)
        return 0 if not cycle_failed else 1

    if mode == "smoke":
        smoke_payload = asyncio.run(_run_smoke_probe(settings))
        result["steps"].append({"name": "smoke", **smoke_payload})
        _write_json(run_dir / "result.json", result)
        return 0 if smoke_payload.get("success", False) else 1

    result["steps"].append({"name": "error", "error": f"Unsupported mode: {mode}"})
    _write_json(run_dir / "result.json", result)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
