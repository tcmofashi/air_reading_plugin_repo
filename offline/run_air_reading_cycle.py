from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from plugins.air_reading_plugin.core.config_loader import load_air_reading_config
from plugins.air_reading_plugin.core.process_lifecycle import build_parent_death_preexec
from plugins.air_reading_plugin.deployment.promote_adapter import promote_adapter, read_promoted_adapter
from plugins.air_reading_plugin.offline.replay_latest_reply_logs import (
    ReplayReportConfig,
    generate_report,
    write_report,
)
from plugins.air_reading_plugin.offline.run_air_reading_batch import (
    DEFAULT_CONFIG_PATH,
    load_batch_config,
    run_air_reading_batch,
)


PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]
CONFIG_PATH_ENV = "AIR_READING_CONFIG_PATH"


@dataclass(frozen=True)
class TrainingPipelineConfig:
    stage1_preset: str
    stage2_preset: str
    stage1_cutoff_len: int
    stage2_cutoff_len: int
    allow_truncation: bool
    num_train_epochs: int
    per_device_train_batch_size: int
    run_output_root: Path
    current_adapter_pointer_path: Path
    default_adapter_path: Path
    cuda_visible_devices: str = "auto"


@dataclass(frozen=True)
class AutomationConfig:
    minimum_feedback_samples: int
    promote_after_report: bool
    restart_after_promote: bool
    restart_command: str | None


@dataclass(frozen=True)
class DeploymentConfig:
    merge_on_promote: bool
    merge_base_model: str
    serving_model_output_path: Path


@dataclass(frozen=True)
class AblationReportSettings:
    reply_log_dir: Path
    data_root: Path
    output_root: Path
    base_model: str
    base_prompt_style: str
    previous_best_prompt_style: str
    new_model_prompt_style: str
    limit: int
    reply_concurrency: int
    constraint_max_new_tokens: int


def _path_value(value: str) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute():
        return raw_path
    return PROJECT_ROOT / raw_path


def load_training_pipeline_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> TrainingPipelineConfig:
    payload = load_air_reading_config(config_path)

    training = payload.get("training_pipeline", {})
    deployment = payload.get("deployment", {})
    if not isinstance(training, dict):
        training = {}
    if not isinstance(deployment, dict):
        deployment = {}

    return TrainingPipelineConfig(
        stage1_preset=str(training.get("stage1_preset") or "feedback_pre_reply"),
        stage2_preset=str(training.get("stage2_preset") or ""),
        stage1_cutoff_len=int(training.get("stage1_cutoff_len", 3072)),
        stage2_cutoff_len=int(training.get("stage2_cutoff_len", 3072)),
        allow_truncation=bool(training.get("allow_truncation", True)),
        num_train_epochs=max(1, int(training.get("num_train_epochs", 3))),
        per_device_train_batch_size=max(1, int(training.get("per_device_train_batch_size", 1))),
        run_output_root=_path_value(
            str(training.get("run_output_root") or "plugins/air_reading_plugin/models/automated_runs")
        ),
        current_adapter_pointer_path=_path_value(
            str(
                deployment.get("current_adapter_pointer_path")
                or "plugins/air_reading_plugin/deployment/current_adapter_path.txt"
            )
        ),
        default_adapter_path=_path_value(
            str(
                deployment.get("default_adapter_path")
                or "plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_lora"
            )
        ),
        cuda_visible_devices=str(training.get("cuda_visible_devices") or "auto"),
    )


def load_automation_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> AutomationConfig:
    payload = load_air_reading_config(config_path)

    automation = payload.get("automation", {})
    if not isinstance(automation, dict):
        automation = {}

    restart_command = automation.get("restart_command")
    restart_command_str = str(restart_command).strip() if restart_command is not None else ""
    return AutomationConfig(
        minimum_feedback_samples=max(0, int(automation.get("minimum_feedback_samples", 20))),
        promote_after_report=bool(automation.get("promote_after_report", True)),
        restart_after_promote=bool(automation.get("restart_after_promote", True)),
        restart_command=restart_command_str or None,
    )


def load_deployment_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> DeploymentConfig:
    payload = load_air_reading_config(config_path)

    deployment = payload.get("deployment", {})
    if not isinstance(deployment, dict):
        deployment = {}

    return DeploymentConfig(
        merge_on_promote=bool(deployment.get("merge_on_promote", True)),
        merge_base_model=str(deployment.get("merge_base_model") or "Qwen/Qwen3.5-0.8B"),
        serving_model_output_path=_path_value(
            str(
                deployment.get("serving_model_output_path")
                or "plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_serving"
            )
        ),
    )


def load_ablation_report_settings(config_path: str | Path = DEFAULT_CONFIG_PATH) -> AblationReportSettings:
    payload = load_air_reading_config(config_path)

    ablation = payload.get("ablation_report", {})
    if not isinstance(ablation, dict):
        ablation = {}

    return AblationReportSettings(
        reply_log_dir=_path_value(str(ablation.get("reply_log_dir") or "logs/reply")),
        data_root=_path_value(str(ablation.get("data_root") or "plugins/air_reading_plugin/data")),
        output_root=_path_value(
            str(ablation.get("output_root") or "plugins/air_reading_plugin/data/replyer_replay_reports")
        ),
        base_model=str(ablation.get("base_model") or "Qwen/Qwen3.5-0.8B"),
        base_prompt_style=str(ablation.get("base_prompt_style") or "default"),
        previous_best_prompt_style=str(ablation.get("previous_best_prompt_style") or "default"),
        new_model_prompt_style=str(ablation.get("new_model_prompt_style") or "default"),
        limit=max(1, int(ablation.get("limit", 10))),
        reply_concurrency=max(1, int(ablation.get("reply_concurrency", 3))),
        constraint_max_new_tokens=max(1, int(ablation.get("constraint_max_new_tokens", 128))),
    )


def _build_train_args(
    *,
    preset: str,
    cutoff_len: int,
    allow_truncation: bool,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    output_dir: Path,
    nproc_per_node: int = 1,
    adapter_name_or_path: Path | None = None,
) -> list[str]:
    worker_count = max(1, int(nproc_per_node))
    torchrun_bin = shutil.which("torchrun")
    if torchrun_bin:
        args = [
            torchrun_bin,
            "--standalone",
            "--nnodes",
            "1",
            "--nproc_per_node",
            str(worker_count),
            "-m",
            "plugins.air_reading_plugin.training.train_lora",
        ]
    else:
        args = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes",
            "1",
            "--nproc_per_node",
            str(worker_count),
            "-m",
            "plugins.air_reading_plugin.training.train_lora",
        ]

    args.extend(
        [
            "--preset",
            preset,
            "--output_dir",
            str(output_dir),
            "--cutoff_len",
            str(cutoff_len),
            "--num_train_epochs",
            str(num_train_epochs),
            "--per_device_train_batch_size",
            str(per_device_train_batch_size),
        ]
    )
    if allow_truncation:
        args.append("--allow_truncation")
    if adapter_name_or_path is not None:
        args.extend(["--adapter_name_or_path", str(adapter_name_or_path)])
    return args


def _select_least_used_gpu() -> str | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None

    if result.returncode != 0:
        return None

    candidates: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        payload = line.strip()
        if not payload:
            continue
        raw_index, _, raw_memory_used = payload.partition(",")
        try:
            index = int(raw_index.strip())
            memory_used = int(raw_memory_used.strip())
        except ValueError:
            continue
        candidates.append((memory_used, index))

    if not candidates:
        return None
    return str(min(candidates)[1])


def _build_training_env(config: TrainingPipelineConfig) -> dict[str, str]:
    env = os.environ.copy()
    raw_value = config.cuda_visible_devices.strip()
    if not raw_value or raw_value.lower() == "inherit":
        return env

    selected_value = raw_value
    if raw_value.lower() == "auto":
        auto_selected = _select_least_used_gpu()
        if auto_selected is None:
            return env
        selected_value = auto_selected

    env["CUDA_VISIBLE_DEVICES"] = selected_value
    return env


def _parse_cuda_visible_devices(raw_value: str | None) -> list[str] | None:
    if raw_value is None:
        return None
    normalized = raw_value.strip()
    if not normalized or normalized.lower() in {"inherit", "auto"}:
        return None
    devices = [part.strip() for part in normalized.split(",") if part.strip()]
    return devices or None


def _infer_nproc_per_node(cuda_visible_devices: str | None) -> int:
    devices = _parse_cuda_visible_devices(cuda_visible_devices)
    if not devices:
        return 1
    return max(1, len(devices))


def _run_logged_command(
    command: list[str],
    log_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=build_parent_death_preexec(),
        )
    return {
        "command": command,
        "exit_code": result.returncode,
        "log_path": str(log_path.resolve()),
    }


def _run_shell_command(command: str, log_path: Path) -> dict[str, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            shell=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=build_parent_death_preexec(),
        )
    return {
        "command": command,
        "exit_code": result.returncode,
        "log_path": str(log_path.resolve()),
    }


def _is_env_truthy(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _resolve_previous_best_adapter(config: TrainingPipelineConfig) -> Path | None:
    pointed_path = read_promoted_adapter(config.current_adapter_pointer_path)
    if pointed_path is not None and pointed_path.exists():
        return pointed_path
    if config.default_adapter_path.exists():
        return config.default_adapter_path
    return None


def _merge_candidate_adapter(
    config: DeploymentConfig,
    *,
    candidate_adapter_path: Path,
    log_path: Path,
) -> dict[str, object]:
    if not config.merge_on_promote:
        return {
            "enabled": False,
            "skipped": True,
            "adapter_path": str(candidate_adapter_path.resolve()),
            "serving_model_output_path": str(config.serving_model_output_path.resolve()),
        }

    command = [
        sys.executable,
        "-m",
        "plugins.air_reading_plugin.deployment.merge_adapter",
        "--base-model",
        config.merge_base_model,
        "--adapter-path",
        str(candidate_adapter_path),
        "--output-dir",
        str(config.serving_model_output_path),
        "--force",
    ]
    result = _run_logged_command(command, log_path)
    result["base_model"] = config.merge_base_model
    result["adapter_path"] = str(candidate_adapter_path.resolve())
    result["serving_model_output_path"] = str(config.serving_model_output_path.resolve())
    return result


def run_two_stage_training(config: TrainingPipelineConfig, *, run_id: str) -> dict[str, object]:
    stage_root = config.run_output_root / run_id
    stage1_output_dir = stage_root / "stage1_feedback_adapter"
    stage2_output_dir = stage_root / "stage2_feedback_adapter"
    training_env = _build_training_env(config)
    selected_cuda_visible_devices = training_env.get("CUDA_VISIBLE_DEVICES")
    nproc_per_node = _infer_nproc_per_node(selected_cuda_visible_devices)

    stage1_command = _build_train_args(
        preset=config.stage1_preset,
        cutoff_len=config.stage1_cutoff_len,
        allow_truncation=config.allow_truncation,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        output_dir=stage1_output_dir,
        nproc_per_node=nproc_per_node,
    )
    stage1_result = _run_logged_command(stage1_command, stage_root / "stage1.log", env=training_env)
    if selected_cuda_visible_devices is not None:
        stage1_result["cuda_visible_devices"] = selected_cuda_visible_devices
    stage1_result["nproc_per_node"] = nproc_per_node
    if stage1_result["exit_code"] != 0:
        return {
            "success": False,
            "failed_stage": "stage1",
            "stage1": stage1_result,
            "stage1_output_dir": str(stage1_output_dir.resolve()),
            "candidate_output_dir": str(stage1_output_dir.resolve()),
        }

    if not config.stage2_preset.strip():
        return {
            "success": True,
            "failed_stage": None,
            "stage_root": str(stage_root.resolve()),
            "stage1": stage1_result,
            "stage2": None,
            "stage1_output_dir": str(stage1_output_dir.resolve()),
            "stage2_output_dir": None,
            "candidate_output_dir": str(stage1_output_dir.resolve()),
        }

    stage2_command = _build_train_args(
        preset=config.stage2_preset,
        cutoff_len=config.stage2_cutoff_len,
        allow_truncation=config.allow_truncation,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        output_dir=stage2_output_dir,
        nproc_per_node=nproc_per_node,
        adapter_name_or_path=stage1_output_dir,
    )
    stage2_result = _run_logged_command(stage2_command, stage_root / "stage2.log", env=training_env)
    if selected_cuda_visible_devices is not None:
        stage2_result["cuda_visible_devices"] = selected_cuda_visible_devices
    stage2_result["nproc_per_node"] = nproc_per_node
    return {
        "success": stage2_result["exit_code"] == 0,
        "failed_stage": None if stage2_result["exit_code"] == 0 else "stage2",
        "stage_root": str(stage_root.resolve()),
        "stage1": stage1_result,
        "stage2": stage2_result,
        "stage1_output_dir": str(stage1_output_dir.resolve()),
        "stage2_output_dir": str(stage2_output_dir.resolve()),
        "candidate_output_dir": str(stage2_output_dir.resolve()),
    }


def _build_report_config(
    settings: AblationReportSettings,
    *,
    run_id: str,
    previous_best_adapter_path: Path | None,
    new_model_adapter_path: Path,
) -> ReplayReportConfig:
    return ReplayReportConfig(
        reply_log_dir=settings.reply_log_dir,
        data_root=settings.data_root,
        base_model=settings.base_model,
        previous_best_adapter_path=previous_best_adapter_path,
        new_model_adapter_path=new_model_adapter_path,
        base_prompt_style=settings.base_prompt_style,
        previous_best_prompt_style=settings.previous_best_prompt_style,
        new_model_prompt_style=settings.new_model_prompt_style,
        limit=settings.limit,
        reply_concurrency=settings.reply_concurrency,
        constraint_max_new_tokens=settings.constraint_max_new_tokens,
        output_dir=settings.output_root / run_id,
    )


def _should_train(
    args: argparse.Namespace,
    automation_config: AutomationConfig,
    batch_result: dict[str, object] | None,
) -> tuple[bool, str | None]:
    if args.skip_training:
        return False, "skip_training"
    if args.skip_batch or batch_result is None:
        return True, None

    feedback_generation = batch_result.get("feedback_generation")
    if isinstance(feedback_generation, dict) and int(feedback_generation.get("failed", 0)) > 0:
        return False, "feedback_generation_failed"

    generated: int | None = None
    if isinstance(feedback_generation, dict):
        if "generated" in feedback_generation:
            generated = int(feedback_generation.get("generated", 0))
        elif "success" in feedback_generation:
            generated = int(feedback_generation.get("success", 0))

    if generated is None:
        feedback_snapshot = batch_result.get("feedback_snapshot")
        copied = 0
        if isinstance(feedback_snapshot, dict):
            copied = int(feedback_snapshot.get("copied", 0))
        generated = copied

    if generated < automation_config.minimum_feedback_samples:
        return False, f"new_feedback_labels_below_threshold:{generated}<{automation_config.minimum_feedback_samples}"
    return True, None


async def _run_async(args: argparse.Namespace) -> dict[str, object]:
    os.environ[CONFIG_PATH_ENV] = str(Path(args.config_path).resolve())
    batch_config = load_batch_config(args.config_path)
    training_config = load_training_pipeline_config(args.config_path)
    automation_config = load_automation_config(args.config_path)
    deployment_config = load_deployment_config(args.config_path)
    ablation_settings = load_ablation_report_settings(args.config_path)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    batch_result: dict[str, object] | None = None
    if not args.skip_batch:
        batch_result = await run_air_reading_batch(batch_config)

    training_result: dict[str, object] | None = None
    should_train, skip_reason = _should_train(args, automation_config, batch_result)
    if should_train:
        training_result = run_two_stage_training(training_config, run_id=run_id)
        if training_result.get("success"):
            previous_best_adapter = _resolve_previous_best_adapter(training_config)
            candidate_adapter = Path(str(training_result["candidate_output_dir"]))
            if not candidate_adapter.exists():
                training_result["success"] = False
                training_result["failed_stage"] = "stage2_output_missing"
            elif not args.skip_report:
                report_config = _build_report_config(
                    ablation_settings,
                    run_id=run_id,
                    previous_best_adapter_path=previous_best_adapter,
                    new_model_adapter_path=candidate_adapter,
                )
                report = await generate_report(report_config)
                report_output = write_report(report, report_config.output_dir)
                report_gate_passed = (
                    report["sample_count"] > 0
                    and bool(report["data_exclusion_ok"])
                    and previous_best_adapter is not None
                    and previous_best_adapter.exists()
                )
                training_result["ablation_report"] = {
                    **report_output,
                    "sample_count": report["sample_count"],
                    "data_exclusion_ok": report["data_exclusion_ok"],
                    "gate_passed": report_gate_passed,
                    "previous_best_adapter_path": (
                        str(previous_best_adapter.resolve()) if previous_best_adapter else None
                    ),
                    "new_model_adapter_path": str(candidate_adapter.resolve()),
                }
                if args.promote and automation_config.promote_after_report and report_gate_passed:
                    merge_result = _merge_candidate_adapter(
                        deployment_config,
                        candidate_adapter_path=candidate_adapter,
                        log_path=Path(str(training_result["stage_root"])) / "merge.log",
                    )
                    training_result["merge"] = merge_result
                    if deployment_config.merge_on_promote and merge_result["exit_code"] != 0:
                        training_result["success"] = False
                        training_result["failed_stage"] = "merge"
                        return _write_cycle_result(run_id, batch_config.run_log_dir, batch_result, training_result)
                    training_result["promotion"] = promote_adapter(
                        adapter_path=candidate_adapter,
                        pointer_path=training_config.current_adapter_pointer_path,
                    )
                    if (
                        automation_config.restart_after_promote
                        and automation_config.restart_command
                        and not _is_env_truthy("AIR_READING_SKIP_DEPLOY_RESTART")
                    ):
                        restart_result = _run_shell_command(
                            automation_config.restart_command,
                            Path(str(training_result["stage_root"])) / "deploy_restart.log",
                        )
                        training_result["deployment_restart"] = restart_result
                        if restart_result["exit_code"] != 0:
                            training_result["success"] = False
                            training_result["failed_stage"] = "deployment_restart"
                    elif automation_config.restart_after_promote and automation_config.restart_command:
                        training_result["deployment_restart"] = {
                            "skipped": True,
                            "reason": "disabled_by_env",
                        }
                elif args.promote and not report_gate_passed:
                    training_result["success"] = False
                    training_result["failed_stage"] = "ablation_report"
        return _write_cycle_result(run_id, batch_config.run_log_dir, batch_result, training_result)

    training_result = {
        "success": True,
        "skipped": True,
        "reason": skip_reason,
    }
    return _write_cycle_result(run_id, batch_config.run_log_dir, batch_result, training_result)


def _write_cycle_result(
    run_id: str,
    run_log_dir: Path,
    batch_result: dict[str, object] | None,
    training_result: dict[str, object] | None,
) -> dict[str, object]:
    result = {
        "created_at": datetime.now().isoformat(),
        "run_id": run_id,
        "batch": batch_result,
        "training": training_result,
    }
    run_log_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_log_dir / f"cycle_{run_id}.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["run_path"] = str(output_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Air-Reading batch -> train -> report -> promote cycle.")
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH), help="Path to plugin config TOML.")
    parser.add_argument("--skip-batch", action="store_true", help="Skip offline batch generation.")
    parser.add_argument("--skip-training", action="store_true", help="Skip two-stage LoRA training.")
    parser.add_argument("--skip-report", action="store_true", help="Skip the ablation replay report.")
    parser.add_argument("--promote", action="store_true", help="Promote the stage2 adapter after report generation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.promote and args.skip_report:
        print(json.dumps({"error": "Promotion requires the ablation replay report."}, ensure_ascii=False, indent=2))
        return 1

    result = asyncio.run(_run_async(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))

    training_result = result.get("training")
    if isinstance(training_result, dict) and not training_result.get("success", True):
        return 1

    batch_result = result.get("batch")
    if isinstance(batch_result, dict):
        feedback_generation = batch_result.get("feedback_generation")
        if isinstance(feedback_generation, dict) and int(feedback_generation.get("failed", 0)) > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
