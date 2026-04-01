from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from plugins.air_reading_plugin.core.config_loader import load_air_reading_config
from plugins.air_reading_plugin.core.offline_pointer import OfflinePointer
from plugins.air_reading_plugin.core.runtime_capture_recovery import RuntimeCaptureRecovery
from plugins.air_reading_plugin.core.runtime_capture_storage import get_runtime_capture_storage
from plugins.air_reading_plugin.core.teacher_data_generator import TeacherDataGenerator
from plugins.air_reading_plugin.training.export_data import DataExporter


PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]
LEGACY_PLUGIN_DIR = PROJECT_ROOT / "plugins" / "adaptive_gating_plugin"
DEFAULT_CONFIG_PATH = PLUGIN_DIR / "config.toml"
CONFIG_PATH_ENV = "AIR_READING_CONFIG_PATH"


@dataclass(frozen=True)
class AirReadingBatchConfig:
    state_path: Path
    feedback_samples_dir: Path
    feedback_batches_dir: Path
    feedback_workdir: Path
    feedback_export_dir: Path
    run_log_dir: Path
    teacher_model: str
    teacher_concurrency: int


def load_batch_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> AirReadingBatchConfig:
    payload = load_air_reading_config(config_path)
    batch = payload.get("offline_batch", {})
    if not isinstance(batch, dict):
        batch = {}

    def path_value(key: str, default: str) -> Path:
        raw_value = Path(str(batch.get(key) or default))
        if raw_value.is_absolute():
            return raw_value
        return PROJECT_ROOT / raw_value

    config = AirReadingBatchConfig(
        state_path=path_value("state_path", "plugins/air_reading_plugin/data/air_reading_offline_state.json"),
        feedback_samples_dir=path_value(
            "feedback_samples_dir",
            "plugins/air_reading_plugin/data/runtime_captures/samples",
        ),
        feedback_batches_dir=path_value(
            "feedback_batches_dir",
            "plugins/air_reading_plugin/data/offline_feedback_batches",
        ),
        feedback_workdir=path_value(
            "feedback_workdir",
            "plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental",
        ),
        feedback_export_dir=path_value(
            "feedback_export_dir",
            "plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback",
        ),
        run_log_dir=path_value("run_log_dir", "plugins/air_reading_plugin/data/offline_runs"),
        teacher_model=str(batch.get("teacher_model") or "qwen35p"),
        teacher_concurrency=max(1, int(batch.get("teacher_concurrency", 100))),
    )
    return config

def _config_to_jsonable(config: AirReadingBatchConfig) -> dict[str, Any]:
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    return payload


def _teacher_output_path(workdir: Path) -> Path:
    return workdir / "output" / "teacher_output.jsonl"


def _maybe_migrate_legacy_state_file(state_path: Path) -> Path | None:
    if state_path.exists():
        return None
    try:
        plugin_relative = state_path.relative_to(PLUGIN_DIR)
    except ValueError:
        return None

    legacy_state_path = LEGACY_PLUGIN_DIR / plugin_relative
    if not legacy_state_path.exists():
        return None

    state_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy_state_path, state_path)
    return legacy_state_path


def _snapshot_feedback_batch(
    feedback_samples_dir: Path,
    pending_records: list[dict[str, Any]],
    feedback_batches_dir: Path,
) -> dict[str, Any]:
    if not pending_records:
        return {"copied": 0, "snapshot_dir": None, "sample_ids": []}

    last_record = pending_records[-1]
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{last_record['id']}"
    batch_root = feedback_batches_dir / batch_id
    snapshot_dir = batch_root / "samples"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    sample_ids: list[str] = []
    missing_sample_ids: list[str] = []
    for record in pending_records:
        sample_id = str(record.get("sample_id") or "").strip()
        if not sample_id:
            continue
        source_path = feedback_samples_dir / f"{sample_id}.json"
        if not source_path.exists():
            missing_sample_ids.append(sample_id)
            continue
        shutil.copy2(source_path, snapshot_dir / source_path.name)
        copied += 1
        sample_ids.append(sample_id)

    manifest = {
        "created_at": datetime.now().isoformat(),
        "batch_id": batch_id,
        "pending_records": len(pending_records),
        "copied": copied,
        "sample_ids": sample_ids,
        "missing_sample_ids": missing_sample_ids,
        "snapshot_dir": str(snapshot_dir),
    }
    (batch_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


async def _run_teacher_generation(
    *,
    source_path: Path,
    source_type: str,
    workdir: Path,
    teacher_model: str,
    concurrency: int,
    task_name: str,
) -> dict[str, Any]:
    output_dir = workdir / "output"
    status_dir = workdir / "status"
    generator = TeacherDataGenerator(
        source_path=source_path,
        source_type=source_type,
        output_dir=output_dir,
        status_dir=status_dir,
        task_name=task_name,
        teacher_model=teacher_model,
        concurrency=concurrency,
    )
    result = await generator.run(resume=True)
    result["workdir"] = str(workdir)
    result["source_path"] = str(source_path)
    return result


def _export_datasets(config: AirReadingBatchConfig) -> dict[str, Any]:
    config.feedback_export_dir.mkdir(parents=True, exist_ok=True)

    feedback_manifest = DataExporter.export_merged_teacher_outputs(
        workdir_paths=[str(config.feedback_workdir)],
        merged_output_path=str(config.feedback_export_dir / "merged_teacher_output.jsonl"),
        train_output_path=str(config.feedback_export_dir / "train_lora.jsonl"),
        train_format="pre_reply",
        manifest_output_path=str(config.feedback_export_dir / "manifest.json"),
    )
    return {"feedback": feedback_manifest}

async def run_air_reading_batch(config: AirReadingBatchConfig) -> dict[str, Any]:
    get_runtime_capture_storage().finalize_expired_sessions()
    migrated_from = _maybe_migrate_legacy_state_file(config.state_path)

    pointer = OfflinePointer(state_path=str(config.state_path))
    recovery = RuntimeCaptureRecovery(samples_dir=config.feedback_samples_dir)
    pending_feedback = recovery.get_incremental(pointer.get_pointer())
    snapshot_manifest = _snapshot_feedback_batch(
        feedback_samples_dir=config.feedback_samples_dir,
        pending_records=pending_feedback,
        feedback_batches_dir=config.feedback_batches_dir,
    )

    feedback_result: dict[str, Any] | None = None
    if snapshot_manifest["copied"] > 0 and snapshot_manifest["snapshot_dir"]:
        feedback_result = await _run_teacher_generation(
            source_path=Path(str(snapshot_manifest["snapshot_dir"])),
            source_type="feedback",
            workdir=config.feedback_workdir,
            teacher_model=config.teacher_model,
            concurrency=config.teacher_concurrency,
            task_name="feedback-air-reading",
        )

    export_manifest = _export_datasets(config)

    advanced_pointer = False
    if pending_feedback and feedback_result and int(feedback_result.get("failed", 0)) == 0:
        last_record = pending_feedback[-1]
        pointer.advance(timestamp=float(last_record["timestamp"]), id=int(last_record["id"]))
        pointer.mark_batch_success(timestamp=float(last_record["timestamp"]), id=int(last_record["id"]))
        advanced_pointer = True

    result = {
        "created_at": datetime.now().isoformat(),
        "config": _config_to_jsonable(config),
        "migrated_legacy_state_path": str(migrated_from) if migrated_from else None,
        "feedback_pending": len(pending_feedback),
        "feedback_snapshot": snapshot_manifest,
        "feedback_generation": feedback_result,
        "exports": export_manifest,
        "pointer": pointer.get_state(),
        "advanced_pointer": advanced_pointer,
    }

    config.run_log_dir.mkdir(parents=True, exist_ok=True)
    run_path = config.run_log_dir / f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    run_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["run_path"] = str(run_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Air-Reading offline batch generation cycle.")
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH), help="Path to plugin config TOML.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ[CONFIG_PATH_ENV] = str(Path(args.config_path).resolve())
    config = load_batch_config(args.config_path)
    result = asyncio.run(run_air_reading_batch(config))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("feedback_generation") and int(result["feedback_generation"].get("failed", 0)) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
