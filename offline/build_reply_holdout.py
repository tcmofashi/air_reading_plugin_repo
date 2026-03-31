import argparse
import json
import tarfile
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a holdout reply archive from logs/reply by excluding samples already present in training data."
    )
    parser.add_argument(
        "--reply-log-dir",
        type=str,
        default="logs/reply",
        help="Source logs/reply directory.",
    )
    parser.add_argument(
        "--train-data-path",
        type=str,
        default="plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback/train_lora.jsonl",
        help="Training JSONL used to exclude already-trained sample_ids.",
    )
    parser.add_argument(
        "--output-tar-path",
        type=str,
        default=None,
        help="Output tar.gz path for the filtered holdout archive.",
    )
    parser.add_argument(
        "--manifest-output",
        type=str,
        default=None,
        help="Optional manifest JSON output path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of newest holdout samples to include.",
    )
    return parser.parse_args()


def load_training_sample_ids(train_data_path: Path) -> set[str]:
    sample_ids: set[str] = set()
    with open(train_data_path, "r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            record = json.loads(payload)
            sample_id = record.get("sample_id")
            if sample_id:
                sample_ids.add(str(sample_id))
    return sample_ids


def list_holdout_reply_logs(reply_log_dir: Path, trained_sample_ids: set[str], limit: int | None = None) -> list[Path]:
    reply_logs: list[tuple[int, Path]] = []
    for reply_log_path in sorted(reply_log_dir.glob("*/*.json")):
        sample_id = reply_log_path.stem
        if sample_id in trained_sample_ids:
            continue
        try:
            timestamp_ms = int(sample_id.split("_", 1)[0])
        except ValueError:
            continue
        reply_logs.append((timestamp_ms, reply_log_path))

    reply_logs.sort(key=lambda item: item[0], reverse=True)
    selected_paths = [path for _, path in reply_logs]
    if limit is not None:
        selected_paths = selected_paths[:limit]
    selected_paths.sort(key=lambda path: path.stem)
    return selected_paths


def build_default_output_paths() -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path("plugins/air_reading_plugin/data/teacher_sources/holdout")
    tar_path = base_dir / f"reply_holdout_{timestamp}.tar.gz"
    manifest_path = base_dir / f"reply_holdout_{timestamp}.manifest.json"
    return tar_path, manifest_path


def archive_holdout_logs(reply_log_dir: Path, selected_paths: list[Path], output_tar_path: Path) -> None:
    output_tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_tar_path, "w:gz") as archive:
        for reply_log_path in selected_paths:
            relative_path = reply_log_path.relative_to(reply_log_dir)
            archive_name = Path("reply") / relative_path
            archive.add(reply_log_path, arcname=str(archive_name))


def build_manifest(
    *,
    reply_log_dir: Path,
    train_data_path: Path,
    output_tar_path: Path,
    selected_paths: list[Path],
    total_training_ids: int,
) -> dict[str, object]:
    sample_ids = [path.stem for path in selected_paths]
    return {
        "created_at": datetime.now().isoformat(),
        "reply_log_dir": str(reply_log_dir),
        "train_data_path": str(train_data_path),
        "output_tar_path": str(output_tar_path),
        "holdout_count": len(selected_paths),
        "training_sample_count": total_training_ids,
        "oldest_holdout_sample_id": min(sample_ids) if sample_ids else None,
        "newest_holdout_sample_id": max(sample_ids) if sample_ids else None,
        "sample_id_examples": sample_ids[:20],
    }


def main() -> int:
    args = parse_args()
    reply_log_dir = Path(args.reply_log_dir)
    train_data_path = Path(args.train_data_path)

    default_tar_path, default_manifest_path = build_default_output_paths()
    output_tar_path = Path(args.output_tar_path) if args.output_tar_path else default_tar_path
    manifest_output = Path(args.manifest_output) if args.manifest_output else default_manifest_path

    trained_sample_ids = load_training_sample_ids(train_data_path)
    selected_paths = list_holdout_reply_logs(reply_log_dir, trained_sample_ids, limit=args.limit)
    archive_holdout_logs(reply_log_dir, selected_paths, output_tar_path)

    manifest = build_manifest(
        reply_log_dir=reply_log_dir,
        train_data_path=train_data_path,
        output_tar_path=output_tar_path,
        selected_paths=selected_paths,
        total_training_ids=len(trained_sample_ids),
    )
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_output, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps({**manifest, "manifest_output": str(manifest_output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
