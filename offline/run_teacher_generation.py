import argparse
import asyncio
import json
from pathlib import Path

from plugins.air_reading_plugin.core.teacher_data_generator import TeacherDataGenerator


def _default_source_path() -> str:
    return "plugins/air_reading_plugin/data/runtime_captures/samples"


def _default_teacher_model() -> str:
    return "qwen35p"


def _slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Air-Reading teacher labels from feedback runtime captures")
    parser.add_argument(
        "--source-path",
        type=str,
        default=None,
        help="Path to feedback runtime capture sample directory",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=None,
        help="Logical task name for status tracking",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="Teacher model alias, e.g. qwen35p, qwen3.5p, or qwen3.5-plus",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for teacher output JSONL",
    )
    parser.add_argument(
        "--status-dir",
        type=str,
        default=None,
        help="Directory for status tracking files",
    )
    parser.add_argument("--concurrency", type=int, default=3, help="Concurrent teacher requests")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume support")
    args = parser.parse_args()
    args.source_type = "feedback"
    if args.source_path is None:
        args.source_path = _default_source_path()
    if args.teacher_model is None:
        args.teacher_model = _default_teacher_model()
    if args.task_name is None:
        args.task_name = f"feedback-{_slugify(args.teacher_model)}-air-reading"
    workdir_name = f"feedback_{_slugify(args.teacher_model)}"
    if args.output_dir is None:
        args.output_dir = f"plugins/air_reading_plugin/data/teacher_workdir/{workdir_name}/output"
    if args.status_dir is None:
        args.status_dir = f"plugins/air_reading_plugin/data/teacher_workdir/{workdir_name}/status"
    return args


async def _run_async(args: argparse.Namespace) -> dict[str, int]:
    generator = TeacherDataGenerator(
        source_path=args.source_path,
        source_type=args.source_type,
        output_dir=args.output_dir,
        status_dir=args.status_dir,
        task_name=args.task_name,
        teacher_model=args.teacher_model,
        concurrency=args.concurrency,
    )
    return await generator.run(limit=args.limit, resume=not args.no_resume)


def main() -> int:
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.status_dir).mkdir(parents=True, exist_ok=True)
    result = asyncio.run(_run_async(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
