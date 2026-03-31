import argparse
import json
from pathlib import Path

from ..training.export_data import DataExporter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge teacher batch outputs and export training-ready JSONL files.")
    parser.add_argument(
        "--workdir",
        action="append",
        required=True,
        help="Teacher batch workdir containing output/teacher_output.jsonl. Repeat for multiple inputs.",
    )
    parser.add_argument("--merged-output", required=True, help="Path for merged raw teacher JSONL output.")
    parser.add_argument("--train-output", required=True, help="Path for training-ready JSONL output.")
    parser.add_argument(
        "--train-format",
        choices=["full_context", "pre_reply"],
        default="full_context",
        help="Training export format. Use pre_reply to exclude historical reply, reasoning, and follow-up feedback from prompt.",
    )
    parser.add_argument("--manifest-output", help="Optional manifest JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = DataExporter.export_merged_teacher_outputs(
        workdir_paths=args.workdir,
        merged_output_path=args.merged_output,
        train_output_path=args.train_output,
        train_format=args.train_format,
        manifest_output_path=args.manifest_output,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
