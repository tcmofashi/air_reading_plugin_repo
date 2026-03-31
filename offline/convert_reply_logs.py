import argparse
import json
import sys
from pathlib import Path

from plugins.air_reading_plugin.core.reply_log_replay_converter import ReplyLogReplayConverter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="convert-reply-logs",
        description="Convert logs/reply JSON files into replay-evidence artifacts",
    )
    parser.add_argument(
        "--reply-log-dir",
        type=str,
        default="logs/reply",
        help="Source logs/reply directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="plugins/air_reading_plugin/data/reply_log_replay_evidence",
        help="Output directory for converted replay-evidence artifacts",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of reply logs to convert",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    converter = ReplyLogReplayConverter(reply_log_dir=args.reply_log_dir, output_dir=args.output_dir)
    converted_paths = converter.convert(limit=args.limit)
    result = {
        "converted_count": len(converted_paths),
        "output_dir": str(Path(args.output_dir)),
        "index_path": str(Path(args.output_dir) / "index.json"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
