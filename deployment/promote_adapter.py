from __future__ import annotations

import argparse
import json
from pathlib import Path


PLUGIN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PLUGIN_DIR.parents[1]
DEFAULT_POINTER_PATH = PLUGIN_DIR / "deployment" / "current_adapter_path.txt"


def _to_pointer_value(adapter_path: Path) -> str:
    try:
        return str(adapter_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(adapter_path.resolve())


def resolve_pointer_value(pointer_value: str | None) -> Path | None:
    raw_value = str(pointer_value or "").strip()
    if not raw_value:
        return None
    raw_path = Path(raw_value)
    if raw_path.is_absolute():
        return raw_path
    return PROJECT_ROOT / raw_path


def read_promoted_adapter(pointer_path: str | Path = DEFAULT_POINTER_PATH) -> Path | None:
    pointer = Path(pointer_path)
    if not pointer.exists():
        return None
    raw_value = pointer.read_text(encoding="utf-8").strip()
    return resolve_pointer_value(raw_value)


def promote_adapter(adapter_path: str | Path, pointer_path: str | Path = DEFAULT_POINTER_PATH) -> dict[str, str]:
    adapter = Path(adapter_path)
    if not adapter.exists():
        raise FileNotFoundError(f"Adapter path does not exist: {adapter}")

    pointer = Path(pointer_path)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer_value = _to_pointer_value(adapter)
    pointer.write_text(pointer_value + "\n", encoding="utf-8")
    return {
        "adapter_path": str(adapter.resolve()),
        "pointer_path": str(pointer.resolve()),
        "pointer_value": pointer_value,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote an Air-Reading LoRA adapter to the current serving pointer.")
    parser.add_argument("--adapter-path", required=True, help="Path to the LoRA adapter directory to promote.")
    parser.add_argument(
        "--pointer-path",
        default=str(DEFAULT_POINTER_PATH),
        help="Path to the current adapter pointer file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = promote_adapter(adapter_path=args.adapter_path, pointer_path=args.pointer_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
