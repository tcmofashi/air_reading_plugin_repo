from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_BASE_MODEL


PLUGIN_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingPreset:
    name: str
    data_path: Path
    output_dir: Path
    model_name_or_path: str = DEFAULT_BASE_MODEL
    adapter_name_or_path: Path | None = None


PRESETS = {
    "feedback_pre_reply": TrainingPreset(
        name="feedback_pre_reply",
        data_path=PLUGIN_DIR / "data/air_reading_teacher/pre_reply/feedback/train_lora.jsonl",
        output_dir=PLUGIN_DIR / "models/air_reader_pre_reply_feedback_constraint_lora",
    ),
}


def get_preset(name: str) -> TrainingPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}") from exc


def list_presets() -> list[str]:
    return sorted(PRESETS)
