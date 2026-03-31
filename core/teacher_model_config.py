import os
import tomllib
from pathlib import Path

from src.config.api_ada_configs import APIProvider, ModelInfo, TaskConfig
from src.config.config import model_config


_TEACHER_MODEL_ALIASES = {
    "qwen35p": "air_reading_qwen3.5p",
    "qwen3.5p": "air_reading_qwen3.5p",
    "qwen3.5-plus": "air_reading_qwen3.5p",
}

_PLUGIN_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"
_CONFIG_PATH_ENV = "AIR_READING_CONFIG_PATH"


def _iter_config_paths() -> list[Path]:
    paths: list[Path] = []
    override = os.environ.get(_CONFIG_PATH_ENV, "").strip()
    if override:
        paths.append(Path(override).expanduser())
    paths.append(_PLUGIN_CONFIG_PATH)
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for path in paths:
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_paths.append(path)
    return unique_paths


def _load_teacher_generation_config() -> dict:
    for config_path in _iter_config_paths():
        if not config_path.exists():
            continue
        with open(config_path, "rb") as handle:
            payload = tomllib.load(handle)
        teacher_generation = payload.get("teacher_generation")
        if isinstance(teacher_generation, dict):
            return teacher_generation
    raise ValueError(
        "Missing [teacher_generation] config in AIR_READING_CONFIG_PATH or air_reading_plugin/config.toml"
    )


def _ensure_plugin_model_registered() -> str:
    teacher_generation = _load_teacher_generation_config()
    provider_payload = teacher_generation.get("api_provider")
    model_payload = teacher_generation.get("model")
    task_payload = teacher_generation.get("task")
    if (
        not isinstance(provider_payload, dict)
        or not isinstance(model_payload, dict)
        or not isinstance(task_payload, dict)
    ):
        raise ValueError("Incomplete air-reading teacher_generation config in air_reading_plugin/config.toml")

    provider_name = str(provider_payload.get("name") or "")
    model_name = str(model_payload.get("name") or "")
    if not provider_name or not model_name:
        raise ValueError("Teacher generation provider/model names cannot be empty")

    if provider_name not in model_config.api_providers_dict:
        provider = APIProvider.from_dict(provider_payload)
        model_config.api_providers.append(provider)
        model_config.api_providers_dict[provider.name] = provider

    if model_name not in model_config.models_dict:
        model = ModelInfo.from_dict(model_payload)
        model_config.models.append(model)
        model_config.models_dict[model.name] = model

    return model_name


def resolve_teacher_model_name(teacher_model: str) -> str:
    normalized = teacher_model.strip()
    normalized = _TEACHER_MODEL_ALIASES.get(normalized, normalized)
    plugin_model_name = _ensure_plugin_model_registered()
    if normalized == plugin_model_name:
        return normalized
    if normalized in model_config.models_dict:
        return normalized
    raise ValueError(f"Unsupported teacher model: {teacher_model}")


def build_teacher_task_config(
    teacher_model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    slow_threshold: float | None = None,
) -> TaskConfig:
    teacher_generation = _load_teacher_generation_config()
    task_payload = teacher_generation.get("task")
    if not isinstance(task_payload, dict):
        raise ValueError("Missing [teacher_generation.task] config in air_reading_plugin/config.toml")
    return TaskConfig(
        model_list=[resolve_teacher_model_name(teacher_model)],
        temperature=float(task_payload.get("temperature", 0.3) if temperature is None else temperature),
        max_tokens=int(task_payload.get("max_tokens", 4096) if max_tokens is None else max_tokens),
        slow_threshold=float(task_payload.get("slow_threshold", 25.0) if slow_threshold is None else slow_threshold),
        selection_strategy=str(task_payload.get("selection_strategy", "random")),
    )
