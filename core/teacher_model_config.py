import os
from pathlib import Path

from src.config.api_ada_configs import APIProvider, ModelInfo, TaskConfig
from src.config.config import model_config

from .config_loader import DEFAULT_PLUGIN_CONFIG_PATH, load_air_reading_config

_TEACHER_MODEL_CANDIDATES = {
    "qwen35p": ("qwen35p", "qwen3.5p", "air_reading_qwen3.5p"),
    "qwen3.5p": ("qwen3.5p", "air_reading_qwen3.5p"),
    "qwen3.5-plus": ("qwen3.5p", "air_reading_qwen3.5p"),
}
_CONFIG_PATH_ENV = "AIR_READING_CONFIG_PATH"
_PLACEHOLDER_API_KEYS = {
    "",
    "***redacted***",
    "empty",
    "placeholder",
    "replace_with_real_key",
    "your_api_key_here",
}


def _iter_config_payloads() -> list[tuple[str, dict]]:
    payloads: list[tuple[str, dict]] = []
    override = os.environ.get(_CONFIG_PATH_ENV, "").strip()
    if override:
        override_path = str(Path(override).expanduser())
        payloads.append((override_path, load_air_reading_config(override_path)))
    payloads.append((str(DEFAULT_PLUGIN_CONFIG_PATH), load_air_reading_config(DEFAULT_PLUGIN_CONFIG_PATH)))
    seen: set[str] = set()
    unique_payloads: list[tuple[str, dict]] = []
    for source, payload in payloads:
        if source in seen:
            continue
        seen.add(source)
        unique_payloads.append((source, payload))
    return unique_payloads


def _looks_like_placeholder_api_key(api_key: object) -> bool:
    normalized = str(api_key or "").strip().lower()
    return normalized in _PLACEHOLDER_API_KEYS


def _candidate_model_names(teacher_model: str) -> list[str]:
    normalized = teacher_model.strip()
    if not normalized:
        raise ValueError("Teacher model name cannot be empty")
    candidates = _TEACHER_MODEL_CANDIDATES.get(normalized.lower(), (normalized,))
    return list(dict.fromkeys(candidates))


def _load_teacher_generation_config() -> dict:
    for _source, payload in _iter_config_payloads():
        teacher_generation = payload.get("teacher_generation")
        if isinstance(teacher_generation, dict):
            return teacher_generation
    raise ValueError(
        "Missing [teacher_generation] config in AIR_READING_CONFIG_PATH or merged air_reading_plugin config."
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
    if _looks_like_placeholder_api_key(provider_payload.get("api_key")):
        raise ValueError(
            "Air-Reading teacher API key is missing. Add [teacher_generation.api_provider].api_key to "
            "plugins/air_reading_plugin/config.local.toml, or use an existing host model such as qwen3.5p."
        )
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
    candidates = _candidate_model_names(teacher_model)
    for candidate in candidates:
        if candidate in model_config.models_dict:
            return candidate

    plugin_model_name = _ensure_plugin_model_registered()
    if plugin_model_name in candidates:
        return plugin_model_name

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
