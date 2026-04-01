from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


PLUGIN_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PLUGIN_CONFIG_PATH = PLUGIN_DIR / "config.toml"
LOCAL_PLUGIN_CONFIG_PATH = PLUGIN_DIR / "config.local.toml"


def merge_config_dicts(target: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_config_dicts(target[key], value)
            continue
        target[key] = value
    return target


def _load_toml_payload(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with open(config_path, "rb") as handle:
        payload = tomllib.load(handle)
    return payload if isinstance(payload, dict) else {}


def _should_merge_local_override(config_path: Path) -> bool:
    try:
        return config_path.resolve() == DEFAULT_PLUGIN_CONFIG_PATH.resolve()
    except OSError:
        return config_path == DEFAULT_PLUGIN_CONFIG_PATH


def load_air_reading_config(config_path: str | Path = DEFAULT_PLUGIN_CONFIG_PATH) -> dict[str, Any]:
    resolved_path = Path(config_path)
    payload = _load_toml_payload(resolved_path)
    if _should_merge_local_override(resolved_path) and LOCAL_PLUGIN_CONFIG_PATH.exists():
        merge_config_dicts(payload, _load_toml_payload(LOCAL_PLUGIN_CONFIG_PATH))
    return payload
