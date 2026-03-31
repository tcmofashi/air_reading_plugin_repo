from __future__ import annotations

import runpy


def _apply_rope_validation_patch() -> None:
    """Patch transformers rope validation for vLLM's Qwen3.5 config shim.

    vLLM 0.18.0 injects ``ignore_keys_at_rope_validation`` as a list inside its
    Qwen3.5 text config. Newer transformers expect a set-like object and crash
    on ``received_keys -= ignore_keys``. Coerce list/tuple values to sets before
    delegating to the upstream validator.
    """

    from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin

    current = RotaryEmbeddingConfigMixin._check_received_keys
    if getattr(current, "_air_reading_patched", False):
        return

    def _patched_check_received_keys(
        rope_type: str,
        received_keys: set,
        required_keys: set,
        optional_keys: set | None = None,
        ignore_keys: set | None = None,
    ) -> None:
        if optional_keys is not None and not isinstance(optional_keys, set):
            optional_keys = set(optional_keys)
        if ignore_keys is not None and not isinstance(ignore_keys, set):
            ignore_keys = set(ignore_keys)
        return current(
            rope_type,
            received_keys,
            required_keys,
            optional_keys=optional_keys,
            ignore_keys=ignore_keys,
        )

    _patched_check_received_keys._air_reading_patched = True
    RotaryEmbeddingConfigMixin._check_received_keys = staticmethod(
        _patched_check_received_keys
    )


def _register_qwen35_text_config() -> None:
    """Register Qwen3.5 text config so vLLM can load merged serving checkpoints.

    Some merged checkpoints keep ``text_config.model_type = "qwen3_5_text"``.
    vLLM imports transformers config resolution before model load, and certain
    environments do not have this alias registered in ``AutoConfig`` by
    default. Register it proactively to keep managed startup deterministic.
    """

    from transformers import AutoConfig
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    AutoConfig.register("qwen3_5_text", Qwen3_5TextConfig, exist_ok=True)


def main() -> None:
    _apply_rope_validation_patch()
    _register_qwen35_text_config()
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ == "__main__":
    main()
