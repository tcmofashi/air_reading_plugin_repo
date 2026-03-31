import os
from copy import deepcopy


DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_PROXY_URL = "http://10.42.0.17:7890"
DEFAULT_NO_PROXY = "localhost,127.0.0.1,0.0.0.0"
DEFAULT_HF_HUB_DOWNLOAD_TIMEOUT = "60"
DEFAULT_DISABLE_VERSION_CHECK = "1"
DEFAULT_PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 1
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 4


BASE_TRAINING_CONFIG = {
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "lora",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target": "all",
    "template": "qwen",
    "cutoff_len": None,
    "overwrite_cache": True,
    "preprocessing_num_workers": 16,
    "logging_steps": 10,
    "save_steps": 100,
    "plot_loss": True,
    "overwrite_output_dir": True,
    "per_device_train_batch_size": DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
    "gradient_accumulation_steps": DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    "gradient_checkpointing": True,
    "learning_rate": 1e-4,
    "num_train_epochs": 3,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.1,
    "bf16": False,
    "fp16": True,
    "ddp_timeout": 180000000,
}


def build_base_training_config() -> dict:
    return deepcopy(BASE_TRAINING_CONFIG)


def apply_network_env(
    *,
    proxy_url: str | None,
    no_proxy: str = DEFAULT_NO_PROXY,
    hf_hub_download_timeout: str = DEFAULT_HF_HUB_DOWNLOAD_TIMEOUT,
    disable_version_check: str = DEFAULT_DISABLE_VERSION_CHECK,
    pytorch_cuda_alloc_conf: str = DEFAULT_PYTORCH_CUDA_ALLOC_CONF,
) -> dict[str, str]:
    applied: dict[str, str] = {}
    if proxy_url:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[key] = proxy_url
            applied[key] = proxy_url

    if no_proxy:
        for key in ("NO_PROXY", "no_proxy"):
            os.environ[key] = no_proxy
            applied[key] = no_proxy

    if hf_hub_download_timeout:
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = hf_hub_download_timeout
        applied["HF_HUB_DOWNLOAD_TIMEOUT"] = hf_hub_download_timeout

    if disable_version_check:
        os.environ["DISABLE_VERSION_CHECK"] = disable_version_check
        applied["DISABLE_VERSION_CHECK"] = disable_version_check

    if pytorch_cuda_alloc_conf:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = pytorch_cuda_alloc_conf
        applied["PYTORCH_CUDA_ALLOC_CONF"] = pytorch_cuda_alloc_conf

    return applied
