"""Air-reading plugin logging utilities."""

import logging
from typing import Optional

PLUGIN_LOGGER_NAME = "air_reading_plugin"


def get_logger(name: Optional[str] = None) -> logging.Logger:
    if name:
        logger_name = f"{PLUGIN_LOGGER_NAME}.{name}"
    else:
        logger_name = PLUGIN_LOGGER_NAME

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = True

    return logger
