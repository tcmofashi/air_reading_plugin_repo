"""Adaptive Gating Plugin - Utility Functions"""

import json
import random
from datetime import datetime, timedelta
from typing import Any, Optional


def parse_json_safe(text: str) -> Optional[dict]:
    if not text:
        return None

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for marker in ["```json", "```"]:
        if marker in text:
            start = text.find(marker) + len(marker)
            end = text.rfind("```")
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    return None


def clamp_score(value: Any, default: float = 0.5) -> float:
    try:
        score = float(value)
        return max(0.0, min(1.0, score))
    except (TypeError, ValueError):
        return default


def calculate_evaluation_delay(minutes_min: int = 15, minutes_max: int = 30) -> datetime:
    delay_minutes = random.randint(minutes_min, minutes_max)
    return datetime.now() + timedelta(minutes=delay_minutes)


def is_time_window_elapsed(scheduled_time: datetime, current_time: Optional[datetime] = None) -> bool:
    if current_time is None:
        current_time = datetime.now()
    return current_time >= scheduled_time


def format_score_summary(scores: dict) -> str:
    if not scores:
        return "N/A"

    parts = []
    for key, value in scores.items():
        if isinstance(value, (int, float)):
            parts.append(f"{key}={value:.2f}")
        else:
            parts.append(f"{key}={value}")

    return ", ".join(parts)
