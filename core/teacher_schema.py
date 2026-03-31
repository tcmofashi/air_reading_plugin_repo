import json
from dataclasses import dataclass
from typing import Any

from .air_reading_prompt import validate_air_reading_constraint


SPEECH_ACT_VALUES = {
    "direct_reply",
    "affiliative_reply",
    "playful_reply",
    "comforting_reply",
    "questioning",
    "sharing",
    "observing",
    "deflecting",
    "closing",
}

AFFECT_VALENCE_VALUES = {
    "positive",
    "neutral",
    "slightly_negative",
    "negative",
    "mixed",
}

ALIGNMENT_VALUES = {
    "supportive",
    "neutral",
    "playful_challenge",
    "genuine_challenge",
    "redirecting",
}

POLITENESS_FACE_VALUES = {
    "no_threat",
    "light_softening",
    "positive_face",
    "negative_face",
    "serious_mitigation",
}

REPLY_PRESSURE_VALUES = {
    "must_reply",
    "should_reply",
    "can_reply",
    "observe_only",
    "stay_silent",
}

RISK_LEVEL_VALUES = {
    "none",
    "low",
    "medium",
    "high",
    "critical",
}

REQUIRED_FIELDS = {
    "speech_act",
    "affect_valence",
    "alignment",
    "politeness_face",
    "reply_pressure",
    "risk_level",
    "tone_hint",
    "focus_hint",
    "boundary_hint",
}


def _normalize_value(value: Any) -> str:
    return str(value or "").strip()


def _validate_length(name: str, value: str, minimum: int, maximum: int) -> None:
    length = len(value)
    if length < minimum or length > maximum:
        raise ValueError(f"{name} length must be in [{minimum}, {maximum}], got {length}")


@dataclass(frozen=True)
class AirReadingTeacherConstraint:
    constraint: str

    @classmethod
    def from_text(cls, text: str) -> "AirReadingTeacherConstraint":
        return cls(constraint=validate_air_reading_constraint(text))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AirReadingTeacherConstraint":
        raw_constraint = payload.get("constraint") if isinstance(payload, dict) else None
        return cls.from_text(str(raw_constraint or ""))

    def to_dict(self) -> dict[str, Any]:
        return {"constraint": self.constraint}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass(frozen=True)
class AirReadingTeacherLabel:
    speech_act: str
    affect_valence: str
    alignment: str
    politeness_face: str
    reply_pressure: str
    risk_level: str
    tone_hint: str
    focus_hint: str
    boundary_hint: str
    specific_hint: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AirReadingTeacherLabel":
        missing = [field for field in REQUIRED_FIELDS if field not in payload]
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")

        data = {
            "speech_act": _normalize_value(payload.get("speech_act")),
            "affect_valence": _normalize_value(payload.get("affect_valence")),
            "alignment": _normalize_value(payload.get("alignment")),
            "politeness_face": _normalize_value(payload.get("politeness_face")),
            "reply_pressure": _normalize_value(payload.get("reply_pressure")),
            "risk_level": _normalize_value(payload.get("risk_level")),
            "tone_hint": _normalize_value(payload.get("tone_hint")),
            "focus_hint": _normalize_value(payload.get("focus_hint")),
            "boundary_hint": _normalize_value(payload.get("boundary_hint")),
            "specific_hint": _normalize_value(payload.get("specific_hint")) or None,
        }

        if data["speech_act"] not in SPEECH_ACT_VALUES:
            raise ValueError(f"Invalid speech_act: {data['speech_act']}")
        if data["affect_valence"] not in AFFECT_VALENCE_VALUES:
            raise ValueError(f"Invalid affect_valence: {data['affect_valence']}")
        if data["alignment"] not in ALIGNMENT_VALUES:
            raise ValueError(f"Invalid alignment: {data['alignment']}")
        if data["politeness_face"] not in POLITENESS_FACE_VALUES:
            raise ValueError(f"Invalid politeness_face: {data['politeness_face']}")
        if data["reply_pressure"] not in REPLY_PRESSURE_VALUES:
            raise ValueError(f"Invalid reply_pressure: {data['reply_pressure']}")
        if data["risk_level"] not in RISK_LEVEL_VALUES:
            raise ValueError(f"Invalid risk_level: {data['risk_level']}")

        _validate_length("tone_hint", data["tone_hint"], 4, 12)
        _validate_length("focus_hint", data["focus_hint"], 6, 15)
        _validate_length("boundary_hint", data["boundary_hint"], 4, 12)
        if data["specific_hint"] is not None:
            _validate_length("specific_hint", data["specific_hint"], 8, 20)

        if data["speech_act"] == "playful_reply" and data["affect_valence"] == "negative":
            raise ValueError("playful_reply conflicts with negative affect_valence")
        if data["reply_pressure"] == "stay_silent" and data["speech_act"] == "direct_reply":
            raise ValueError("stay_silent conflicts with direct_reply")

        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speech_act": self.speech_act,
            "affect_valence": self.affect_valence,
            "alignment": self.alignment,
            "politeness_face": self.politeness_face,
            "reply_pressure": self.reply_pressure,
            "risk_level": self.risk_level,
            "tone_hint": self.tone_hint,
            "focus_hint": self.focus_hint,
            "boundary_hint": self.boundary_hint,
            "specific_hint": self.specific_hint,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
