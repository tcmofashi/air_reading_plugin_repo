from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TeacherSourceSample:
    sample_id: str
    chat_id: str
    timestamp: float
    prompt: str
    reply: str
    reasoning: str
    model: str
    source_path: str
    source_kind: str = "feedback_runtime_capture"
    follow_up_messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "chat_id": self.chat_id,
            "timestamp": self.timestamp,
            "prompt": self.prompt,
            "reply": self.reply,
            "reasoning": self.reasoning,
            "model": self.model,
            "source_path": self.source_path,
            "source_kind": self.source_kind,
            "follow_up_messages": self.follow_up_messages,
        }
