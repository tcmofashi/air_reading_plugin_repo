import time
from dataclasses import dataclass
from typing import Any

from src.common.logger import get_logger
from src.llm_models.payload_content.message import Message, MessageBuilder, RoleType
from src.llm_models.utils_model import LLMRequest

from .air_reading_prompt import (
    build_air_reading_output_instruction_block,
    build_air_reading_strategy_prompt,
    normalize_air_reading_constraint,
)
from .teacher_model_config import build_teacher_task_config
from .teacher_sample_loader import TeacherSourceSample
from .teacher_schema import AirReadingTeacherConstraint


logger = get_logger("air_reading_teacher")


@dataclass(frozen=True)
class TeacherGenerationResult:
    sample: TeacherSourceSample
    constraint: AirReadingTeacherConstraint
    raw_response: str
    model_name: str
    generation_ms: int

    def to_record(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample.sample_id,
            "chat_id": self.sample.chat_id,
            "timestamp": self.sample.timestamp,
            "source": {
                "dataset": "teacher_source_feedback_runtime_capture",
                "chat_id": self.sample.chat_id,
                "source_model": self.sample.model,
                "source_reply": self.sample.reply,
                "source_path": self.sample.source_path,
            },
            "teacher": {
                "model_name": self.model_name,
                "request_type": "air_reading_teacher",
                "schema_version": "2.0.0",
                "target_format": "natural_language_constraint",
            },
            "input": {
                "prompt": self.sample.prompt,
                "reply": self.sample.reply,
                "reasoning": self.sample.reasoning,
                "follow_up_messages": self.sample.follow_up_messages,
            },
            "target": self.constraint.to_dict(),
            "meta": {
                "teacher_confidence": None,
                "raw_teacher_response": self.raw_response,
                "generation_ms": self.generation_ms,
            },
        }


@dataclass(frozen=True)
class TeacherGenerationTrace:
    final_text: str
    model_name: str
    trace_text: str
    history: list[tuple[RoleType, str]]


class TeacherLLM:
    def __init__(self, teacher_model: str = "qwen3.5-plus", request_type: str = "air_reading_teacher"):
        self.teacher_model = teacher_model
        self.llm_request = LLMRequest(
            model_set=build_teacher_task_config(teacher_model),
            request_type=request_type,
        )

    def _build_feedback_heuristics(self) -> str:
        return """反馈启发式：
1. 先在脑中做“启发式空气阅读”：根据后续互动人数、是否有人接话延续、是否出现附和/追问/玩笑跟进、是否明显冷场，粗判这条回复更可能被喜欢、被讨厌，还是效果一般。常见启发是：互动的人越多、接话越自然，通常越受欢迎；若明显被冷落、无人接话、只有 bot 自己补充，通常效果较差。
2. 进一步参考这些群聊启发式信号，但不要机械套用：
   - 被别人复读、模仿、顺着玩梗，通常说明这句回复有记忆点，偏正向。
   - 原本热闹的对话在 bot 回复后突然没人接话，通常说明 bot 把节奏打断了，偏负向。
   - 出现“bot 在说胡话了”“被玩坏了”“又开始幻觉了”之类反馈，通常说明回复跳脱、失真或让人出戏，偏负向。
   - 出现单独的“?”、“？”，在群聊里常常表示 bot 的话出人意料、把人逗住或让人想追问，通常不算坏效果，很多时候反而说明回复有效，但仍要结合上下文看是困惑、惊到还是嫌弃。
   - 出现惊叹、惊讶、惊喜、笑、跟着起哄、继续接梗，通常偏正向。
   - 若只有礼貌性附和、弱回应，或反馈集中在吐槽 bot 自己而不是继续话题，通常只能算一般甚至偏负向。
3. bot 自己的后续补充不算“被喜欢”；后续反馈主要用于帮助判断互动策略和风险，不要机械地把“热闹”直接等同于某一个标签。
"""

    def _render_follow_up_messages(self, follow_up_messages: list[dict[str, Any]]) -> str:
        if not follow_up_messages:
            return "无"
        lines: list[str] = []
        for item in follow_up_messages:
            speaker = item.get("speaker_label") or item.get("user_nickname") or item.get("role") or "user"
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"- {speaker}：{content}")
        return "\n".join(lines) if lines else "无"

    def _build_sample_context(self, sample: TeacherSourceSample, *, include_feedback: bool = True) -> str:
        feedback_section = ""
        if include_feedback:
            feedback_section = f"""

【回复后的用户反馈】
{self._render_follow_up_messages(sample.follow_up_messages)}
"""
        return f"""【原始 Reply Prompt】
{sample.prompt}

【Bot 已生成回复】
{sample.reply}

【可选 reasoning】
{sample.reasoning or "无"}{feedback_section}
"""

    def build_prompt(self, sample: TeacherSourceSample) -> str:
        supplemental_sections: list[tuple[str, str]] = []
        reply_text = str(sample.reply or "").strip()
        if reply_text:
            supplemental_sections.append(("历史 bot 回复", reply_text))
        reasoning_text = str(sample.reasoning or "").strip()
        if reasoning_text:
            supplemental_sections.append(("历史 reasoning", reasoning_text))
        supplemental_sections.append(("回复后的用户反馈", self._render_follow_up_messages(sample.follow_up_messages)))
        return build_air_reading_strategy_prompt(sample.prompt, supplemental_sections=supplemental_sections)

    def _build_multiturn_system_prompt(self, sample: TeacherSourceSample) -> str:
        sections = [
            "你是对话空气阅读标注专家。你要基于同一份样本，按三轮任务逐步完成空气阅读判断。",
            "",
            "工作流：",
            "1. 判断氛围与效果",
            "2. 反思解释",
            "3. 生成自然语言约束",
            "",
            "规则：",
            "1. 前两轮只输出当前任务要求的分析，不要提前输出最终约束。",
            "2. 第三轮只输出最终自然语言约束，不要解释，不要 markdown。",
            "3. 你必须保留前两轮结论，并在第三轮基于整个上文收敛到最终约束。",
            "4. 最终约束是给“下一条回复”用的内部策略提示，不是发给用户看的回复正文。",
            "5. 最终约束应尽量体现当前氛围、建议语气、回应重点、需要避免的方向。",
        ]
        sections.extend(["", self._build_feedback_heuristics().strip()])
        return "\n".join(sections)

    def _build_feedback_stage_one_prompt(self, sample: TeacherSourceSample) -> str:
        return f"""{self._build_sample_context(sample)}

任务1：判断氛围与效果
请根据这条 bot 回复后的群聊反馈，判断当前更像什么氛围，以及这条回复整体是：
- 被喜欢
- 被讨厌
- 效果一般

请用启发式空气阅读的方式判断，并给出关键依据。

输出格式：
结论：...
依据：
- ...
- ...
"""

    def _build_feedback_stage_two_prompt(self) -> str:
        return """任务2：反思解释
基于你上一步的氛围/效果判断，反思至少两种可能原因，再选出最能解释这些反馈的一种。

同时总结：
- 下一句最该抓住什么
- 下一句最该避免什么

输出格式：
备选解释：
1. ...
2. ...
最终解释：...
回应重点：...
避免方向：...
"""

    def _build_stage_three_prompt(self) -> str:
        return "\n".join(
            [
                "任务3：生成自然语言约束",
                "结合前两轮的结论，输出最终用于指导“下一条回复”的自然语言约束。",
                "不要复述前两轮分析，只保留最后的策略约束。",
                "",
                build_air_reading_output_instruction_block(include_examples=True, include_trigger=True),
            ]
        )

    def build_repair_prompt(self, raw_text: str, validation_error: str) -> str:
        return "\n".join(
            [
                "你刚输出的 Air-Reading 自然语言约束未通过校验，请只修正格式或表达方式，并重新输出一段合格的自然语言约束。",
                "",
                f"校验错误：{validation_error}",
                "",
                "原始输出：",
                str(raw_text or "").strip() or "无",
                "",
                "要求：",
                "1. 保持原有语义尽量不变。",
                "2. 仍然用于指导下一条回复，不是聊天正文。",
                "3. 尽量体现当前氛围、建议语气、回应重点、需要避免的方向。",
                "4. 只输出约束本身，不要解释，不要 JSON，不要 Markdown。",
                "5. 不要加“输出：”“建议：”“策略：”这类前缀。",
                "",
                "现在请输出：",
            ]
        )

    def normalize_constraint(self, text: str) -> str:
        return normalize_air_reading_constraint(text)

    def _build_message(self, role: RoleType, content: str) -> Message:
        return MessageBuilder().set_role(role).add_text_content(content).build()

    async def _generate_with_history(
        self,
        history: list[tuple[RoleType, str]],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str]:
        def message_factory(_client: Any) -> list[Message]:
            return [self._build_message(role, content) for role, content in history]

        response_text, (_, model_name, _) = await self.llm_request.generate_response_with_message_async(
            message_factory=message_factory,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response_text, model_name

    def _format_multiturn_trace(self, rounds: list[tuple[str, str]]) -> str:
        sections: list[str] = []
        for title, content in rounds:
            sections.append(f"[{title}]\n{content}")
        return "\n\n".join(sections)

    def _build_stage_one_prompt(self, sample: TeacherSourceSample) -> str:
        return self._build_feedback_stage_one_prompt(sample)

    def _build_stage_two_prompt(self, sample: TeacherSourceSample) -> str:
        return self._build_feedback_stage_two_prompt()

    async def _generate_constraint(
        self,
        sample: TeacherSourceSample,
        temperature: float,
        max_tokens: int,
    ) -> TeacherGenerationTrace:
        history: list[tuple[RoleType, str]] = [(RoleType.System, self._build_multiturn_system_prompt(sample))]
        rounds: list[tuple[str, str]] = []

        history.append((RoleType.User, self._build_stage_one_prompt(sample)))
        stage_one_text, _ = await self._generate_with_history(
            history=history,
            temperature=temperature,
            max_tokens=min(max_tokens, 900),
        )
        rounds.append(("STEP1_JUDGEMENT", stage_one_text))
        history.append((RoleType.Assistant, stage_one_text))

        history.append((RoleType.User, self._build_stage_two_prompt(sample)))
        stage_two_text, _ = await self._generate_with_history(
            history=history,
            temperature=temperature,
            max_tokens=min(max_tokens, 900),
        )
        rounds.append(("STEP2_REFLECTION", stage_two_text))
        history.append((RoleType.Assistant, stage_two_text))

        history.append((RoleType.User, self._build_stage_three_prompt()))
        final_text, model_name = await self._generate_with_history(
            history=history,
            temperature=temperature,
            max_tokens=min(max_tokens, 160),
        )
        rounds.append(("STEP3_CONSTRAINT", final_text))
        history.append((RoleType.Assistant, final_text))
        return TeacherGenerationTrace(
            final_text=final_text,
            model_name=model_name,
            trace_text=self._format_multiturn_trace(rounds),
            history=history,
        )

    async def generate_label(
        self, sample: TeacherSourceSample, temperature: float = 0.2, max_tokens: int = 1200
    ) -> TeacherGenerationResult:
        started = time.time()
        trace = await self._generate_constraint(
            sample=sample,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        model_name = trace.model_name or self.teacher_model
        raw_response = trace.trace_text

        try:
            constraint = AirReadingTeacherConstraint.from_text(trace.final_text)
        except ValueError as exc:
            repair_history = list(trace.history)
            repair_history.append((RoleType.User, self.build_repair_prompt(trace.final_text, str(exc))))
            repaired_text, repaired_model_name = await self._generate_with_history(
                history=repair_history,
                temperature=0.1,
                max_tokens=300,
            )
            constraint = AirReadingTeacherConstraint.from_text(repaired_text)
            model_name = repaired_model_name or model_name
            raw_response = trace.trace_text + "\n\n[REPAIRED]\n" + repaired_text

        return TeacherGenerationResult(
            sample=sample,
            constraint=constraint,
            raw_response=raw_response,
            model_name=model_name,
            generation_ms=int((time.time() - started) * 1000),
        )
