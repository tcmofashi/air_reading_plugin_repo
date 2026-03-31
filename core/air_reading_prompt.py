import re
from typing import Any


AIR_READING_OUTPUT_EXAMPLES = (
    "群里现在偏冷，语气收一点，重点先接住对方意思，别自顾自展开。",
    "现在是轻松玩梗的氛围，可以顺着接，重点延续笑点，别突然认真说教。",
    "大家像在确认信息，语气自然简洁，重点先澄清事实，别跑题发挥。",
)

_KNOWN_PREFIXES = (
    "现在请输出：",
    "输出：",
    "约束：",
    "策略：",
    "策略约束：",
    "回复策略：",
    "建议：",
)

_JSON_FIELD_MARKERS = (
    '"speech_act"',
    '"affect_valence"',
    '"alignment"',
    '"politeness_face"',
    '"reply_pressure"',
    '"risk_level"',
    '"tone_hint"',
    '"focus_hint"',
    '"boundary_hint"',
)

AIR_READING_PROMPT_STYLES = ("default", "free_cot")


def _validate_prompt_style(prompt_style: str) -> str:
    style = str(prompt_style or "default").strip() or "default"
    if style not in AIR_READING_PROMPT_STYLES:
        raise ValueError(f"Unsupported air-reading prompt style: {style}")
    return style


def build_air_reading_output_instruction_block(
    *,
    include_examples: bool = True,
    include_trigger: bool = True,
    allow_internal_reasoning: bool = False,
) -> str:
    sections = [
        "这段约束应尽量体现：",
        "- 当前氛围",
        "- 建议语气",
        "- 回应重点",
        "- 需要避免的方向",
        "",
        "要求：",
        "- 用自然中文表达",
        "- 简短、直接、可执行",
        "- 优先压缩成一句短促的策略提示，通常一两句就够",
        "- 省略原因、铺垫和复述，不要展开说明",
        "- 不要输出分析过程",
        "- 不要输出 JSON、标签、分点或 Markdown",
        "- 不要直接代写完整回复",
        '- 输出应更像“回复策略提示”，而不是解释说明',
    ]
    if allow_internal_reasoning:
        sections.append("- 可以先在心里完成判断，但最终只输出结论")
    if include_examples:
        sections.extend(["", "示例：", *AIR_READING_OUTPUT_EXAMPLES])
    if include_trigger:
        sections.extend(["", "现在请输出："])
    return "\n".join(sections)


def build_air_reading_strategy_prompt(
    reply_prompt: str,
    *,
    supplemental_sections: list[tuple[str, str]] | None = None,
    prompt_style: str = "default",
) -> str:
    style = _validate_prompt_style(prompt_style)
    prompt_text = str(reply_prompt or "").strip() or "无可用 reply prompt。"
    sections = [
        prompt_text,
        "",
        "以上是原始 reply prompt。",
    ]
    if supplemental_sections:
        for title, content in supplemental_sections:
            rendered = str(content or "").strip()
            if not rendered:
                continue
            sections.extend(["", f"【{title}】", rendered])
    if style == "free_cot":
        strategy_intro = (
            "现在不要直接输出回复正文。请先自行判断当前氛围、语气、回应重点和需要避免的方向，"
            "再只输出一段用于指导“下一条回复”的自然语言约束。"
        )
        instruction_block = build_air_reading_output_instruction_block(
            include_examples=False,
            include_trigger=True,
            allow_internal_reasoning=True,
        )
    else:
        strategy_intro = "现在不要直接输出回复正文，而是基于上面的上下文，输出一段用于指导“下一条回复”的自然语言约束。"
        instruction_block = build_air_reading_output_instruction_block(
            include_examples=True,
            include_trigger=True,
        )
    sections.extend(
        [
            "",
            strategy_intro,
            "",
            instruction_block,
        ]
    )
    return "\n".join(sections)


def extract_air_reading_constraint(target: Any) -> str:
    if isinstance(target, dict):
        return str(target.get("constraint") or "")
    if isinstance(target, str):
        return target
    return ""


def normalize_air_reading_constraint(text: str) -> str:
    content = str(text or "").strip()
    fenced_match = re.search(r"```(?:text|json|markdown)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
    if fenced_match:
        content = fenced_match.group(1).strip()

    content = re.sub(r"\s+", " ", content).strip()
    for prefix in _KNOWN_PREFIXES:
        if content.startswith(prefix):
            content = content[len(prefix) :].strip()
            break

    content = re.sub(r"^[*-]\s*", "", content).strip()
    return content


def validate_air_reading_constraint(text: str) -> str:
    normalized = normalize_air_reading_constraint(text)
    if not normalized:
        raise ValueError("Constraint text is empty")
    if normalized.startswith("{") or normalized.startswith("["):
        raise ValueError("Constraint text must be natural language, not JSON")
    if "```" in normalized:
        raise ValueError("Constraint text must not contain code fences")
    if normalized.startswith(("- ", "* ", "1.", "2.", "3.")):
        raise ValueError("Constraint text must not be a list")
    lowered = normalized.lower()
    if any(marker in lowered for marker in _JSON_FIELD_MARKERS):
        raise ValueError("Constraint text still contains legacy JSON label fields")
    return normalized
