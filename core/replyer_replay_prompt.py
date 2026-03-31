"""Plugin-local copy of the main replyer prompt contract for offline replay.

This file mirrors the active group-chat replyer prompt templates from
``src/chat/replyer/prompt/replyer_prompt.py`` so the plugin can replay the
current reply pipeline without importing prompt registration side effects.
"""

from __future__ import annotations

import re

REPLYER_PROMPT_TEMPLATE_0 = """{knowledge_prompt}{tool_info_block}{extra_info_block}
{expression_habits_block}{memory_retrieval}{jargon_explanation}

你正在qq群里聊天，下面是群里正在聊的内容，其中包含聊天记录和聊天中的图片
其中标注 {bot_name}(你) 的发言是你自己的发言，请注意区分:
{time_block}
{dialogue_prompt}

{reply_target_block}。
{planner_reasoning}
{identity}
{chat_prompt}你正在群里聊天,现在请你读读之前的聊天记录，然后给出日常且口语化的回复，
尽量简短一些。{keywords_reaction_prompt}
请注意把握聊天内容，不要回复的太有条理。
{reply_style}
请注意不要输出多余内容(包括不必要的前后缀，冒号，括号，表情包，at或 @等 )，只输出发言内容就好。
最好一次对一个话题进行回复，免得啰嗦或者回复内容太乱。
现在，你说："""

REPLYER_PROMPT_TEMPLATE = """{knowledge_prompt}{tool_info_block}{extra_info_block}
{expression_habits_block}{memory_retrieval}{jargon_explanation}

你正在qq群里聊天，下面是群里正在聊的内容，其中包含聊天记录和聊天中的图片
其中标注 {bot_name}(你) 的发言是你自己的发言，请注意区分:
{time_block}
{dialogue_prompt}

{reply_target_block}。
{planner_reasoning}
{identity}
{chat_prompt}你正在群里聊天,现在请你读读之前的聊天记录，把握当前的话题，然后给出日常且简短的回复。
最好一次对一个话题进行回复，免得啰嗦或者回复内容太乱。
{keywords_reaction_prompt}
请注意把握聊天内容。
{reply_style}
请注意不要输出多余内容(包括不必要的前后缀，冒号，括号，at或 @等 )，只输出发言内容就好。
现在，你说："""

REPLYER_SYSTEM_TEMPLATE_0 = """{knowledge_prompt}{tool_info_block}{extra_info_block}
{expression_habits_block}{memory_retrieval}{jargon_explanation}

{identity}
{chat_prompt}你正在群里聊天，请根据聊天记录给出日常且口语化的回复，
尽量简短一些。{keywords_reaction_prompt}
请注意把握聊天内容，不要回复的太有条理。
{reply_style}
请注意不要输出多余内容(包括不必要的前后缀，冒号，括号，表情包，at或 @等 )，只输出发言内容就好。
最好一次对一个话题进行回复，免得啰嗦或者回复内容太乱。

以下是对话历史，其中标注 {bot_name}(你) 的发言是你自己的发言，请注意区分。"""

REPLYER_SYSTEM_TEMPLATE = """{knowledge_prompt}{tool_info_block}{extra_info_block}
{expression_habits_block}{memory_retrieval}{jargon_explanation}

{identity}
{chat_prompt}你正在群里聊天，请根据聊天记录把握当前的话题，然后给出日常且简短的回复。
最好一次对一个话题进行回复，免得啰嗦或者回复内容太乱。
{keywords_reaction_prompt}
请注意把握聊天内容。
{reply_style}
请注意不要输出多余内容(包括不必要的前后缀，冒号，括号，at或 @等 )，只输出发言内容就好。

以下是对话历史，其中标注 {bot_name}(你) 的发言是你自己的发言，请注意区分。"""

REPLY_TRIGGER = "现在，你说："

_STYLE_GUIDANCE_PATTERNS = (
    re.compile(r"你正在群里聊天,现在请你读读之前的聊天记录"),
    re.compile(r"你正在群里聊天，请根据聊天记录"),
    re.compile(r"你正在和.+?聊天,现在请你读读之前的聊天记录"),
    re.compile(r"你正在和.+?聊天，请根据聊天记录"),
)

_CONSTRAINT_BLOCK_TEMPLATE = """【前置 Air-Reading 回复策略约束】
{constraint}

请在保持原有人设、聊天事实和口语风格的前提下，尽量先满足这条策略约束，再自然回复。若约束与聊天事实冲突，以聊天事实为准。"""


def render_constraint_block(constraint: str) -> str:
    text = str(constraint or "").strip()
    if not text:
        return ""
    return _CONSTRAINT_BLOCK_TEMPLATE.format(constraint=text)


def _find_style_guidance_anchor(prompt_text: str) -> int | None:
    matches = [match.start() for pattern in _STYLE_GUIDANCE_PATTERNS if (match := pattern.search(prompt_text))]
    if not matches:
        return None
    return min(matches)


def inject_constraint_into_reply_prompt(reply_prompt: str, constraint: str) -> str:
    prompt_text = str(reply_prompt or "").rstrip()
    constraint_block = render_constraint_block(constraint)
    if not constraint_block:
        return prompt_text

    style_anchor = _find_style_guidance_anchor(prompt_text)
    if style_anchor is not None:
        prefix = prompt_text[:style_anchor].rstrip()
        suffix = prompt_text[style_anchor:].lstrip()
        if prefix:
            return f"{prefix}\n\n{constraint_block}\n\n{suffix}"
        return f"{constraint_block}\n\n{suffix}"

    if REPLY_TRIGGER not in prompt_text:
        return f"{prompt_text}\n\n{constraint_block}\n\n{REPLY_TRIGGER}"

    prefix, trigger, suffix = prompt_text.rpartition(REPLY_TRIGGER)
    if not prefix:
        return f"{prompt_text}\n\n{constraint_block}"
    rebuilt = prefix.rstrip()
    return f"{rebuilt}\n\n{constraint_block}\n\n{trigger}{suffix}"
