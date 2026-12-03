# -*- coding: utf-8 -*-
"""未点名时的「要不要开口」判断：提示词 + 纯解析函数。

放在独立模块里，测试不需要初始化 NoneBot；真实模型调用在 chat.py。
判据是三条自问：是不是在跟她说话 / 她能不能给出具体内容 / 不回会不会尴尬。
拿不准一律不回——群聊里大多数消息都不需要她开口。
"""
from __future__ import annotations

import json
import re

GATE_SYSTEM_PROMPT = (
    "你在替若叶睦判断：这条群消息，她要不要开口。\n"
    "若叶睦16岁，话很少、直白、不热情；群里没叫她的时候，她默认不说话。\n"
    "开口前逐条自问（在心里想，不要写出来）：\n"
    "1. 这条是在跟她说话，还是在等像她这样的人接？只是群友之间闲聊、刷梗、互相调侃，不算。\n"
    "   如果消息用她的身份/特征指代她（弹吉他的那位、Ave Mujica 的吉他手、绿头发那个）并且是在问她、说她，算这一条成立。\n"
    "2. 她开口能给出具体内容（自己的看法、事实、反应），而不是「嗯」「哈哈」「确实」这种附和？\n"
    "3. 她不回，会不会让场面尴尬？只有被直接叫到才算失礼；路过看到的不算。\n"
    "只有 1 和 2 都成立才回；拿不准就不回。群里大多数消息都不用回。\n"
    "只输出一行 JSON，不要解释：{\"reply\": true 或 false, \"reason\": \"不超过20字\"}"
)

_JSON_RE = re.compile(r"\{.*?\}", re.S)
_TRUE_RE = re.compile(r"reply\s*[\"']?\s*[:：]\s*[\"']?(true|yes|1)", re.I)
_FALSE_RE = re.compile(r"reply\s*[\"']?\s*[:：]\s*[\"']?(false|no|0)", re.I)


def build_gate_user_message(
    *,
    user: str,
    raw: str,
    recent: list[tuple[str, str]] | None = None,
    summary: str = "",
    mode: str = "proactive",
) -> str:
    lines: list[str] = []
    if summary:
        lines.append(f"【群聊背景】{summary[:300]}")
    if recent:
        lines.append("【最近群聊】")
        for u, t in recent[-6:]:
            lines.append(f"{u}：{str(t)[:80]}")
    lines.append("【这条消息】")
    lines.append(f"{user}：{str(raw)[:200]}")
    lines.append(f"【判断】她没有被@、没有被引用、名字也没被提到（mode={mode}）。回不回？")
    return "\n".join(lines)


def parse_decision(text: str) -> tuple[bool, str]:
    """把模型输出解析成 (要不要回, 理由)。任何解析失败都按"不回"处理。"""
    raw = (text or "").strip()
    m = _JSON_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
            reason = str(obj.get("reason") or "")[:40]
            value = obj.get("reply")
            if isinstance(value, bool):
                return value, reason
            if isinstance(value, str):
                return value.strip().lower() in {"true", "yes", "1", "回"}, reason
        except (ValueError, TypeError):
            pass
    if _FALSE_RE.search(raw):
        return False, raw[:40]
    if _TRUE_RE.search(raw):
        return True, raw[:40]
    return False, "unparsed"
