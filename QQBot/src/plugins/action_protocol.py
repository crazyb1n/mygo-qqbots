"""若叶睦的轻量动作协议（Phase 1，2026-10-28）。

只做确定性解析，不调用模型、不依赖 NoneBot；解析失败返回 None，调用方继续走
原有硬命令/planner/LLM。这样不会截胡黄瓜、点歌、娃娃、使用说明等成熟路径。

动作优先级：voice > search > sticker > remember > none。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

SUPPORTED_LANGS = frozenset({"zh", "ja", "en"})
LANG_ALIASES = {
    "中文": "zh", "汉语": "zh", "普通话": "zh", "国语": "zh",
    "日语": "ja", "日文": "ja",
    "英语": "en", "英文": "en",
}
_LANG_TOKEN = "中文|汉语|普通话|国语|日语|日文|英语|英文"

# 这些消息已有专用处理器，动作层不得截胡。
_HARD_PREFIXES = (
    "点歌", "唱一首", "唱首", "我想听", "会唱什么", "歌单",
    "签到", "种黄瓜", "仓库", "我的黄瓜", "排行榜", "好感度",
    "菜单", "菜品", "菜谱", "商城", "商店", "购买", "买",
    "投喂", "投食", "喂食", "赠送", "送黄瓜",
    "猜大小", "押大小", "猜数字", "猜数",
    "今日邦娃", "今日棉娃", "抽卡", "单抽", "十连",
    "使用说明", "说明书", "帮助", "help", "功能说明",
    "双bot对话", "两个bot对话", "让她们对话",
)

_VOICE_WITH_TEXT_RE = re.compile(
    rf"^(?:用|拿)?(?P<lang>{_LANG_TOKEN})(?:的)?(?:语音|声音)?"
    r"(?:说|讲|念)(?:一遍|一下|一句)?[，,：:\s]*(?P<text>.*)$",
    re.S,
)
_VOICE_NO_TEXT_RE = re.compile(
    rf"^(?:来|说|发|给我发|给我来)(?:一)?(?:句|个|条)?"
    rf"(?P<lang>{_LANG_TOKEN})(?:的)?(?:语音|话)?[。！!～~]*$",
    re.S,
)
_VOICE_NO_TEXT_RE2 = re.compile(
    rf"^(?:发|来)(?:一)?(?:个|条)?(?P<lang>{_LANG_TOKEN})(?:语音|的语音)[。！!～~]*$",
    re.S,
)
_SEARCH_RE = re.compile(
    r"^(?:帮我)?(?:搜一下|搜一搜|搜搜|搜索|查一下|查一查|查查|帮我查|帮我搜)"
    r"[：:，,\s]*(?P<query>.{2,60})$",
    re.S,
)
_SEARCH_SHORT_RE = re.compile(r"^搜(?!狗|索)[：:，,\s]*(?P<query>.{2,60})$", re.S)
_STICKER_RE = re.compile(
    r"^(?:给)?(?:我)?(?:发|来)(?:一)?(?:个|张)?(?:经典)?表情(?:包)?[。！!～~]*$",
    re.S,
)
_REMEMBER_RE = re.compile(r"^(?:记住|记一下|记着)[，:：, ]*(?P<text>.{2,80})$", re.S)
_NONE_RE = re.compile(r"^(?:别回|不用回|不要回|安静|闭嘴|先别说话)[。！!～~]*$", re.S)


@dataclass(frozen=True)
class Action:
    kind: str                 # voice|search|sticker|remember|none
    text: str = ""
    lang: str = ""
    query: str = ""
    reason: str = ""


def normalize_lang(token: str) -> str:
    return LANG_ALIASES.get((token or "").strip(), "")


def _clean(text: str) -> str:
    return (text or "").strip().strip("，,：: ")


def parse_action(raw: str, addressed: bool = False) -> Optional[Action]:
    """把自然语言动作解析成 Action；不命中/未点名返回 None。

    ``addressed`` 为 False 时一律返回 None（动作只对 @/引用/点名/双bot对话生效），
    避免把群友之间的聊天误判成命令。
    """
    if not addressed:
        return None
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()

    # 已有专用处理器的命令不截胡（含“投喂黄瓜”等黄瓜命令）。
    if any(low.startswith(prefix) for prefix in _HARD_PREFIXES):
        return None

    for pattern in (_VOICE_WITH_TEXT_RE, _VOICE_NO_TEXT_RE, _VOICE_NO_TEXT_RE2):
        m = pattern.match(text)
        if m:
            lang = normalize_lang(m.group("lang"))
            if not lang:
                continue
            body = _clean(m.groupdict().get("text") or "")
            return Action(
                kind="voice", text=body[:400], lang=lang,
                reason="explicit_lang" if body else "generate",
            )

    for pattern in (_SEARCH_RE, _SEARCH_SHORT_RE):
        m = pattern.match(text)
        if m:
            query = _clean(m.group("query"))
            if len(query) >= 2:
                return Action(kind="search", query=query[:60], reason="explicit_search")

    if _STICKER_RE.match(text):
        return Action(kind="sticker", reason="explicit_sticker")

    m = _REMEMBER_RE.match(text)
    if m:
        body = _clean(m.group("text"))
        if len(body) >= 2:
            return Action(kind="remember", text=body[:80], reason="explicit_remember")

    if _NONE_RE.match(text):
        return Action(kind="none", reason="explicit_none")

    return None
