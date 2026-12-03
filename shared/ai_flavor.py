"""Remove explicit service templates; preserve refusal, uncertainty and idioms."""
from __future__ import annotations
import re

HARD_PATTERNS = [
    r"^你想我说什么[。！？!?]?$",
    r"^你想让我(?:也)?(?:接|回)(?:这句|哪句|哪句话)[。！？!?]?$",
    r"^(?:这句|这个话题)我(?:就)?不接[。！？!?]?$",
    r"^(?:那)?我不接[。！？!?]?$",
    r"作为(?:一个)?(?:AI|人工智能|助手|模型|语言模型)",
    r"我是(?:AI|人工智能|机器人|语言模型)",
    r"请问有什么(?:我)?可以帮", r"有什么(?:我)?可以帮(?:你|您)",
    r"很高兴为您", r"正在为您", r"^希望(?:能|可以)帮(?:到)?你[。！？!?]?$",
]
_HARD_RE = re.compile("|".join(f"(?:{p})" for p in HARD_PATTERNS))
_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")


def find_ai_flavor(text):
    return _HARD_RE.findall(text or "")


def has_ai_flavor(text):
    return bool(_HARD_RE.search(text or ""))


def filter_reply(text):
    if not text:
        return "", []
    hits, kept_lines = [], []
    for line in text.splitlines():
        kept = []
        for part in _SPLIT_RE.split(line):
            match = _HARD_RE.search(part.strip())
            if match:
                hit = match.group(0)
                hits.append("我不接" if re.fullmatch(r"(?:那)?我不接[。！？!?]?", hit) else hit)
            else:
                kept.append(part)
        joined = "".join(kept).strip()
        if joined:
            kept_lines.append(joined)
    return "\n".join(kept_lines), hits
