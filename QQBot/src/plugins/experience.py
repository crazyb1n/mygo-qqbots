"""多层经验库：按「抽象→一般→具体→执行」四层组织，主AI按需检索注入，并能自我沉淀。

对应架构文档《若叶睦-agent架构-逻辑文档.md》3.4 节。

- L0 抽象层：人格法则 = chat.py 的 SYSTEM_PROMPT_MUTSUMI（恒注入，不在这里）
- L1 一般层 scenarios.json：场景应对经验（被夸/被怼/求助/玩梗…），按 tags 检索
- L2 具体层 group.json：本群情报（群梗词典/成员称呼/约定/雷区），按关键词检索
- L3 执行层 tasks.json：任务经验（这类题怎么解、上次同类任务怎么做）

条目格式：{"text": ≤120字, "tags": [...], "about": "可选：相关人QQ号", "at": ts, "hits": n}
检索：关键词（tags/正文包含）+ 场景标签打分，每层 top3，总注入预算控制在 ~150 字。
沉淀：chat.py 的"记住"指令 / agent_core 任务后 distill；去重（新条目包含旧条目正文即视为重复）。
所有文件人工可编辑（改完不用重启？——不，缓存常驻，改完需要重启 bot）。

============================ 2026-11-23 按群隔离（第一批） ============================

背景（实锤）：检索与写入都不带来源，甲群教的"本群读书会在周五"会被乙群读到、乙群写满还会
把甲群的记录挤掉。群聊历史本来就按群号分开，只有经验库是"一个库全群共用"。

规则：
- 每条 L2/L3 条目带 ``scope``：``group:<群号>`` 或 ``private:<QQ号>``（见 ``group_scope`` /
  ``private_scope``）。没有 scope 的旧条目 = 来源不明 → **继续留在文件里，但默认不注入任何群**。
- 检索、去重、命中计数、容量淘汰全部在同一个 scope 内进行；乙群写满不会淘汰甲群。
- 人工确认可公共使用的人格/场景规则（L1）继续共享：L1 与 ``scope == "shared"`` 的条目对所有
  群可见。要把某条旧 L2 改成公共，人工把它的 ``scope`` 写成 ``"shared"`` 即可。
- 旧 JSON 不需要迁移：缺 scope 的条目按上面的规则读，写回时原样保留（不猜测来源）。
"""
from collections import Counter
import json
import os
import re
import sys
from pathlib import Path
import time
from typing import Dict, List, Optional

from src.experience_seeds import SEED_L2, SHARED, correct_seed_scope

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.json_store import JsonStoreError, atomic_write_json, read_json

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

CAPS = {"L1": 40, "L2": 80, "L3": 30}
# 全库达到上限时，拒绝净新增；已满配额的群可在自己的配额内换一条。
GLOBAL_CAPS = {"L1": 160, "L2": 1200, "L3": 600}
# 检索返回条数
TOP_K = 3
MAX_TEXT_CHARS = 120

#: 这几层在没有 scope 时按公共处理（人格 / 场景应对经验本来就是通用的）
SHARED_LAYERS = frozenset({"L1"})

BASE_DIR = ""
FILES: Dict[str, str] = {}
_cache: Dict[str, Optional[list]] = {}
_hit_deltas: dict[str, Counter] = {}
_next_hit_flush = 0.0


def _reset(base_dir: str = "") -> None:
    """重算路径并清缓存（进程启动、测试注入临时目录时用）。"""
    global BASE_DIR, FILES, _cache, _next_hit_flush
    _hit_deltas.clear()
    _next_hit_flush = time.monotonic() + 60
    base = (
        (base_dir or "").strip()
        or os.getenv("MUTSUMI_EXPERIENCE_DIR", "").strip()
        or os.path.join(_MODULE_DIR, "experience")
    )
    BASE_DIR = base
    FILES = {
        "L1": os.path.join(base, "scenarios.json"),
        "L2": os.path.join(base, "group.json"),
        "L3": os.path.join(base, "tasks.json"),
    }
    _cache = {"L1": None, "L2": None, "L3": None}


# ---------- 来源（scope） ----------

def group_scope(group_id) -> str:
    """群号 → 来源标记；空群号返回空串（调用方拿到空串说明这条消息没有来源）。"""
    gid = str(group_id or "").strip()
    return f"group:{gid}" if gid else ""


def private_scope(user_id) -> str:
    uid = str(user_id or "").strip()
    return f"private:{uid}" if uid else ""


def _norm_scope(scope) -> str:
    return str(scope or "").strip()


def _item_scope(item: dict) -> str:
    return _norm_scope(item.get("scope"))


def _visible(item: dict, layer: str, scope) -> bool:
    """这条经验能不能给这个来源看。"""
    item_scope = _item_scope(item)
    if item_scope == SHARED:
        return True
    if scope:
        if not item_scope:
            # 来源不明的旧条目：L1（人格/场景）按公共处理，L2/L3 不注入任何群
            return layer in SHARED_LAYERS
        return item_scope == scope
    # 没有来源的读取（工具/人工脚本）：只看无来源条目 + 公共层
    return (not item_scope) or layer in SHARED_LAYERS or item_scope == SHARED


def _same_scope(item: dict, scope) -> bool:
    """去重与淘汰只和"同一个来源"的条目比。"""
    return _item_scope(item) == _norm_scope(scope)


class MemoryCapacityError(Exception):
    """当前层的可用容量不足。"""


def _valid_items(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _load(layer: str) -> list:
    if _cache.get(layer) is None:
        items = read_json(FILES[layer], list, validate=_valid_items)
        if layer == "L2":
            for item in items:
                correct_seed_scope(item)
        _cache[layer] = items
    return _cache[layer]


def _save(layer: str, items: list) -> None:
    atomic_write_json(FILES[layer], items, validate=_valid_items)
    _cache[layer] = items
    _hit_deltas.pop(layer, None)


def _hit_key(item):
    return (_item_scope(item), item["text"], item.get("at"))


def flush_hits():
    """合并统计增量；重新读取文件，保留其它维护操作改过的条目。"""
    global _next_hit_flush
    _next_hit_flush = time.monotonic() + 60
    for layer, counts in list(_hit_deltas.items()):
        try:
            items = read_json(FILES[layer], list, validate=_valid_items)
            for item in items:
                if layer == "L2":
                    correct_seed_scope(item)
                delta = counts.get(_hit_key(item), 0)
                if delta:
                    item["hits"] = item.get("hits", 0) + delta
            _save(layer, items)
        except JsonStoreError as error:
            print(f"[EXP] {layer} 命中计数保存失败: {error}", flush=True)


def _entry(text: str, tags=None, about: str = "", scope=None) -> dict:
    item = {"text": text.strip()[:MAX_TEXT_CHARS], "tags": list(tags or []), "about": about,
            "at": time.time(), "hits": 0}
    scope = _norm_scope(scope)
    if scope:
        item["scope"] = scope
    return item


SEED_L1 = [
    {"text": "有人连续问怪问题逗我时，不用每个都接，挑一个回，其余沉默，面无表情反而好笑", "tags": ["被逗", "怪问题", "玩梗"], "about": ""},
    {"text": "群友求助时如果帮不上，直说'不会'或'不知道'，但可以补一句谁来帮帮他之类的人话（很短）", "tags": ["求助"], "about": ""},
]
SEED_L3 = []


def _seed() -> None:
    """首启动播种：文件不存在才写入种子（不覆盖人工编辑）。"""
    try:
        os.makedirs(BASE_DIR, exist_ok=True)
    except Exception as e:
        print(f"[EXP] 建目录失败: {e}", flush=True)
        return
    pairs = [("L1", SEED_L1), ("L2", SEED_L2), ("L3", SEED_L3)]
    for layer, seed in pairs:
        if not os.path.exists(FILES[layer]):
            try:
                with open(FILES[layer], "w", encoding="utf-8") as f:
                    json.dump(seed, f, ensure_ascii=False, indent=1)
                _cache[layer] = None
                print(f"[EXP] {layer} 播种 {len(seed)} 条", flush=True)
            except Exception as e:
                print(f"[EXP] 播种{layer}失败: {e}", flush=True)


# ---------- 沉淀（写入） ----------

def _normalize(t: str) -> str:
    return re.sub(r"[\s，。！？、…,.!?~～]+", "", (t or "").strip())


def _rank(item: dict) -> float:
    return float(item.get("at", 0) or 0) + int(item.get("hits", 0) or 0) * 86400


def learn(layer: str, text: str, tags=None, about: str = "", *, scope=None) -> bool:
    """记一条经验。去重：同来源内清洗后互相包含视为重复。超限只淘汰同来源最旧/最少用的。

    没有 scope 时写入的是"无来源条目"：L1 视为公共，L2/L3 保留在文件里但不注入任何群
    （调用方正常情况下都应该带 scope，见 chat.py / agent_core.distill）。
    """
    text = (text or "").strip()
    if not text or layer not in FILES:
        return False
    items = _load(layer)
    norm = _normalize(text)
    if not norm:
        return False
    scope = _norm_scope(scope)
    for index, it in enumerate(items):
        if not _same_scope(it, scope):
            continue
        old = _normalize(it.get("text", ""))
        if old and (norm in old or old in norm):
            updated = items.copy()
            updated[index] = dict(it, hits=it.get("hits", 0) + 1)
            _save(layer, updated)
            return False

    siblings = [it for it in items if _same_scope(it, scope)]
    updated = items.copy()
    if scope and scope != SHARED and len(siblings) >= CAPS[layer]:
        updated.remove(min(siblings, key=_rank))
    elif len(siblings) >= CAPS[layer] or len(items) >= GLOBAL_CAPS[layer]:
        raise MemoryCapacityError(layer)

    updated.append(_entry(text, tags, about, scope))
    _save(layer, updated)
    print(f"[EXP] {layer} 新增经验 scope={scope or '-'}: {text[:40]!r}", flush=True)
    return True


# ---------- 检索（注入） ----------

def _match_score(item: dict, text_norm: str, words: List[str]) -> int:
    score = 0
    hay = _normalize(item.get("text", ""))
    for t in item.get("tags", []):
        tn = _normalize(t)
        if tn and tn in text_norm:
            score += 3
    for w in words:
        if w and (w in hay or w in _normalize(" ".join(item.get("tags", [])))):
            score += 2
    if item.get("about") and item["about"] in text_norm:
        score += 4
    return score


def retrieve(text: str, layers=("L2", "L1", "L3"), *, scope=None) -> List[str]:
    """按需检索：返回当前来源命中的经验条目文本（去重、按层顺序：具体→一般→执行）。
    没命中返回空列表——宁可不注入，也不塞无关记忆。"""
    text_norm = _normalize(text)
    if not text_norm:
        return []
    # 抽取关键词：2字以上的中文词片段 + 现有 tag/正文词的命中
    words = re.findall(r"[\u4e00-\u9fff]{2,6}", text)
    out: List[str] = []
    for layer in layers:
        items = _load(layer)
        scored = []
        for index, it in enumerate(items):
            if not _visible(it, layer, scope):
                continue
            score = _match_score(it, text_norm, words)
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda pair: (pair[0], items[pair[1]].get("hits", 0)), reverse=True)
        updated = items.copy()
        for _, index in scored[:TOP_K]:
            it = items[index]
            if it["text"] not in out:
                out.append(it["text"])
                updated[index] = dict(it, hits=it.get("hits", 0) + 1)
                _hit_deltas.setdefault(layer, Counter())[_hit_key(it)] += 1
        _cache[layer] = updated
        if len(out) >= TOP_K * 2:
            break
    if _hit_deltas and time.monotonic() >= _next_hit_flush:
        flush_hits()
    return out[:TOP_K * 2]


def render_hint(text: str, *, scope=None) -> str:
    """把检索结果渲染成可注入 system/user 的提示块。无命中返回空串。"""
    lines = retrieve(text, scope=scope)
    if not lines:
        return ""
    return "【你记得的关于这个群的事（贴合就自然用上，不合贴就忽略）】\n" + "\n".join(f"- {l}" for l in lines)


def note_for(uid: str, *, scope=None) -> str:
    """某个人的专属记忆（about=QQ号）。没有返回空串。

    目前没有调用者；保留签名时同样按来源过滤，谁要用都不会串群。
    """
    uid = str(uid or "").strip()
    if not uid:
        return ""
    lines = [it["text"] for it in _load("L2")
             if it.get("about") == uid and _visible(it, "L2", scope)]
    return "\n".join(lines)


def counts(scope=None) -> dict:
    """各层条数。给 scope 时只数这个来源看得见的条目。"""
    if scope is None:
        return {k: len(_load(k)) for k in FILES}
    return {k: sum(1 for it in _load(k) if _visible(it, k, scope)) for k in FILES}


_reset()
_seed()
