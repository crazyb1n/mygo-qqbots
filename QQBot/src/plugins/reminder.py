# -*- coding: utf-8 -*-
"""若叶睦「定时提醒」插件（2026-11-17，用户要求）。

背景：私聊里她说「记下了」，但原实现**没有任何定时能力**，
那条 22:20 的承诺永远不会兑现。本插件补上真正的定时私信。

边界（刻意收窄，避免变成群发/骚扰工具——项目原规则是「绝不主动发私信」，
这里只对**用户本人主动请求**的提醒开一个口子）：

* 只响应**私聊**，且只发给请求者本人（不回群、不发给别人）；
* 每人最多 3 条待发；最远 7 天；
* 必须解析出明确时间（``22:20`` / ``晚上十点二十`` / ``十点二十``…），
  解析不出就不接（不发承诺）；
* 「取消提醒」清空自己的待发列表。

持久化：``reminders.json``（项目根）；进程重启后自动重建 apscheduler 任务。
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from nonebot import get_bots, get_driver, on_message
from nonebot.adapters.onebot.v11 import MessageSegment, PrivateMessageEvent
from nonebot.adapters.onebot.v11.exception import ApiNotAvailable
from nonebot.rule import Rule
from nonebot.typing import T_State
from nonebot_plugin_apscheduler import scheduler
from shared.json_store import JsonStoreError, atomic_write_json, read_json

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "reminders.json"
MAX_PER_USER = 3
MAX_AHEAD_DAYS = 7
RETRY_SECONDS = 20
RETRY_MAX = 15
MISFIRE_GRACE_SECONDS = 300
_delivering: set[str] = set()

_CN = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
       "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_NUM = r"(?:\d{1,2}|[零一二三四五六七八九十]{1,3})"
_DAY_OFFSETS = {"今天": 0, "明天": 1, "后天": 2, "後天": 2}
_DAILY_RE = re.compile(r"每天|每日|每晚|每夜|天天")
_TIME_RE = re.compile(
    r"(?:(?P<day>今天|明天|后天|後天)\s*)?"
    rf"(?:(?P<period>早上|上午|中午|下午|晚上|夜里|凌晨)\s*)?"
    rf"(?P<hour>{_NUM})\s*[点:：]\s*(?P<minute>{_NUM})?\s*(?P<half>半)?\s*(?:分)?"
)


def _num(token: str) -> int | None:
    """解析 0~59 的阿拉伯数字/中文数字（十、二十、二十三…）。"""
    if not token:
        return None
    token = token.strip()
    if token.isdigit():
        return int(token)
    if token == "半":
        return 30
    if token == "十":
        return 10
    if token.startswith("十") and len(token) == 2:
        return 10 + _CN.get(token[1], 0)
    if len(token) == 1:
        return _CN.get(token)
    if "十" in token:
        parts = token.split("十")
        tens = _CN.get(parts[0], 0) if parts[0] else 1
        ones = _CN.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        return tens * 10 + ones
    return None


def _parse_time(text: str, now: datetime) -> tuple[datetime, tuple[int, int]] | None:
    """找日期和钟点，返回目标时间与应从提醒正文移除的范围。"""
    m = _TIME_RE.search(text or "")
    if not m:
        return None
    hour = _num(m.group("hour"))
    minute = 30 if m.group("half") else _num(m.group("minute") or "")
    if minute is None:
        minute = 0
    if hour is None or not (0 <= hour <= 23) or not (0 <= minute <= 59):
        return None

    period = m.group("period") or ""
    if re.search(r"(每晚|每夜)", text or "") and hour < 12:
        period = period or "晚上"          # 「每晚十点」= 22:00（"每"挡在"晚上"前面）
    if period in ("下午", "晚上", "夜里"):
        if hour < 12:
            hour += 12
        elif hour == 12:
            hour = 12
    elif period == "中午" and 1 <= hour <= 6:
        hour += 12

    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    day = m.group("day")
    if day:
        target += timedelta(days=_DAY_OFFSETS[day])
        return (target, m.span()) if target > now else None
    if target <= now:
        target += timedelta(days=1)     # 说过了的时间 = 明天的这个点
    return target, m.span()


_FILLER_RE = re.compile(
    r"(?:若叶睦|小睦|爱音|你)?[，,。！!～~\s]*"
    r"(?:到时候|到点|准时|记得|别忘了)?[，,。！!～~\s]*"
    r"(?:给我|帮我|替我)?[，,。！!～~\s]*"
    r"(?:发|发个|发一条|发条)?(?:消息|私信|信息|微信)?[，,。！!～~\s]*"
    r"(?:提醒|叫|喊|通知)(?:我|一下|一声)?[，,。！!～~\s]*"
    r"(?:一下|一声)?[，,。！!～~：:\s]*"
)


def _clean_text(rest: str) -> str:
    """去掉「提醒我/给我发消息」这类填充词，留下要提醒的事。"""
    text = _FILLER_RE.sub("", rest or "")
    text = re.sub(r"^[，,。！!～~：:\s]+", "", text)
    text = re.sub(r"[，,。！!～~\s]+$", "", text)
    return text.strip(" ，,。！!～~：:")


def parse_reminder(raw: str) -> dict | None:
    """解析一条提醒请求；不是提醒请求/时间或内容缺一 → None。

    2026-11-18：支持「每天/每日/每晚/天天 22:20 提醒我…」→ repeat=daily。
    """
    if not raw or "提醒" not in raw:
        return None
    now = datetime.now()
    parsed = _parse_time(raw, now)
    if not parsed:
        return None
    target, (start, end) = parsed
    repeat = "daily" if _DAILY_RE.search(raw) else ""
    if target > now + timedelta(days=MAX_AHEAD_DAYS):
        return None
    rest = (raw[:start] + " " + raw[end:]).strip()
    text = _clean_text(rest)
    text = _DAILY_RE.sub("", text).strip()
    if len(text) < 2:
        return None
    item = {"at": target.strftime("%Y-%m-%d %H:%M"), "text": text[:60]}
    if repeat:
        item["repeat"] = repeat
    return item


def _valid_queue(data) -> bool:
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return False
    for item in data["items"]:
        if not isinstance(item, dict) or not item.get("id") or not item.get("uid"):
            return False
        if not isinstance(item.get("text"), str) or not item["text"].strip():
            return False
        try:
            datetime.strptime(item.get("at"), "%Y-%m-%d %H:%M")
        except (ValueError, TypeError):
            return False
    return True


def _load() -> list[dict] | None:
    try:
        return read_json(STORE, lambda: {"items": []}, validate=_valid_queue)["items"]
    except JsonStoreError as error:
        print(f"[REMIND] 读取失败 {error}", flush=True)
        return None


def _save(items: list[dict]) -> bool:
    try:
        atomic_write_json(STORE, {"items": items}, validate=_valid_queue)
        return True
    except JsonStoreError as error:
        print(f"[REMIND] 保存失败 {error}", flush=True)
        return False


def _save_delivery(rid: str, state: str | None, occurrence: str) -> bool:
    """重读记录再更新，避免覆盖等待发送期间的取消或新增。"""
    items = _load()
    if items is None:
        return False
    item = next((x for x in items if str(x.get("id")) == rid), None)
    if item is None:
        return False
    if state is None:
        items.remove(item)
    else:
        item.update(delivery_state=state, delivery_date=occurrence)
    return _save(items)


def _close_loop(uid: str, text: str, repeat: str = "") -> None:
    """把"提醒已办"写进私聊记忆，避免模型一直当未完成。

    2026-11-18 实锤：22:20 的「做作业」已经发出，但私聊历史里只剩下
    "……记下了 / 十点二十的事，记着"——模型看不到闭环，02:06 又提起。
    """
    try:
        from . import chat as chat_mod  # 延迟 import：避免插件加载顺序问题

        if repeat == "daily":
            note = f"（系统提示：今天 {text} 的提醒已经发送完毕，这次已完成，不要再提。）"
        else:
            note = f"（系统提示：{text} 的提醒已经发送完毕，这件事已结束，不要再提。）"
        chat_mod._remember(f"private:{uid}:mutsumi",
                           {"role": "user", "content": note},
                           cross_label="若叶睦")
        chat_mod.save_memory(force=True)
        print(f"[REMIND] 已写入闭环记忆 uid={uid}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[REMIND] 闭环记忆写入失败 {type(e).__name__}: {e}", flush=True)


async def _phrased(text: str) -> str:
    """白名单用户：用人设口吻说这句话（失败退回模板）。"""
    try:
        from . import chat as chat_mod  # 延迟 import：避免插件加载顺序问题

        r = await asyncio.wait_for(
            chat_mod.client.chat.completions.create(
                model=chat_mod.DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": chat_mod.SYSTEM_PROMPT_MUTSUMI},
                    {"role": "user", "content": f"（私聊到点提醒）该提醒对方：{text}。"
                                                "只输出一句不超过 20 字的提醒，不要解释。"},
                ],
                max_tokens=256,
                temperature=0.8,
                **chat_mod._reasoning_kwargs("chat"),
            ),
            timeout=20,
        )
        out = (r.choices[0].message.content or "").strip()
        return out or f"……到点了。{text}。"
    except Exception as e:  # noqa: BLE001
        print(f"[REMIND] 人设生成失败 {type(e).__name__}: {e}，退回模板", flush=True)
        return f"……到点了。{text}。"


async def _deliver(uid: str, text: str, rid: str, repeat: str = "") -> None:
    """同一提醒同时只执行一次，发送状态在请求发出前落盘。"""
    if rid in _delivering:
        return
    _delivering.add(rid)
    try:
        await _deliver_pending(uid, text, rid, repeat)
    finally:
        _delivering.discard(rid)


async def _deliver_pending(uid: str, text: str, rid: str, repeat: str) -> None:
    from .dm_policy import may_proactive_dm

    items = _load()
    if items is None:
        return
    item = next((x for x in items if str(x.get("id")) == rid), None)
    if item is None:
        return
    occurrence = item["at"][:10]
    daily = repeat == "daily"
    if daily:
        # Cron 的容错窗口可能跨过午夜，仍按本次到点的日期记账。
        now = datetime.now()
        occurrence = (now - timedelta(days=1) if now.strftime("%H:%M") < item["at"][11:]
                      else now).date().isoformat()
    if item.get("delivery_state") in ("uncertain", "sent") and (
        not daily or item.get("delivery_date") == occurrence
    ):
        return

    if _expired(item, datetime.now()):
        _save_delivery(rid, None, occurrence)
        return
    body = await _phrased(text) if may_proactive_dm(uid) else text
    for attempt in range(RETRY_MAX):
        if _expired(item, datetime.now()):
            _save_delivery(rid, None, occurrence)
            return
        bot = next(iter(get_bots().values()), None)
        if bot is None:
            if (attempt == 0 or attempt == RETRY_MAX - 1) and not _save_delivery(rid, "retry", occurrence):
                return
        else:
            # 进程可能在 QQ 接收后、收到回执前退出。带这个标记的本次提醒不自动重发。
            if not _save_delivery(rid, "uncertain", occurrence):
                return
            try:
                await bot.send_private_msg(user_id=int(uid), message=MessageSegment.text(body))
            except ApiNotAvailable:
                # OneBot 在请求尚未发出时抛出，可安全再试。
                if not _save_delivery(rid, "retry", occurrence):
                    return
            except Exception as e:  # noqa: BLE001
                # 网络错误及 NapCat 通用失败码也可能是等待 QQ 回执超时。
                print(f"[REMIND] 送达状态不明 id={rid} error={type(e).__name__}", flush=True)
                return
            else:
                _save_delivery(rid, "sent" if daily else None, occurrence)
                print(f"[REMIND] 已发送 uid={uid} id={rid} repeat={repeat or '-'}", flush=True)
                _close_loop(uid, text, repeat)
                return
        if attempt < RETRY_MAX - 1:
            await asyncio.sleep(RETRY_SECONDS)
    if not daily:
        # 在最后一次 await 期间也可能收到重连事件。后备回调重读记录及期限。
        now = datetime.now()
        deadline = datetime.strptime(item["at"], "%Y-%m-%d %H:%M") + timedelta(seconds=MISFIRE_GRACE_SECONDS + 1)
        next_try = min(now + timedelta(seconds=max(1, RETRY_SECONDS)), deadline)
        scheduler.add_job(_deliver, "date", run_date=max(now, next_try), args=[uid, text, rid, repeat],
                          id=f"reminder_{rid}", replace_existing=True, misfire_grace_time=None)
    print(f"[REMIND] 本轮重试结束，保留待发记录 id={rid}", flush=True)


def _expired(item: dict, now: datetime) -> bool:
    if item.get("repeat") == "daily" or item.get("delivery_state") == "uncertain":
        return False
    when = datetime.strptime(item["at"], "%Y-%m-%d %H:%M")
    return (now - when).total_seconds() > MISFIRE_GRACE_SECONDS


def _schedule(item: dict) -> None:
    try:
        when = datetime.strptime(item["at"], "%Y-%m-%d %H:%M")
    except Exception:  # noqa: BLE001
        return
    repeat = str(item.get("repeat") or "")
    if repeat == "daily":
        # 每天型：cron 到点重复；job 常驻，取消时才 remove
        scheduler.add_job(
            _deliver, "cron", hour=when.hour, minute=when.minute, start_date=when,
            args=[str(item["uid"]), str(item["text"]), str(item["id"]), repeat],
            id=f"reminder_{item['id']}", replace_existing=True, misfire_grace_time=MISFIRE_GRACE_SECONDS,
        )
        print(f"[REMIND] 每日排队 {when.strftime('%H:%M')} uid={item['uid']} "
              f"text={item['text']!r}", flush=True)
        return
    if item.get("delivery_state") == "uncertain":
        return
    scheduler.add_job(
        _deliver, "date", run_date=max(when, datetime.now()),
        args=[str(item["uid"]), str(item["text"]), str(item["id"]), ""],
        id=f"reminder_{item['id']}", replace_existing=True, misfire_grace_time=MISFIRE_GRACE_SECONDS,
    )
    print(f"[REMIND] 排队 {item['at']} uid={item['uid']} text={item['text']!r}", flush=True)


def _load_and_register(*, reconnect=False) -> None:
    items = _load()
    if items is None:
        return
    now = datetime.now()
    keep = [x for x in items if not _expired(x, now)]
    if len(keep) != len(items) and not _save(keep):
        return
    for item in keep:
        if reconnect and (item.get("repeat") == "daily" or datetime.strptime(item["at"], "%Y-%m-%d %H:%M") > now):
            continue
        if str(item["id"]) not in _delivering:
            _schedule(item)
    print(f"[REMIND] 已加载 {len(keep)} 条待发提醒", flush=True)


def _is_reminder_request(event, raw: str) -> bool:
    if not isinstance(event, PrivateMessageEvent):
        return False
    if str(event.user_id) == str(event.self_id):
        return False
    return bool(parse_reminder(raw))


def _is_cancel_request(event, raw: str) -> bool:
    if not isinstance(event, PrivateMessageEvent):
        return False
    if str(event.user_id) == str(event.self_id):
        return False
    return "取消提醒" in (raw or "") or "别提醒了" in (raw or "")


reminder_matcher = on_message(
    Rule(lambda event, state: _is_reminder_request(event, event.get_plaintext().strip())
         or _is_cancel_request(event, event.get_plaintext().strip())),
    priority=5, block=True,
)


@reminder_matcher.handle()
async def handle_reminder(event: PrivateMessageEvent, state: T_State) -> None:
    uid = str(event.user_id)
    raw = event.get_plaintext().strip()
    items = _load()
    if items is None:
        await reminder_matcher.finish("……这次没能读出提醒清单。等会儿再试一下。")
        return

    if _is_cancel_request(event, raw):
        kept = [x for x in items if str(x["uid"]) != uid]
        removed = len(items) - len(kept)
        if removed and not _save(kept):
            await reminder_matcher.finish("……这次没能取消。等会儿再试一下。")
            return
        for x in items:
            if str(x["uid"]) == uid:
                try:
                    scheduler.remove_job(f"reminder_{x['id']}")
                except Exception:  # noqa: BLE001
                    pass
        print(f"[REMIND] 取消 uid={uid} 共 {removed} 条", flush=True)
        await reminder_matcher.finish(f"……好。取消了 {removed} 条。" if removed
                                      else "……本来就没有要提醒的。")
        return

    parsed = parse_reminder(raw)
    if not parsed:
        return
    now = datetime.now()
    items = [x for x in items if not _expired(x, now)]
    mine = [x for x in items if str(x["uid"]) == uid
            and (x.get("repeat") == "daily" or x.get("delivery_state") != "uncertain")]
    if len(mine) >= MAX_PER_USER:
        await reminder_matcher.finish(f"……手上已经有 {len(mine)} 条了。先说「取消提醒」再记新的。")
        return

    item = {"id": uuid.uuid4().hex[:8], "uid": uid,
            "at": parsed["at"], "text": parsed["text"],
            "created": int(time.time())}
    if parsed.get("repeat"):
        item["repeat"] = parsed["repeat"]
    items.append(item)
    if not _save(items):
        await reminder_matcher.finish("……这次没存好。等会儿再试一下。")
        return
    _schedule(item)
    hhmm = parsed["at"][11:]
    offset = (datetime.fromisoformat(parsed["at"]).date() - datetime.now().date()).days
    day = {0: "今天", 1: "明天", 2: "后天"}.get(offset, parsed["at"][:10])
    print(f"[REMIND] 登记 uid={uid} at={parsed['at']} text={parsed['text']!r} "
          f"repeat={parsed.get('repeat') or '-'}", flush=True)
    if parsed.get("repeat") == "daily":
        await reminder_matcher.finish(f"……好。以后每天 {hhmm} 提醒你：{parsed['text']}。"
                                      f"不想要了就说「取消提醒」。")
    await reminder_matcher.finish(f"……好。{day} {hhmm} 提醒你：{parsed['text']}。")


@get_driver().on_bot_connect
async def _on_reconnect() -> None:
    _load_and_register(reconnect=True)


_load_and_register()
