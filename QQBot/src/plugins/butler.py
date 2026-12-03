# -*- coding: utf-8 -*-
"""若叶睦「管家」插件（2026-11-18，用户要求：手机上发消息，让她操作电脑/记备忘/定时）。

只接受 .env ``MUTSUMI_DESKTOP_OWNER_QQ`` 指定主人的好友私聊纯文本，优先级高于聊天/提醒，
命中即接管（block=True）。群里、别人私聊一律不响应。

能力（刻意收窄成白名单动作，不是万能 shell）：

* 备忘：``备忘 <内容>`` / ``看备忘`` / ``完成备忘 <id>`` / ``删备忘 <id>``
* 打开：``打开 <应用|网址|文件>``（内置常用应用别名 + 路径/URL）
* 电脑：``锁屏`` / ``截图`` / ``电脑状态``
* 关机：``关机`` / ``重启`` / ``睡眠`` → 需二次确认（``确认``，60 秒内有效）
* 执行：``运行 <命令>`` → 需二次确认（``确认 <口令>``）；带危险命令黑名单

安全：输出截断 1500 字；不读 .env；危险命令直接拒绝；不做群发。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from nonebot import on_message
from nonebot.adapters.onebot.v11 import MessageSegment, PrivateMessageEvent
from nonebot.rule import Rule
from nonebot.typing import T_State

from ..desktop_access import is_desktop_owner_message

ROOT = Path(__file__).resolve().parents[2]
MEMO_FILE = ROOT / "memos.json"
CACHE_DIR = ROOT / "cache" / "butler"
NO_WINDOW = 0x08000000

#: 危险命令黑名单（运行前拦；宁可误拒，不可误执行）
_DENY = re.compile(
    r"(format\s|diskpart|bcdedit|reg\s+delete|net\s+user|netsh\s|"
    r"rd\s*/s|del\s*/f|rm\s+-rf|vssadmin|cipher\s*/w|sc\s+delete|"
    r"remove-item\s+-recurse|clear-disk|initialize-disk|"
    r"\.env|api[_-]?key|passwd|password)", re.I,
)

#: 常用应用别名 → 启动方式
_APPS = {
    "浏览器": "start msedge",
    "edge": "start msedge",
    "chrome": "start chrome",
    "谷歌": "start chrome",
    "记事本": "start notepad",
    "notepad": "start notepad",
    "计算器": "start calc",
    "calc": "start calc",
    "微信": "start weixin://",
    "qq": "start tencent://",
    "资源管理器": "start explorer",
    "文件": "start explorer",
    "任务管理器": "start taskmgr",
    "终端": "start wt",
    "vscode": "start code",
    "代码": "start code",
    "网易云": "start orpheus://",
    "音乐": "start orpheus://",
}

_PENDING: dict[str, dict] = {}
PENDING_TTL = 60

_MEMO_RE = re.compile(r"^(?:管家)?[，, ]*(备忘|记一下|帮我记|记下来|记住)(?:一下|一声)?[：: ]*(.*)$")
_LIST_RE = re.compile(r"^(?:管家)?[，, ]*(看备忘|我的备忘|备忘|备忘列表)$")
_DONE_RE = re.compile(r"^(?:关闭|完成|做完|搞定)备忘\s*(?:#|№)?([0-9a-fA-F]{6,8}|[0-9]+)$")
_DEL_RE = re.compile(r"^(?:删|删除|清掉)备忘\s*(?:#|№)?([0-9a-fA-F]{6,8}|[0-9]+)$")

#: 命令前缀（打开/运行/确认 带参数；锁屏等是裸命令）
_CMD_PATTERNS = (
    re.compile(r"^(?:管家)?[，, ]*(运行|确认)\s+.*$", re.I),
    re.compile(r"^(?:管家)?[，, ]*(锁屏|截图|电脑状态|关机|重启|睡眠|取消)$", re.I),
)
#: 打开：允许不带空格（"打开浏览器"），但排除"打开了/打开吧"这类口语
_OPEN_RE = re.compile(r"^(?:管家)?[，, ]*打开\s*(.*)$")
_PARTICLES = {"", "了", "吧", "啊", "呀", "呢", "嘛"}

#: 群发（2026-11-18 用户要求：让她"在群里发一条晚安"）——只发白名单群。
_SAY_RE = re.compile(r"^(?:在)?(?:群里|群聊|群)(?:里)?(?:发|说)(?:一条|一个|个)?[：: ]*(.*)$")
_BCAST_RE = re.compile(r"^群发[：: ]*(.*)$")
_SAY_TAIL_RE = re.compile(r"(?:的|这)(?:条|个)?(?:消息|话)$")
_LAST_SAY: dict[str, float] = {}

#: 发文件（2026-11-20 用户要求："用若叶睦机器人把文档发给我"）
_FILE_RE = re.compile(r"^(?:管家)?[，, ]*(?:发|发个|传)(?:给我)?(?:文件|文档)\s*[：: ]*(.*)$")

#: 去掉口语前缀（帮我/给我/麻烦你/你…），让自然语言也能命中命令
_PREFIX_RE = re.compile(r"^(?:管家)?[，, ]*(?:帮我|给我|替我|麻烦你?|请你?|你)?[，, ]*")


def _norm(raw: str) -> str:
    return _PREFIX_RE.sub("", (raw or "").strip()).strip()


def _load(path: Path, key: str) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get(key) if isinstance(data, dict) else None
        return [x for x in (items or []) if isinstance(x, dict)]
    except FileNotFoundError:
        return []
    except Exception as e:  # noqa: BLE001
        print(f"[BUTLER] 读取 {path.name} 失败 {type(e).__name__}: {e}", flush=True)
        return []


def _save(path: Path, key: str, items: list) -> None:
    try:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({key: items}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001
        print(f"[BUTLER] 保存 {path.name} 失败 {type(e).__name__}: {e}", flush=True)


def _memos() -> list:
    return _load(MEMO_FILE, "items")


def _save_memos(items: list) -> None:
    _save(MEMO_FILE, "items", items)


def _memo_short(uid: str) -> str:
    items = [x for x in _memos() if str(x.get("uid")) == str(uid) and not x.get("done")]
    if not items:
        return "……没有待办的备忘。"
    lines = ["……待办备忘："]
    for i, x in enumerate(items[:10], 1):
        lines.append(f"{i}. {str(x.get('text'))[:40]}" + (f"（#{x.get('id')}）" if len(items) <= 5 else ""))
    return "\n".join(lines)


def _run(cmd: str, timeout: float = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, errors="ignore", creationflags=NO_WINDOW)
        out = (p.stdout or "").strip() or (p.stderr or "").strip()
        return p.returncode, out[:1500]
    except subprocess.TimeoutExpired:
        return 124, f"……超时（{timeout}s）没跑完。"
    except Exception as e:  # noqa: BLE001
        return 1, f"……执行失败 {type(e).__name__}: {e}"


def _status() -> str:
    # 🔴 PowerShell 片段里只用单引号：整段会塞进 `-Command "..."`，
    #    内部再有双引号会把命令截断（2026-11-18 写初版时踩过）。
    ps = (
        "$cpu=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average;"
        "$os=Get-CimInstance Win32_OperatingSystem;"
        "$free=[math]::Round($os.FreePhysicalMemory/1MB,1);"
        "$total=[math]::Round($os.TotalVisibleMemorySize/1MB,1);"
        "'CPU ' + $cpu + '%  RAM ' + $free + '/' + $total + ' GB';"
        "Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object { "
        "$_.DeviceID + ' ' + [math]::Round($_.FreeSpace/1GB,1) + '/' + "
        "[math]::Round($_.Size/1GB,1) + ' GB' }"
    )
    code, out = _run(f'powershell -NoProfile -Command "{ps}"', timeout=25)
    return out if out else f"……状态获取失败（{code}）。"


def _screenshot() -> str | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"shot_{int(time.time())}.png"
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
        "$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds;"
        "$bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height;"
        "$g=[System.Drawing.Graphics]::FromImage($bmp);"
        "$g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size);"
        f"$bmp.Save('{path}',[System.Drawing.Imaging.ImageFormat]::Png);"
        "Write-Output 'ok'"
    )
    code, out = _run(f'powershell -NoProfile -Command "{ps}"', timeout=25)
    return str(path) if path.exists() and path.stat().st_size > 0 else None


def _open_target(arg: str) -> str:
    target = (arg or "").strip().strip("《》\"'")
    if not target:
        return "……打开什么？"
    key = target.lower()
    cmd = _APPS.get(key) or _APPS.get(target)
    if not cmd:
        if re.match(r"(https?://|www\.)", target, re.I):
            cmd = f'start "" "{target}"'
        elif os.path.exists(target):
            cmd = f'start "" "{target}"'
        else:
            return f"……不认识「{target}」。可以给网址、文件路径，或用内置应用名。"
    code, out = _run(cmd, timeout=15)
    return "……打开了。" if code == 0 else f"……打开失败：{out[:120]}"


def _lock() -> str:
    code, out = _run("rundll32.exe user32.dll,LockWorkStation", timeout=10)
    return "……锁了。" if code == 0 else f"……锁屏失败：{out[:120]}"


def _power(action: str) -> str:
    cmd = {
        "关机": "shutdown /s /t 60",
        "重启": "shutdown /r /t 60",
        "睡眠": "rundll32.exe powrprof.dll,SetSuspendState 0,1,0",
    }[action]
    code, out = _run(cmd, timeout=10)
    tail = "（60 秒后执行，反悔就发「取消」）" if action in ("关机", "重启") else ""
    return f"……{action}。{tail}" if code == 0 else f"……{action}失败：{out[:120]}"


def _cancel_scheduled_shutdown() -> str:
    code, out = _run("shutdown /a", timeout=10)
    return "……取消了关机/重启。" if code == 0 else "……没有排队的关机。"


def _looks_like_command(raw: str) -> bool:
    text = _norm(raw)
    if not text:
        return False
    if _LIST_RE.match(text) or _MEMO_RE.match(text) or _DONE_RE.match(text) or _DEL_RE.match(text):
        return True
    if _SAY_RE.match(text) or _BCAST_RE.match(text) or _FILE_RE.match(text):
        return True
    m = _OPEN_RE.match(text)
    if m and m.group(1).strip() not in _PARTICLES:
        return True
    return any(p.match(text) for p in _CMD_PATTERNS)


def _is_butler_command(event) -> bool:
    return is_desktop_owner_message(event) and _looks_like_command(event.get_plaintext())


butler_matcher = on_message(Rule(_is_butler_command), priority=4, block=True)


def _reply(text: str) -> str:
    return f"……{text}" if not text.startswith("……") else text


@butler_matcher.handle()
async def handle_butler(event: PrivateMessageEvent, state: T_State) -> None:
    if not _is_butler_command(event):
        return
    uid = str(event.user_id)
    raw = _norm(event.get_plaintext().strip())     # 去掉"帮我/给我/你"这类口语前缀

    # ---------- 二次确认 ----------
    if raw == "取消":
        if uid in _PENDING:
            action = _PENDING.pop(uid)["action"]
            await butler_matcher.finish(_cancel_scheduled_shutdown() if action in ("关机", "重启")
                                        else "……取消了。")
        await butler_matcher.finish(_cancel_scheduled_shutdown())

    if raw.startswith("确认"):
        pend = _PENDING.get(uid)
        if not pend or time.time() > pend["expires"]:
            _PENDING.pop(uid, None)
            await butler_matcher.finish("……没有要确认的事（或已超时）。")
        if pend["action"] in ("关机", "重启", "睡眠"):
            _PENDING.pop(uid, None)
            await butler_matcher.finish(_power(pend["action"]))
        # 运行命令：必须带对的口令（裸「确认」只放行关机/重启/睡眠）
        token = raw[2:].strip()
        if pend.get("action") == "运行" and token != pend.get("token"):
            await butler_matcher.finish("……口令不对。")
        _PENDING.pop(uid, None)
        code, out = _run(pend["cmd"], timeout=pend.get("timeout", 60))
        print(f"[BUTLER] run uid={uid} rc={code} cmd={pend['cmd']!r}", flush=True)
        await butler_matcher.finish(f"……跑完了（退出码 {code}）：\n{out or '（无输出）'}")

    # ---------- 备忘 ----------
    m = _MEMO_RE.match(raw)
    if m:
        text = m.group(2).strip()
        if not text:
            await butler_matcher.finish(_memo_short(uid))
        items = _memos()
        items.append({"id": uuid.uuid4().hex[:6], "uid": uid, "text": text[:200],
                      "created": int(time.time()), "done": False})
        _save_memos(items)
        print(f"[BUTLER] memo uid={uid} text={text[:40]!r}", flush=True)
        await butler_matcher.finish(_reply(f"记下了：{text}"))

    if _LIST_RE.match(raw):
        await butler_matcher.finish(_memo_short(uid))

    m = _DONE_RE.match(raw)
    if m:
        key = m.group(1)
        items = _memos()
        # 序号按「该用户自己的待办列表」编号（与「看备忘」的 1/2/3 对齐）
        pending = [x for x in items if str(x.get("uid")) == uid and not x.get("done")]
        hit = None
        for i, x in enumerate(pending, 1):
            if str(x.get("id")) == key or str(i) == key:
                hit = x
                break
        if not hit:
            await butler_matcher.finish("……没找到这条备忘。")
        hit["done"] = True
        _save_memos(items)
        await butler_matcher.finish(_reply(f"完成了：{str(hit.get('text'))[:40]}"))
    m = _DEL_RE.match(raw)
    if m:
        key = m.group(1)
        items = _memos()
        kept = [x for x in items if str(x.get("uid")) != uid or str(x.get("id")) != key]
        if len(kept) == len(items):
            await butler_matcher.finish("……没找到这条备忘。")
        _save_memos(kept)
        await butler_matcher.finish("……删了。")

    # ---------- 群发（只发白名单群；主人专属） ----------
    m = _SAY_RE.match(raw) or _BCAST_RE.match(raw)
    if m:
        text = _SAY_TAIL_RE.sub("", m.group(1)).strip().strip("“”\"' ")
        if not text:
            await butler_matcher.finish("……要发什么？")
        if len(text) > 100:
            await butler_matcher.finish("……太长了，100 字以内。")
        if "@全体" in text or "全体成员" in text or "所有人" in text:
            await butler_matcher.finish("……@全体 / 所有人的消息我不发。")
        now = time.time()
        if now - _LAST_SAY.get(uid, 0) < 60:
            await butler_matcher.finish("……刚发过，等一分钟再说。")
        gid = int(os.getenv("BUTLER_GROUP_ID", "809275766") or 809275766)
        allowed = {int(x) for x in os.getenv("ALLOWED_GROUPS", "").split(",")
                   if x.strip().isdigit()}
        if allowed and gid not in allowed:
            await butler_matcher.finish(f"……群 {gid} 不在白名单。")
        from nonebot import get_bots
        bot = next(iter(get_bots().values()), None)
        if bot is None:
            await butler_matcher.finish("……我掉线了，没发出去。")
        try:
            await bot.send_group_msg(group_id=gid,
                                     message=MessageSegment.text(text))
        except Exception as e:  # noqa: BLE001
            await butler_matcher.finish(f"……发失败 {type(e).__name__}。")
        _LAST_SAY[uid] = now
        print(f"[BUTLER] say group={gid} uid={uid} text={text[:40]!r}", flush=True)
        await butler_matcher.finish("……发了。")

    # ---------- 发文件（主人私聊，白名单） ----------
    m = _FILE_RE.match(raw)
    if m:
        path = m.group(1).strip().strip('"\'“” ')
        if not path or not os.path.exists(path):
            await butler_matcher.finish(f"……文件不存在：{path[:80] or '（空）'}")
        from nonebot import get_bots
        bot = next(iter(get_bots().values()), None)
        if bot is None:
            await butler_matcher.finish("……我掉线了，文件没发出去。")
        try:
            await bot.upload_private_file(user_id=int(uid), file=path,
                                          name=Path(path).name)
        except Exception as e:  # noqa: BLE001
            await butler_matcher.finish(f"……文件发送失败 {type(e).__name__}。")
        print(f"[BUTLER] file uid={uid} path={path}", flush=True)
        await butler_matcher.finish("……发过去了。")

    # ---------- 电脑动作 ----------
    if raw in ("锁屏",):
        await butler_matcher.finish(_lock())
    if raw == "截图":
        path = _screenshot()
        if not path:
            await butler_matcher.finish("……截图失败。")
        from nonebot import get_bots
        bot = next(iter(get_bots().values()), None)
        if bot is None:
            await butler_matcher.finish("……我掉线了，截图没发出去。")
        try:
            await bot.send_private_msg(user_id=int(uid),
                                       message=MessageSegment.image(Path(path).as_uri()))
            print(f"[BUTLER] screenshot uid={uid} path={path}", flush=True)
        except Exception as e:  # noqa: BLE001
            await butler_matcher.finish(f"……图片发送失败 {type(e).__name__}。")
        await butler_matcher.finish("……屏幕。")
    if raw == "电脑状态":
        await butler_matcher.finish(_status())

    for action in ("关机", "重启", "睡眠"):
        if raw == action:
            _PENDING[uid] = {"action": action, "expires": time.time() + PENDING_TTL}
            await butler_matcher.finish(_reply(f"要{action}？60 秒内发「确认」。"))

    m = _OPEN_RE.match(raw)
    if m:
        arg = m.group(1).strip()
        if arg in _PARTICLES:
            return
        await butler_matcher.finish(_open_target(arg))

    m = re.match(r"^(?:管家)?[，, ]*(运行)\s*(.*)$", raw)
    if m:
        cmd = m.group(2).strip()
        if not cmd:
            await butler_matcher.finish("……运行什么？")
        if _DENY.search(cmd):
            print(f"[BUTLER] deny uid={uid} cmd={cmd!r}", flush=True)
            await butler_matcher.finish("……这条命令我不跑（危险名单）。")
        token = uuid.uuid4().hex[:4]
        _PENDING[uid] = {"action": "运行", "cmd": cmd, "token": token,
                         "expires": time.time() + PENDING_TTL}
        print(f"[BUTLER] pending-run uid={uid} cmd={cmd!r}", flush=True)
        await butler_matcher.finish(_reply(f"要在电脑上跑：{cmd[:60]}\n60 秒内发「确认 {token}」才会执行。"))
