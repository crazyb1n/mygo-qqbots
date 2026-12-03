"""主人好友私聊的下载助手。消息只在本机传递给短生命周期的文件工作进程。"""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from nonebot.typing import T_State

from nonebot import on_message
from nonebot.adapters.onebot.v11 import Bot, MessageSegment, PrivateMessageEvent
from nonebot.rule import Rule

from ..desktop_access import is_desktop_owner_message
from ..download_tasks import ALREADY_HANDLED, parse

WORKER = Path(__file__).resolve().parents[1] / "download_tasks.py"


# 简短序号绑定到最后成功发出的清单。进程重启后仍可用清单上的完整编号。
_pending_choice = None
_file_lock = asyncio.Lock()
_FOLLOWUPS = {"choose", "refine", "pick_match"}
_FILE_OPS = {"list", "search", "send_file", "send_recent", "fetch"} | _FOLLOWUPS


def choice_for(event):
    if _pending_choice:
        owner, token, deadline = _pending_choice
        if str(event.user_id) == owner and time.monotonic() < deadline:
            return token
    return None


def accepts(event, state: T_State = None):
    if not is_desktop_owner_message(event):
        return False
    command = parse(event.get_plaintext())
    if not command:
        return False
    if command[0] in _FOLLOWUPS:
        token = choice_for(event)
        if state is not None:
            state["choice_token"] = token
        return token is not None
    return True


def run_worker(request):
    binary = Path(sys.executable).with_name("python.exe")
    result = subprocess.run([str(binary), "-I", "-B", "-X", "utf8", str(WORKER)],
                            input=json.dumps(request), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            encoding="utf-8", timeout=30, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return json.loads(result.stdout)


matcher = on_message(rule=Rule(accepts), priority=3, block=True)


@matcher.handle()
async def handle_download(event: PrivateMessageEvent, bot: Bot, state: T_State = None):
    if not accepts(event):
        return
    request = {"uid": str(event.user_id), "text": event.get_plaintext(),
               "event": f"{event.self_id}/{event.time}/{event.message_id}"}
    op = parse(request["text"])[0]
    if op in _FILE_OPS:
        token = (state or {}).get("choice_token") or choice_for(event)
        async with _file_lock:
            if op in _FOLLOWUPS and (not token or token != choice_for(event)):
                await matcher.send("清单已更新或过期，请使用清单上的完整取件口令。")
                return
            request["choice_token"] = token
            await handle_files(request, op, bot, event.user_id)
        return
    try:
        reply = await asyncio.to_thread(run_worker, request)
    except (OSError, subprocess.SubprocessError, ValueError):
        reply = "下载助手暂时无法完成请求。若已确认过操作，请先发「整理进度」核对。"
    await matcher.send(MessageSegment.text(reply))


async def handle_files(request, op, bot, uid):
    global _pending_choice
    try:
        with TemporaryDirectory(prefix="mutsumi-pick-") as folder:
            request["stage"] = folder
            reply = await asyncio.to_thread(run_worker, request)
            if reply == ALREADY_HANDLED:
                return
            if isinstance(reply, dict) and "choices" in reply:
                _pending_choice = None
                await matcher.send(MessageSegment.text(reply["text"]))
                _pending_choice = (str(uid), reply["choices"], time.monotonic() + max(0, reply["expires"] - time.time()))
                return
            if isinstance(reply, dict):
                _pending_choice = None
                try:
                    await asyncio.wait_for(bot.upload_private_file(
                        user_id=uid, file=str(Path(folder) / "payload"), name=reply["upload_name"]), timeout=90)
                except Exception:
                    reply = "QQ 没有确认这次上传。请先查看私聊文件，若未收到可重新搜索取件。"
                else:
                    return
            elif op in {"list", "search", "send_file", "send_recent"}:
                _pending_choice = None
    except (OSError, subprocess.SubprocessError, ValueError):
        reply = "这次未能完成取件，请重新搜索。"
    await matcher.send(MessageSegment.text(reply))
