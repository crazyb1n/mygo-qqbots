"""将绑定主人的明确桌面任务交给独立本机 Agent。"""
import asyncio
from contextlib import closing
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nonebot import on_message
from nonebot.adapters.onebot.v11 import Message, MessageSegment, PrivateMessageEvent
from nonebot.rule import Rule

from ..desktop_access import is_desktop_owner_message

WORKER = Path(__file__).resolve().parents[1] / "desktop_agent.py"
DATABASE = WORKER.parents[1] / "download_tasks.sqlite3"
busy = asyncio.Lock()


def goal_for(event):
    if not is_desktop_owner_message(event):
        return None
    text = event.get_plaintext().strip()
    prefix = re.match(r"^(?:(?:若叶睦|小睦|睦)[，,、：:\s]*)?(?:电脑任务|交给\s*agent|让\s*agent\s*执行)[，,、：:\s]*", text, re.I)
    return text[prefix.end():].strip() if prefix else None


def accepts(event):
    return goal_for(event) is not None


def claim(uid, event_id):
    with closing(sqlite3.connect(DATABASE, timeout=3)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS desktop_agent_events "
                           "(owner TEXT, event TEXT, PRIMARY KEY(owner,event))")
        return connection.execute("INSERT OR IGNORE INTO desktop_agent_events VALUES(?,?)",
                                  (uid, event_id)).rowcount == 1


def execute(uid, goal, folder):
    request = {"uid": uid, "goal": goal, "stage": folder}
    reply = subprocess.run([str(Path(sys.executable).with_name("python.exe")), "-I", "-B", "-X", "utf8", str(WORKER)],
                           input=json.dumps(request), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           encoding="utf8", timeout=90, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return json.loads(reply.stdout)


matcher = on_message(rule=Rule(accepts), priority=2, block=True)


@matcher.handle()
async def handle_agent(event: PrivateMessageEvent):
    goal = goal_for(event)
    if goal is None:
        return
    if not goal or len(goal) > 1200:
        await matcher.send("在「电脑任务」后写下目标，最多 1200 字。例如：把最新的民法讲义目录截给我。")
        return
    uid = str(event.user_id)
    key = f"{event.self_id}/{event.time}/{event.message_id}"
    try:
        if not await asyncio.to_thread(claim, uid, key):
            return
    except sqlite3.Error:
        await matcher.send("暂时无法登记电脑任务，请稍后重试。")
        return
    if busy.locked():
        await matcher.send("上一个电脑任务还在执行，请等它结束再发。")
        return
    async with busy:
        try:
            with TemporaryDirectory(prefix="mutsumi-agent-") as folder:
                result = await asyncio.to_thread(execute, uid, goal, folder)
                reply = Message(MessageSegment.text(result["text"]))
                if result.get("image"):
                    data = (Path(folder) / "page.png").read_bytes()
                    reply += MessageSegment.image(data)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            reply = Message(MessageSegment.text("这次没有收到本机 Agent 的结果。"))
        await matcher.send(reply)
