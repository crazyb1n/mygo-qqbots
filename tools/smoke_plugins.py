"""Real NoneBot plugin loading, only in the temporary source sandbox."""
from __future__ import annotations
import asyncio
import contextlib
import importlib
import io
import os
import runpy
import re
import sys
import types
from pathlib import Path

if os.environ.get("QQBOT_PHASE1_SANDBOX") != "1":
    raise RuntimeError("Run tools/test.py to create the isolated sandbox first")

ROOT = Path(__file__).resolve().parent.parent
instance = sys.argv[1]
if instance not in ("QQBot", "QQBot-Viola", "QQBot-Anon"):
    raise RuntimeError("unexpected instance")
directory = ROOT / instance
os.environ["DEEPSEEK_API_KEY"] = "offline-placeholder"
os.environ["DEEPSEEK_BASE_URL"] = "https://offline.invalid/v1"
os.chdir(directory if len(sys.argv) < 3 else ROOT)
sys.path.insert(0, str(directory))

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    # Execute the actual entry module via an absolute path; do not call main/run.
    runpy.run_path(str(directory / "bot.py"), run_name="offline_entry")
    import nonebot
    from nonebot.adapters.onebot.v11 import Adapter
    nonebot.init(driver="~fastapi", log_level="CRITICAL")
    diagnostics = io.StringIO()
    nonebot.logger.remove()
    nonebot.logger.add(diagnostics, level="ERROR", format="{message}", diagnose=False)
    nonebot.get_driver().register_adapter(Adapter)
    if instance == "QQBot":
        assert nonebot.load_plugin("nonebot_plugin_apscheduler")
    loaded = nonebot.load_plugins(str(directory / "src/plugins"))
    target = directory / "src/plugins" / ("anonbot.py" if instance == "QQBot-Anon" else "chat.py")
    plugin = next((item.module for item in loaded
                   if Path(item.module.__file__).resolve() == target.resolve()), None)
    if plugin is None:
        # Report only exception types and source locations, not startup logs,
        # arguments, character text or credentials.
        errors = sorted(set(re.findall(r"\b([A-Za-z_]+(?:Error|Exception)):", diagnostics.getvalue())))
        sites = re.findall(r'File "([^"\n]+\.py)", line (\d+)', diagnostics.getvalue())[-4:]
        raise AssertionError(f"chat plugin failed to load: types={errors}, sites={sites}")
    matcher = plugin.handler if instance == "QQBot-Anon" else plugin.private_matcher
    expected = plugin.handle_message if instance == "QQBot-Anon" else plugin.handle_private_message
    assert any(handler.call is expected for handler in matcher.handlers), "handler was not registered"
    assert plugin.health.snapshot()["business"] == "idle"
    if instance != "QQBot-Anon":
        # Test the real decorated function with NoneBot-style keyword injection.
        async def call_private():
            calls, sent = [], []
            entered, release = asyncio.Event(), asyncio.Event()
            async def create(**kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    entered.set()
                    await release.wait()
                return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
                    message=types.SimpleNamespace(content="嗯。"))])
            async def send_private_msg(**kwargs):
                sent.append(kwargs)
            plugin.client.chat.completions.create = create
            plugin._record_usage = lambda usage: None
            event = types.SimpleNamespace(user_id=70001, sender=None, get_plaintext=lambda: "你好")
            bot = types.SimpleNamespace(send_private_msg=send_private_msg)
            a = asyncio.create_task(plugin.handle_private_message(bot=bot, event=event, state={}))
            await entered.wait()
            b = asyncio.create_task(plugin.handle_private_message(bot=bot, event=event, state={}))
            await asyncio.sleep(0)
            assert len(calls) == 1, "private calls overlap"
            release.set()
            await asyncio.wait_for(asyncio.gather(a, b), 5)
            assert len(calls) == len(sent) == 2
        asyncio.run(call_private())
    if instance == "QQBot":
        replays = runpy.run_path(str(directory / "tests/replay_chat.py"))
        asyncio.run(replays["replay"](plugin))
        repairs = runpy.run_path(str(directory / "tests/replay_repairs.py"))
        reminder = importlib.import_module("src.plugins.reminder")
        repairs["run"](plugin, reminder, replays["group_event"])
        downloads = next(p.module for p in loaded if p.module.__name__.endswith(".download_assistant"))
        download_replay = runpy.run_path(str(directory / "tests/replay_downloads.py"))
        asyncio.run(download_replay["replay"](downloads, replays["group_event"]))
print(f"SMOKE PASSED: {instance} cwd={'instance' if len(sys.argv) < 3 else 'absolute-entry'}")
