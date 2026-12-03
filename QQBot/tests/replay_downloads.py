"""真实 QQ 事件、matcher 和子进程，使用临时下载目录，不访问用户文件。"""
import os
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from nonebot.adapters.onebot.v11 import Message, MessageSegment, PrivateMessageEvent


async def replay(plugin, group_event):
    from src.plugins import butler, dm_policy

    uid = 70002
    assert plugin.matcher.block and plugin.matcher.priority < 10
    assert any(h.call is plugin.handle_download for h in plugin.matcher.handlers)

    def event(text, mid=9, sender=uid, subtype="friend"):
        return PrivateMessageEvent(time=1, self_id=90001, post_type="message", message_type="private",
                                   user_id=sender, sub_type=subtype, message_id=mid, message=Message(text),
                                   original_message=Message(text), raw_message=str(text), font=0,
                                   sender={"user_id": sender, "nickname": "甲"})

    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "Downloads"
        root.mkdir()
        source = root / "【民法】课件.pdf"
        source.write_bytes(b"test course")
        dest = root / "课程整理" / "民法" / source.name
        fixture = base / "fixture.py"
        fixture.write_text(
            f"import runpy\nfrom pathlib import Path\n"
            f"module = runpy.run_path({str(plugin.WORKER)!r})\n"
            f"module['main'](root=Path({str(root)!r}), database={str(base / 'test.sqlite3')!r})\n",
            encoding="utf-8")
        send = AsyncMock()
        uploads = []
        async def upload(**kwargs):
            uploads.append((kwargs["user_id"], kwargs["name"], Path(kwargs["file"]).read_bytes()))
        bot = SimpleNamespace(upload_private_file=AsyncMock(side_effect=upload))
        with patch.dict(os.environ, MUTSUMI_DESKTOP_OWNER_QQ=str(uid)), \
                patch.object(plugin, "WORKER", fixture), patch.object(plugin.matcher, "send", send):
            from src.plugins import desktop_agent_bridge as bridge
            with patch.object(bridge, "DATABASE", base / "agent.sqlite3"), \
                    patch.object(bridge.matcher, "send", AsyncMock()) as agent_send, \
                    patch.object(bridge, "execute", return_value={"text": "回传结果"}) as run:
                task = event("电脑任务，看看下载盘剩余空间", 90)
                assert bridge.accepts(task)
                for bad in (event("看看下载盘剩余空间"), event("电脑任务，测试", sender=70003),
                            group_event("电脑任务，测试", 93)):
                    assert not bridge.accepts(bad)
                    await bridge.handle_agent(bad)
                await bridge.handle_agent(task)
                await bridge.handle_agent(task)
                assert run.call_count == agent_send.await_count == 1
                assert run.call_args.args[:2] == (str(uid), "看看下载盘剩余空间")
                # 验证群协议的图片段确实携带了工作目录里的 PNG。
                def render_reply(uid, goal, folder):
                    from PIL import Image
                    Image.new("RGB", (3, 3)).save(Path(folder) / "page.png")
                    return {"text": "第 2 页", "image": True}
                run.side_effect = render_reply
                await bridge.handle_agent(event("电脑任务，把讲义第 2 页截给我", 94))
                segments = agent_send.await_args.args[0]
                assert [s.type for s in segments] == ["text", "image"]
                assert str(segments[1].data["file"]).startswith("base64://iVBOR")
            # 主动私聊名单的变动不能授予或撤销本机权限。
            with patch.object(dm_policy, "PROACTIVE_DM_QQ", {"70003"}):
                assert butler._is_butler_command(event("电脑状态"))
                assert plugin.accepts(event("下载助手"))
                for check, cmd in ((butler._is_butler_command, "电脑状态"), (plugin.accepts, "下载助手")):
                    for denied in (event(cmd, sender=70003), event(cmd, subtype="group"),
                                   group_event(cmd, 13), event(MessageSegment.reply(8) + Message(cmd))):
                        assert not check(denied)
                    with patch.dict(os.environ, MUTSUMI_DESKTOP_OWNER_QQ=""):
                        assert not check(event(cmd))
                with patch.object(butler, "_status") as status:
                    await butler.handle_butler(event("电脑状态", sender=70003), {})
                    status.assert_not_called()
            for forbidden in (event("找下载文件", sender=70003), event("找下载文件", subtype="group"),
                              group_event("找下载文件", 12), event(MessageSegment.reply(7) + Message("找下载文件")),
                              event("今天天气不错")):
                assert not plugin.accepts(forbidden)
                await plugin.handle_download(forbidden, bot)
            send.assert_not_awaited()
            plan = event("睦，按课程整理，先给我看", 1)
            assert plugin.accepts(plan)
            await plugin.handle_download(plan, bot)
            preview = send.await_args.args[0].data["text"]
            assert source.name in preview and source.is_file() and not dest.exists()
            token = preview.splitlines()[0].split(" · ")[1]
            confirm = event("确认整理 " + token, 2)
            await plugin.handle_download(confirm, bot)
            assert dest.read_bytes() == b"test course" and not source.exists()
            await plugin.handle_download(event("撤回整理 " + token, 3), bot)
            await plugin.handle_download(confirm, bot)
            assert source.read_bytes() == b"test course" and not dest.exists()
            async def search(mid):
                await plugin.handle_download(event("睦，找一下民法", mid), bot)
                return send.await_args.args[0].data["text"].splitlines()[0].split(" · ")[1]
            token = await search(4)
            await plugin.handle_download(event(f"取文件 {token} 9", 5), bot)
            assert "序号" in send.await_args.args[0].data["text"]
            pick = event(f"取文件 {token} 1", 6)
            await plugin.handle_download(pick, bot)
            await plugin.handle_download(pick, bot)
            assert uploads == [(uid, source.name, b"test course")]
            token = await search(7)
            source.write_bytes(b"replacement")
            await plugin.handle_download(event(f"取文件 {token} 1", 8), bot)
            assert "变化" in send.await_args.args[0].data["text"]
            token = await search(10)
            bot.upload_private_file.side_effect = TimeoutError()
            pick = event(f"取文件 {token} 1", 11)
            await plugin.handle_download(pick, bot)
            assert "没有确认" in send.await_args.args[0].data["text"]
            await plugin.handle_download(pick, bot)
            assert bot.upload_private_file.await_count == 2

            bot.upload_private_file.side_effect = upload
            await plugin.handle_download(event("找下载文件", 20), bot)
            recent = send.await_args.args[0].data["text"]
            assert "1. " + source.name in recent
            recent_token = recent.splitlines()[0].split(" · ")[1]
            # 新文件不能改变已发清单的序号。
            (root / "新下载.txt").write_bytes(b"new")
            await plugin.handle_download(event("找下载文件", 20), bot)
            assert send.await_args.args[0].data["text"] == recent
            await plugin.handle_download(event(f"取文件 {recent_token} 1", 21), bot)
            assert uploads[-1] == (uid, source.name, b"replacement")
            assert bot.upload_private_file.await_count == 3
            lecture = root / "【民法】第三讲_讲义.pdf"
            lecture.write_bytes(b"first")
            natural = "把刚下载的民法讲义发我"
            assert not plugin.accepts(event("第二份"))
            assert not plugin.accepts(event(natural, sender=70003))
            await plugin.handle_download(event(natural, 30), bot)
            assert uploads[-1] == (uid, lecture.name, b"first")
            await plugin.handle_download(event(natural, 30), bot)
            assert bot.upload_private_file.await_count == 4
            other = root / "民法_补充讲义.pdf"
            other.write_bytes(b"second")
            await plugin.handle_download(event(natural, 31), bot)
            menu = send.await_args.args[0].data["text"]
            assert lecture.name in menu and other.name in menu
            chosen = next(p for p in (lecture, other) if f"2. {p.name}" in menu)
            pick = event("第二份", 32)
            state = {}
            assert plugin.accepts(pick, state) and state.get("choice_token")
            assert not plugin.accepts(event("第二份", sender=70003))
            with patch.object(plugin.time, "monotonic", return_value=plugin._pending_choice[2] + 1):
                assert not plugin.accepts(pick)
            await plugin.handle_download(pick, bot, state)
            assert uploads[-1] == (uid, chosen.name, chosen.read_bytes())
            assert bot.upload_private_file.await_count == 5 and not plugin.accepts(pick)
            # 上份清单的选择重投到新会话时绝不能触发第二次上传。
            await plugin.handle_download(event(natural, 33), bot)
            await plugin.handle_download(pick, bot, state)
            await plugin.handle_download(pick, bot, {})
            assert bot.upload_private_file.await_count == 5

            # 从纯搜索开始连续缩小范围。修改时间更新的 Word 和后来下载的 PDF 都不该被取到。
            word = root / "民法_讲义.docx"
            word.write_bytes(b"word")
            os.utime(lecture, (100, 100))
            os.utime(other, (200, 200))
            await plugin.handle_download(event("找一下民法", 40), bot)
            assert plugin.accepts(event("只看 PDF"))
            assert not plugin.accepts(event("只看 PDF", sender=70003))
            await plugin.handle_download(event("只看 PDF", 41), bot)
            filtered = send.await_args.args[0].data["text"]
            assert other.name in filtered and word.name not in filtered
            (root / "民法刚到.pdf").write_bytes(b"newer")
            await plugin.handle_download(event("找一下民法", 40), bot)
            assert send.await_args.args[0].data["text"] == filtered
            # 两份旧讲义仍在清单中，按修改时间挑出较新的那份。
            await plugin.handle_download(event("只看名字里带讲义的", 42), bot)
            await plugin.handle_download(event("把最新的那份发我", 43), bot)
            assert uploads[-1] == (uid, other.name, b"second")
            assert bot.upload_private_file.await_count == 6
            assert not plugin.accepts(event("把最新的那份发我"))
