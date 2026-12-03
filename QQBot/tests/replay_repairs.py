"""Offline handler and delivery replays using the plugins loaded by smoke_plugins.py."""
import asyncio
import io
import unittest
from datetime import datetime
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from nonebot.adapters.onebot.v11 import Message, MessageSegment, PrivateMessageEvent
from nonebot.adapters.onebot.v11.event import Reply
from nonebot.adapters.onebot.v11.exception import ActionFailed, ApiNotAvailable, NetworkError
from nonebot.exception import FinishedException
from src.plugins import dm_policy, live2d_emotion


GROUP_A = 80001
GROUP_B = 80002
USER = 70002
MODEL_TEXT = "需要再问问。"
MATH_TEXT = "① \\frac{1}{2}\n② x > 3\n③ |x| = 2\n④ \\boxed{\\frac{x_{1}}{1+x^{2}}}"
PLAN = {"agent": "writer", "need": "整理答案"}


class Clock(datetime):
    current = datetime(2026, 11, 23, 9, 0)

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


def model_response(text):
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(
        message=SimpleNamespace(content=text))])


def sent_body(message):
    return "".join(segment.data["text"] for segment in message if segment.type == "text")


def run(chat, reminder, group_event):
    class RepairReplays(unittest.IsolatedAsyncioTestCase):
        def setUp(self):
            self.tmp = Path(self.enterContext(TemporaryDirectory()))
            self.send = AsyncMock(return_value={"message_id": 5101})
            self.send_group = AsyncMock(return_value={"message_id": 5102})
            self.bot = SimpleNamespace(send_group_msg=self.send_group, send_private_msg=AsyncMock())
            self.model = AsyncMock(return_value=model_response(MODEL_TEXT))
            self.enterContext(patch.object(chat.agent_core, "understand", AsyncMock(return_value=None)))
            self.enterContext(patch.object(chat.chat_matcher, "send", self.send))
            self.enterContext(patch.object(chat.client.chat.completions, "create", self.model))
            self.enterContext(patch.object(chat.experience, "render_hint", return_value=""))
            self.enterContext(patch.object(chat.cucumber, "DATA_FILE", self.tmp / "game.json"))
            self.enterContext(patch.object(chat, "save_memory"))
            self.enterContext(patch.object(chat, "ALLOWED_GROUPS", {GROUP_A, GROUP_B}))
            self.enterContext(patch.object(chat, "contexts", {}))
            self.enterContext(patch.object(chat, "MORTIS_TRIGGER_RATE", 0))
            self.enterContext(patch.object(chat, "ENABLE_TTS", False))
            self.enterContext(patch.object(chat, "ENABLE_SUMMARY", False))
            self.enterContext(patch.object(chat, "ENABLE_SPECIAL", True))
            self.enterContext(patch.object(chat, "_cs_module", return_value=None))
            self.enterContext(patch.object(chat, "_tarot_deck", return_value=None))
            self.enterContext(patch.object(live2d_emotion, "shot_for_reply", AsyncMock(return_value=None)))
            self.enterContext(patch.object(chat, "_circuit_open", return_value=False))
            self.enterContext(patch.object(chat.random, "random", return_value=0))
            self.enterContext(patch.object(chat.random, "choice", side_effect=lambda rows: rows[0]))
            self.enterContext(patch.object(chat, "_distill_last", {}))
            self.enterContext(patch.object(chat, "pending_tasks", {}))
            self.distill = self.enterContext(patch.object(chat.agent_core, "distill", AsyncMock()))
            self.enterContext(patch.object(reminder, "datetime", Clock))
            self.enterContext(patch.object(Clock, "current", datetime(2026, 11, 23, 9)))
            self.enterContext(patch.object(reminder, "STORE", self.tmp / "reminders.json"))
            self.scheduler = self.enterContext(patch.object(reminder, "scheduler"))
            self.private = AsyncMock(return_value={"message_id": 5201})
            self.enterContext(patch.object(reminder, "get_bots", return_value={
                "90001": SimpleNamespace(send_private_msg=self.private)}))
            self.enterContext(patch.object(reminder, "RETRY_SECONDS", 0))
            self.enterContext(patch.object(dm_policy, "may_proactive_dm", return_value=False))
            self.close_loop = self.enterContext(patch.object(reminder, "_close_loop"))
            self.message_ids = count(501)

        async def group(self, raw, group_id=GROUP_A):
            event = group_event(raw, next(self.message_ids), MessageSegment.at(90001), group_id=group_id)
            await chat.handle_group_message(bot=self.bot, event=event, state={})

        async def test_shared_links_read_only_when_addressed(self):
            self.enterContext(patch.object(chat, "recent_group_links", {}))
            read = self.enterContext(patch.object(chat.link_reader, "read_one",
                         AsyncMock(return_value=("网页正文节选", "集合地点改为北门"))))
            await chat.handle_group_message(bot=self.bot, event=group_event("https://example.org/topic", 480), state={})
            read.assert_not_awaited()
            await self.group("小睦，刚才那个链接讲了什么？")
            read.assert_awaited_once()
            self.assertIn("集合地点改为北门", self.model.await_args.kwargs["messages"][-1]["content"])
            self.assertEqual(sent_body(self.send.await_args.args[0]), MODEL_TEXT)
            read.reset_mock()
            await self.group("小睦，刚才那个链接讲了什么？", group_id=GROUP_B)
            read.assert_not_awaited()

            self.bot.call_api = AsyncMock(return_value={"group_id":GROUP_A, "message": [
                {"type":"text", "data":{"text":"https://example.org/quoted"}}]})
            read.return_value = ("视频页标题和简介", "演奏会宣传短片")
            event = group_event("小睦，读一下这个链接", 486, MessageSegment.reply(-812))
            await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.assertEqual(read.await_args.args[0].url, "https://example.org/quoted")
            self.assertIn("只读到视频页文字", sent_body(self.send.await_args.args[0]))
            self.model.reset_mock()
            read.return_value = ("无法读取", "")
            await self.group("小睦，看看 https://example.org/missing")
            self.model.assert_not_awaited()
            self.assertIn("没读到", sent_body(self.send.await_args.args[0]))

        async def test_private_share_card_with_no_plaintext(self):
            card = Message(MessageSegment("share", {"url":"https://example.org/entry", "title":"分享标题"}))
            event = PrivateMessageEvent(time=1, self_id=90001, post_type="message", message_type="private",
                                       sub_type="friend", user_id=USER, message_id=712, message=card,
                                       original_message=card, raw_message=str(card), font=0, sender={"nickname":"甲"})
            with patch.object(chat.link_reader, "read_one", AsyncMock(return_value=("QQ 分享卡片", "分享标题"))):
                await chat.handle_private_message(bot=self.bot, event=event, state={})
            answer = sent_body(self.bot.send_private_msg.await_args.kwargs["message"])
            self.assertIn("只读到分享卡片", answer)

        async def test_recaps_nested_quoted_forward_instead_of_planning(self):
            def forward(rows):
                return {"type": "forward", "data": {"id": "unused-inline", "content": rows}}
            def row(name, parts):
                return {"sender": {"nickname": name}, "message": parts}
            def txt(text):
                return {"type": "text", "data": {"text": text}}
            images = [{"type": "image", "data": {"file": str(i)}} for i in range(9)]
            inner = [row("阿青", [txt("周五在南门吗？")]), row("阿蓝", [txt("改到周六北门。")]),
                     row("阿绿", images)]
            self.bot.call_api = AsyncMock(return_value={"group_id": GROUP_A, "message": [
                forward([row("转发者", [forward([row("中转者", [forward(inner)])])])])]})
            vision = self.enterContext(patch.object(chat, "_describe_image_sdata", AsyncMock(return_value="图上写着九点")))
            self.enterContext(patch.object(chat, "ENABLE_IMAGE", True))
            self.model.return_value = model_response("阿青原本问的是周五南门，后来阿蓝把集合改到了周六北门。")
            event = group_event("小睦，概括这个聊天记录", 501, MessageSegment.reply(-811))
            await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.bot.call_api.assert_awaited_once_with("get_msg", message_id=-811)
            prompt = self.model.await_args.kwargs["messages"][-1]["content"]
            for word in ("阿青", "阿蓝", "改到周六北门", "图上写着九点"):
                self.assertIn(word, prompt)
            self.assertNotIn("转发者", prompt)
            self.assertEqual(vision.await_count, 6)
            answer = sent_body(self.send.await_args.args[0])
            self.assertIn("周五南门，后来阿蓝把集合改到了周六北门", answer)
            self.assertIn("图片共 9 张，读到 6 张", answer)
            chat.agent_core.understand.assert_not_awaited()

            self.model.reset_mock()
            vision.return_value = ""
            await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.model.assert_not_awaited()
            answer = sent_body(self.send.await_args.args[0])
            self.assertIn("9 张图", answer)
            self.assertIn("我没读到图里的内容", answer)
            self.assertIn("改到周六北门", answer)
            self.bot.call_api.return_value = {"group_id": GROUP_B, "message": [txt("别群里的约定")]}
            await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.model.assert_not_awaited()
            self.assertIn("没有读到", sent_body(self.send.await_args.args[0]))

        async def test_read_images_in_forwarded_record_uses_napcat_fallback(self):
            path = self.tmp / "record.png"
            path.touch()
            image = {"type": "image", "data": {"file": "d" * 32 + ".png",
                     "url": "https://gchat.qpic.cn/download?appid=1407&fileid=test&rkey=test"}}
            forward = MessageSegment("forward", {"id": "record-1", "content": [
                {"sender": {"nickname": "甲"}, "message": [image]},
            ]})
            self.bot.call_api = AsyncMock(return_value={"file": str(path)})
            with patch.object(chat.vision, "describe_image", return_value=None) as http, \
                    patch.object(chat.vision, "describe_file", return_value="截图写着许可编号 9135"):
                event = group_event("小睦，读一下这份聊天记录里的图", 530, forward)
                await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.bot.call_api.assert_awaited_once_with("get_image", file=image["data"]["file"])
            self.assertTrue(http.call_args_list[0].args[0].startswith("https://multimedia.nt.qq.com.cn/"))
            self.model.assert_awaited_once()
            messages = self.model.await_args.kwargs["messages"]
            self.assertIn("概括", messages[0]["content"])
            self.assertIn("许可编号 9135", messages[-1]["content"])
            self.assertIn("图片共 1 张，读到 1 张", sent_body(self.send.await_args.args[0]))

        async def test_private_forward_without_plaintext_reads_images(self):
            self.enterContext(patch.object(chat, "recent_private_forward", {}))
            message = Message([MessageSegment("forward", {"id": "record-2"})])
            event = PrivateMessageEvent(time=1, self_id=90001, post_type="message",
                                        message_type="private", sub_type="friend", user_id=USER,
                                        message_id=531, message=message, original_message=message,
                                        raw_message=str(message), font=0, sender={"nickname": "甲"})
            self.bot.call_api = AsyncMock(return_value={"messages": [
                {"sender": {"nickname": "乙"}, "message": [
                    {"type": "image", "data": {"url": "https://offline.invalid/record.png"}},
                ]},
            ]})
            with patch.object(chat.vision, "describe_image", return_value="截图写着红色入口"):
                await chat.handle_private_message(bot=self.bot, event=event, state={})
            self.bot.call_api.assert_awaited_once_with("get_forward_msg", id="record-2")
            self.assertIn("截图写着红色入口", self.model.await_args.kwargs["messages"][-1]["content"])
            self.assertIn("图片共 1 张，读到 1 张",
                          sent_body(self.bot.send_private_msg.await_args.kwargs["message"]))

            self.bot.call_api.reset_mock()
            self.bot.call_api.side_effect = [
                {"message_type": "private", "user_id": USER, "message": message},
                self.bot.call_api.return_value,
            ]
            followup = Message("看一下聊天记录里的图")
            event.message = event.original_message = followup
            event.raw_message = str(followup)
            event.message_id = 532
            with patch.object(chat.vision, "describe_image", return_value="截图写着蓝色入口"):
                await chat.handle_private_message(bot=self.bot, event=event, state={})
            self.assertEqual([call.args[0] for call in self.bot.call_api.await_args_list],
                             ["get_msg", "get_forward_msg"])
            self.assertIn("截图写着蓝色入口", self.model.await_args.kwargs["messages"][-1]["content"])

        async def test_long_record_keeps_recognized_image_in_the_middle(self):
            source = chat.group_recap.Material("指定的聊天记录")
            source.entries = [("甲", "开头" + "字" * 960)] * 20 + [("乙", {"file": "image"})]
            source.entries += [("丙", "结尾" + "字" * 960)] * 20
            evidence, limits = await source.evidence(AsyncMock(return_value="关键截图编号 5864"))
            self.assertIn("开头", evidence)
            self.assertIn("关键截图编号 5864", evidence)
            self.assertIn("结尾", evidence)
            self.assertLessEqual(len(evidence), 16000)
            self.assertIn("图片共 1 张，读到 1 张", limits)

        async def test_recent_forward_only_answers_when_addressed(self):
            self.enterContext(patch.object(chat, "recent_group_forward", {}))
            forward = MessageSegment("forward", {"id": "example"})
            self.bot.call_api = AsyncMock(return_value={"group_id": GROUP_A, "message": [
                {"type": "text", "data": {"text": "琴谱改用第二版"}}]})
            await chat.handle_group_message(bot=self.bot, event=group_event("", 480, forward), state={})
            await chat.handle_group_message(bot=self.bot, event=group_event("概括一下", 481), state={})
            self.bot.call_api.assert_not_awaited()
            self.send.assert_not_awaited()
            await chat.handle_group_message(bot=self.bot, event=group_event("小睦，概括一下", 482), state={})
            self.bot.call_api.assert_awaited_once_with("get_msg", message_id=480)
            self.assertIn("琴谱改用第二版", self.model.await_args.kwargs["messages"][-1]["content"])
            self.assertEqual(chat.group_recap.intent("总结刚才的群聊", attached=True), "recent")
            self.assertIsNone(chat.group_recap.intent("别总结这份聊天记录", attached=True))

        async def test_recent_recap_stops_at_request_and_keeps_speakers(self):
            def msg(mid, group, who, text):
                return {"message_id": mid, "group_id": group, "time": 1, "sender": {"card": who},
                        "message": [{"type": "text", "data": {"text": text}}]}
            self.bot.call_api = AsyncMock(return_value={"messages": [
                msg(20, GROUP_A, "甲", "排练改在周三。"), msg(21, GROUP_B, "丙", "别群的暗号"),
                msg(22, GROUP_A, "乙", "地址还没定。"), msg(501, GROUP_A, "丁", "请概括"),
                msg(510, GROUP_A, "丙", "请求之后才说的。")]})
            await self.group("刚才群里聊了什么？")
            self.bot.call_api.assert_awaited_once_with("get_group_msg_history", group_id=GROUP_A, count=80)
            prompt = self.model.await_args.kwargs["messages"][-1]["content"]
            for word in ("甲", "乙", "排练改在周三", "地址还没定"):
                self.assertIn(word, prompt)
            for word in ("别群的暗号", "请求之后才说的"):
                self.assertNotIn(word, prompt)
            chat.agent_core.understand.assert_not_awaited()

        async def test_group_reply_uses_its_own_sticker_menu(self):
            right = self.tmp / "celebrate.png"
            wrong = self.tmp / "sleep.png"
            right.touch()
            wrong.touch()
            catalog = {"sleep": {"note": "打瞌睡", "path": str(wrong), "uses_seen": 100},
                       "party": {"note": "欢呼庆祝", "path": str(right)}}
            self.enterContext(patch.object(chat.sticker_mod, "_load", return_value=catalog))
            self.assertEqual(chat.sticker_mod.pick_for_prompt("今天没通过考试")[1], {})
            self.assertEqual(chat.sticker_mod.pick_for_prompt("讲义放哪个文件夹？")[1], {})
            self.enterContext(patch.object(chat, "_sticker_echo_last", {}))
            image = self.enterContext(patch.object(chat, "_send_sticker_file", AsyncMock(return_value=True)))
            async def respond(**kw):
                prompt = "\n".join(m["content"] for m in kw["messages"])
                self.assertIn("欢呼庆祝", prompt)
                self.assertNotIn("打瞌睡", prompt)
                self.assertNotIn("给一句短的冷淡挡回", prompt)
                catalog["party"]["path"] = str(wrong)
                return model_response("终于过了。[表情:1][表情:99]")
            self.model.side_effect = respond
            await self.group("我终于通过了！")
            self.assertEqual(sent_body(self.send_group.await_args.kwargs["message"]), "终于过了。")
            self.assertEqual(image.await_args.args[2], str(right))
            image.assert_awaited_once()
            live2d_emotion.shot_for_reply.assert_not_awaited()
            self.assertEqual(chat._split_sticker_mark("[自拍][表情:1]来了。", {"1":str(right)}),
                             (None, "来了。", True))

        async def test_text_context_and_address_gate(self):
            party = self.tmp / "party.png"
            party.touch()
            catalog = {"party": {"path": str(party), "note": "欢呼庆祝"}}
            self.enterContext(patch.object(chat.sticker_mod, "_load", return_value=catalog))
            self.enterContext(patch.object(chat.sticker_mod, "collect_from_message", AsyncMock(return_value=0)))
            self.enterContext(patch.object(chat, "group_chat_recent", {}))
            self.enterContext(patch.object(chat, "group_recent_raw", {}))
            self.enterContext(patch.object(chat, "_sticker_echo_last", {}))
            image = self.enterContext(patch.object(chat, "_send_sticker_file", AsyncMock(return_value=True)))
            async def incoming(raw, *segments, group=GROUP_A):
                event = group_event(raw, next(self.message_ids), *segments, group_id=group)
                await chat.handle_group_message(bot=self.bot, event=event, state={})

            self.enterContext(patch.object(chat, "ACTION_PROTOCOL_ENABLED", True))
            await incoming("明天加班", group=GROUP_B)
            await incoming("祥子在练琴", MessageSegment.at(70003))
            for _ in range(3):
                await incoming("一起练琴")
            await incoming("", MessageSegment.image("test.png"))
            await incoming("练了三天，今天通过考试了！")
            self.send.assert_not_awaited()
            self.send_group.assert_not_awaited()
            self.model.assert_not_awaited()
            image.assert_not_awaited()
            self.model.return_value = model_response("三天没白练。")
            await incoming("小睦你怎么看？")
            prompt = "\n".join(m["content"] for m in self.model.await_args.kwargs["messages"])
            self.assertIn("今天通过考试了", prompt)
            self.assertNotIn("明天加班", prompt)
            self.assertEqual(sent_body(self.send_group.await_args.kwargs["message"]), "三天没白练。")
            image.assert_awaited_once()
            self.assertEqual(image.await_args.args[2], str(party))
            self.assertTrue(image.await_args.kwargs["emoji"])
            self.assertFalse(live2d_emotion.shot_for_reply.called)

            await incoming("接着聊")
            self.model.assert_awaited_once()
            await incoming("我赢了！", MessageSegment.at(90001))
            image.assert_awaited_once()  # 自动配图冷却
            chat._sticker_echo_last.clear()
            self.model.return_value = model_response("在二楼。")
            await incoming("小睦，明天的排练你怎么看？")
            image.assert_awaited_once()
            await incoming("考过了，终于通过了！")
            await incoming("发个表情包")
            image.assert_awaited_once()
            await incoming("小睦发个表情包")
            self.assertEqual(image.await_count, 2)
            self.assertEqual(image.await_args.args[2], str(party))
            chat._sticker_echo_last.clear()
            self.bot.call_api = AsyncMock(return_value={"message": [
                {"type": "text", "data": {"text": "隔壁乐队今天通过考试了！"}}]})
            await incoming("今天加班，好累。")
            await incoming("小睦，你怎么看？", MessageSegment.reply(-811))
            self.bot.call_api.assert_awaited_once_with("get_msg", message_id=-811)
            self.assertEqual(image.await_count, 3)
            self.assertEqual(image.await_args.args[2], str(party))
            for raw, answer in (("小睦，我赢了，只要文字", "赢得漂亮。[表情:1]"),
                                ("小睦，今天通过考试了！", "辛苦了。[无图]")):
                chat._sticker_echo_last.clear()
                self.model.return_value = model_response(answer)
                await incoming(raw)
                self.assertEqual(image.await_count, 3)
                self.assertNotIn("[", sent_body(self.send_group.await_args.kwargs["message"]))

        async def test_persona_provider_routes_and_recovers(self):
            primary = AsyncMock()
            provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=primary)))
            self.enterContext(patch.object(chat, "persona_client", provider))
            self.enterContext(patch.object(chat, "PERSONA_MODEL", "test/role"))
            kwargs = dict(model="old-chat", messages=[{"role": "user", "content": "给排练起个名字。"}],
                          reasoning_effort="low", max_tokens=2048, temperature=0.6)
            primary.return_value = model_response("屋檐下。")
            primary.return_value.choices[0].finish_reason = "stop"
            r = await chat._persona_completion(**kwargs)
            self.assertEqual(r.choices[0].message.content, "屋檐下。")
            primary.assert_awaited_once_with(**dict(kwargs, model="test/role", reasoning_effort="off", max_tokens=256))
            self.model.assert_not_awaited()
            primary.side_effect = TimeoutError()
            await chat._persona_completion(**kwargs)
            self.model.assert_awaited_once_with(**kwargs)
            self.model.reset_mock()
            primary.side_effect = None
            primary.return_value = model_response("")
            primary.return_value.choices[0].finish_reason = "stop"
            await chat._persona_completion(**kwargs)
            self.model.assert_awaited_once_with(**kwargs)

        async def test_repeated_specific_answer_stays_relevant(self):
            self.model.return_value = model_response("走西门。")
            await self.group("明天从哪边进去？")
            await self.group("再确认一下，从哪边进？")
            self.assertEqual(sent_body(self.send_group.await_args.kwargs["message"]), "走西门。")

        async def assert_scoped_reply(self, raw, expected):
            # Start each pair with fresh history so the normal anti-repetition guard
            # doesn't replace the same synthetic model response in later replays.
            chat.contexts.clear()
            self.send.reset_mock()
            self.send_group.reset_mock()
            self.model.reset_mock()
            await self.group(raw)
            self.send.assert_awaited_once()
            self.assertEqual(sent_body(self.send.await_args.args[0]), expected)
            self.model.assert_not_awaited()
            await self.group(raw, GROUP_B)
            self.send.assert_awaited_once()
            self.model.assert_awaited_once()
            self.send_group.assert_awaited_once()
            self.assertEqual(sent_body(self.send_group.await_args.kwargs["message"]), MODEL_TEXT)

        async def test_confirmed_bubbles_and_quote_fallback(self):
            lines = ["带蓝伞。", "走西门。", "明天见。"]
            self.model.return_value = model_response("\n".join(lines))
            self.enterContext(patch.object(chat.asyncio, "sleep", AsyncMock()))
            for outcomes, accepted, attempts in (
                ([{"message_id": 1}, {"message_id": 2}, {"message_id": 3}], 3, 3),
                ([{"message_id": 1}, NetworkError("timeout")], 1, 2),
                ([ActionFailed(retcode=1400), {"message_id": 4}, {"message_id": 2}, {"message_id": 3}], 3, 4),
                ([NetworkError("timeout")], 0, 1),
            ):
                with self.subTest(attempts=attempts):
                    chat.contexts.clear()
                    self.send_group.reset_mock()
                    self.send_group.side_effect = outcomes
                    await self.group("明天走哪条路？")
                    self.assertEqual(self.send_group.await_count, attempts)
                    messages = [c.kwargs["message"] for c in self.send_group.await_args_list]
                    self.assertEqual([m[0].type for m in messages], ["reply"] + ["text"] * (attempts - 1))
                    if attempts == 4:
                        self.assertIn(4, chat.bot_recent_msg_ids[GROUP_A])
                        self.assertEqual(sent_body(messages[0]), sent_body(messages[1]))
                    for persona in ("mutsumi", "mortis"):
                        hist = chat.contexts[f"{GROUP_A}:{persona}"]
                        replies = [m["content"].removeprefix("〔若叶睦〕") for m in hist if m["role"] == "assistant"]
                        self.assertEqual(replies, ["\n".join(lines[:accepted])] if accepted else [])
                    self.send.assert_not_awaited()
            self.send_group.side_effect = None
            await self.group("接下来呢？")
            prompt = self.model.await_args.kwargs["messages"]
            self.assertFalse(any(m["role"] == "assistant" and "走西门" in m["content"] for m in prompt))

        async def test_private_partial_reply_and_voice_receipt(self):
            event = SimpleNamespace(user_id=USER, sender=None, get_plaintext=lambda: "明天走哪条路？")
            self.enterContext(patch.object(chat.asyncio, "sleep", AsyncMock()))
            self.bot.send_private_msg.side_effect = [{"message_id": 1}, NetworkError("timeout")]
            self.model.return_value = model_response("带蓝伞。\n走西门。\n明天见。")
            await chat.handle_private_message(bot=self.bot, event=event, state={})
            self.assertEqual(self.bot.send_private_msg.await_count, 2)
            hist = chat.contexts[f"private:{USER}:mutsumi"]
            self.assertEqual([m["content"] for m in hist if m["role"] == "assistant"], ["带蓝伞。"])
            event.get_plaintext = lambda: "语音说 明天见"
            self.bot.send_private_msg.reset_mock()
            self.bot.send_private_msg.side_effect = NetworkError("timeout")
            with patch.object(chat, "ENABLE_TTS", True), patch.object(chat, "TTS_ENABLED", True), \
                    patch.object(chat, "TTS_REF_AUDIO", "ref"), patch.object(chat, "_tts_synthesize", return_value="test.wav"):
                await chat.handle_private_message(bot=self.bot, event=event, state={})
            self.bot.send_private_msg.assert_awaited_once()
            replies = [m["content"] for m in chat.contexts[f"private:{USER}:mutsumi"] if m["role"] == "assistant"]
            self.assertEqual(replies, ["带蓝伞。"])

        async def test_auto_voice_only_falls_back_before_submission(self):
            self.enterContext(patch.object(chat, "ENABLE_TTS", True))
            self.enterContext(patch.object(chat, "TTS_ENABLED", True))
            self.enterContext(patch.object(chat, "TTS_REF_AUDIO", "ref"))
            self.enterContext(patch.object(chat, "TTS_AUTO_RATE", 1))
            synth = self.enterContext(patch.object(chat, "_tts_synthesize", return_value=None))
            await self.group("明天走哪条路？")
            self.send.assert_awaited_once()
            self.assertEqual(chat.contexts[f"{GROUP_A}:mutsumi"][-1]["content"], MODEL_TEXT)
            chat.contexts.clear()
            self.send.reset_mock()
            synth.return_value = "test.wav"
            self.send_group.side_effect = NetworkError("timeout")
            await self.group("明天走哪条路？")
            self.send_group.assert_awaited_once()
            self.send.assert_not_awaited()
            self.assertEqual([m["role"] for m in chat.contexts[f"{GROUP_A}:mutsumi"]], ["user"])

        async def test_competing_plans_and_owner_confirmation(self):
            started, release = asyncio.Event(), asyncio.Event()
            plan = dict(PLAN, brief="整理", steps=["整理", "复核"], need_confirm=True)
            async def understand(*args):
                started.set()
                await release.wait()
                return plan
            self.enterContext(patch.object(chat, "AGENT_MODE", True))
            self.enterContext(patch.object(chat.agent_core, "understand", side_effect=understand))
            execute = self.enterContext(patch.object(chat, "_execute_and_deliver", AsyncMock(return_value=True)))
            first = asyncio.create_task(self.group("帮我整理一下今天的笔记"))
            await asyncio.wait_for(started.wait(), 3)
            await self.group("帮我整理一下明天的笔记")
            release.set()
            await first
            task = chat.pending_tasks[str(GROUP_A)]
            self.assertEqual(task["message_id"], 5101)
            for uid, gid, ref, raw in ((USER+1, GROUP_A, 5101, "好"), (USER+1, GROUP_A, 5101, "算了"),
                                       (USER, GROUP_A, 5100, "好"), (USER, GROUP_B, 5101, "好")):
                event = group_event(raw, next(self.message_ids), MessageSegment.reply(ref), group_id=gid)
                event.user_id = uid
                await chat.handle_group_message(bot=self.bot, event=event, state={})
                self.assertIs(chat.pending_tasks[str(GROUP_A)], task)
                execute.assert_not_awaited()
            await self.group("好")
            await self.group("好")
            execute.assert_awaited_once()
            self.assertNotIn(str(GROUP_A), chat.pending_tasks)
            task["at"] -= chat.TASK_PENDING_EXPIRE + 1
            chat.pending_tasks[str(GROUP_A)] = task
            await self.group("好")
            execute.assert_awaited_once()
            self.assertNotIn(str(GROUP_A), chat.pending_tasks)

        async def test_reconnect_dispatch_and_expiry(self):
            args = self.make_reminder()
            self.private.side_effect = ApiNotAvailable()
            with patch.object(reminder, "RETRY_MAX", 1):
                await reminder._deliver(*args)
            self.private.side_effect = None
            Clock.current = datetime(2026, 11, 23, 9, 4, 59)
            await reminder._on_reconnect()
            delivery = self.scheduler.add_job.call_args
            await reminder._on_reconnect()
            duplicate = self.scheduler.add_job.call_args
            self.assertEqual(delivery.kwargs["id"], duplicate.kwargs["id"])
            await asyncio.gather(delivery.args[0](*delivery.kwargs["args"]), duplicate.args[0](*duplicate.kwargs["args"]))
            self.assertEqual(self.private.await_count, 2)
            self.assertEqual(reminder._load(), [])
            self.make_reminder()
            Clock.current = datetime(2026, 11, 23, 9, 5, 1)
            self.scheduler.add_job.reset_mock()
            await reminder._on_reconnect()
            self.scheduler.add_job.assert_not_called()
            self.assertEqual(reminder._load(), [])

        async def test_cancel_while_waiting_and_daily_midnight(self):
            args = self.make_reminder()
            self.private.side_effect = ApiNotAvailable()
            async def cancel(delay):
                await self.request_reminder("取消提醒")
            with patch.object(reminder.asyncio, "sleep", side_effect=cancel):
                await reminder._deliver(*args)
            self.private.assert_awaited_once()
            self.assertEqual(reminder._load(), [])

            args = self.make_reminder("daily")
            items = reminder._load()
            items[0]["at"] = "2026-11-23 23:59"
            reminder._save(items)
            Clock.current = datetime(2026, 11, 24, 0, 1)
            self.private.side_effect = None
            reminder._load_and_register()
            cron = self.scheduler.add_job.call_args
            self.assertEqual(cron.args[1], "cron")
            await cron.args[0](*cron.kwargs["args"])
            self.assertEqual(reminder._load()[0]["delivery_date"], "2026-11-23")
            await cron.args[0](*cron.kwargs["args"])
            self.assertEqual(self.private.await_count, 2)
            Clock.current = datetime(2026, 11, 24, 23, 59)
            await cron.args[0](*cron.kwargs["args"])
            self.assertEqual(self.private.await_count, 3)

        async def test_mortis_prefix_once_and_group_silence(self):
            lines = ["带蓝伞。", "走西门。", "明天见。"]
            self.model.return_value = model_response("\n".join(lines))
            self.enterContext(patch.object(chat.asyncio, "sleep", AsyncMock()))
            with patch.object(chat, "MORTIS_TRIGGER_RATE", 1):
                await self.group("明天走哪条路？")
            messages = [sent_body(c.kwargs["message"]) for c in self.send_group.await_args_list]
            self.assertEqual(messages, ["【墨提斯】" + lines[0], *lines[1:]])
            self.assertEqual(chat.contexts[f"{GROUP_A}:mortis"][-1]["content"], "\n".join(lines))
            self.send_group.reset_mock()
            self.model.return_value = model_response("【沉默】")
            await self.group("还有什么？")
            self.send_group.assert_not_awaited()

        async def test_addressed_elsewhere_stays_silent(self):
            await self.group("明天走哪条路？")
            self.model.reset_mock()
            self.send_group.reset_mock()
            event = group_event("你怎么看？", 77, MessageSegment.at(99999))
            with patch.object(chat, "REPLY_RATE", 1):
                await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.model.assert_not_awaited()
            self.send_group.assert_not_awaited()

        async def test_member_jokes_use_group_at_actual_send(self):
            fixed = {"keywords": ["虚构成员甲"], "reply": "虚构成员甲是本群的虚构梗。"}
            self.enterContext(patch.object(chat, "SPECIAL_RULES", [*chat.SPECIAL_RULES, fixed]))
            self.enterContext(patch.dict(chat.NAME_ALIASES, {"虚构成员甲": ["虚构成员甲别名"]}))
            # Give this otherwise unconfirmed rule a fictional source for the replay.
            with patch.dict(fixed, group_ids={str(GROUP_A)}):
                for raw in ("虚构成员甲是谁？", "虚构成员甲别名是谁？"):
                    with self.subTest(raw=raw), patch.object(chat, "AGENT_MODE", False):
                        await self.assert_scoped_reply(raw, "虚构成员甲是本群的虚构梗。")

        async def test_other_member_paths_and_public_character_reply(self):
            probability = {"keywords": ["虚构成员乙"], "reply": "虚构旧梗。", "prob": 1}
            self.enterContext(patch.object(chat, "PROB_RULES", [probability]))
            self.enterContext(patch.dict(chat.NAME_ALIASES, {"虚构成员乙": ["虚构成员乙别名"]}))
            user_rule = {"group_ids": {str(GROUP_A)}, "reply": "这是按人接梗。", "prob": 1}
            cases = (
                ("虚构成员乙是谁？", "虚构旧梗。", patch.dict(probability, group_ids={str(GROUP_A)})),
                ("虚构成员乙别名是谁？", "虚构旧梗。", patch.dict(probability, group_ids={str(GROUP_A)})),
                ("你好。", user_rule["reply"], patch.dict(chat.SPECIAL_USER_RULES, {str(USER): user_rule})),
                ("你好。", user_rule["reply"], patch.dict(chat.PROB_USER_RULES, {str(USER): user_rule})),
            )
            for raw, expected, scoped in cases:
                with self.subTest(raw=raw, expected=expected), scoped, patch.object(chat, "AGENT_MODE", False):
                    await self.assert_scoped_reply(raw, expected)

            self.send.reset_mock()
            self.model.reset_mock()
            await self.group("虚构成员甲是谁？")
            self.send.assert_not_awaited()
            self.model.assert_awaited_once()
            self.model.reset_mock()
            for group in (GROUP_A, GROUP_B):
                await self.group("森美奈美是谁？", group)
                self.assertEqual(sent_body(self.send.await_args.args[0]), "为什么要说这么坏心眼的话。")
            self.assertEqual(self.send.await_count, 2)
            self.model.assert_not_awaited()

        async def test_addressed_and_quoted_images_reach_the_group_model(self):
            url = "https://multimedia.nt.qq.com.cn/download?appid=1407&fileid=test&rkey=test"
            image = MessageSegment("image", {"file": "b" * 32 + ".png", "url": url})
            seen = Mock(return_value="红色方块，数字4827")
            with patch.object(chat.vision, "describe_image", seen), \
                    patch.object(chat.sticker_mod, "collect_from_message", AsyncMock(return_value=0)):
                event = group_event("看一下这张图", 545, MessageSegment.at(90001), image)
                await chat.handle_group_message(bot=self.bot, event=event, state={})
                self.assertEqual(seen.call_args.args[0], url)
                self.assertIn("红色方块，数字4827", self.model.await_args.kwargs["messages"][-1]["content"])
                self.send_group.assert_awaited_once()

                self.model.reset_mock()
                self.send_group.reset_mock()
                seen.side_effect = TimeoutError
                path = self.tmp / "synthetic.png"
                path.touch()
                self.bot.call_api = AsyncMock(side_effect=[
                    {"message": str(image)}, {"file": str(path)},
                ])
                with patch.object(chat.vision, "describe_file", return_value="绿色圆圈，数字9135") as read:
                    event = group_event("图里是什么", 546, MessageSegment.at(90001), MessageSegment.reply(544))
                    await chat.handle_group_message(bot=self.bot, event=event, state={})
                self.assertEqual([call.args[0] for call in self.bot.call_api.await_args_list], ["get_msg", "get_image"])
                read.assert_called_once()
                self.assertIn("绿色圆圈，数字9135", self.model.await_args.kwargs["messages"][-1]["content"])
                self.send_group.assert_awaited_once()

        async def test_quoted_homework_reuses_the_adapter_reply_and_reads_the_question(self):
            event = group_event("这题怎么做？", 551, MessageSegment.at(90001), MessageSegment.reply(550))
            image = Message([MessageSegment("image", {"url": "https://offline.invalid/math.png"})])
            event.reply = Reply(time=1, message_type="group", message_id=550, real_id=550,
                                sender={"user_id": USER}, message=image, group_id=GROUP_A)
            self.bot.call_api = AsyncMock()
            with patch.object(chat, "ENABLE_HOMEWORK", True), \
                    patch.object(chat.vision, "describe_image", return_value="求 6 + 5") as read:
                await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.bot.call_api.assert_not_awaited()
            read.assert_called_once()
            self.assertEqual(read.call_args.kwargs["prompt"], chat.vision.OCR_PROMPT)
            self.assertIn("求 6 + 5", self.model.await_args.kwargs["messages"][-1]["content"])

        async def test_private_attachment_without_text_reaches_model(self):
            message = Message([MessageSegment("image", {"url": "https://offline.invalid/test.png"})])
            event = PrivateMessageEvent(time=1, self_id=90001, post_type="message",
                                        message_type="private", sub_type="friend", user_id=USER,
                                        message_id=547, message=message, original_message=message,
                                        raw_message=str(message), font=0, sender={"nickname": "甲"})
            with patch.object(chat.vision, "describe_image", return_value="蓝色三角，数字5864"):
                await chat.handle_private_message(bot=self.bot, event=event, state={})
            self.model.assert_awaited_once()
            self.assertIn("蓝色三角，数字5864", self.model.await_args.kwargs["messages"][-1]["content"])
            self.bot.send_private_msg.assert_awaited_once()

        async def test_unreadable_attachment_gets_a_clear_reply(self):
            image = MessageSegment("image", {"url": "https://offline.invalid/expired.png"})
            event = group_event("看一下这张聊天记录截图", 548, MessageSegment.at(90001), image)
            with patch.object(chat.vision, "describe_image", return_value=None), \
                    patch.object(chat.sticker_mod, "collect_from_message", AsyncMock(return_value=0)):
                await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.model.assert_not_awaited()
            self.send.assert_awaited_once()
            self.assertIn("再发一次", sent_body(self.send.await_args.args[0]))

        async def test_homework_ocr_uses_image_fallback_without_a_second_vision_request(self):
            image = MessageSegment("image", {"file": "c" * 32 + ".png"})
            event = group_event("这题怎么做？", 549, MessageSegment.at(90001), image)
            path = self.tmp / "problem.png"
            path.touch()
            self.bot.call_api = AsyncMock(return_value={"file": str(path)})
            self.model.return_value = model_response("答案是 7。")
            with patch.object(chat, "ENABLE_HOMEWORK", True), \
                    patch.object(chat.sticker_mod, "collect_from_message", AsyncMock(return_value=0)), \
                    patch.object(chat.vision, "describe_image", return_value=None) as url, \
                    patch.object(chat.vision, "describe_file", return_value="求 3 + 4") as file:
                await chat.handle_group_message(bot=self.bot, event=event, state={})
            self.bot.call_api.assert_awaited_once()
            url.assert_called_once()
            file.assert_called_once()
            self.assertEqual(file.call_args.kwargs["prompt"], chat.vision.OCR_PROMPT)
            self.assertIn("求 3 + 4", self.model.await_args.kwargs["messages"][-1]["content"])
            self.assertEqual(sent_body(self.send.await_args.args[0]), "答案是 7。")

        async def test_math_text_at_both_send_paths(self):
            with patch.object(chat, "ENABLE_HOMEWORK", True):
                self.model.return_value = model_response(MATH_TEXT)
                await self.group("这题怎么做？")
            self.model.assert_awaited_once()
            self.assertEqual(self.model.await_args.kwargs["messages"][0]["content"], chat.HOMEWORK_PROMPT)
            self.send.assert_awaited_once()
            homework = sent_body(self.send.await_args.args[0])

            self.send.reset_mock()
            event = group_event("帮我整理答案", 502)
            with patch.object(chat.agent_core, "run_subagent", AsyncMock(return_value=(MATH_TEXT, None))):
                self.assertTrue(await chat._execute_and_deliver(event, PLAN, "帮我整理答案"))
            self.send.assert_awaited_once()
            task = sent_body(self.send.await_args.args[0])
            with self.subTest(path="homework"):
                self.assertEqual(homework, MATH_TEXT)
            with self.subTest(path="task"):
                self.assertEqual(task, f"{chat.agent_core.DELIVER_LEADS[0]}\n{MATH_TEXT}")

        async def test_task_distills_only_after_delivery(self):
            raw = "帮我整理答案"
            event = group_event(raw, 503)
            success = {"message_id": 5103}
            for outcomes, expected, attempts in (
                ([success], True, 1),
                ([ActionFailed(retcode=1400), success], True, 2),
                ([ActionFailed(retcode=1400), ActionFailed(retcode=1400)], False, 2),
                ([NetworkError("WebSocket timeout")], False, 1),
                ([ActionFailed(retcode=1200, wording="Timeout: NTEvent")], False, 1),
            ):
                with self.subTest(expected=expected, attempts=attempts):
                    self.send.reset_mock(side_effect=True)
                    self.distill.reset_mock()
                    chat._distill_last.clear()
                    self.send.side_effect = outcomes
                    with patch.object(chat.agent_core, "run_subagent", AsyncMock(return_value=("答案。", None))):
                        delivered = await chat._execute_and_deliver(event, PLAN, raw)
                    self.assertEqual((delivered, self.send.await_count, self.distill.await_count),
                                     (expected, attempts, int(expected)))
                    self.assertEqual(bool(chat._distill_last), expected)
                    for index, call in enumerate(self.send.await_args_list):
                        message = call.args[0]
                        self.assertEqual(sent_body(message), f"{chat.agent_core.DELIVER_LEADS[0]}\n答案。")
                        self.assertEqual([seg.type for seg in message], ["reply", "text"] if index == 0 else ["text"])

        async def test_unconfirmed_delivery_stops_at_the_group_entry(self):
            plan = dict(PLAN, steps=[], need_confirm=False)
            with patch.object(chat, "AGENT_MODE", True), \
                    patch.object(chat.agent_core, "understand", AsyncMock(return_value=plan)), \
                    patch.object(chat.agent_core, "run_subagent", AsyncMock(return_value=("答案。", None))):
                self.send.side_effect = NetworkError("synthetic timeout")
                await self.group("帮我整理一下今天的笔记")
                self.send.assert_awaited_once()
                self.model.assert_not_awaited()
                self.send_group.assert_not_awaited()
                self.distill.assert_not_awaited()

                self.send.reset_mock()
                self.send.side_effect = [{"message_id": 123}, NetworkError("synthetic timeout")]
                chat.pending_tasks[str(GROUP_A)] = {"uid": str(USER), "plan": plan, "at": chat.time.time()}
                await self.group("好")
                self.assertEqual(self.send.await_count, 2)
                self.model.assert_not_awaited()
                self.send_group.assert_not_awaited()
                self.distill.assert_not_awaited()

        async def test_rejected_task_result_still_falls_back_to_chat(self):
            plan = dict(PLAN, steps=[], need_confirm=False)
            with patch.object(chat, "AGENT_MODE", True), \
                    patch.object(chat.agent_core, "understand", AsyncMock(return_value=plan)), \
                    patch.object(chat.agent_core, "run_subagent", AsyncMock(return_value=("", None))):
                await self.group("帮我整理一下今天的笔记")
            self.model.assert_awaited_once()
            self.send_group.assert_awaited_once()
            self.distill.assert_not_awaited()

        async def test_unconfirmed_plan_does_not_replace_pending_task(self):
            earlier = {"uid": str(USER), "plan": dict(PLAN), "at": chat.time.time()}
            chat.pending_tasks[str(GROUP_A)] = earlier
            plan = dict(PLAN, brief="新方案", steps=["先整理", "再复核"], need_confirm=True)
            self.send.side_effect = NetworkError("synthetic timeout")
            with patch.object(chat, "AGENT_MODE", True), \
                    patch.object(chat.agent_core, "understand", AsyncMock(return_value=plan)):
                await self.group("帮我整理一下今天的笔记")
            self.send.assert_awaited_once()
            self.assertIs(chat.pending_tasks[str(GROUP_A)], earlier)
            self.model.assert_not_awaited()

        async def test_nonebot_finish_does_not_fallback_from_task(self):
            self.send.side_effect = FinishedException()
            plan = dict(PLAN, brief="整理答案", steps=[], need_confirm=False)
            with patch.object(chat, "AGENT_MODE", True), \
                    patch.object(chat.agent_core, "understand", AsyncMock(return_value=plan)), \
                    patch.object(chat.agent_core, "run_subagent", AsyncMock(return_value=("答案。", None))):
                with self.assertRaises(FinishedException):
                    await self.group("帮我整理一下今天的笔记")
            self.send.assert_awaited_once()
            self.send_group.assert_not_awaited()
            self.model.assert_not_awaited()
            self.distill.assert_not_awaited()

        async def test_reminder_date_and_saved_body_through_private_handler(self):
            await self.request_reminder("明天下午三点提醒我交作业")
            saved = reminder._load()
            self.assertEqual(len(saved), 1)
            self.assertEqual((saved[0]["at"], saved[0]["text"]), ("2026-11-24 15:00", "交作业"))
            scheduled = self.scheduler.add_job.call_args
            self.assertEqual(scheduled.kwargs["run_date"], datetime(2026, 11, 24, 15))
            self.assertEqual(scheduled.kwargs["args"][1], "交作业")
            self.assertEqual(reminder.parse_reminder("提醒我明天上午十点交作业")["text"], "交作业")
            self.assertEqual(reminder.parse_reminder("后天上午十点提醒我交作业")["at"], "2026-11-25 10:00")
            self.assertIsNone(reminder.parse_reminder("今天上午八点提醒我交作业"))

        async def test_unreadable_queue_preserved_through_registration_and_cancel(self):
            for data in (b'{"items": [', b'{"items": {}}', b'{"items":[{"text":"partial"}]}',
                         b'{"items":[{"id":"a","uid":"1","at":"bad date","text":"old"}]}'):
                for raw in ("明天下午三点提醒我交作业", "取消提醒"):
                    with self.subTest(data=data, raw=raw):
                        reminder.STORE.write_bytes(data)
                        reminder._load_and_register()
                        reply = await self.request_reminder(raw)
                        self.assertEqual(reminder.STORE.read_bytes(), data)
                        self.assertIn("读", reply)
                        self.scheduler.add_job.assert_not_called()
                        self.scheduler.remove_job.assert_not_called()

        async def request_reminder(self, raw):
            message = Message(raw)
            event = PrivateMessageEvent(time=1, self_id=90001, post_type="message",
                                       message_type="private", sub_type="friend", user_id=USER,
                                       message_id=504, message=message, original_message=message,
                                       raw_message=raw, font=0, sender={"nickname": "甲"})
            with patch.object(reminder.reminder_matcher, "finish", AsyncMock(side_effect=FinishedException)) as finish:
                with self.assertRaises(FinishedException):
                    await reminder.handle_reminder(event, {})
                return finish.await_args.args[0]

        def make_reminder(self, repeat=""):
            item = {"id": "abcd0001", "uid": str(USER), "at": "2026-11-23 09:00",
                    "text": "交作业", "repeat": repeat}
            reminder._save([item])
            return [item["uid"], item["text"], item["id"], repeat]

        async def test_reminder_retry_and_restart_recovery(self):
            args = self.make_reminder()
            self.private.side_effect = [ApiNotAvailable(), {"message_id": 5201}]
            Clock.current = datetime(2026, 11, 23, 9, 1)
            reminder._load_and_register()
            self.scheduler.add_job.assert_called_once()
            delivery = self.scheduler.add_job.call_args
            await delivery.args[0](*delivery.kwargs["args"])
            self.assertEqual(self.private.await_count, 2)
            self.assertEqual(self.private.await_args.kwargs["message"].data["text"], "交作业")
            self.close_loop.assert_called_once_with(str(USER), "交作业", "")
            self.assertEqual(reminder._load(), [])
            self.scheduler.add_job.reset_mock()
            reminder._load_and_register()
            self.scheduler.add_job.assert_not_called()
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 2)

        async def test_reminder_explicit_failure_retains_item(self):
            args = self.make_reminder()
            self.private.side_effect = ApiNotAvailable()
            with patch.object(reminder, "RETRY_MAX", 2):
                await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 2)
            self.assertEqual(len(reminder._load()), 1)
            self.close_loop.assert_not_called()
            self.private.side_effect = None
            reminder._load_and_register()
            self.assertTrue(self.scheduler.add_job.called)
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 3)
            self.assertEqual(reminder._load(), [])

        async def test_reminder_interrupted_send_is_not_replayed_after_restart(self):
            args = self.make_reminder()
            entered = asyncio.Event()

            async def send_without_ack(**kwargs):
                entered.set()
                await asyncio.Future()

            self.private.side_effect = send_without_ack
            delivery = asyncio.create_task(reminder._deliver(*args))
            await entered.wait()
            delivery.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await delivery
            reminder._load_and_register()
            self.scheduler.add_job.assert_not_called()
            await reminder._deliver(*args)
            self.private.assert_awaited_once()
            self.close_loop.assert_not_called()

        async def test_reminder_uncertain_cancellation_and_daily(self):
            args = self.make_reminder()
            self.private.side_effect = NetworkError("WebSocket timeout")
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 1)
            self.assertEqual(len(reminder._load()), 1)
            self.close_loop.assert_not_called()
            reminder._load_and_register()
            self.scheduler.add_job.assert_not_called()
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 1)
            await self.request_reminder("取消提醒")
            self.assertEqual(reminder._load(), [])
            self.scheduler.remove_job.assert_called_with("reminder_abcd0001")

            args = self.make_reminder("daily")
            reminder._load_and_register()
            self.assertEqual(self.scheduler.add_job.call_args.args[1], "cron")
            await reminder._deliver(*args)
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 2)
            self.close_loop.assert_not_called()
            Clock.current = datetime(2026, 11, 24, 9)
            self.private.side_effect = [ApiNotAvailable(), {"message_id": 5202}]
            await reminder._deliver(*args)
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 4)
            self.close_loop.assert_called_once_with(str(USER), "交作业", "daily")
            self.assertEqual(len(reminder._load()), 1)
            await self.request_reminder("取消提醒")
            await reminder._deliver(*args)
            self.assertEqual(self.private.await_count, 4)
            self.assertEqual(reminder._load(), [])

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RepairReplays)
    report = io.StringIO()
    result = unittest.TextTestRunner(stream=report, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(report.getvalue())
