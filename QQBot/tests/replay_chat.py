"""Conversation replays invoked by tools/smoke_plugins.py in the offline sandbox.

两段：
1. 原有的语音/猜大小/长消息回放（防止本轮改动碰坏它们）；
2. 经验按群隔离的端到端回放（2026-11-23 第一批）：甲群教一句、乙群问同一件事，
   检查真正交给模型的提示里有没有串群；再从任务编排入口走一遍，
   确认 agent_core.distill 拿到的是原任务的来源群。
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from nonebot.adapters.onebot.v11 import GroupMessageEvent, Message, MessageSegment
from src.plugins import live2d_emotion

GROUP_A = 80001
GROUP_B = 80002
HINT_PREFIX = "【你记得的关于这个群的事"
MEMORY_TEXT = "本群读书会在周五"


def group_event(text, message_id, *segments, group_id=GROUP_A):
    message = Message([*segments, MessageSegment.text(text)])
    return GroupMessageEvent(
        time=1, self_id=90001, post_type="message", message_type="group",
        sub_type="normal", user_id=70002, group_id=group_id, message_id=message_id,
        message=message, original_message=message, raw_message=str(message),
        font=0, sender={"nickname": "甲"},
    )


def hint_blocks(messages):
    return [m["content"] for m in messages
            if m.get("role") == "system" and str(m.get("content", "")).startswith(HINT_PREFIX)]


async def replay(chat):
    long_text = "从河边走回学校，路上一直在下雨。" * 8 + "明天要带哪把伞？"
    response = SimpleNamespace(usage=None, choices=[SimpleNamespace(
        message=SimpleNamespace(content="带蓝伞。"))])
    model = AsyncMock(return_value=response)
    send_group = AsyncMock(return_value={"message_id": 5001})
    bot = SimpleNamespace(send_group_msg=send_group, send_private_msg=AsyncMock())
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        stack.enter_context(patch.object(chat.cucumber, "DATA_FILE", Path(tmp) / "game.json"))
        stack.enter_context(patch.object(chat, "MORTIS_TRIGGER_RATE", 0))
        stack.enter_context(patch.object(chat.agent_core, "understand", AsyncMock(return_value=None)))
        stack.enter_context(patch.object(chat, "ENABLE_TTS", False))
        stack.enter_context(patch.object(live2d_emotion, "shot_for_reply", new=AsyncMock(return_value=None)))
        stack.enter_context(patch.object(chat, "_cs_module", return_value=None))
        stack.enter_context(patch.object(chat, "_tarot_deck", return_value=None))
        stack.enter_context(patch.object(chat.client.chat.completions, "create", model))
        voice = stack.enter_context(patch.object(chat, "_send_voice", new_callable=AsyncMock))
        matcher_send = stack.enter_context(patch.object(chat.chat_matcher, "send", new_callable=AsyncMock))
        matcher_send.return_value = {"message_id": 5002}

        await chat.handle_group_message(bot=bot, event=group_event("语音说 今天签到了吗", 10), state={})
        voice.assert_not_awaited()
        event = group_event("小睦，语音说 今天签到了吗", 1)
        await chat.handle_group_message(bot=bot, event=event, state={})
        voice.assert_awaited_once_with(bot, event, "今天签到了吗", explicit=True)
        send_group.assert_not_awaited()
        matcher_send.assert_not_awaited()
        model.assert_not_awaited()

        chat.cucumber.sign_in("80001", "70002", "甲")
        await chat.handle_group_message(bot=bot, event=group_event("小睦，猜大小 1", 2), state={})
        send_group.assert_awaited_once()
        assert "骰子已摇好" in str(send_group.await_args.kwargs["message"])
        answer = group_event("大", 3, MessageSegment.reply(5001))
        await chat.handle_group_message(bot=bot, event=answer, state={})
        matcher_send.assert_awaited_once()
        assert "骰子：" in str(matcher_send.await_args.args[0])
        balance = chat.cucumber._load()["users"]["80001:70002"]["small"]
        await chat.handle_group_message(bot=bot, event=answer, state={})
        assert matcher_send.await_count == 2
        assert "还没开始" in str(matcher_send.await_args.args[0])
        assert chat.cucumber._load()["users"]["80001:70002"]["small"] == balance
        model.assert_not_awaited()

        event = group_event(long_text, 4, MessageSegment.at(90001))
        await chat.handle_group_message(bot=bot, event=event, state={})
        model.assert_awaited_once()
        assert model.await_args.kwargs["messages"][-1]["content"] == "【正在回这条】甲：" + long_text
        assert send_group.await_count == 2
        assert "带蓝伞" in str(send_group.await_args.kwargs["message"])

        private = SimpleNamespace(user_id=70002, sender=event.sender, get_plaintext=lambda: long_text)
        await chat.handle_private_message(bot=bot, event=private, state={})
        assert model.await_count == 2
        assert model.await_args.kwargs["messages"][-1] == {"role": "user", "content": "甲：" + long_text}
        bot.send_private_msg.assert_awaited_once()
        for key in ("80001:mutsumi", "private:70002:mutsumi"):
            latest_user = next(item for item in reversed(chat.contexts[key]) if item["role"] == "user")
            assert latest_user["content"] == "甲：" + long_text[:80]

        await replay_experience_isolation(chat, bot, model, matcher_send, tmp)


async def replay_experience_isolation(chat, bot, model, matcher_send, tmp):
    """甲群教的记忆不会进乙群提示；任务沉淀带回来源群。"""
    experience = chat.experience
    # 全程只写临时目录，不碰实例里的 experience/*.json
    experience._reset(str(Path(tmp) / "experience"))
    try:
        await _experience_isolation(chat, bot, model, matcher_send)
    finally:
        experience._reset()


async def _experience_isolation(chat, bot, model, matcher_send):
    experience = chat.experience
    scope_a = experience.group_scope(GROUP_A)
    scope_b = experience.group_scope(GROUP_B)

    # ① 甲群用「记住」命令教一句（走 handle_group_message 的命令入口）
    before = matcher_send.await_count
    await chat.handle_group_message(
        bot=bot,
        event=group_event(f"记住 {MEMORY_TEXT}", 11, MessageSegment.at(90001)),
        state={},
    )
    assert matcher_send.await_count == before + 1, "记住命令没有回话"
    stored = [it for it in experience._load("L2") if it.get("text") == MEMORY_TEXT]
    assert len(stored) == 1, f"记住命令写入异常: {stored}"
    assert stored[0].get("scope") == scope_a, f"写入来源不对: {stored[0]}"

    # ② 乙群问同一件事：交给模型的提示里不能出现甲群那条
    model.reset_mock()
    await chat.handle_group_message(
        bot=bot,
        event=group_event(f"{MEMORY_TEXT}吗？", 12, MessageSegment.at(90001), group_id=GROUP_B),
        state={},
    )
    assert model.await_count == 1, "乙群那条没有走到模型"
    prompts_b = hint_blocks(model.await_args.kwargs["messages"])
    assert not any(MEMORY_TEXT in block for block in prompts_b), f"乙群拿到了甲群记忆: {prompts_b}"

    # ③ 甲群问同一件事：提示里必须有
    model.reset_mock()
    await chat.handle_group_message(
        bot=bot,
        event=group_event(f"{MEMORY_TEXT}吗？", 13, MessageSegment.at(90001), group_id=GROUP_A),
        state={},
    )
    assert model.await_count == 1, "甲群那条没有走到模型"
    prompts_a = hint_blocks(model.await_args.kwargs["messages"])
    assert any(MEMORY_TEXT in block for block in prompts_a), f"甲群取不回自己的记忆: {prompts_a}"

    # ④ 任务编排入口：经验检索与沉淀都必须带原任务的来源群
    seen_hints, seen_scopes = [], []

    async def fake_understand(raw, user_name, ctx_lines=None, exp_hint=""):
        seen_hints.append(exp_hint)
        return {"need": "查一下读书会时间", "brief": "查读书会", "agent": "writer",
                "steps": ["查一下"], "need_confirm": False}

    async def fake_distill(need, result, **kwargs):
        seen_scopes.append(kwargs.get("scope"))
        return None

    with patch.object(chat.agent_core, "understand", fake_understand), \
            patch.object(chat.agent_core, "run_subagent",
                         AsyncMock(return_value=("读书会周五，别迟到。", None))), \
            patch.object(chat.agent_core, "distill", fake_distill):
        chat._distill_last.pop(str(GROUP_A), None)
        await chat.handle_group_message(
            bot=bot,
            event=group_event(f"帮我查一下{MEMORY_TEXT}的事", 14, MessageSegment.at(90001),
                              group_id=GROUP_A),
            state={},
        )
    assert seen_hints and any(MEMORY_TEXT in hint for hint in seen_hints), \
        f"任务规划没有读到本群记忆: {seen_hints}"
    assert seen_scopes == [scope_a], f"沉淀来源不对: {seen_scopes}"

    with patch.object(chat.agent_core, "understand", fake_understand), \
            patch.object(chat.agent_core, "run_subagent",
                         AsyncMock(return_value=("随便答一句。", None))), \
            patch.object(chat.agent_core, "distill", fake_distill):
        chat._distill_last.pop(str(GROUP_B), None)
        await chat.handle_group_message(
            bot=bot,
            event=group_event(f"帮我查一下{MEMORY_TEXT}的事", 15, MessageSegment.at(90001),
                              group_id=GROUP_B),
            state={},
        )
    assert seen_scopes[-1] == scope_b, f"乙群沉淀来源不对: {seen_scopes}"
    assert not any(MEMORY_TEXT in hint for hint in seen_hints[1:]), \
        f"乙群的任务规划读到了甲群记忆: {seen_hints}"

    # 实际运行两条“记住”路径；写不进去时只发一条明确的失败回复。
    for actions_enabled in (True, False):
        with patch.object(chat, "ACTION_PROTOCOL_ENABLED", actions_enabled):
            event = group_event("记住 篮球训练改到周日", 16, MessageSegment.at(90001), group_id=GROUP_B)
            for failure, expected in (
                (patch.dict(experience.GLOBAL_CAPS, L2=len(experience._load("L2"))), "放满了"),
                (patch.object(experience, "atomic_write_json",
                              side_effect=experience.JsonStoreError("写入失败")), "没存好"),
            ):
                before = matcher_send.await_count
                with failure:
                    await chat.handle_group_message(bot=bot, event=event, state={})
                assert matcher_send.await_count == before + 1
                assert expected in str(matcher_send.await_args.args[0])
                experience._reset(experience.BASE_DIR)
                assert experience.retrieve("篮球训练", scope=scope_b) == []
