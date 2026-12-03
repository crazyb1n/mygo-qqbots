# -*- coding: utf-8 -*-
"""离线单测：丛雨丸 /抽卡 接力判定（chat_logic.qy_cmd_word）。

背景（2026-10-27 用户需求）：小团伙等群里，用养成 bot 的正确方式是
@丛雨丸 + "/抽卡"；群友让若叶睦“抽卡”时，她要替群友发这条命令。
"""
import unittest

from src.plugins.chat_logic import qy_cmd_word


class QyCmdWordTest(unittest.TestCase):
    def test_addressed_word_triggers(self):
        for text in ("抽卡", "睦，抽卡", "单抽", "十连", "抽一发"):
            with self.subTest(text=text):
                self.assertEqual(qy_cmd_word(text, addressed=True), "/抽卡")

    def test_explicit_request_without_address(self):
        for text in ("帮我抽卡", "给我抽个卡", "来一发", "替你抽一下", "赶紧抽卡", "抽个卡"):
            with self.subTest(text=text):
                self.assertEqual(qy_cmd_word(text), "/抽卡")

    def test_plain_discussion_misses(self):
        for text in (
            "抽卡？这玩意儿蒋某不懂",
            "你那抽卡抽得一脸苦相",
            "抽卡系统好坑",
            "这次抽卡好非",
            "抽卡快乐",
        ):
            with self.subTest(text=text):
                self.assertIsNone(qy_cmd_word(text))

    def test_already_a_bot_command_not_relayed(self):
        # 群友自己 @ 丛雨丸 发的 /抽卡 不该再被睦转发一次
        self.assertIsNone(qy_cmd_word("/抽卡", addressed=False))

    def test_no_word_misses(self):
        self.assertIsNone(qy_cmd_word("在吗", addressed=True))
        self.assertIsNone(qy_cmd_word("帮我看看这个", addressed=True))


if __name__ == "__main__":
    unittest.main()
