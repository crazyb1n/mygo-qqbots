# -*- coding: utf-8 -*-
"""动作协议纯函数单测（Phase 1，2026-10-28）。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plugins.action_protocol import parse_action  # noqa: E402


class VoiceActionTest(unittest.TestCase):
    def test_explicit_language_with_text(self):
        cases = [
            ("用英语说 你好", "en", "你好"),
            ("英语说 hello", "en", "hello"),
            ("用日语说 こんにちは", "ja", "こんにちは"),
            ("用中文说 hello", "zh", "hello"),
            ("拿英文讲 这句话", "en", "这句话"),
        ]
        for raw, lang, body in cases:
            with self.subTest(raw=raw):
                a = parse_action(raw, addressed=True)
                self.assertEqual(a.kind, "voice")
                self.assertEqual(a.lang, lang)
                self.assertEqual(a.text, body)

    def test_language_only_generates(self):
        for raw, lang in (
            ("来句中文的", "zh"),
            ("发个英语语音", "en"),
            ("说句日语", "ja"),
            ("来条英文语音", "en"),
        ):
            with self.subTest(raw=raw):
                a = parse_action(raw, addressed=True)
                self.assertEqual(a.kind, "voice")
                self.assertEqual(a.lang, lang)
                self.assertEqual(a.text, "")

    def test_voice_body_truncated(self):
        a = parse_action("用英语说 " + "a" * 600, addressed=True)
        self.assertEqual(len(a.text), 400)


class SearchActionTest(unittest.TestCase):
    def test_search_variants(self):
        cases = [
            ("搜一下 幽灵", "幽灵"),
            ("帮我查一下 青木阳菜", "青木阳菜"),
            ("搜幽灵", "幽灵"),
            ("搜索 母鸡卡", "母鸡卡"),
        ]
        for raw, query in cases:
            with self.subTest(raw=raw):
                a = parse_action(raw, addressed=True)
                self.assertEqual(a.kind, "search")
                self.assertEqual(a.query, query)

    def test_search_does_not_hijack_sogou_or_bare(self):
        self.assertIsNone(parse_action("搜狗", addressed=True))
        self.assertIsNone(parse_action("查一下", addressed=True))
        self.assertIsNone(parse_action("搜索", addressed=True))


class StickerRememberNoneTest(unittest.TestCase):
    def test_sticker(self):
        for raw in ("发个表情", "给我来个表情", "来一个经典表情", "发个表情包"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_action(raw, addressed=True).kind, "sticker")

    def test_remember(self):
        a = parse_action("记住 我不吃香菜", addressed=True)
        self.assertEqual(a.kind, "remember")
        self.assertEqual(a.text, "我不吃香菜")
        self.assertIsNone(parse_action("记住", addressed=True))

    def test_none(self):
        for raw in ("别回", "不用回", "安静"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_action(raw, addressed=True).kind, "none")


class PriorityAndGuardsTest(unittest.TestCase):
    def test_not_addressed_returns_none(self):
        for raw in ("用英语说 你好", "搜幽灵", "发个表情", "记住 我不吃香菜"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_action(raw, addressed=False))

    def test_hard_commands_not_hijacked(self):
        for raw in (
            "点歌 春日影", "签到", "投喂黄瓜", "使用说明", "猜大小 5",
            "今日邦娃", "抽卡", "菜单", "好感度", "双bot对话",
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_action(raw, addressed=True))

    def test_priority_voice_over_remember_like_text(self):
        a = parse_action("用英语说 记住 你好", addressed=True)
        self.assertEqual(a.kind, "voice")
        self.assertEqual(a.text, "记住 你好")


if __name__ == "__main__":
    unittest.main()
