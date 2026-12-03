# -*- coding: utf-8 -*-
"""AI 味硬拦截：元对话/客服腔/免责声明按句切掉，正常台词必须原样保留。"""
import unittest

from src.plugins import ai_flavor


class FilterReplyTests(unittest.TestCase):
    def test_drops_meta_clause_keeps_normal_prefix(self):
        clean, hits = ai_flavor.filter_reply("……打乱了。那我不接。")
        self.assertEqual(clean, "……打乱了。")
        self.assertIn("我不接", hits)

    def test_drops_whole_meta_question(self):
        clean, hits = ai_flavor.filter_reply("你想我说什么。")
        self.assertEqual(clean, "")
        self.assertTrue(hits)

    def test_drops_service_tone(self):
        for text in ("作为AI，我不能提供这个。", "请问有什么可以帮你的吗。",
                     "希望可以帮到你。"):
            clean, hits = ai_flavor.filter_reply(text)
            self.assertEqual(clean, "", text)
            self.assertTrue(hits, text)

    def test_keeps_natural_lines_untouched(self):
        for text in ("……原神？\n只是变冷了吧。", "……嗯。\n陪着就行。", "火锅。", "我不敢乱下结论。",
                     "我不能帮你作弊。", "我不接陌生电话。", "这事我不确定。"):
            clean, hits = ai_flavor.filter_reply(text)
            self.assertEqual(clean, text)
            self.assertEqual(hits, [])

    def test_mixed_bubbles(self):
        clean, hits = ai_flavor.filter_reply("……加一。\n你想让我也接这句？")
        self.assertEqual(clean, "……加一。")
        self.assertEqual(len(hits), 1)

    def test_has_ai_flavor(self):
        self.assertTrue(ai_flavor.has_ai_flavor("这句我不接"))
        self.assertFalse(ai_flavor.has_ai_flavor("……不加。"))


if __name__ == "__main__":
    unittest.main()
