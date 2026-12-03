# -*- coding: utf-8 -*-
"""未点名时的开口判断：解析必须保守（拿不准=不回），上下文拼装要带上当前消息。"""
import unittest

from src.plugins import proactive_gate as pg


class ParseDecisionTests(unittest.TestCase):
    def test_true_json(self):
        keep, reason = pg.parse_decision('{"reply": true, "reason": "在等她接"}')
        self.assertTrue(keep)
        self.assertEqual(reason, "在等她接")

    def test_false_json(self):
        keep, reason = pg.parse_decision('{"reply": false, "reason": "群友互聊"}')
        self.assertFalse(keep)
        self.assertEqual(reason, "群友互聊")

    def test_code_fence(self):
        keep, _ = pg.parse_decision('```json\n{"reply": true, "reason": "问她吉他"}\n```')
        self.assertTrue(keep)

    def test_boolean_string(self):
        self.assertTrue(pg.parse_decision('reply: "true"')[0])
        self.assertFalse(pg.parse_decision('reply: "false"')[0])

    def test_garbage_defaults_to_silence(self):
        for text in ("", "嗯", "我不知道", '{"reason": "x"}', '{"reply": "maybe"}'):
            keep, _ = pg.parse_decision(text)
            self.assertFalse(keep, text)

    def test_reason_truncated(self):
        _, reason = pg.parse_decision('{"reply": false, "reason": "' + "长" * 100 + '"}')
        self.assertLessEqual(len(reason), 40)


class BuildMessageTests(unittest.TestCase):
    def test_includes_current_message_and_context(self):
        text = pg.build_gate_user_message(
            user="皮埃尔早坂",
            raw="今天好冷",
            recent=[("A", "吃了吗"), ("B", "没吃")],
            summary="群友在聊天气",
            mode="proactive",
        )
        self.assertIn("皮埃尔早坂：今天好冷", text)
        self.assertIn("群友在聊天气", text)
        self.assertIn("A：吃了吗", text)
        self.assertIn("mode=proactive", text)

    def test_keeps_only_last_six_recent(self):
        recent = [(f"u{i}", f"m{i}") for i in range(10)]
        text = pg.build_gate_user_message(user="u", raw="r", recent=recent)
        self.assertNotIn("u0：m0", text)
        self.assertIn("u9：m9", text)

    def test_long_raw_truncated(self):
        text = pg.build_gate_user_message(user="u", raw="啊" * 500)
        self.assertLess(len(text), 400)


if __name__ == "__main__":
    unittest.main()
