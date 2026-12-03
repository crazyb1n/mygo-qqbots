# -*- coding: utf-8 -*-
"""黄瓜状态/追问 FAQ 单测（Phase 1，2026-10-28）。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plugins import cucumber  # noqa: E402


class CucumberFaqTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_file = Path(self.tmp.name) / "cucumber_data.json"
        self.patch = mock.patch.object(cucumber, "DATA_FILE", self.data_file)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_sign_in_records_reward_and_faq(self):
        reply = cucumber.sign_in("1104088329", "10001", "甲")
        self.assertIn("签到成功", reply)
        reward = cucumber._load()["users"]["1104088329:10001"]["last_sign_reward"]
        self.assertIn(reward, (1, 2, 3))
        faq = cucumber.faq("1104088329", "10001", "为什么我的这么少")
        self.assertIn("随机 1~3", faq)
        self.assertIn(str(reward), faq)
        self.assertIn("不是 bug", faq)

    def test_sign_rule_without_sign(self):
        faq = cucumber.faq("1104088329", "10002", "签到奖励怎么算")
        self.assertIn("随机 1~3", faq)
        self.assertIn("还没签到", faq)

    def test_feed_unknown_records_miss(self):
        cucumber.note_feed_miss("1104088329", "10003", "投喂黄瓜炒黄瓜", "乙")
        faq = cucumber.faq("1104088329", "10003", "为什么不加好感度")
        self.assertIn("黄瓜炒黄瓜", faq)
        self.assertIn("不在菜单", faq)
        self.assertIn("菜单", faq)

    def test_feed_success_records_and_faq(self):
        data = cucumber._load()
        u = cucumber._get_user(data, "1104088329", "10004")
        u["small"] = 5
        cucumber._save(data)
        reply = cucumber.feed("1104088329", "10004", "拍黄瓜", "丙")
        self.assertIn("好感度 +1", reply)
        faq = cucumber.faq("1104088329", "10004", "为什么不加好感度")
        self.assertIn("已经加过", faq)
        self.assertIn("拍黄瓜", faq)

    def test_feed_insufficient_records_reason(self):
        reply = cucumber.feed("1104088329", "10005", "拍黄瓜", "丁")
        self.assertIn("黄瓜不够", reply)
        faq = cucumber.faq("1104088329", "10005", "为什么不加好感度")
        self.assertIn("黄瓜不够", faq)

    def test_faq_does_not_hijack_plain_affection_query(self):
        self.assertIsNone(cucumber.faq("1104088329", "10006", "好感度"))


if __name__ == "__main__":
    unittest.main()
