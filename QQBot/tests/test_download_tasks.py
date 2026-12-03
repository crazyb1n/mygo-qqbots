import os
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import patch
import unittest

from src.download_tasks import Tasks, parse


class DownloadTasksTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.root = self.base / "Downloads"
        self.root.mkdir()
        self.file = self.root / "【法理学】课件.pdf"
        self.file.write_bytes(b"lecture")
        self.dst = self.root / "课程整理" / "法理学" / self.file.name
        self.db = sqlite3.connect(self.base / "state.sqlite3", isolation_level=None)
        self.addCleanup(self.db.close)
        self.worker = Tasks(self.db, self.root, "owner")
        self.seq = 0

    def send(self, raw):
        self.seq += 1
        return self.worker.execute(str(self.seq), parse(raw))

    def preview(self):
        self.send("按课程整理，先给我看")
        return self.worker.get()["token"]

    def test_list_preview_and_scope(self):
        secret = self.base / "outside.pdf"
        secret.write_bytes(b"other")
        (self.root / "recent.part").write_bytes(b"download")
        (self.root / "unclassified.pdf").write_bytes(b"unclassified")
        for _ in ["睦，找一下刚下载的文件", "找下载文件"]:
            listing = self.send(_)
            self.assertIn(self.file.name, listing)
            self.assertNotIn("outside", listing)
            self.assertNotIn("recent.part", listing)
        token = self.preview()
        self.assertNotIn("unclassified", str(self.worker.get(token)))
        self.assertTrue(self.file.exists())
        self.assertFalse(self.dst.parent.exists())
        self.assertIsNone(parse("好"))
        self.assertIsNone(parse("运行 powershell"))

    def test_natural_file_intent_and_recent_cutoff(self):
        for raw in ("把刚下载的民法讲义发我", "小睦，能帮我把刚下载的民法讲义发给我吗？"):
            self.assertEqual(parse(raw), ("send_recent", "民法 讲义", []))
        self.assertEqual(parse("发我一份民法讲义"), ("send_file", "民法 讲义", []))
        self.assertEqual(parse("第二份"), ("choose", "", [2]))
        self.assertIsNone(parse("不要把民法讲义发我"))
        self.assertIsNone(parse("发我一句晚安"))
        old = self.root / "【民法】第三讲_讲义.pdf"
        old.write_bytes(b"old lecture")
        os.utime(old, (1, 1))
        self.assertEqual(parse("把刚下载的文件发我"), ("send_recent", "", []))
        with patch("src.download_tasks.time.time_ns", return_value=old.stat().st_ctime_ns + 2 * 86400 * 10**9):
            self.assertIn("24 小时", self.worker.execute("old", parse("把刚下载的民法讲义发我"), self.base))
        reply = self.worker.execute("any", parse("发我一份民法讲义"), self.base)
        self.assertEqual(reply["upload_name"], old.name)
        self.db.execute("UPDATE file_searches SET expires=0")
        self.assertIn("处理过", self.worker.execute("any", parse("发我一份民法讲义"), self.base))

    def test_revision_and_owner_binding(self):
        token = self.preview()
        self.send("排除 " + token + " 1")
        revision = self.worker.get()["token"]
        self.assertNotEqual(token, revision)
        self.assertIn("没有找到", self.send("确认整理 " + token))
        other = Tasks(self.db, self.root, "different")
        self.assertIn("没有找到", other.execute("1", parse("确认整理 " + revision)))
        self.send("确认整理 " + revision)
        self.assertTrue(self.file.exists())

    def test_pick_scoped_immutable_list_with_two_equal_names(self):
        folder = self.root / "课程整理" / "民法"
        folder.mkdir(parents=True)
        other = folder / self.file.name
        other.write_bytes(b"another copy")
        preview = self.send("找文件 法理学")
        token = preview.splitlines()[0].split(" · ")[1]
        line = next(l for l in preview.splitlines() if "课程整理" in l)
        select = parse(f"取文件 {token} {line.split('.')[0]}")
        outsider = Tasks(self.db, self.root, "other")
        self.assertIn("失效", outsider.execute("x", select, self.base))
        self.assertEqual(self.worker.execute("y", select, self.base)["upload_name"], self.file.name)
        self.assertEqual((self.base / "payload").read_bytes(), b"another copy")
        self.db.execute("UPDATE file_searches SET expires=0 WHERE token=?", (token,))
        self.assertIn("失效", self.worker.execute("z", select, self.base))

    @unittest.skipUnless(os.name == "nt", "Windows no-replace rename")
    def test_move_duplicate_and_undo_collision_retry(self):
        token = self.preview()
        command = parse("确认整理 " + token)
        first = self.worker.execute("move-msg", command)
        self.assertEqual(self.worker.execute("move-msg", command), first)
        self.assertEqual(self.dst.read_bytes(), b"lecture")
        self.file.write_bytes(b"new")
        self.send("撤回整理 " + token)
        self.assertEqual(self.file.read_bytes(), b"new")
        self.assertTrue(self.dst.exists())
        self.file.unlink()
        self.send("撤回整理 " + token)
        self.assertEqual(self.file.read_bytes(), b"lecture")
        self.assertFalse(self.dst.exists())
        self.worker.execute("move-msg", command)
        self.assertTrue(self.file.exists())

    @unittest.skipUnless(os.name == "nt", "Windows no-replace rename")
    def test_pause_between_files_and_crash_after_rename(self):
        second = self.root / "民法笔记.docx"
        second.write_bytes(b"notes")
        token = self.preview()
        _, run = self.worker.request("confirm", parse("确认整理 " + token))
        self.worker.step(*run)   # 文件意图已提交
        row = self.worker.get()["rows"][0]
        src, dest = self.worker.paths(row, create=True)
        src.rename(dest)        # 模拟 rename 成功后工作进程终止
        restarted = Tasks(self.db, self.root, "owner")
        restarted.step(*run)
        self.send("停一下，告诉我已经动了哪些")
        self.assertFalse(restarted.step(*run))
        self.assertEqual([r["state"] for r in restarted.get()["rows"]], ["moved", "pending"])
        self.worker.execute("confirm", parse("确认整理 " + token))
        self.assertEqual(restarted.get()["phase"], "paused")
        self.send("撤回整理 " + token)
        self.assertTrue(src.exists())
        self.assertFalse(dest.exists())

    def test_refined_snapshot_order_ties_and_changes(self):
        for name in ("第一讲.pdf", "第二讲.PDF", "第三讲.docx"):
            path = self.root / name
            path.write_bytes(name.encode())
            os.utime(path, (300, 300))
        menu = self.worker.execute("list", parse("找文件 讲"), interactive=True)
        def follow(event, text, token):
            return self.worker.execute(event, parse(text), self.base, token)
        pdf = follow("filter", "只看 PDF", menu["choices"])
        self.assertEqual(pdf["expires"], menu["expires"])
        self.assertNotIn("第三讲", pdf["text"])
        extra = self.root / "第四讲.pdf"
        extra.write_bytes(b"outside snapshot")
        ambiguous = follow("latest", "把最新的那份发我", pdf["choices"])
        self.assertIn("并列最新", ambiguous["text"])
        self.assertNotIn(extra.name, ambiguous["text"])
        self.assertFalse((self.base / "payload").exists())
        selected = follow("narrow", "只看名字里带第二讲的", ambiguous["choices"])
        self.assertIn("第二讲.PDF", selected["text"])
        self.assertFalse((self.base / "payload").exists())
        (self.root / "第二讲.PDF").write_bytes(b"replacement")
        self.assertIn("变化", follow("pick", "把最新的那份发我", selected["choices"]))
        self.assertFalse((self.base / "payload").exists())
        self.db.execute("UPDATE file_searches SET expires=0")
        self.assertIn("过期", follow("expired", "只看 PDF", pdf["choices"]))

    def test_changed_file_and_existing_destination_are_skipped(self):
        token = self.preview()
        self.file.write_bytes(b"changed")
        self.assertIn("跳过", self.send("确认整理 " + token))
        token = self.preview()
        self.dst.parent.mkdir(exist_ok=True, parents=True)
        self.dst.write_bytes(b"occupied")
        self.assertIn("跳过", self.send("确认整理 " + token))
        self.assertEqual(self.dst.read_bytes(), b"occupied")
        self.assertEqual(self.file.read_bytes(), b"changed")

    def test_cancelled_preview_and_duplicate_delivery(self):
        self.worker.execute("preview-msg", parse("整理下载目录"))
        token = self.worker.get()["token"]
        self.send("停一下")
        self.worker.execute("preview-msg", parse("整理下载目录"))
        self.send("确认整理 " + token)
        self.assertEqual(self.worker.get()["phase"], "cancelled")
        self.assertTrue(self.file.exists())
