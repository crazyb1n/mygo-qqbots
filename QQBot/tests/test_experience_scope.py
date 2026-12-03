"""按群隔离经验库（2026-11-23 第一批）的离线回归。

全部在临时目录里跑，只用虚构群号（如 910001 / 910002），不碰线上 experience/。
聊天与任务入口的端到端验证在 tests/replay_chat.py 里（由 tools/smoke_plugins.py 调起，
那份回放用的是真实 chat 插件与提示词组装）。
"""
import asyncio
import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# 离线用例：必须在导入插件前给占位密钥，避免读到真实 .env（也避免联网）
os.environ.setdefault("DEEPSEEK_API_KEY", "offline-placeholder")
os.environ.setdefault("DEEPSEEK_BASE_URL", "https://offline.invalid/v1")

from src.plugins import agent_core, experience

GROUP_A = "910001"
GROUP_B = "910002"


class ExperienceScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        experience._reset(self.tmp.name)
        # 播种：写入种子后清缓存，保证用例从干净状态开始
        experience._seed()
        experience._reset(self.tmp.name)

    def tearDown(self):
        experience._reset()
        self.tmp.cleanup()

    # ---------- 基本隔离 ----------

    def test_hits_batch_preserves_external_edits_and_immediate_learning(self):
        scope = experience.group_scope(GROUP_A)
        experience.learn("L2", "集合在西门", tags=["西门"], scope=scope)
        path = Path(experience.FILES["L2"])
        with mock.patch.object(experience, "atomic_write_json", wraps=experience.atomic_write_json) as write:
            for _ in range(10):
                experience.retrieve("西门", scope=scope)
            write.assert_not_called()
            items = json.loads(path.read_text("utf-8"))
            items.append({"text": "新增记录", "scope": scope, "tags": [], "hits": 0})
            path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
            experience.flush_hits()
            write.assert_called_once()
            experience.retrieve("西门", scope=scope)
            experience.learn("L2", "下次走东门", scope=scope)
            self.assertEqual(write.call_count, 2)
        items = {row["text"]: row for row in json.loads(path.read_text("utf-8"))}
        self.assertEqual(items["集合在西门"]["hits"], 11)
        self.assertIn("新增记录", items)
        self.assertIn("下次走东门", items)

    def test_group_a_memory_never_reaches_group_b(self):
        self.assertTrue(experience.learn(
            "L2", "本群读书会在周五", tags=["读书会"],
            scope=experience.group_scope(GROUP_A)))
        self.assertEqual(
            experience.retrieve("读书会", scope=experience.group_scope(GROUP_A)),
            ["本群读书会在周五"])
        self.assertEqual(experience.retrieve("读书会", scope=experience.group_scope(GROUP_B)), [])
        self.assertEqual(experience.render_hint("读书会", scope=experience.group_scope(GROUP_B)), "")

    def test_two_groups_can_store_the_same_wording(self):
        self.assertTrue(experience.learn(
            "L2", "本群读书会在周五", tags=["读书会"], scope=experience.group_scope(GROUP_A)))
        self.assertTrue(experience.learn(
            "L2", "本群读书会在周五", tags=["读书会"], scope=experience.group_scope(GROUP_B)))
        items = [it for it in experience._load("L2") if it.get("text") == "本群读书会在周五"]
        self.assertEqual(len(items), 2)
        self.assertEqual(
            sorted(experience._item_scope(it) for it in items),
            sorted([experience.group_scope(GROUP_A), experience.group_scope(GROUP_B)]))

    def test_dedup_only_inside_the_same_scope(self):
        experience.learn("L2", "甲群约定周五", tags=["约定"], scope=experience.group_scope(GROUP_A))
        # 同一句再教一遍（同来源）→ 视为重复，hits 强化，不新增
        self.assertFalse(experience.learn(
            "L2", "甲群约定周五", tags=["约定"], scope=experience.group_scope(GROUP_A)))
        # 乙群说同一句 → 不相同来源，必须真的存进去
        self.assertTrue(experience.learn(
            "L2", "甲群约定周五", tags=["约定"], scope=experience.group_scope(GROUP_B)))

    def test_group_b_overflow_never_evicts_group_a_records(self):
        with mock.patch.dict(experience.CAPS, {"L2": 2}):
            experience.learn("L2", "甲群关键记忆", tags=["关键"], scope=experience.group_scope(GROUP_A))
            for i in range(5):
                experience.learn("L2", f"乙群新条目{i}", tags=["乙群"],
                                 scope=experience.group_scope(GROUP_B))
        kept_a = [it for it in experience._load("L2")
                  if experience._item_scope(it) == experience.group_scope(GROUP_A)]
        kept_b = [it for it in experience._load("L2")
                  if experience._item_scope(it) == experience.group_scope(GROUP_B)]
        self.assertEqual([it["text"] for it in kept_a], ["甲群关键记忆"])
        self.assertEqual(len(kept_b), 2)
        self.assertIn("甲群关键记忆",
                      experience.retrieve("关键记忆", scope=experience.group_scope(GROUP_A)))

    def test_private_and_group_scopes_do_not_mix(self):
        experience.learn("L2", "私聊里的秘密", tags=["秘密"],
                         scope=experience.private_scope("70001"))
        self.assertEqual(experience.retrieve("秘密", scope=experience.private_scope("70001")),
                         ["私聊里的秘密"])
        self.assertEqual(experience.retrieve("秘密", scope=experience.group_scope(GROUP_A)), [])
        self.assertEqual(experience.retrieve("秘密", scope=experience.private_scope("70002")), [])

    def test_global_limit_protects_all_other_sources_after_reload(self):
        path = Path(experience.FILES["L2"])
        # 正式上限，填充分到不同虚构群，每群不超过自己的配额。
        full = [{"text": "甲群唯一记忆", "scope": "group:A", "at": 0},
                {"text": "来源待确认"}, {"text": "公共常识", "scope": "shared"}]
        for i in range(experience.GLOBAL_CAPS["L2"] - len(full)):
            full.append({"text": f"背景{i:04}", "scope": f"group:{10000 + i // 80}", "hits": 100000})
        for hits in (0, 100000):
            with self.subTest(hits=hits):
                for item in full[:3]:
                    item["hits"] = hits
                path.write_text(json.dumps(full), encoding="utf-8")
                experience._reset(self.tmp.name)
                with self.assertRaises(experience.MemoryCapacityError):
                    experience.learn("L2", "乙群新约定", scope="group:B")
                experience._reset(self.tmp.name)
                self.assertEqual(experience._load("L2"), full)

    def test_full_group_can_replace_only_its_own_entry_in_full_layer(self):
        with mock.patch.dict(experience.CAPS, L3=1), mock.patch.dict(experience.GLOBAL_CAPS, L3=2):
            experience.learn("L3", "长期保存", scope="group:A")
            experience.learn("L3", "过期安排", scope="group:B")
            self.assertTrue(experience.learn("L3", "新的安排", scope="group:B"))
        experience._reset(self.tmp.name)
        self.assertEqual([it["text"] for it in experience._load("L3")], ["长期保存", "新的安排"])

    def test_failed_commit_keeps_previous_cache_and_disk(self):
        experience.learn("L3", "第一条", scope="group:A")
        with mock.patch.dict(experience.CAPS, L3=1), mock.patch.object(
                experience, "atomic_write_json", side_effect=experience.JsonStoreError("写入失败")):
            with self.assertRaises(experience.JsonStoreError):
                experience.learn("L3", "第二条", scope="group:A")
            self.assertEqual([it["text"] for it in experience._load("L3")], ["第一条"])
        experience._reset(self.tmp.name)
        self.assertEqual([it["text"] for it in experience._load("L3")], ["第一条"])

    def test_old_seed_labels_are_corrected_on_load_and_by_migration(self):
        from tools import migrate_experience_scope as migration

        path = Path(experience.FILES["L2"])
        old = [dict(item, scope="shared") for item in experience.SEED_L2]
        group_owned = dict(old[0], scope="group:A")
        manual = {"text": "人工共享规则", "scope": "shared"}
        legacy = {"text": "群号待核实"}
        old.extend([group_owned, manual, legacy])
        path.write_text(json.dumps(old), encoding="utf-8")
        before = path.read_bytes()
        experience._reset(self.tmp.name)
        normalized = experience._load("L2")
        self.assertEqual([it for it in normalized[:8] if it.get("scope")], [
            next(it for it in old[:8] if "黄瓜农场" in it["text"])])
        self.assertEqual(normalized[8:], [group_owned, manual, legacy])
        for item in normalized[:8]:
            hint = experience.render_hint(item["tags"][0], scope="group:B")
            self.assertEqual(item["text"] in hint, item.get("scope") == "shared")
        path.write_bytes(before)
        with mock.patch.object(migration, "FILES", {"L2": path, "L3": Path(experience.FILES["L3"])}):
            self.assertEqual(migration.main(["--dry-run"]), 0)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(migration.main([]), 0)
            migrated = json.loads(path.read_bytes())
            self.assertEqual(migrated, normalized)
            backups = list(path.parent.glob("group.json.bak.*_scope"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), before)
            self.assertEqual(migration.main([]), 0)
            self.assertEqual(list(path.parent.glob("group.json.bak.*_scope")), backups)

    # ---------- 兼容旧数据 ----------

    def test_legacy_entries_without_scope_survive_but_are_not_injected(self):
        legacy = [
            {"text": "旧无来源群情报读书会", "tags": ["读书会"], "about": "", "hits": 3},
            {"text": "旧无来源任务经验", "tags": ["任务"], "about": ""},
        ]
        Path(experience.FILES["L2"]).write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
        Path(experience.FILES["L3"]).write_text(
            json.dumps([legacy[1]], ensure_ascii=False), encoding="utf-8")
        experience._reset(self.tmp.name)
        for scope in (experience.group_scope(GROUP_A), experience.group_scope(GROUP_B)):
            self.assertEqual(experience.retrieve("读书会", scope=scope), [])
            self.assertEqual(experience.retrieve("任务", scope=scope), [])
        # 写一条新记录后旧条目仍然在文件里
        experience.learn("L2", "新的甲群记忆读书会", tags=["读书会"],
                         scope=experience.group_scope(GROUP_A))
        raw = json.loads(Path(experience.FILES["L2"]).read_text(encoding="utf-8"))
        self.assertTrue(any(it.get("text") == "旧无来源群情报读书会" for it in raw))
        self.assertTrue(any(it.get("text") == "新的甲群记忆读书会" for it in raw))

    def test_scenarios_layer_and_shared_entries_stay_public(self):
        experience.learn("L1", "被夸时只回一句", tags=["被夸"])
        self.assertEqual(experience.retrieve("被夸一下", layers=("L1",),
                                             scope=experience.group_scope(GROUP_B)),
                         ["被夸时只回一句"])
        experience.learn("L2", "全群通用的暗号说法", tags=["暗号"], scope=experience.SHARED)
        self.assertEqual(experience.retrieve("暗号", layers=("L2",),
                                             scope=experience.group_scope(GROUP_B)),
                         ["全群通用的暗号说法"])
        # 播种的群梗（代码里写死的公共知识）标 shared，仍然对所有群可见
        seeded = [it for it in experience._load("L2")
                  if experience._item_scope(it) == experience.SHARED]
        self.assertTrue(seeded, "播种条目应当标 shared")

    # ---------- 重启后仍然隔离 ----------

    def test_isolation_survives_reload(self):
        experience.learn("L2", "甲的约定读书会", tags=["读书会"],
                         scope=experience.group_scope(GROUP_A))
        experience.learn("L2", "乙的约定读书会", tags=["读书会"],
                         scope=experience.group_scope(GROUP_B))
        experience._reset(self.tmp.name)          # 模拟重启：缓存清空，从磁盘重载
        self.assertEqual(experience.retrieve("读书会", scope=experience.group_scope(GROUP_A)),
                         ["甲的约定读书会"])
        self.assertEqual(experience.retrieve("读书会", scope=experience.group_scope(GROUP_B)),
                         ["乙的约定读书会"])

    def test_note_for_is_scoped_too(self):
        experience.learn("L2", "甲群里小明的外号", tags=["外号"], about="70001",
                         scope=experience.group_scope(GROUP_A))
        self.assertEqual(experience.note_for("70001", scope=experience.group_scope(GROUP_A)),
                         "甲群里小明的外号")
        self.assertEqual(experience.note_for("70001", scope=experience.group_scope(GROUP_B)), "")

    def test_counts_can_be_scoped(self):
        before_a = experience.counts(experience.group_scope(GROUP_A))["L2"]
        before_b = experience.counts(experience.group_scope(GROUP_B))["L2"]
        experience.learn("L2", "甲群一条", tags=["甲"], scope=experience.group_scope(GROUP_A))
        self.assertEqual(experience.counts(experience.group_scope(GROUP_A))["L2"], before_a + 1)
        self.assertEqual(experience.counts(experience.group_scope(GROUP_B))["L2"], before_b)
        # 无 scope 的总数是文件真实条数（含无来源的旧条目）
        self.assertGreaterEqual(experience.counts()["L2"], before_a + 1)


class DistillScopeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        experience._reset(self.tmp.name)
        experience._seed()
        experience._reset(self.tmp.name)

    def tearDown(self):
        experience._reset()
        self.tmp.cleanup()

    def _patch_layer(self, layer):
        payload = json.dumps({"layer": layer, "text": "秘密任务方法"})
        response = types.SimpleNamespace(
            usage=None,
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=payload))])
        return mock.patch.object(agent_core.client.chat.completions, "create",
                                 mock.AsyncMock(return_value=response))

    def test_l2_and_l3_results_stay_in_the_source_group(self):
        for layer in ("L2", "L3"):
            with self.subTest(layer=layer):
                with self._patch_layer(layer):
                    written = asyncio.run(agent_core.distill(
                        "帮我想个办法", "先这样再那样",
                        scope=experience.group_scope(GROUP_A)))
                self.assertEqual(written, layer)
                self.assertEqual(
                    experience.retrieve("秘密", layers=(layer,),
                                        scope=experience.group_scope(GROUP_A)),
                    ["秘密任务方法"])
                self.assertEqual(
                    experience.retrieve("秘密", layers=(layer,),
                                        scope=experience.group_scope(GROUP_B)), [])

    def test_distill_without_scope_writes_legacy_entry_that_is_not_injected(self):
        with self._patch_layer("L3"):
            written = asyncio.run(agent_core.distill("来源不明任务", "内容"))
        self.assertEqual(written, "L3")
        self.assertEqual(experience.retrieve("秘密", layers=("L3",),
                                             scope=experience.group_scope(GROUP_A)), [])
        items = experience._load("L3")
        self.assertTrue(any(it.get("text") == "秘密任务方法" and not it.get("scope")
                            for it in items))


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        result = unittest.main(verbosity=2, exit=False).result
    raise SystemExit(0 if result.wasSuccessful() else 1)
