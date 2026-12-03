"""一次性迁移：给若叶睦的经验库补上「来源」字段（2026-11-23 第一批）。

做两件事，都只动 ``QQBot/src/plugins/experience/*.json``：

默认只校正 L2 的八条预置知识。黄瓜农场玩法可公共使用，其余七条保留正文、等待确认来源。
人工归群的记录保持原状。只有显式指定 --adopt-legacy 才把旧记录归入指定群。
写盘前备份，重复运行不会重复修改。

用法（在 ``D:\\control bot`` 下）：
    .\\QQBot\\.venv\\Scripts\\python.exe -X utf8 tools/migrate_experience_scope.py --dry-run
    .\\QQBot\\.venv\\Scripts\\python.exe -X utf8 tools/migrate_experience_scope.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "QQBot" / "src" / "plugins" / "experience"
FILES = {"L1": BASE / "scenarios.json", "L2": BASE / "group.json", "L3": BASE / "tasks.json"}


sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "QQBot"))
from shared.json_store import atomic_write_json
from src.experience_seeds import correct_seed_scope


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--adopt-legacy", metavar="group:ID")
    parser.add_argument("--layers", default="L2,L3")
    args = parser.parse_args(argv)
    adopt = args.adopt_legacy
    if adopt and not (adopt.startswith("group:") and adopt[6:].isascii() and adopt[6:].isdigit()):
        parser.error("--adopt-legacy 必须指定 group:数字群号")
    adopt_layers = {x.strip().upper() for x in args.layers.split(",")}
    if not adopt_layers <= FILES.keys():
        parser.error("--layers 可选 L1,L2,L3")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for layer, path in FILES.items():
        if not path.exists():
            print(f"{layer}: {path.name} 不存在，跳过")
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            print(f"{layer}: 不是列表，跳过（不改动）")
            continue
        changed = adopted = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            if layer == "L2" and correct_seed_scope(item):
                changed += 1
            if adopt and layer in adopt_layers and not item.get("scope"):
                item["scope"] = adopt
                adopted += 1
        remaining = sum(1 for i in items if isinstance(i, dict) and not i.get("scope"))
        print(f"{layer}: 校正预置来源 {changed} 条，人工归群 {adopted} 条，仍无来源 {remaining} 条")
        if (changed or adopted) and not args.dry_run:
            backup = path.with_suffix(path.suffix + f".bak.{stamp}_scope")
            shutil.copyfile(path, backup)
            atomic_write_json(path, items)
            print(f"{layer}: 已写盘，备份 {backup.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
