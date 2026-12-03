from pathlib import Path
import py_compile

root = Path(__file__).resolve().parents[1]
for folder in ("QQBot/src", "QQBot/tests", "shared", "tools"):
    for path in (root / folder).rglob("*.py"):
        py_compile.compile(str(path), doraise=True)
for path in (root / "bot.py", root / "QQBot/bot.py"):
    py_compile.compile(str(path), doraise=True)
print("CHECK PASSED")
