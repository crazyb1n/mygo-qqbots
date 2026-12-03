from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
with TemporaryDirectory(prefix="mutsumi-offline-") as folder:
    target = Path(folder)
    for directory in ("QQBot", "shared", "tools"):
        shutil.copytree(root / directory, target / directory,
                        ignore=shutil.ignore_patterns(".env*", "__pycache__", "*.pyc"))
    (target / "sitecustomize.py").write_text(
        "import socket, inspect\n"
        "original_connect = socket.socket.connect\n"
        "def deny(*args, **kwargs):\n"
        "    if any(f.function == '_fallback_socketpair' for f in inspect.stack()):\n"
        "        return original_connect(*args, **kwargs)\n"
        "    raise RuntimeError('network disabled in offline tests')\n"
        "socket.socket.connect = deny\n"
        "socket.socket.connect_ex = deny\n"
        "socket.create_connection = deny\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if not key.endswith(("API_KEY", "TOKEN")) and key != "MUTSUMI_EXPERIENCE_DIR"}
    env.update(PYTHONPATH=os.pathsep.join([str(target), str(target / "QQBot")]),
               QQBOT_PHASE1_SANDBOX="1")
    for args in (("-m", "unittest", "discover", "-s", "QQBot/tests"),
                 ("tools/smoke_plugins.py", "QQBot"),
                 ("tools/smoke_plugins.py", "QQBot", "absolute-entry")):
        subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=target,
                       env=env, check=True, timeout=120)
