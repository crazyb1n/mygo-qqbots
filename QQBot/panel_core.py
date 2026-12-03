"""QQ 机器人控制面板核心模块。

提供：进程控制（启动/停止机器人、NapCat）、配置读写（panel_config.json）、日志读取。
GUI 与 HTTP 接口共用此模块。
"""
import json
import os
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent          # QQBot 目录
VENV_PY = BASE_DIR / ".venv" / "Scripts" / "python.exe"
BOT_LOG = BASE_DIR / "bot_standalone.log"
PANEL_CONFIG = BASE_DIR / "panel_config.json"
NAPCAT_SHELL = BASE_DIR / "napcat" / "shell"

_bot_proc: subprocess.Popen | None = None
_napcat_proc: subprocess.Popen | None = None

# ---------- 配置文件 ----------

DEFAULT_CONFIG = {
    "enable_special": True,
    "enable_meme": True,
    "enable_homework": True,
    "enable_image": True,
    "enable_summary": True,
    "enable_speaking": True,
    "allowed_groups": [0, 0],
    "reply_rate": 0.3,
    "image_reply_rate": 0.3,
    "cooldown_seconds": 10,
    "history_turns": 10,
}


def load_config() -> dict:
    try:
        with open(PANEL_CONFIG, encoding="utf-8") as f:
            data = json.load(f)
        merged = dict(DEFAULT_CONFIG)
        merged.update({k: v for k, v in data.items() if k in DEFAULT_CONFIG})
        return merged
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg: dict) -> dict:
    merged = load_config()
    for k, v in cfg.items():
        if k in DEFAULT_CONFIG:
            merged[k] = v
    with open(PANEL_CONFIG, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    return merged


def get_status() -> dict:
    """返回当前状态：机器人/NapCat 是否在运行。"""
    return {
        "bot_running": _bot_proc is not None and _bot_proc.poll() is None,
        "napcat_running": _napcat_proc is not None and _napcat_proc.poll() is None,
    }


# ---------- 机器人进程 ----------

def start_bot() -> dict:
    global _bot_proc
    if _bot_proc is not None and _bot_proc.poll() is None:
        return {"ok": False, "msg": "机器人已在运行"}
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    logf = open(BOT_LOG, "a", encoding="utf-8")
    _bot_proc = subprocess.Popen(
        [str(VENV_PY), "-u", "bot.py"],
        cwd=str(BASE_DIR),
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return {"ok": True, "msg": f"机器人已启动 (PID {_bot_proc.pid})"}


def stop_bot() -> dict:
    global _bot_proc
    if _bot_proc is None or _bot_proc.poll() is not None:
        return {"ok": False, "msg": "机器人未在运行"}
    _bot_proc.terminate()
    try:
        _bot_proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        _bot_proc.kill()
    _bot_proc = None
    return {"ok": True, "msg": "机器人已停止"}


def restart_bot() -> dict:
    stop_bot()
    time.sleep(1)
    return start_bot()


# ---------- NapCat 进程 ----------

def start_napcat() -> dict:
    global _napcat_proc
    if _napcat_proc is not None and _napcat_proc.poll() is None:
        return {"ok": False, "msg": "NapCat 已在运行"}
    # NapCat 启动需要管理员权限，用 start 分离进程
    shell = str(NAPCAT_SHELL)
    bat = str(BASE_DIR / "start_napcat.bat")
    _napcat_proc = subprocess.Popen(
        ["cmd", "/c", "start", '"QQNapCat"', "/min", "call", bat],
        cwd=shell,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return {"ok": True, "msg": "NapCat 启动命令已发送（会弹出QQ登录窗口）"}


def stop_napcat() -> dict:
    global _napcat_proc
    # 结束 NapCat 主进程及由其拉起的 QQ
    for name in ("NapCatWinBootMain", "QQ", "QQEX"):
        try:
            subprocess.run(["taskkill", "/f", "/im", f"{name}.exe"], capture_output=True)
        except Exception:
            pass
    _napcat_proc = None
    return {"ok": True, "msg": "NapCat / QQ 进程已结束"}


# ---------- 日志 ----------

def tail_log(lines: int = 200) -> str:
    try:
        content = BOT_LOG.read_text(encoding="utf-8", errors="ignore")
        return "\n".join(content.splitlines()[-lines:])
    except Exception:
        return "(日志不可用)"


# ---------- .env 辅助 ----------

def read_env() -> dict:
    env = {}
    try:
        for line in (BASE_DIR / ".env").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip().strip('"')
    except Exception:
        pass
    return env
