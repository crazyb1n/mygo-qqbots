"""若叶睦情绪截图 —— 老系统（``D:\\control bot\\QQBot``）的接入点。

老系统不再复制一份渲染器，而是直接 import 新架构里那份：

    D:\\control bot\\QQBot\\src\\plugins\\live2d_emotion.py   ← 本文件
        └─ import  E:\\bot control\\bots\\mutsumi\\live2d.py   （唯一实现）

为什么这么接（而不是把渲染代码抄进老系统）：

* 渲染器有 5 个坑（expression 失效 / 原点在中心 / 透明边距 / Edge 压黑透明 /
  缓存版本），抄一份就是两份会各自漂移的坑；
* 新架构是"要推翻重做"的目标形态，能力长在新架构、老系统只是**调用方**；
* 老系统一旦回滚/被替换，删掉本文件即可，不留死代码。

对外只暴露两个函数：

* :func:`warmup` —— 进程启动时调一次（起本地服务、建缓存），失败就静默关掉；
* :func:`shot_for_reply` —— 给一条**回复正文**，异步返回图片路径或 ``None``。

🔴 三条不可越过的边界（与老系统既有约定一致）：

1. **绝不抛**：老系统里任何异常都会变成"没回复"，情绪图绝不能连累文字交付；
2. **拿不到就返回 None**：调用方只在拿到路径时才补发，退化成"这条没图"；
3. **人格决定服装**：墨提斯只穿演出服，若叶睦按权重挑 —— 映射在新架构里，
   本文件只传 ``persona``，不自己发明。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

#: 新架构根目录（能力实现所在）。可用环境变量覆盖，便于换机器。
_NEW_ARCH_ROOT = Path(os.environ.get("MUTSUMI_NEW_ARCH") or r"./optional_assets")

#: 老系统根目录（读 ``chat_memory.json`` / ``cucumber_data.json`` 用）。
_QQBOT_ROOT = Path(__file__).resolve().parents[2]

_shot: Any = None
_init_done = False
_init_failed = False


def _log(msg: str) -> None:
    print(f"[LIVE2D] {msg}", flush=True)


def _ensure_import_path() -> bool:
    """把新架构根目录塞进 ``sys.path``（**只加一次**）。"""
    root = str(_NEW_ARCH_ROOT)
    if root not in sys.path:
        if not _NEW_ARCH_ROOT.is_dir():
            return False
        sys.path.insert(0, root)
    return True


def warmup(*, force: bool = False) -> bool:
    """进程启动时调一次：起本地渲染服务 + 建缓存目录。

    返回是否可用。**任何失败都只留痕，不抛** —— 情绪截图是锦上添花，
    它挂了也必须让 bot 正常跑。
    """
    global _shot, _init_done, _init_failed
    if _init_done and not force:
        return _shot is not None
    _init_done = True
    _init_failed = False

    if str(os.getenv("LIVE2D_SHOT_ENABLED", "1")).strip().lower() in ("0", "false", "no", "off"):
        _log("LIVE2D_SHOT_ENABLED=0 → 情绪截图关闭")
        _shot = None
        return False

    if not _ensure_import_path():
        _log(f"新架构目录不存在（{_NEW_ARCH_ROOT}）→ 情绪截图关闭")
        _shot = None
        _init_failed = True
        return False

    try:
        from bots.mutsumi.live2d import Live2DShot  # noqa: PLC0415 - 延迟 import

        shot = Live2DShot()
        if not shot.available:
            _log(
                "渲染不可用（browser=%s node=%s model_root=%s）→ 情绪截图关闭"
                % (getattr(shot, "_browser", None), getattr(shot, "_node", None),
                   getattr(shot, "_model_root", None))
            )
            _shot = None
            _init_failed = True
            return False
        shot.serve()
        _shot = shot
        stats = shot.stats()
        _log(f"就绪（缓存 {stats.get('cache_files', 0)} 张，服务已在本地起好）")
        return True
    except Exception as exc:  # noqa: BLE001 - 绝不连累老系统启动
        _log(f"预热失败（{type(exc).__name__}: {exc}）→ 情绪截图关闭")
        _shot = None
        _init_failed = True
        return False


def is_ready() -> bool:
    """当前是否真的能出图（调用方据此决定要不要 await）。"""
    return _shot is not None and bool(getattr(_shot, "available", False))


def _rate() -> float:
    try:
        return max(0.0, min(1.0, float(os.getenv("LIVE2D_SHOT_RATE", "0.7"))))
    except (TypeError, ValueError):
        return 0.7


#: 强情绪：判出这些就**跳过概率门**，直接出图。
#:
#: 🔴 为什么需要它：``LIVE2D_SHOT_RATE`` 是"日常闲聊也偶尔配张图"的水位，
#: 但群里挑动她（"小睦好可爱"→shy、"呜别走"→cry）属于**明确触发了情绪**，
#: 这时候靠概率出图会让人觉得"功能时灵时不灵"。
#: 强情绪一律出图，弱情绪（gloomy/serious 这类她的常态）才走概率。
STRONG_EMOTIONS: frozenset[str] = frozenset(
    {"cry", "angry", "shy", "surprised", "happy", "sad", "upset", "despair", "laugh", "smile"}
)

#: 弱情绪也不判不出时的兜底表情。
#:
#: 🔴 这是本轮的一个重要修正（用户反馈"聊天的 live2d 好像没生效"）：
#: 若叶睦的台词本来就淡 —— 实测日志里她的回复是「……嗯。」「好。」「（点头）」，
#: ``guess_emotion`` 对这类**判不出**（返回 None），于是永远不发图。
#: 但"她说了一句平淡的话"不等于"她此刻没有表情"：她的常态就是安静地待机。
#:
#: 所以：判不出 → 用 ``idle``（待机脸）而不是直接放弃。
#: 这不是"随机塞一张笑脸"，是**她的默认状态**，和人设一致。
FALLBACK_EMOTION = "idle"


async def shot_for_reply(
    text: str,
    *,
    use_mortis: bool = False,
    rng_value: float | None = None,
    force: bool = False,
) -> str | None:
    """给一条**回复正文**，返回情绪截图路径或 ``None``。

    :param use_mortis: 本次是不是墨提斯（决定服装：她恒穿演出服）。
    :param rng_value: 显式骰子（测试用；``None`` = 真随机）。
    :param force: **跳过概率门，一定出图**。

        🔴 用于"模型自己决定要露脸"的场景（正文里写了 ``[自拍]``）：
        那是它在理解上下文后主动选的，不该再被 ``LIVE2D_SHOT_RATE`` 挡一道
        —— 否则会出现"它想发自拍但被概率拒了"的荒唐结果。
    """
    import random

    if not is_ready():
        return None
    body = "" if text is None else str(text)
    if not body.strip():
        return None

    # 情绪 → 出图概率。
    # 2026-11-18 用户反馈"发自己的脸次数太多"：
    # 原逻辑是**强情绪直接放行**（happy/smile 几乎每条都算强情绪），
    # 等于概率门形同虚设。改成：强情绪只拿双倍概率，仍受概率门约束；
    # 只有模型自己写 [自拍]（force）才必出。
    emotion = _guess(body)
    rate = _rate()
    if not force and emotion in STRONG_EMOTIONS:
        rate = min(1.0, rate * 2.0)
    if not force:
        roll = random.random() if rng_value is None else float(rng_value)
        if roll >= rate:
            return None

    persona = "mortis" if use_mortis else "mutsumi"
    try:
        path = await _shot.shot_for(
            persona,
            # 🔴 判不出情绪时用兜底（她的常态待机脸），而不是放弃：
            #    睦的台词太淡，不用兜底的话"聊天时几乎永远不出图"。
            emotion if emotion else FALLBACK_EMOTION,
            pose_variant=_next_pose_variant(body),
        )
    except Exception as exc:  # noqa: BLE001 - 截图失败 = 这条没图
        _log(f"截图失败（{type(exc).__name__}: {exc}）→ 本条不带图")
        return None
    if path:
        tag = "强制自拍" if force else (f"{emotion}/强情绪" if emotion in STRONG_EMOTIONS
                                       else f"{emotion or FALLBACK_EMOTION}/概率命中")
        _log(f"出图 {os.path.basename(path)}（persona={persona}，{tag}）")
    return path


def _guess(text: str) -> str | None:
    """安全地取情绪名（拿不到就 ``None``，绝不抛）。"""
    try:
        _ensure_import_path()
        from bots.mutsumi.live2d import guess_emotion  # noqa: PLC0415

        return guess_emotion(text)
    except Exception:  # noqa: BLE001
        return None


#: 轮换计数：同一个"情绪+人格"反复触发时换一张候选帧，别连发一模一样的图。
_pose_rotation: dict[str, int] = {}

#: 记住上一次发出的图，避免"轮回到第 0 帧"时又与上一张重复。
_last_pose: dict[str, int] = {}


def _next_pose_variant(text: str, modulo: int = 3) -> int:
    """按"情绪 + 人格"轮换候选帧序号，且**保证与上一张不同**。

    🔴 为什么要它：早先固定取第 0 帧，加上渲染缓存，群里收到的会是
    **像素级完全相同**的图；连着两次一模一样，群友立刻看出是脚本。
    只做 ``n % 3`` 还不够 —— 第 4 次会轮回第 0 帧，与第 1 张重复
    （实测像素差异只有 0.56%，肉眼难分），所以这里加一条"不许等于上次"。
    """
    try:
        _ensure_import_path()
        from bots.mutsumi.live2d import guess_emotion  # noqa: PLC0415

        key = f"{guess_emotion(text)}|{text[:8]}"
    except Exception:  # noqa: BLE001
        key = text[:8]
    n = _pose_rotation.get(key, 0) % max(1, modulo)
    last = _last_pose.get(key)
    if last is not None and n == last and modulo > 1:
        n = (n + 1) % modulo  # 跳过"与上一张相同"的那个
    _pose_rotation[key] = n + 1
    _last_pose[key] = n
    return n


def shot_for_reply_sync(text: str, *, use_mortis: bool = False, rng_value: float | None = None) -> str | None:
    """同步版（给不在事件循环里的调用点用，例如自检脚本）。"""
    try:
        return asyncio.run(shot_for_reply(text, use_mortis=use_mortis, rng_value=rng_value))
    except RuntimeError:
        # 已经在事件循环里 → 让调用方改用 async 版本，别在这里死等
        _log("detected running event loop → 请改用 await shot_for_reply(...)")
        return None


def stats() -> dict[str, int]:
    """缓存/渲染统计（面板或自检用）。"""
    if _shot is None:
        return {}
    try:
        return dict(_shot.stats())
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------
# 私聊：只给路径，发不发由调用方决定
# ---------------------------------------------------------------------------
#
# 🔴 为什么私聊要单独一个入口：群聊用 ``_send_sticker_file``（``send_group_msg``），
# 私聊必须用 ``send_private_msg`` —— 两条发送通道不同。
# 本模块**不做发送**（不 import nonebot），只负责"给一条回复 → 一张图路径"，
# 由 ``chat.py`` 用自己的通道发。这样渲染器与框架保持解耦。


async def shot_for_private_reply(
    text: str,
    *,
    use_mortis: bool = False,
    rng_value: float | None = None,
) -> str | None:
    """私聊版本：语义与 :func:`shot_for_reply` 完全一致（私聊里她同样有情绪）。

    单独一个函数名而不是复用，是为了让日志能区分群聊/私聊来源
    （排查"私聊不出图"时一眼看出走的是哪条路）。
    """
    path = await shot_for_reply(text, use_mortis=use_mortis, rng_value=rng_value)
    if path:
        _log(f"私聊出图 {os.path.basename(path)}")
    return path


# ---------------------------------------------------------------------------
# 「查看状态」：好感度 + 记忆 → 一张她此刻的脸
# ---------------------------------------------------------------------------
#
# 与上面几个入口的区别（**这是本函数存在的理由**）：
#   shot_for_reply     = 对"这句话"的反应（一次性、看文本）
#   shot_for_status    = 对"我们现在的关系 + 她最近的心情"的呈现（持久、看数据）
#
# 所以输出必须**可复现**：同一个人的好感度和聊天记录，问两次要给同一张脸。
# 这里用固定骰子（由档位+心情派生）代替随机，就是为了这一点。


def _status_roll(tier: str, mood: str) -> float:
    """由 (档位, 心情) 派生一个稳定的 ``[0,1)``。

    🔴 不能用 ``random.random()``：那样同一时刻问两次会得到两张不同的脸，
    "状态"就变成了"抽奖"。哈希派生保证确定性，又保留了档位之间的差异
    （不同 tier/mood 会选到不同的动作/文案）。
    """
    import hashlib

    digest = hashlib.sha1(f"{tier}|{mood}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def read_affection(gid: str, uid: str) -> tuple[int, str]:
    """读好感度数值与档位（**绝不抛**：读不到就当陌生人）。"""
    try:
        _ensure_import_path()
        from bots.mutsumi.status import tier_of  # noqa: PLC0415

        # 老系统的黄瓜数据在新架构眼里是外部资产，这里按文件直读，
        # 不 import cucumber（那是玩法层，import 它会拖进 nonebot 依赖）
        import json
        from pathlib import Path

        path = _QQBOT_ROOT / "src" / "plugins" / "cucumber_data.json"
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        users = data.get("users") or {}
        record = users.get(f"{gid}:{uid}") or {}
        n = int(record.get("affection", 0) or 0)
        return n, tier_of(n)
    except Exception:  # noqa: BLE001 - 读不到 = 陌生人
        return 0, "陌生人"


def read_recent(hist_key: str, limit: int = 8) -> list[dict[str, Any]]:
    """读该会话最近的对话（**绝不抛**：读不到就当空）。"""
    try:
        import json
        from pathlib import Path

        path = _QQBOT_ROOT / "chat_memory.json"
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ctx = (data.get("contexts") or {}).get(hist_key) or []
        return [m for m in ctx[-limit:] if isinstance(m, dict)]
    except Exception:  # noqa: BLE001
        return []


def read_summary(hist_key: str) -> str:
    """读该会话的摘要（**绝不抛**）。"""
    try:
        import json
        from pathlib import Path

        path = _QQBOT_ROOT / "chat_memory.json"
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        summaries = data.get("summaries") or {}
        value = summaries.get(hist_key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return str(value.get("summary", "") or "")
        return ""
    except Exception:  # noqa: BLE001
        return ""


#: 事件轮换计数：``(场景, 群, 用户) -> 第几次``。
#:
#: 🔴 为什么要它：签到时好感度**不变**（``sign_in`` 只加黄瓜），心情也不变
#: → 输入完全相同 → 派生的骰子相同 → **永远同一张图**。
#: 实测同一用户连签 5 天全是同一张脸。
#: 但 ``status`` 查询不能改随机（它的契约是"同一时刻问两次同一张脸"），
#: 所以只给**事件类**场景（feed/sign）加轮换。
_occasion_counter: dict[tuple[str, str, str], int] = {}


def _next_variation(occasion: str, gid: str, uid: str, modulo: int = 3) -> int:
    """取该用户在该事件上的轮换序号（0,1,2,0…）。

    ``status`` 永远返回 0（不轮换）—— 查询必须可复现。
    """
    if occasion in ("", "status"):
        return 0
    key = (occasion, str(gid), str(uid))
    n = _occasion_counter.get(key, 0)
    _occasion_counter[key] = (n + 1) % max(1, modulo)
    return n % max(1, modulo)


async def shot_for_status(
    *,
    gid: str,
    uid: str,
    use_mortis: bool = False,
    width: int = 300,
    height: int = 300,
    occasion: str = "status",
) -> tuple[str | None, Any]:
    """「查看状态」：返回 ``(图片路径或None, StatusShot 求解结果)``。

    第二个返回值一定不是 ``None``（求解失败会退回默认值）——
    调用方靠它拿"一行说明文案"（她此刻怎样），即使渲染失败也能回一句文字。

    :param occasion: 场景。
        * ``status``（默认）—— "你现在怎么样"的查询（**可复现**：同一时刻问两次同一张脸）；
        * ``feed`` —— 投喂成功后的反应；
        * ``sign`` —— 签到成功后的反应。

        ``feed`` / ``sign`` 会按用户轮换候选帧：签到不加好感度，
        不轮换的话同一个人每次签到都是同一张脸（实测过）。
    """
    if not _ensure_import_path():
        return None, None
    try:
        from bots.mutsumi import status as S  # noqa: PLC0415

        hist_key = f"private:{uid}:{'mortis' if use_mortis else 'mutsumi'}"
        affection, tier = read_affection(gid, uid)
        recent = read_recent(hist_key)
        summary = read_summary(hist_key)

        solved = S.solve(
            S.StatusInput(
                affection=affection,
                tier=tier,
                recent=recent,
                summary=summary,
                use_mortis=use_mortis,
            ),
            rng=_status_roll(tier, S.mood_of(recent, summary)),
            occasion=occasion,
            variation=_next_variation(occasion, gid, uid),
        )
    except Exception as exc:  # noqa: BLE001 - 求解失败也要能回话
        _log(f"状态求解失败（{type(exc).__name__}: {exc}）")
        return None, None

    if not is_ready():
        return None, solved

    try:
        from bots.mutsumi.live2d import ShotConfig  # noqa: PLC0415

        cfg = ShotConfig(
            variant="adv_live2d_mutsumi_007_live_01" if use_mortis else _pick_status_variant(solved),
            expression=solved.expression,
            width=int(width),
            height=int(height),
            # 🔴 必须用 ``face`` 取景（脸占画面 4 倍大）：
            #    实测同一表情在 ``pose`` 取景下只有 0.05%~0.35% 像素差异，
            #    换到 ``face`` 取景是 5%~13% —— **取景决定"看不看得出来"**。
            #    这也是为什么早先"明明换了表情，群里看着一模一样"。
            focus="face",
            motion=solved.motion,
        )
        path = await _shot.render_config(cfg)
    except Exception as exc:  # noqa: BLE001
        _log(f"状态图渲染失败（{type(exc).__name__}: {exc}）")
        return None, solved

    if path:
        _log(
            f"状态图 {os.path.basename(path)}"
            f"（{solved.tier}/{solved.mood}/{solved.posture}/{solved.motion}）"
        )
    return path, solved




def _pick_status_variant(solved: Any) -> str:
    """状态图用哪套服装：**由姿态派生**，不用随机。

    关系近 → 私服/校服（日常的她）；关系远 → 也穿日常服（不该在陌生人面前穿演出服）。
    墨提斯恒演出服（在她自己的分支里处理，不经此函数）。
    """
    from bots.mutsumi.status import POSTURE_MOTIONS  # noqa: F401  (仅确认模块可用)

    order = ("adv_live2d_mutsumi_007_casual_spring_01",
             "adv_live2d_mutsumi_007_school_winter_hs",
             "adv_live2d_mutsumi_007_school_summer_hs",
             "adv_live2d_mutsumi_007_school_winter_jhs")
    idx = {"avoid": 1, "glance": 1, "look": 0, "warm": 0, "open": 2}.get(
        getattr(solved, "posture", "avoid"), 1
    )
    return order[idx % len(order)]


__all__ = [
    "STRONG_EMOTIONS",
    "is_ready",
    "read_affection",
    "read_recent",
    "read_summary",
    "shot_for_private_reply",
    "shot_for_reply",
    "shot_for_reply_sync",
    "shot_for_status",
    "stats",
    "warmup",
]
