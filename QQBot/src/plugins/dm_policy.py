# -*- coding: utf-8 -*-
"""主动私聊白名单（2026-11-18 用户指令）。

原规则：项目私聊模块注释写着「只响应，绝不主动发私信」——对所有人一律生效。
现规则：**白名单里的人在例外**（允许她主动私聊）；名单外一切照旧。

名单来源：``.env`` 的 ``PROACTIVE_DM_QQ``（逗号分隔的 QQ 号）。
当前只有主人：``0``（皮埃尔早坂）。

🔴 这里只定义**权限**，不定义"什么时候该发"——具体主动私聊行为由调用方决定
（目前是 reminder 的到点提醒：对自己的主人用人设口吻说，对其他人保持模板句）。
"""
from __future__ import annotations

import os

PROACTIVE_DM_QQ = {
    x.strip()
    for x in os.getenv("PROACTIVE_DM_QQ", "").split(",")
    if x.strip().isdigit()
}


def may_proactive_dm(uid) -> bool:
    """这个 QQ 号是否允许被主动私聊。"""
    return str(uid).strip() in PROACTIVE_DM_QQ
