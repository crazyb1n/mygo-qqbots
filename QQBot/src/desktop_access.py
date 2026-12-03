"""若叶睦本机助手共用的主人好友私聊入口。"""
import os

from nonebot.adapters.onebot.v11 import PrivateMessageEvent


def is_desktop_owner_message(event):
    owner = os.getenv("MUTSUMI_DESKTOP_OWNER_QQ", "").strip()
    return (owner.isascii() and owner.isdigit()
            and isinstance(event, PrivateMessageEvent) and event.sub_type == "friend"
            and str(event.user_id) == owner and event.user_id != event.self_id
            and event.reply is None
            and all(segment.type == "text" for segment in event.original_message)
            and all(segment.type == "text" for segment in event.message))
