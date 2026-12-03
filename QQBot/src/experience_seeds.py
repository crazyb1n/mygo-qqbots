"""若叶睦预置群记忆及历史版本的来源标记兼容规则。"""

SHARED = "shared"

SEED_L2 = [{'text': '示例群情报 1', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 2', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 3', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 4', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 5', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 6', 'tags': ['示例'], 'about': ''}, {'text': '示例群情报 7', 'tags': ['示例'], 'about': ''}, {'text': '黄瓜是我的象征：我种黄瓜、送黄瓜、黄瓜农场游戏是群里的日常玩法（签到/投喂/好感度）', 'tags': ['黄瓜', '农场', '签到', '投喂'], 'about': '', 'scope': 'shared'}]

_SEED_SCOPES = {item["text"]: item.get("scope") for item in SEED_L2}


def correct_seed_scope(item: dict) -> bool:
    """仅校正旧版自动设置的公共标记，保留已明确归群的记录。"""
    text = item.get("text")
    if text not in _SEED_SCOPES or item.get("scope") not in (None, "", SHARED):
        return False
    intended = _SEED_SCOPES[text]
    if (item.get("scope") or None) == intended:
        return False
    if intended:
        item["scope"] = intended
    else:
        item.pop("scope", None)
    return True
