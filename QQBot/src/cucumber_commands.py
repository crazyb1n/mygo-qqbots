"""若叶睦农场指令解析与结算入口。"""
import re

from nonebot.adapters.onebot.v11 import GroupMessageEvent

from .plugins import cucumber


def _handle_cucumber(gid: str, raw: str, uid: str, name: str = "") -> str | None:
    """黄瓜农场命令处理（gid=当前群号；黄瓜/好感度按群独立记账，别的群的数据不参与计算）。
    命中返回回复，否则返回 None。"""
    low = raw.lower().strip()
    # 黄瓜追问优先用真实状态回答（2026-10-28）：避免 LLM 编“重复不加”之类规则。
    faq_reply = cucumber.faq(gid, uid, raw, name)
    if faq_reply:
        return faq_reply
    # 签到
    if low in ("签到", "种黄瓜", "签到种黄瓜", "签到得黄瓜"):
        return cucumber.sign_in(gid, uid, name)
    # 仓库
    if low in ("仓库", "我的仓库", "我的黄瓜", "黄瓜仓库"):
        return cucumber.warehouse(gid, uid, name)
    # 排行榜
    if low in ("排行榜", "黄瓜排行榜", "排名", "黄瓜排名"):
        return cucumber.ranking(gid)
    # 猜大小：猜大小 5（押注5根，等引用回复大/小）。用正则全匹配，避免"猜大小便"等误伤
    m = re.fullmatch(r"(?:猜|押)大小\s*(\d+)?", low)
    if m:
        if m.group(1):
            return cucumber.start_guess(gid, uid, int(m.group(1)), name)
        return "格式：猜大小 5（押5根小黄瓜，然后引用我的消息回复大或小）"
    # 猜数字：猜数字（开始，等引用回复）
    if low in ("猜数字", "猜数"):
        return cucumber.start_number(gid, uid, name)
    # 木子米今天吃什么（随机菜品，人设口吻）。整句匹配，避免"他吃什么过敏"这类误伤
    if re.fullmatch(r"(今天|晚上|中午|早上|午饭|晚饭|夜宵|你|木子米|若叶睦)?(吃什么|吃啥|吃了什么|吃了啥)", low):
        return cucumber.eat_today()
    # 菜单
    if low in ("菜单", "菜品", "菜谱", "木子米的菜单", "今天有什么菜"):
        return cucumber.menu()
    # 好感度
    if low in ("好感度", "好感", "亲密", "亲密值", "木子米好感度"):
        return cucumber.affection(gid, uid, name)
    # 黄瓜互兑：3 小黄瓜 = 1 大黄瓜（兑换黄瓜 大 / 兑换黄瓜 小 [数量]）
    m = re.fullmatch(r"(?:兑换黄瓜|黄瓜兑换|换黄瓜)\s*(大|小)\s*(\d+)?", low)
    if m:
        count = int(m.group(2)) if m.group(2) else 1
        direction = "to_big" if m.group(1) == "大" else "to_small"
        return cucumber.exchange(gid, uid, direction, count, name)
    if low in ("兑换黄瓜", "黄瓜兑换", "怎么兑换黄瓜", "兑换比例"):
        return "黄瓜兑换：3 根小黄瓜 = 1 根大黄瓜。\n发：兑换黄瓜 大 [数量]（小换大）或 兑换黄瓜 小 [数量]（大换小）。"
    # 大黄瓜兑换商城
    if low in ("商城", "商店", "小卖部", "兑换商城", "兑换商店"):
        return cucumber.shop()
    m = re.match(r"(?:购买|买)\s*(.+)", low)
    if m:
        item = _match_shop_item(m.group(1))
        if item:
            return cucumber.buy(gid, uid, item, name)
    # 投喂/兑换：投喂 菜名 或 兑换 商品名/菜名（可带 木子米/若叶睦 等称呼，如"投喂木子米 拍黄瓜"）
    if any(kw in low for kw in ("投喂", "投食", "喂食", "兑换")):
        # "兑换 X"：先匹配商城商品，再匹配菜品
        item = _match_shop_item(low)
        if item:
            return cucumber.buy(gid, uid, item, name)
        dish = _match_feed_dish(low)
        if dish:
            return cucumber.feed(gid, uid, dish, name)
        # 以“投喂/投食/喂食”开头的，明确是投喂尝试：即使菜名不在菜单里，
        # 也直接回菜单提示，不再放回 LLM 让它说“不太对”。
        if any(low.startswith(k) for k in ("投喂", "投食", "喂食")):
            cucumber.note_feed_miss(gid, uid, raw, name)
            return "菜单里没有这道菜……发'菜单'看看有什么菜，投喂菜单里的菜才会加好感度。"
        # 没匹配到：只有消息很短（像投喂尝试，如"投喂""投喂一下"）才提示格式；
        # 长句（"怎么兑换积分啊"）不劫持，当普通对话处理
        if len(raw) <= 6:
            return "想投喂木子米？发'菜单'看看有什么菜，然后说：投喂 菜名（如：投喂 拍黄瓜）。发'商城'看大黄瓜商品。"
        return None
    # 引用机器人消息时给出答案：大/小/数字
    return None


def _match_shop_item(low: str) -> str | None:
    """从消息里提取商城商品名（按最长匹配）。"""
    for s in sorted(cucumber.SHOP_BY_NAME, key=len, reverse=True):
        if s in low:
            return s
    return None


def _match_feed_dish(low: str) -> str | None:
    """从投喂消息里提取菜名：去掉触发词和人名后，按最长菜名匹配。"""
    for kw in ("投喂", "投食", "喂食", "兑换"):
        low = low.replace(kw, "")
    for alias in ("木子米", "若叶睦", "小睦", "睦", "若叶"):
        low = low.replace(alias, "")
    low = low.strip().strip("，。！？、  ")
    if not low:
        return None
    for d in sorted(cucumber.DISH_BY_NAME, key=len, reverse=True):
        if d in low:
            return d
    return None


def _handle_cucumber_answer(gid: str, raw: str, uid: str, name: str = "") -> str | None:
    """处理引用机器人消息时的游戏答案（猜大小/猜数字结算，按群各自结算）。"""
    low = raw.lower().strip()
    if low in ("大", "小"):
        return cucumber.answer_guess(gid, uid, low, name)
    if low.isdigit():
        return cucumber.answer_number(gid, uid, int(low), name)
    return None


def _handle_gift(raw: str, event: GroupMessageEvent, name: str = "") -> str | None:
    """赠送黄瓜：'赠送 [大黄瓜|小黄瓜] [数量] @某人' 或 '赠送 [数量] 12345678'。
    返回回复文本；不是赠送命令返回 None。"""
    low = raw.lower().strip()
    if not re.match(r"(?:赠送|赠送黄瓜|送黄瓜)", low):
        return None
    # 目标：@ 段优先（排除 @ 机器人自己）；也支持 raw 里的纯文本 "@QQ"
    target_qq = None
    for seg in event.message:
        if seg.type == "at":
            qq = str(seg.data.get("qq", "")).strip()
            if qq and qq != str(event.self_id):
                target_qq = qq
                break
    if not target_qq:
        m_at = re.search(r"@(\d{5,12})", raw)
        if m_at and m_at.group(1) != str(event.self_id):
            target_qq = m_at.group(1)
    # 去掉 @ 文本再解析主体（"赠送 2 @222" 的 @222 不干扰数量解析）
    low_clean = re.sub(r"@\d+", "", low)
    low_clean = re.sub(r"\[CQ:at,qq=\d+\]", "", low_clean)
    # 解析：赠送 [类型] [数量] [目标QQ]（@ 目标在 at 段，不在 raw 里）
    m = re.fullmatch(
        r"(?:赠送|赠送黄瓜|送黄瓜)\s*(大黄瓜|小黄瓜)?\s*(\d+)?\s*(\d{5,12})?\s*",
        low_clean,
    )
    if not m:
        return None
    kind, cnt_s, qq_s = m.group(1), m.group(2), m.group(3)
    kind = "big" if kind == "大黄瓜" else "small"
    count = int(cnt_s) if cnt_s else 1
    if not target_qq and qq_s:
        target_qq = qq_s
    if not target_qq:
        return "想送黄瓜？@ 要送的人，然后说：赠送 [数量]（如：赠送 5 @某人，或：赠送 大黄瓜 2 @某人）。"
    kind_name = "大黄瓜" if kind == "big" else "小黄瓜"
    return cucumber.gift(str(event.group_id), str(event.user_id), target_qq, kind, count, name)
