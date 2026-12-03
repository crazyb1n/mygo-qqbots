"""主人私聊的下载文件任务。工作进程只接收固定操作，路径来自本机下载目录。"""
import json
import heapq
import os
import re
import secrets
import sqlite3
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LIMIT = 10
ALREADY_HANDLED = "这条取件请求已经处理过了。"
COURSES = ("法理学", "民法", "刑法", "宪法", "行政法", "经济法", "国际法", "诉讼法",
           "高等数学", "线性代数", "概率论", "统计学", "经济学", "英语", "物理", "化学", "生物")
DOCUMENTS = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".txt", ".md", ".epub"}
HELP = ("下载助手\n可以说「把刚下载的民法讲义发我」，有多份时回「第二份」。列出清单后可说「只看 PDF」「把最新的那份发我」。\n找下载文件 ／ 找文件 关键词 ／ 取文件 清单编号 序号\n按课程整理，先给我看\n"
        "排除 编号 2,3 ／ 确认整理 编号\n整理进度 ／ 停一下 ／ 撤回整理 编号")
ACTIVE = {"preview", "moving", "undoing", "paused", "undo_paused"}
STATUS = {"preview": "待确认", "moving": "整理中", "undoing": "撤回中", "paused": "整理已停止",
          "undo_paused": "撤回已停止", "done": "整理结束", "undone": "撤回结束", "cancelled": "已取消"}


_FILE_WORDS = ("讲义", "课件", "笔记", "报告", "合同", "作业", "试卷", "课表", "简历", "清单", "文档", "表格", "论文")
_SEND_REQUEST = re.compile(
    r"(?:能不能|可不可以|可以|能|请|麻烦你?)?(?:帮我)?(?:"
    r"(?:把|将|找一下|找出)\s*(?P<before>[^，。！？!?；;]{1,90}?)[，, ]*(?:发|传)(?:一下)?给?我"
    r"|(?:发|传)给?我\s*(?P<after>[^，。！？!?；;]{1,90}?))"
    r"(?:一下)?(?:吗|吧|谢谢)?$"
)
_ORDINALS = "一二三四五六七八九十"


_FORMATS = {"pdf": (".pdf",), "word": (".doc", ".docx"), "ppt": (".ppt", ".pptx"),
            "excel": (".xls", ".xlsx"), "图片": (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")}
_FORMAT_WORD = "|".join(_FORMATS)


def file_followup(text):
    browse = re.fullmatch(r"(?:只看|只列出|只留)\s*(.+)", text)
    pick = re.fullmatch(r"(?:把|将)(.+?)(?:发|传)给?我(?:吧|吗)?|(?:发|传)给?我(.+)", text)
    if not (browse or pick):
        return None
    detail = (browse[1] if browse else pick[1] or pick[2]).strip()
    # 有明确的文件名条件时才把自由文本当作筛选词。
    keyword = re.fullmatch(r'(?:文件名|名字)(?:里|中)?(?:带有?|包含|含有?)\s*[「“《]([^」”》\n]{1,40})[」”》](?:的)?(?:那份|那个)?', detail)
    if not keyword:
        keyword = re.fullmatch(r'(?:文件名|名字)(?:里|中)?(?:带有?|包含|含有?|有)\s*([^「」“”《》\n]{1,40}?)的(?:那份|那个)?', detail)
    if keyword:
        term = keyword[1].strip().casefold()
        if not term:
            return None
        criteria = {"keyword": term}
    else:
        form = re.fullmatch(
            rf"(?P<latest>最近修改|最后修改|最新)?的?\s*(?P<format>{_FORMAT_WORD})?\s*"
            r"(?:格式)?(?:的)?(?:那一?[份个张]|这一?[份个张]|文件)?", detail, re.I)
        if not form or not (form["latest"] or form["format"]):
            return None
        criteria = {"latest": bool(form["latest"]), "format": (form["format"] or "").lower()}
    return ("refine" if browse else "pick_match"), criteria, []


def natural_file_request(text):
    choice = re.fullmatch(r"(?:发|取|选|要)?第([1-9]\d?|[一二三四五六七八九十两])(?:份|个|项)", text)
    if choice:
        n = choice[1].replace("两", "二")
        return "choose", "", [int(n) if n.isdigit() else _ORDINALS.index(n) + 1]
    match = _SEND_REQUEST.fullmatch(text)
    if not match:
        return None
    subject = (match["before"] or match["after"]).strip()
    subject = re.sub(r"^(?:一|那|这)(?:份|个|张)", "", subject).strip()
    recent = re.match(r"^(?:刚刚?|最近|最新)下载(?:好|下来)?的?", subject)
    if recent:
        subject = subject[recent.end():].strip()
    subject = re.sub(r"^(?:那|这|一)(?:份|个|张)", "", subject).strip()
    quoted = re.fullmatch(r"[《「“](.+)[》」”]", subject)
    if quoted:
        subject = quoted[1].strip()
    # 路径请求留给既有的专门入口；这里仅匹配下载目录内的文件名。
    if not subject or re.search(r'[\\/:*?"<>|\n]', subject):
        return None
    filename = bool(re.search(r"\.[a-z0-9]{1,8}$", subject, re.I))
    if not (recent or quoted or filename or any(w in subject for w in _FILE_WORDS)):
        return None
    if not (quoted or filename):
        for word in (*COURSES, *_FILE_WORDS):
            subject = subject.replace(word, f" {word} ")
        subject = " ".join(w for w in subject.split() if w != "的")
    if subject in {"文件", "那份文件", "东西"}:
        return ("send_recent" if recent else "help"), "", []
    return ("send_recent" if recent else "send_file"), subject, []


def parse(text):
    text = re.sub(r"^(?:若叶睦|小睦|睦)[，,、\s]+", "", text.strip())
    text = text.removeprefix("帮我").rstrip("。！？!?").strip()
    simple = {"下载助手": "help", "找下载文件": "list", "找一下刚下载的文件": "list",
              "整理下载目录": "preview", "按课程整理": "preview", "按课程整理，先给我看": "preview",
              "把刚下载的课件按课程整理一下": "preview",
              "整理进度": "status", "停止整理": "stop", "停一下": "stop",
              "停一下，告诉我已经动了哪些": "stop"}
    if text in simple:
        return simple[text], "", []
    natural = file_followup(text) or natural_file_request(text)
    if natural:
        return natural
    search = re.fullmatch(r"(?:找文件\s+|找一下\s*)(.{1,80})", text)
    if search and search[1].strip():
        return "search", search[1].strip(), []
    pick = re.fullmatch(r"取文件\s+([a-fA-F0-9]{8})\s+([1-9]\d?)", text)
    if pick:
        return "fetch", pick[1].lower(), [int(pick[2])]
    if text.startswith(("取文件", "找文件")):
        return "help", "", []
    match = re.fullmatch(r"(确认整理|撤回整理|排除)\s+([a-fA-F0-9]{8})(?:\s+([\d,，、 ]{1,40}))?", text)
    if match:
        op, token, nums = match.groups()
        if (op == "排除") == bool(nums):
            return {"确认整理": "move", "撤回整理": "undo", "排除": "exclude"}[op], token.lower(), [
                int(n) for n in re.findall(r"\d+", nums or "")]
    if text.startswith(("确认整理", "撤回整理", "排除 ", "下载助手")):
        return "help", "", []
    return None


def download_folder():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
        path, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
    return Path(os.path.expandvars(path))


def checked_dir(path):
    if not path.is_absolute() or path.anchor.startswith("\\\\") or ".." in path.parts:
        raise ValueError("下载位置须是本机目录。")
    for parent in (*reversed(path.parents), path):
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("目录含链接或重解析点，已停止。")
    return path


def fingerprint(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        return []
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def course(name):
    # 显式课程标签只接受中文字母数字，避免将文件名解释为路径。
    marked = re.match(r"^【([\u4e00-\u9fffA-Za-z0-9]{1,20})】", name)
    if marked and not Path(marked[1]).is_reserved():
        return marked[1]
    matches = [c for c in COURSES if c in name]
    return matches[0] if len(matches) == 1 else None


def inventory(root, documents):
    checked_dir(root)
    rows = []
    for path in root.iterdir():
        if path.name.startswith(("~$", ".")) or path.suffix.lower() in {".part", ".tmp", ".crdownload", ".download"}:
            continue
        label = course(path.name)
        if documents and (not label or path.suffix.lower() not in DOCUMENTS):
            continue
        sig = fingerprint(path)
        if sig:
            rows.append({"name": path.name, "course": label, "sig": sig, "state": "pending"})
    rows.sort(key=lambda row: (-row["sig"][-1], row["name"].casefold()))
    return rows[:LIMIT]


def search_files(root, phrase, *, since=None, suffix=None):
    def normalize(value):
        return re.sub(r"[\s_.·-]+", "", value.casefold())
    terms = [key for word in phrase.split() if (key := normalize(word))]
    if not terms and since is None and suffix is None:
        return []
    def matches():
        for directory, children, names in os.walk(checked_dir(root)):
            parent = Path(directory)
            try:
                checked_dir(parent)
            except (ValueError, OSError):
                children.clear()
                continue
            for child in children.copy():
                try:
                    checked_dir(parent / child)
                except (ValueError, OSError):
                    children.remove(child)
            for name in names:
                path = parent / name
                if name.startswith((".", "~$")) or path.suffix.lower() in {".part", ".tmp", ".crdownload", ".download"}:
                    continue
                if suffix and path.suffix.lower() != suffix:
                    continue
                if all(term in normalize(name) for term in terms):
                    try:
                        sig = fingerprint(path)
                        if not sig:
                            continue
                        rank = sig[-1]
                        if since is not None:
                            info = path.lstat()
                            rank = getattr(info, "st_birthtime_ns", info.st_mtime_ns)
                            if rank < since:
                                continue
                    except OSError:
                        continue
                    yield str(path.relative_to(root)), sig, rank
    ranked = heapq.nsmallest(LIMIT, matches(), key=lambda item: (-item[2], item[0].casefold()))
    return [(name, sig) for name, sig, _ in ranked]


def show(job):
    lines = [f"{STATUS[job['phase']]} · {job['token']}"]
    states = {"pending": "待移动", "excluded": "已排除", "move_intent": "待核对",
              "moved": "已移动", "undo_intent": "待核对", "restored": "已撤回", "skip": "跳过"}
    for i, row in enumerate(job["rows"], 1):
        state = "撤回待核对" if row.get("undo_blocked") else states[row["state"]]
        lines.append(f"{i}. {row['name']} → 课程整理/{row['course']}/ 〔{state}{row.get('note','')}〕")
    token = job["token"]
    if job["phase"] == "preview":
        lines.append(f"确认整理 {token}；要跳过第 2 项可发「排除 {token} 2」。")
    elif job["phase"] in {"moving", "paused"}:
        lines.append(f"继续或恢复请发「确认整理 {token}」，已移动项可用「撤回整理 {token}」。")
    elif any(r["state"] in {"moved", "undo_intent"} for r in job["rows"]):
        lines.append(f"撤回整理 {token}")
    return "\n".join(lines)


class Tasks:
    def __init__(self, db, root, owner):
        self.db = db
        self.root = root
        self.owner = owner
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("CREATE TABLE IF NOT EXISTS jobs (owner TEXT, token TEXT, payload TEXT, PRIMARY KEY(owner,token))")
        db.execute("CREATE TABLE IF NOT EXISTS receipts (owner TEXT, event TEXT, reply TEXT, PRIMARY KEY(owner,event))")
        db.execute("CREATE TABLE IF NOT EXISTS file_searches (owner TEXT, token TEXT, event TEXT, expires REAL, root TEXT, "
                   "rows TEXT, used INTEGER DEFAULT 0, PRIMARY KEY(owner,token), UNIQUE(owner,event))")

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def get(self, token=""):
        sql = "SELECT payload FROM jobs WHERE owner=?"
        row = (self.db.execute(sql + " AND token=?", (self.owner, token)) if token else
               self.db.execute(sql + " ORDER BY rowid DESC LIMIT 1", (self.owner,))).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, job):
        self.db.execute("INSERT INTO jobs VALUES(?,?,?) ON CONFLICT(owner,token) DO UPDATE SET payload=excluded.payload",
                        (self.owner, job["token"], json.dumps(job, ensure_ascii=False)))

    def request(self, event, command):
        op, token, numbers = command
        if op in {"status", "help"}:
            return self.prepare(op, token, numbers)
        with self.transaction():
            old = self.db.execute("SELECT reply FROM receipts WHERE owner=? AND event=?", (self.owner, event)).fetchone()
            if old:
                # A repeated QQ event must never start or resume a paused operation.
                return old[0], None
            reply, run = self.prepare(op, token, numbers)
            self.db.execute("INSERT INTO receipts VALUES(?,?,?)", (self.owner, event, reply))
            return reply, run

    def prepare(self, op, token, numbers):
        if op == "help":
            return HELP, None
        latest = self.get()
        job = self.get(token) if token else latest
        if op == "preview":
            if latest and latest["phase"] in ACTIVE:
                return show(latest), None
            rows = inventory(self.root, True)
            if not rows:
                return "没有识别出适合整理的课件。可用「【课程名】文件名.pdf」标明课程。", None
            job = {"token": secrets.token_hex(4), "phase": "preview", "rows": rows, "root": str(self.root)}
        elif not job:
            return "没有找到这份整理任务。发「按课程整理」可以预览。", None
        elif op == "status":
            return show(job), None
        elif op == "stop":
            job["phase"] = {"moving": "paused", "undoing": "undo_paused", "preview": "cancelled"}.get(job["phase"], job["phase"])
        elif op == "exclude":
            if job["phase"] != "preview" or not numbers or any(n < 1 or n > len(job["rows"]) for n in numbers):
                return "只能排除当前预览中的有效序号。", None
            for n in numbers:
                job["rows"][n - 1]["state"] = "excluded"
            # 修改后的清单签发新编号，旧确认失效。
            self.db.execute("DELETE FROM jobs WHERE owner=? AND token=?", (self.owner, job["token"]))
            job["token"] = secrets.token_hex(4)
        elif op in {"move", "undo"}:
            if latest["token"] != job["token"] and latest["phase"] in ACTIVE:
                return "请先处理或停止当前任务。", None
            allowed = {"move": {"preview", "paused", "moving"}, "undo": {"done", "paused", "undo_paused", "undoing", "undone"}}
            if job["phase"] not in allowed[op]:
                return show(job), None
            if str(self.root) != job["root"]:
                return "下载目录已变更，无法按原预览执行。", None
            if op == "undo" and not any(r["state"] in {"move_intent", "moved", "undo_intent"} for r in job["rows"]):
                if job["phase"] == "paused":
                    job["phase"] = "cancelled"
                    self.save(job)
                return show(job), None
            if op == "undo":
                for row in job["rows"]:
                    row.pop("undo_blocked", None)
            if job["token"] != latest["token"]:
                # “停止整理”及“整理进度”始终指向正在操作的那一份清单。
                self.db.execute("UPDATE jobs SET rowid=(SELECT max(rowid)+1 FROM jobs) WHERE owner=? AND token=?",
                                (self.owner, token))
            job["phase"] = "moving" if op == "move" else "undoing"
            self.save(job)
            return "已受理任务 " + token + "。发「整理进度」可查看。", (token, job["phase"])
        else:
            return HELP, None
        self.save(job)
        return show(job), None

    def paths(self, row, create):
        root = checked_dir(self.root)
        name, label = row["name"], row["course"]
        if not name or Path(name).name != name or not label or course(name) != label:
            raise ValueError("预览路径无效。")
        dest = root / "课程整理" / label
        for directory in (dest.parent, dest):
            if create:
                directory.mkdir(exist_ok=True)
            checked_dir(directory)
        return root / name, dest / name

    def transition(self, row, undo):
        """重放已持久化的意图；仅认同一文件，移动使用 Windows 禁止覆盖的 rename。"""
        src, dst = self.paths(row, create=not undo)
        if undo:
            src, dst = dst, src
        before, after = fingerprint(src), fingerprint(dst)
        if before is None and after == row["sig"]:
            pass  # 前次 rename 已成功，进程在写回记录前退出。
        elif before == row["sig"] and after is None:
            if os.name != "nt":
                raise ValueError("此执行器仅支持 Windows。")
            src.rename(dst)
        else:
            raise ValueError("文件已改变或目标同名")
        row["state"] = "restored" if undo else "moved"
        row.pop("note", None)

    def step(self, token, phase):
        with self.transaction():
            job = self.get(token)
            if job["phase"] != phase:
                return False
            undo = phase == "undoing"
            candidates = {"moved", "undo_intent", "move_intent"} if undo else {"pending", "move_intent"}
            rows = reversed(job["rows"]) if undo else iter(job["rows"])
            row = next((r for r in rows if r["state"] in candidates and not (undo and r.get("undo_blocked"))), None)
            if row is None:
                job["phase"] = "undone" if undo else "done"
            else:
                try:
                    if undo and row["state"] == "move_intent":
                        # A pause/crash may have happened before or after the move. Never complete a forward move here.
                        orig = self.root / row["name"]
                        checked_dir(self.root)
                        if fingerprint(orig) == row["sig"]:
                            row["state"] = "pending"
                        else:
                            self.transition(row, True)
                    elif row["state"] in {"pending", "moved"}:
                        src, dst = self.paths(row, create=not undo)
                        if undo:
                            src, dst = dst, src
                        if fingerprint(src) != row["sig"] or fingerprint(dst) is not None:
                            raise ValueError("文件已改变或目标同名")
                        row["state"] = "undo_intent" if undo else "move_intent"
                    else:
                        self.transition(row, undo)
                except (OSError, ValueError) as error:
                    row["note"] = "，" + (str(error) if isinstance(error, ValueError) else "文件不可访问")
                    if undo:
                        row.update(state="moved", undo_blocked=True)
                    else:
                        row["state"] = "skip"
            self.save(job)
            return row is not None

    def claimed_request(self, event):
        # 在调用者的事务内占用 QQ 事件，同一消息重投不能触发第二次上传。
        cursor = self.db.execute("INSERT OR IGNORE INTO receipts VALUES(?,?,?)",
                                 (self.owner, event, ALREADY_HANDLED))
        return cursor.rowcount == 0

    def store_menu(self, event, rows, expires):
        token = secrets.token_hex(4)
        self.db.execute("INSERT INTO file_searches(owner,token,event,expires,root,rows) VALUES(?,?,?,?,?,?)",
                        (self.owner, token, event, expires, str(self.root), json.dumps(rows)))
        return token

    @staticmethod
    def menu(token, rows, expires, title="取件清单"):
        lines = [f"{title} · {token}"]
        lines.extend(f"{i}. {name}" for i, (name, _) in enumerate(rows, 1))
        lines.append(f"可以回「第一份」「只看 PDF」或「把最新的那份发我」。完整取件口令：取文件 {token} 序号")
        return {"text": "\n".join(lines), "choices": token, "expires": expires}

    def refine(self, event, token, criteria, stage, *, pick):
        with self.transaction():
            if self.claimed_request(event):
                return ALREADY_HANDLED
            result = self.db.execute(
                "SELECT rows,expires FROM file_searches WHERE owner=? AND token=? AND root=? AND used=0 AND expires>?",
                (self.owner, token, str(self.root), time.time())).fetchone()
            if not result:
                return "清单已过期或已取件，请重新搜索。"
            saved, expires = result
            original = json.loads(saved)
            formats = _FORMATS.get(criteria.get("format"))
            keyword = criteria.get("keyword", "")
            rows = [(name, sig) for name, sig in original if keyword in Path(name).name.casefold()
                    and (not formats or Path(name).suffix.casefold() in formats)]
            if rows and criteria.get("latest"):
                latest = max(sig[-1] for _, sig in rows)
                rows = [(name, sig) for name, sig in rows if sig[-1] == latest]
            if not rows:
                return "这份清单里没有符合条件的文件，可以换个条件。"
            if pick and len(rows) == 1:
                number = next(i for i, (name, _) in enumerate(original, 1) if name == rows[0][0])
            else:
                number = None
                key = self.store_menu(event, rows, expires)
        if number is not None:
            return self.fetch(token, number, stage)
        menu = self.menu(key, rows, expires)
        if criteria.get("latest") and len(rows) > 1:
            menu["text"] += "\n这几份的修改时间并列最新。"
        return menu

    def file_list(self, event, phrase=None, *, auto=False, recent=False, stage=None, interactive=False):
        # 遍历目录期间不占数据库写锁，停止整理仍能及时受理。
        if phrase is None:
            rows = [(row["name"], row["sig"]) for row in inventory(self.root, False)]
        else:
            since = time.time_ns() - 86400 * 10**9 if recent else None
            rows = search_files(self.root, phrase, since=since)
        with self.transaction():
            now = time.time()
            if (auto or interactive) and self.claimed_request(event):
                return ALREADY_HANDLED
            self.db.execute("DELETE FROM file_searches WHERE expires<=?", (now,))
            prior = self.db.execute("SELECT token,rows,expires FROM file_searches WHERE owner=? AND event=?",
                                    (self.owner, event)).fetchone()
            if prior:
                key, saved, expires = prior
                rows = json.loads(saved)
            elif rows:
                expires = now + 900
                key = self.store_menu(event, rows, expires)
            else:
                if recent:
                    return "最近 24 小时没有匹配的文件。可去掉“刚下载的”再试。"
                return "下载目录顶层暂无文件。" if phrase is None else "下载目录里没有找到匹配的文件。"
        if auto and len(rows) == 1:
            return self.fetch(key, 1, stage)
        title = "最近下载（按修改时间）" if phrase is None else "取件清单"
        menu = self.menu(key, rows, expires, title)
        return menu if auto or interactive else menu["text"]

    def fetch(self, token, number, stage, *, event=None):
        with self.transaction():
            if event is not None and self.claimed_request(event):
                return ALREADY_HANDLED
            hit = self.db.execute("SELECT root,rows,used FROM file_searches WHERE owner=? AND token=? AND expires>?",
                                  (self.owner, token, time.time())).fetchone()
            if not hit or hit[0] != str(self.root):
                return "取件清单已失效，请重新搜索。"
            if hit[2]:
                return "这份清单已经取过件，请查看私聊；需要再次发送时请重新搜索。"
            rows = json.loads(hit[1])
            if not 1 <= number <= len(rows):
                return "序号超出这份清单，请按清单里的序号选择。"
            relative, sig = rows[number - 1]
            self.db.execute("UPDATE file_searches SET used=1 WHERE owner=? AND token=?", (self.owner, token))
        path = self.root / relative
        try:
            path.relative_to(self.root)
            checked_dir(path.parent)
            if fingerprint(path) != sig:
                raise ValueError
            with path.open("rb") as src, (stage / "payload").open("xb") as dst:
                def signature():
                    info = os.fstat(src.fileno())
                    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
                if signature() != sig:
                    raise ValueError
                remaining = sig[2]
                while remaining:
                    chunk = src.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError
                    dst.write(chunk)
                    remaining -= len(chunk)
                if signature() != sig or fingerprint(path) != sig:
                    raise ValueError
        except (ValueError, OSError):
            return "文件已变化、移走或无法复制，请重新搜索。"
        return {"upload_name": path.name}

    def execute(self, event, command, stage=None, choice_token=None, *, interactive=False):
        if command[0] in {"refine", "pick_match"}:
            return self.refine(event, choice_token, command[1], stage, pick=command[0] == "pick_match")
        if command[0] in {"send_file", "send_recent"}:
            return self.file_list(event, command[1], auto=True, recent=command[0] == "send_recent", stage=stage)
        if command[0] == "choose":
            return self.fetch(choice_token, command[2][0], stage, event=event)
        if command[0] in {"list", "search"}:
            return self.file_list(event, command[1] or None, interactive=interactive)
        if command[0] == "fetch":
            return self.fetch(command[1], command[2][0], stage)
        reply, run = self.request(event, command)
        if run:
            while self.step(*run):
                pass
            with self.transaction():
                reply = show(self.get(run[0]))
                self.db.execute("UPDATE receipts SET reply=? WHERE owner=? AND event=?", (reply, self.owner, event))
        return reply


def main(*, root=None, database=None):
    request = json.load(sys.stdin)
    owner = os.getenv("MUTSUMI_DESKTOP_OWNER_QQ", "").strip()
    if not owner.isascii() or not owner.isdigit() or request["uid"] != owner:
        raise ValueError("未授权。")
    command = parse(request["text"])
    if not command:
        raise ValueError("未识别的下载指令。")
    path = database or Path(__file__).resolve().parents[1] / "download_tasks.sqlite3"
    with sqlite3.connect(path, isolation_level=None) as db:
        tasks = Tasks(db, root or download_folder(), owner)
        stage = Path(request["stage"]) if command[0] in {"fetch", "choose", "send_file", "send_recent", "pick_match"} else None
        print(json.dumps(tasks.execute(request["event"], command, stage, request.get("choice_token"),
                                       interactive=True), ensure_ascii=True))


if __name__ == "__main__":
    main()
