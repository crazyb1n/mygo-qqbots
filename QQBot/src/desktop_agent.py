"""主人 QQ 私聊派发的本机 Agent。模型只选择工具，工具在当前 Windows 账户执行。"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

if __package__:
    from .download_tasks import checked_dir, download_folder, fingerprint, search_files
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from download_tasks import checked_dir, download_folder, fingerprint, search_files

GUIDE = """你是用户电脑上的任务执行器。逐步选择工具，每次仅输出一个 JSON 对象。
工具：
{"tool":"find_pdf","terms":["民法","讲义"]} 在下载目录按文件名搜索 PDF。关键词取自主人原话，拆开课程和文档类型，不加日期、动作、扩展名。若没有文件名条件可给空数组。
{"tool":"pdf_page","page":"contents"} 定位目录，或 page 用从1开始的整数定位指定页。必须先 find_pdf 成功。
{"tool":"disk"} 查询下载目录所在盘的空间。
{"tool":"start_app","app":"记事本"} 打开记事本或计算器，app 只能是主人明确要求的这两个名称之一。这只负责启动，不执行输入、计算或保存。
{"tool":"unsupported"} 主人要做的事超出工具能力。
以工具返回的实际状态决定下一步。用户要开 PDF、翻页或取页图时先查文件再选页，只打开文件选第一页。不得把涉及其他软件、删除、编辑或发送给第三方的任务替换成上述任务。"""
CAPABILITIES = "现在我能打开记事本或计算器，查下载盘剩余空间，也能在下载目录找 PDF、打开指定页、把页图发回这段私聊。"


class TaskError(ValueError):
    """可原样返回主人的本机任务结果。"""


def start_app(name):
    binary = {"计算器": "calc.exe", "记事本": "notepad.exe"}[name]
    system = Path(os.environ["SystemRoot"]) / "System32"
    subprocess.Popen([str(system / binary)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_page(path, page):
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(variable)
        if base:
            edge = Path(base) / "Microsoft/Edge/Application/msedge.exe"
            if edge.is_file():
                subprocess.Popen([str(edge), "--new-window", path.as_uri() + f"#page={page}"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
    return False


def snapshot(path, sig):
    checked_dir(path.parent)
    if sig[2] > 64 * 1024**2:
        raise TaskError("这份 PDF 超过 64 MB，本次没有打开。")
    def identity(info):
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
    if fingerprint(path) != sig:
        raise TaskError("文件已变化，请重新发起任务。")
    with path.open("rb") as source:
        if identity(os.fstat(source.fileno())) != sig:
            raise TaskError("文件已变化，请重新发起任务。")
        data = source.read(sig[2] + 1)
        if len(data) != sig[2] or identity(os.fstat(source.fileno())) != sig:
            raise TaskError("读取时文件发生变化，请重新发起任务。")
    return data


def locate_and_render(data, target, output):
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(data) as doc:
        if target == "contents":
            number = None
            for idx in range(min(len(doc), 50)):
                page = doc[idx]
                try:
                    text = page.get_textpage().get_text_bounded()
                finally:
                    page.close()
                heads = ["".join(line.lower().split()) for line in text.splitlines()[:12]]
                if any(h in {"目录", "目錄", "contents", "tableofcontents"} for h in heads):
                    number = idx + 1
                    break
            if number is None:
                raise TaskError(f"检查了前 {min(len(doc), 50)} 页，没有识别到目录标题。扫描版可以告诉我具体页码。")
        elif type(target) is int and 1 <= target <= len(doc):
            number = target
        else:
            raise TaskError(f"文件一共 {len(doc)} 页，请给我有效的 PDF 页码。")
        page = doc[number - 1]
        width, height = page.get_size()
        if min(width, height) <= 0:
            raise TaskError("这一页的尺寸无法读取。")
        bitmap = page.render(scale=min(2.5, 1800 / max(width, height)))
        try:
            bitmap.to_pil().save(output, "PNG")
        finally:
            bitmap.close()
        return number, len(doc)


def run_goal(goal, root, stage, decide, opener=open_page):
    messages = [{"role": "system", "content": GUIDE}, {"role": "user", "content": goal}]
    selected = None
    for _ in range(4):
        action = decide(messages)
        if not isinstance(action, dict):
            raise TaskError("Agent 没有返回可执行的操作。")
        tool = action.get("tool")
        if tool == "start_app":
            app = action.get("app")
            if app not in ("计算器", "记事本") or app not in goal or not re.search(r"打开|启动", goal) or re.search(r"(?:不要|不用|别|不必|不)(?:打开|启动)", goal):
                return {"text": "没有确定要打开哪个应用。"}
            start_app(app)
            return {"text": f"已在电脑上发起启动{app}的请求。"}
        if tool == "disk":
            space = shutil.disk_usage(checked_dir(root))
            return {"text": f"下载目录所在盘剩余 {space.free / 1024**3:.1f} GB，共 {space.total / 1024**3:.1f} GB。"}
        if tool == "find_pdf":
            terms = action.get("terms")
            if (not isinstance(terms, list) or len(terms) > 6 or
                    any(not isinstance(t, str) or not t.strip() or len(t) > 60 or
                        t.casefold() not in goal.casefold() for t in terms)):
                raise TaskError("没有识别到可靠的文件名，请带上文件名关键词再试。")
            rows = search_files(root, " ".join(terms), suffix=".pdf")
            if not rows:
                return {"text": "下载目录里没有找到符合这次描述的 PDF。"}
            newest = bool(re.search(r"最新|最近修改|最后修改", goal))
            if len(rows) > 1 and (not newest or rows[0][1][-1] == rows[1][1][-1]):
                return {"text": "有多份可能的 PDF，请在电脑任务里补上文件名：\n" +
                        "\n".join(name for name, _ in rows[:5])}
            name, sig = rows[0]
            selected = (root / name, sig)
            observation = {"selected": True, "next": "pdf_page"}
        elif tool == "pdf_page" and selected:
            path, sig = selected
            target = action.get("page")
            if ("目录" in goal or "目錄" in goal) and target != "contents":
                raise TaskError("没有确认目录位置，本次没有发送页图。")
            explicit = re.search(r"第\s*(\d+)\s*页", goal)
            if explicit and target != "contents" and target != int(explicit[1]):
                raise TaskError("没有确认你指定的页码，请重试。")
            number, count = locate_and_render(snapshot(path, sig), target, stage / "page.png")
            text = f"{path.name}，第 {number}/{count} 页" + ("（目录）。" if target == "contents" else "。")
            show = bool(re.search(r"打开|開啟", goal)) and not re.search(r"(?:别|不要|不用|无需|不必|不)打开", goal)
            if show:
                checked_dir(path.parent)
                if fingerprint(path) != sig:
                    raise TaskError("文件已变化，请重新发起任务。")
                text += "已请求 Edge 打开这一页。" if opener(path, number) else "这台电脑没有找到 Edge。"
            return {"text": text, "image": not show or bool(re.search(r"截|页图|图片|发给?我|传给?我", goal))}
        else:
            return {"text": CAPABILITIES}
        messages.extend([{"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
                         {"role": "user", "content": "本机工具结果：" + json.dumps(observation)}])
    return {"text": "这次没有在步数限制内完成。"}


def run_request(req):
    uid = req.get("uid", "")
    if not isinstance(uid, str) or not uid.isascii() or not uid.isdigit() or uid != os.environ.get("MUTSUMI_DESKTOP_OWNER_QQ"):
        raise TaskError("未授权。")
    import httpx2
    from openai import OpenAI
    with OpenAI(api_key=os.environ["MUTSUMI_PERSONA_API_KEY"], base_url="https://api.commandcode.ai/provider/v1",
                http_client=httpx2.Client(trust_env=False), timeout=20, max_retries=0) as client:
        def decide(messages):
            reply = client.chat.completions.create(model=os.environ["MUTSUMI_PERSONA_MODEL"], messages=messages,
                        reasoning_effort="off", temperature=0, max_tokens=180)
            raw = (reply.choices[0].message.content or "").strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = raw.split("\n", 1)[-1][:-3].strip()
            return json.loads(raw)
        return run_goal(req["goal"], download_folder(), Path(req["stage"]), decide)


if __name__ == "__main__":
    try:
        result = run_request(json.load(sys.stdin))
    except json.JSONDecodeError:
        result = {"text": "Agent 没有返回有效操作，请再试一次。"}
    except TaskError as exc:
        result = {"text": str(exc)[:150]}
    except Exception as exc:
        result = {"text": f"本机任务没能完成（{type(exc).__name__}）。"}
    print(json.dumps(result, ensure_ascii=True))
