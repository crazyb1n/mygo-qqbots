"""从 QQ 分享中读取公开网页。仅使用网页提供的文字。"""
import asyncio
import http.client
import ipaddress
import json
import re
import socket
import ssl
import time
import zlib
from xml.etree import ElementTree
from dataclasses import dataclass
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from nonebot.adapters.onebot.v11 import Message

URL = re.compile(r"""(?i)(?:https?://|www\.|(?<![\w.])b23\.tv/|(?<![\w.])v\.douyin\.com/)[^\s<>"'【】「」《》，。！？；、（）]+""")
ASK = re.compile(r"链接|网址|网页|文章|视频|分享|这篇|这条|这是什么|看看这个|讲了?什么|说了?什么|讲的啥|概括一下|总结一下")
NO_READ = re.compile(r"(?:不要|别|不用|无需)(?:帮我|再|去)?(?:打开|点开|读|看|访问|解析)")
MAX_BYTES = 1024 * 1024
SLOTS = asyncio.Semaphore(3)


@dataclass(frozen=True)
class Link:
    url: str
    card: str = ""
    source: str = "QQ 分享卡片"


def extract(segments):
    found = {}
    if isinstance(segments, str):
        segments = Message(segments)
    for seg in segments or ():
        kind, data = (seg.get("type"), seg.get("data", {})) if isinstance(seg, dict) else (seg.type, seg.data)
        if kind == "text":
            text = str(data.get("text", ""))
            share = re.search(r"复制打开抖音[，,、：: ]*([^\n]{4,350}?)\s*(?=https?://)", text)
            for match in URL.finditer(text):
                url = match[0].rstrip(".,;!?]】")
                if url.endswith(")") and url.count(")") > url.count("("):
                    url = url[:-1]
                if not url.lower().startswith(("http://", "https://")):
                    url = "https://" + url
                if share and re.match(r"https?://(?:v\.|www\.)?douyin\.com/", url, re.I):
                    found.setdefault(url, Link(url, share[1].strip(), "分享文案"))
                else:
                    found.setdefault(url, Link(url))
        elif kind == "xml":
            blob = data.get("data", "")
            if not isinstance(blob, str) or len(blob) > 100000 or "<!" in blob.upper():
                continue
            try:
                document = ElementTree.fromstring(blob)
            except ElementTree.ParseError:
                continue
            url = document.get("url", "")
            if url.startswith(("https://", "http://")):
                note = " ".join((document.findtext(".//" + tag) or "").strip()[:350] for tag in ("title", "summary"))
                found[url] = Link(url, note.strip())
        elif kind in {"json", "share"}:
            if kind == "share":
                items = [data]
            else:
                try:
                    blob = data.get("data", "")
                    card = json.loads(blob) if isinstance(blob, str) and len(blob) <= 100000 else blob
                    meta = card.get("meta", {}) if isinstance(card, dict) else {}
                    items = meta.values() if isinstance(meta, dict) else []
                except (ValueError, TypeError):
                    continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                url = next((u for k in ("qqdocurl", "jumpUrl", "jump_url", "url")
                            if isinstance(u := item.get(k), str) and u.startswith(("https://", "http://"))), "")
                if url:
                    snippet = " ".join(dict.fromkeys(v.strip()[:350] for k in ("title", "desc", "summary", "content")
                                                     if isinstance(v := item.get(k), str) and v.strip()))
                    found[url] = Link(url, snippet)
    return list(found.values())


def _public(addr):
    ip = ipaddress.ip_address(addr)
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        return False
    if ip.version == 6:
        return (not ip.ipv4_mapped and not ip.sixtofour and not ip.teredo
                and ip not in ipaddress.ip_network("64:ff9b::/96")
                and ip not in ipaddress.ip_network("64:ff9b:1::/48"))
    return True


def _parse(url):
    if len(url) > 4096 or re.search(r"[\x00-\x20\x7f\\]", url):
        raise ValueError
    u = urlsplit(url)
    if (u.scheme not in ("http", "https") or not u.hostname or u.username is not None
            or u.password is not None or "%" in u.hostname or u.port not in (None, 80, 443)):
        raise ValueError
    return u


def _addresses(host, port):
    rows = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    # 本机代理给公网域名返回 198.18/15 占位地址。只在这个网段重新查询真实 A 记录。
    if (rows and "." in host and not re.fullmatch(r"[\d.]+", host)
            and all(ipaddress.ip_address(row[4][0]) in ipaddress.ip_network("198.18.0.0/15") for row in rows)):
        resolver = http.client.HTTPSConnection("1.1.1.1", timeout=3, context=ssl.create_default_context())
        try:
            resolver.request("GET", "/dns-query?name=" + quote(host, safe="") + "&type=A",
                             headers={"Accept": "application/dns-json", "Host": "cloudflare-dns.com"})
            with resolver.getresponse() as reply:
                if reply.status != 200:
                    raise ValueError
                result = json.loads(reply.read(20000))
            if result.get("Status") != 0:
                raise ValueError
            rows = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (str(ipaddress.IPv4Address(a["data"])), port))
                    for a in result.get("Answer", []) if a.get("type") == 1]
        finally:
            resolver.close()
    if not rows or any(not _public(a[4][0]) for a in rows):
        raise ValueError
    return rows


def _request(url, deadline):
    u = _parse(url)
    host = u.hostname.encode("idna").decode("ascii")
    port = u.port or (443 if u.scheme == "https" else 80)
    if ("." not in host and ":" not in host) or host.endswith((".local", ".localhost", ".internal")):
        raise ValueError
    addresses = _addresses(host, port)
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return min(4, left)
    # 连接到刚验证的地址；Host 和 TLS 证书验证仍使用原始域名。
    for family, typ, proto, _, target in addresses:
        conn = http.client.HTTPConnection(host, port)
        try:
            conn.sock = socket.socket(family, typ, proto)
            conn.sock.settimeout(remaining())
            conn.sock.connect(target)
            if u.scheme == "https":
                conn.sock = ssl.create_default_context().wrap_socket(conn.sock, server_hostname=host)
            path = quote(u.path or "/", safe="/:@!$&'()*+,;=-._~%")
            query = quote(u.query, safe="=&/:?@!$'()*+,;-%")
            conn.request("GET", urlunsplit(("", "", path, query, "")), headers={
                "Host": u.netloc.encode("idna").decode("ascii"), "User-Agent": "Mozilla/5.0 (compatible; MutsumiLinkReader/1.0)",
                "Accept": "text/html,text/plain,application/xhtml+xml", "Accept-Encoding": "identity"})
            with conn.getresponse() as response:
                if response.status in {301, 302, 303, 307, 308}:
                    return response.getheader("Location") or "", "", b""
                mime = response.getheader("Content-Type", "").lower()
                if response.status != 200 or mime.split(";")[0].strip() not in {"text/html", "application/xhtml+xml", "text/plain"}:
                    raise ValueError
                data = bytearray()
                while len(data) < MAX_BYTES:
                    remaining()
                    part = response.read1(min(65536, MAX_BYTES - len(data)))
                    if not part:
                        break
                    data.extend(part)
                encoding = response.getheader("Content-Encoding", "identity").lower()
                if encoding == "gzip":
                    data = zlib.decompressobj(31).decompress(data, MAX_BYTES)
                elif encoding not in {"identity", ""}:
                    raise ValueError
                return "", mime, bytes(data)
        except (TimeoutError, ssl.SSLError):
            raise
        except OSError:
            if target == addresses[-1][4]:
                raise
        finally:
            conn.close()
    raise OSError


def _clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _page(url, mime, data):
    charset = re.search(r"charset\s*=\s*[\"']?([\w.-]+)", mime)
    if mime.startswith("text/plain"):
        return "网页文字", _clean(data.decode(charset[1] if charset else "utf8", "replace"))[:6500]
    soup = BeautifulSoup(data, "html.parser", from_encoding=charset[1] if charset else None)
    def meta(key):
        tag = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
        return _clean(tag.get("content", "") if tag else "")
    title = meta("og:title") or _clean(soup.title.get_text(" ", strip=True) if soup.title else "")
    desc = meta("og:description") or meta("description")
    if re.search(r"验证码|安全验证|访问验证|just a moment|access denied|captcha", title, re.I):
        return "", ""
    host = urlsplit(url).hostname or ""
    video = any(host == h or host.endswith("." + h) for h in ("bilibili.com", "b23.tv", "douyin.com", "youtu.be", "youtube.com"))
    if video or meta("og:type").startswith("video"):
        if not desc and title.casefold() in {"抖音", "抖音 - 记录美好生活", "哔哩哔哩", "bilibili", "youtube"}:
            return "", ""
        return "视频页标题和简介", _clean(" ".join(dict.fromkeys([title, desc])))[:1000]
    for tag in soup.select("script,style,nav,footer,aside,form,noscript,svg,iframe,template,[hidden]"):
        tag.decompose()
    article = soup.select_one("#js_content,article,main,[role=main]")
    if article is None:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        body = " ".join(paragraphs)
    else:
        body = article.get_text(" ", strip=True)
    if _clean(body):
        return "网页正文节选", (title[:200] + "\n" + _clean(body)[:6500]).strip()
    return "网页标题和简介", _clean(" ".join(dict.fromkeys([title, desc])))[:1000]


def read(link):
    url = link.url
    deadline = time.monotonic() + 12
    try:
        for _ in range(5):
            redirect, mime, data = _request(url, deadline)
            if redirect:
                url = urljoin(url, redirect)
                continue
            label, text = _page(url, mime, data)
            if text:
                return label, text
            break
    except (ValueError, OSError, http.client.HTTPException, UnicodeError, LookupError, zlib.error):
        pass
    return (link.source, link.card) if link.card else ("无法读取", "")


async def read_one(link):
    try:
        await asyncio.wait_for(SLOTS.acquire(), timeout=2)
    except TimeoutError:
        return "读取繁忙", ""
    try:
        return await asyncio.to_thread(read, link)
    finally:
        SLOTS.release()
