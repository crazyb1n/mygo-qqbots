import socket
import unittest
from unittest.mock import patch

from src import link_reader as reader


class LinkReaderTest(unittest.TestCase):
    def test_article_and_video_evidence(self):
        page = b"<title>Update</title><nav>MENU</nav><article><p>Meet at the north gate.</p></article><script>bad()</script>"
        with patch.object(reader, "_request", return_value=("", "text/html; charset=utf-8", page)):
            label, body = reader.read(reader.Link("https://example.com/"))
        self.assertEqual(label, "网页正文节选")
        self.assertIn("north gate", body)
        self.assertNotIn("MENU", body)
        self.assertNotIn("bad()", body)
        video = b'<meta property="og:title" content="Quartet"><meta property="og:description" content="Rehearsal"><p>Recommended video</p>'
        self.assertEqual(reader._page("https://www.bilibili.com/video/1", "text/html", video),
                         ("视频页标题和简介", "Quartet Rehearsal"))

    def test_redirect_target_is_checked_before_connect(self):
        row = (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 80))
        with patch.object(reader.socket, "getaddrinfo", return_value=[row]), patch.object(reader.socket, "socket") as connect:
            with self.assertRaises(ValueError):
                reader._request("http://127.0.0.1/", 0)
            connect.assert_not_called()
        with patch.object(reader, "_request", side_effect=[("http://127.0.0.1/", "", b""), ValueError()]) as get:
            card = reader.Link("https://example.com/", "群分享了排练时间")
            self.assertEqual(reader.read(card), ("QQ 分享卡片", card.card))
            self.assertEqual(get.call_args.args[0], "http://127.0.0.1/")
        for url in ("file:///x", "https://user@example.com/", "http://127.0.0.1:3001/"):
            with self.assertRaises(ValueError):
                reader._parse(url)

    def test_qq_card_and_short_link(self):
        parts = [{"type": "json", "data": {"data": '{"meta":{"detail_1":{"qqdocurl":"https://b23.tv/test","title":"演出","preview":"https://example.com/cover"}}}'}}]
        self.assertEqual(reader.extract(parts), [reader.Link("https://b23.tv/test", "演出")])
        self.assertEqual(reader.extract([{"type": "text", "data": {"text": "小睦看看 b23.tv/test。"}}]),
                         [reader.Link("https://b23.tv/test")])
