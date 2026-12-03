import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from src import desktop_agent as agent


def lecture_pdf():
    # Two searchable pages, requiring no PDF writer in the production environment.
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for title in ("Civil Law", "Contents"):
        page = len(objects) + 1
        stream = f"BT /F1 28 Tf 45 300 Td ({title}) Tj 0 -45 Td /F1 14 Tf (Civil Law - Lecture 3) Tj ET".encode()
        objects.extend([f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 450 400] /Resources << /Font << /F1 3 0 R >> >> /Contents {page+1} 0 R >>".encode(),
                        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"])
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for n in offsets[1:]:
        data.extend(f"{n:010} 00000 n \n".encode())
    return bytes(data) + f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()


class AgentTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.goal = "打开最新的民法讲义，翻到目录，把那页截给我"
        self.path = self.root / "民法讲义.pdf"
        self.path.write_bytes(lecture_pdf())
        self.find = {"tool": "find_pdf", "terms": ["民法", "讲义"]}
        self.decide = Mock(side_effect=[self.find, {"tool": "pdf_page", "page": "contents"}])
        self.open = Mock(return_value=True)

    def run_task(self):
        return agent.run_goal(self.goal, self.root, self.root, self.decide, self.open)

    def test_open_latest_and_render_actual_contents(self):
        old = self.root / "旧民法讲义.pdf"
        old.write_bytes(b"not a pdf")
        os.utime(old, (1, 1))
        result = self.run_task()
        self.assertTrue(result["image"])
        self.assertIn("第 2/2 页", result["text"])
        self.open.assert_called_once_with(self.path, 2)
        self.assertTrue((self.root / "page.png").read_bytes().startswith(b"\x89PNG"))
        self.assertNotIn(str(self.root), str(self.decide.call_args))
        self.assertNotIn(self.path.name, str(self.decide.call_args))

    def test_tied_files_stop_before_open(self):
        other = self.root / "新民法讲义.pdf"
        other.write_bytes(b"other")
        for path in (other, self.path):
            os.utime(path, (1, 1))
        self.assertIn("多份", self.run_task()["text"])
        self.open.assert_not_called()
        self.assertEqual(self.decide.call_count, 1)

    def test_wrong_contents_page_is_not_delivered(self):
        self.decide.side_effect = [self.find, {"tool": "pdf_page", "page": 1}]
        with self.assertRaisesRegex(ValueError, "目录"):
            self.run_task()
        self.open.assert_not_called()

    def test_only_launch_named_application(self):
        with patch.object(agent, "start_app") as launch:
            for goal, requested in (("打开计算器", "记事本"), ("不要打开计算器", "计算器"), ("打开计算器", "计算器")):
                result = agent.run_goal(goal, self.root, self.root, lambda _: {"tool": "start_app", "app": requested})
                self.assertNotIn("image", result)
            launch.assert_called_once_with("计算器")

    def test_unsupported_goal(self):
        self.decide.side_effect = [{"tool": "unknown"}]
        self.assertNotIn("image", self.run_task())
        self.open.assert_not_called()
