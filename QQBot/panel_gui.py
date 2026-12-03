"""QQ 机器人控制面板 - 桌面 GUI (PySide6)

功能：启停机器人 / NapCat、调整回复概率、开关功能、查看日志、局域网访问地址。
"""
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QCheckBox, QDoubleSpinBox, QSpinBox, QPlainTextEdit,
    QGroupBox, QFrame, QMessageBox, QLineEdit, QListWidget,
)

sys.path.insert(0, str(Path(__file__).parent))
import panel_core as core


class PanelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("QQ 机器人控制面板")
        self.resize(860, 640)
        self.cfg = core.load_config()
        self._build_ui()
        self._load_cfg_to_ui()
        self._start_http()
        # 状态刷新定时器
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_status)
        self.timer.start(3000)
        self._refresh_status()

    def _start_http(self):
        import socket
        import panel_http
        self.http_server = panel_http.start_http_server()
        try:
            ip = socket.gethostbyname(socket.gethostname())
            self.http_addr = f"http://{ip}:8765"
        except Exception:
            self.http_addr = "http://127.0.0.1:8765"
        self.lbl_http.setText(f"局域网面板：{self.http_addr}  （手机连同一WiFi，浏览器打开）")

    def _copy_addr(self):
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(self.http_addr)
        QMessageBox.information(self, "已复制", f"地址已复制：{self.http_addr}")

    # ---------- UI 构建 ----------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # 顶部：状态 + 启停按钮
        top = QFrame()
        top.setFrameShape(QFrame.StyledPanel)
        top_layout = QHBoxLayout(top)
        self.lbl_bot = QLabel("机器人：未知")
        self.lbl_napcat = QLabel("NapCat：未知")
        self.btn_bot = QPushButton("启动机器人")
        self.btn_bot.clicked.connect(self._toggle_bot)
        self.btn_napcat = QPushButton("启动 NapCat")
        self.btn_napcat.clicked.connect(self._toggle_napcat)
        self.btn_restart = QPushButton("重启机器人")
        self.btn_restart.clicked.connect(self._restart_bot)
        top_layout.addWidget(self.lbl_bot)
        top_layout.addWidget(self.lbl_napcat)
        top_layout.addStretch(1)
        top_layout.addWidget(self.btn_bot)
        top_layout.addWidget(self.btn_napcat)
        top_layout.addWidget(self.btn_restart)
        root.addWidget(top)

        # 局域网 HTTP 面板
        http_box = QFrame()
        http_box.setFrameShape(QFrame.StyledPanel)
        http_layout = QHBoxLayout(http_box)
        self.lbl_http = QLabel("局域网面板：启动中…")
        self.btn_copy = QPushButton("复制地址")
        self.btn_copy.clicked.connect(self._copy_addr)
        http_layout.addWidget(QLabel("🌐"))
        http_layout.addWidget(self.lbl_http)
        http_layout.addStretch(1)
        http_layout.addWidget(self.btn_copy)
        root.addWidget(http_box)

        # 中部：功能开关 + 参数
        mid = QHBoxLayout()

        switch_box = QGroupBox("功能开关")
        sw = QVBoxLayout(switch_box)
        self.cb_speaking = QCheckBox("🔇 总发言开关（关=机器人不出声）")
        self.cb_special = QCheckBox("固定接梗（人物梗/群规等）")
        self.cb_meme = QCheckBox("原作梗接梗")
        self.cb_homework = QCheckBox("解题功能")
        self.cb_image = QCheckBox("图片/视频识别")
        self.cb_summary = QCheckBox("群聊上下文摘要")
        for cb in (self.cb_speaking, self.cb_special, self.cb_meme, self.cb_homework, self.cb_image, self.cb_summary):
            sw.addWidget(cb)
        self.btn_save_switch = QPushButton("保存开关")
        self.btn_save_switch.clicked.connect(self._save_switches)
        sw.addWidget(self.btn_save_switch)
        mid.addWidget(switch_box, 1)

        param_box = QGroupBox("参数调整")
        pg = QGridLayout(param_box)
        pg.addWidget(QLabel("接话概率 (0~1)"), 0, 0)
        self.sp_reply = QDoubleSpinBox()
        self.sp_reply.setRange(0, 1)
        self.sp_reply.setSingleStep(0.05)
        pg.addWidget(self.sp_reply, 0, 1)
        pg.addWidget(QLabel("图片回复概率"), 1, 0)
        self.sp_image = QDoubleSpinBox()
        self.sp_image.setRange(0, 1)
        self.sp_image.setSingleStep(0.05)
        pg.addWidget(self.sp_image, 1, 1)
        pg.addWidget(QLabel("冷却秒数"), 2, 0)
        self.sp_cooldown = QSpinBox()
        self.sp_cooldown.setRange(1, 120)
        pg.addWidget(self.sp_cooldown, 2, 1)
        pg.addWidget(QLabel("历史轮数"), 3, 0)
        self.sp_history = QSpinBox()
        self.sp_history.setRange(2, 50)
        pg.addWidget(self.sp_history, 3, 1)
        self.btn_save_param = QPushButton("保存参数（需重启机器人生效）")
        self.btn_save_param.clicked.connect(self._save_params)
        pg.addWidget(self.btn_save_param, 4, 0, 1, 2)
        mid.addWidget(param_box, 1)

        root.addLayout(mid)

        # 白名单管理
        wl_box = QGroupBox("QQ 群白名单（只在白名单群回复；留空=全群回复）")
        wl = QHBoxLayout(wl_box)
        self.wl_list = QListWidget()
        self.wl_list.setMaximumHeight(90)
        wl.addWidget(self.wl_list, 1)
        wl_right = QVBoxLayout()
        self.wl_input = QLineEdit()
        self.wl_input.setPlaceholderText("输入群号")
        wl_right.addWidget(self.wl_input)
        btn_row = QHBoxLayout()
        self.btn_wl_add = QPushButton("添加")
        self.btn_wl_add.clicked.connect(self._add_whitelist)
        self.btn_wl_rm = QPushButton("删除选中")
        self.btn_wl_rm.clicked.connect(self._remove_whitelist)
        self.btn_wl_save = QPushButton("保存白名单")
        self.btn_wl_save.clicked.connect(self._save_whitelist)
        btn_row.addWidget(self.btn_wl_add)
        btn_row.addWidget(self.btn_wl_rm)
        btn_row.addWidget(self.btn_wl_save)
        wl_right.addLayout(btn_row)
        wl.addLayout(wl_right)
        root.addWidget(wl_box)

        # 日志区
        log_box = QGroupBox("实时日志")
        log_layout = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        log_layout.addWidget(self.log_view)
        self.btn_refresh_log = QPushButton("刷新日志")
        self.btn_refresh_log.clicked.connect(self._refresh_log)
        log_layout.addWidget(self.btn_refresh_log)
        root.addWidget(log_box, 1)

        # 底部：局域网访问地址
        self.lbl_lan = QLabel("局域网访问地址：启动后显示")
        root.addWidget(self.lbl_lan)

    # ---------- 配置 UI ----------
    def _load_cfg_to_ui(self):
        c = self.cfg
        self.cb_speaking.setChecked(c.get("enable_speaking", True))
        self.cb_special.setChecked(c.get("enable_special", True))
        self.cb_meme.setChecked(c.get("enable_meme", True))
        self.cb_homework.setChecked(c.get("enable_homework", True))
        self.cb_image.setChecked(c.get("enable_image", True))
        self.cb_summary.setChecked(c.get("enable_summary", True))
        self.sp_reply.setValue(float(c.get("reply_rate", 0.3)))
        self.sp_image.setValue(float(c.get("image_reply_rate", 0.3)))
        self.sp_cooldown.setValue(int(c.get("cooldown_seconds", 10)))
        self.sp_history.setValue(int(c.get("history_turns", 10)))
        # 白名单
        self.wl_list.clear()
        for g in c.get("allowed_groups", []):
            self.wl_list.addItem(str(g))

    def _add_whitelist(self):
        text = self.wl_input.text().strip()
        if not text.isdigit():
            QMessageBox.warning(self, "提示", "请输入纯数字群号")
            return
        if text not in [self.wl_list.item(i).text() for i in range(self.wl_list.count())]:
            self.wl_list.addItem(text)
        self.wl_input.clear()

    def _remove_whitelist(self):
        row = self.wl_list.currentRow()
        if row >= 0:
            self.wl_list.takeItem(row)

    def _save_whitelist(self):
        groups = [int(self.wl_list.item(i).text()) for i in range(self.wl_list.count())]
        core.save_config({"allowed_groups": groups})
        self.cfg = core.load_config()
        QMessageBox.information(self, "已保存", "白名单已保存（需重启机器人完全生效）")

    def _save_switches(self):
        cfg = {
            "enable_speaking": self.cb_speaking.isChecked(),
            "enable_special": self.cb_special.isChecked(),
            "enable_meme": self.cb_meme.isChecked(),
            "enable_homework": self.cb_homework.isChecked(),
            "enable_image": self.cb_image.isChecked(),
            "enable_summary": self.cb_summary.isChecked(),
        }
        core.save_config(cfg)
        self.cfg = core.load_config()
        QMessageBox.information(self, "已保存", "开关已保存（重启机器人后完全生效）")

    def _save_params(self):
        cfg = {
            "reply_rate": self.sp_reply.value(),
            "image_reply_rate": self.sp_image.value(),
            "cooldown_seconds": self.sp_cooldown.value(),
            "history_turns": self.sp_history.value(),
        }
        core.save_config(cfg)
        self.cfg = core.load_config()
        QMessageBox.information(self, "已保存", "参数已保存，建议重启机器人使其生效")

    # ---------- 进程控制 ----------
    def _toggle_bot(self):
        st = core.get_status()
        if st["bot_running"]:
            r = core.stop_bot()
            QMessageBox.information(self, "停止", r["msg"])
        else:
            r = core.start_bot()
            QMessageBox.information(self, "启动", r["msg"])
        self._refresh_status()

    def _toggle_napcat(self):
        st = core.get_status()
        if st["napcat_running"]:
            r = core.stop_napcat()
        else:
            r = core.start_napcat()
        QMessageBox.information(self, "NapCat", r["msg"])
        self._refresh_status()

    def _restart_bot(self):
        r = core.restart_bot()
        QMessageBox.information(self, "重启", r["msg"])
        self._refresh_status()

    # ---------- 状态 / 日志刷新 ----------
    def _refresh_status(self):
        st = core.get_status()
        self.lbl_bot.setText("机器人：运行中" if st["bot_running"] else "机器人：已停止")
        self.lbl_napcat.setText("NapCat：运行中" if st["napcat_running"] else "NapCat：已停止")
        self.btn_bot.setText("停止机器人" if st["bot_running"] else "启动机器人")
        self.btn_napcat.setText("停止 NapCat" if st["napcat_running"] else "启动 NapCat")

    def _refresh_log(self):
        self.log_view.setPlainText(core.tail_log(500))


def main():
    app = QApplication(sys.argv)
    win = PanelWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
