# 若叶睦 QQ 机器人

若叶睦是基于 NoneBot2 和 OneBot 11 的 QQ 机器人，支持若叶睦／墨提斯群聊和私聊、图片与合并转发识别、截图解题、网页摘要、黄瓜农场、到点提醒，以及主人私聊中的下载助手和电脑任务。

## 运行

需要 Python 3.12、对应账号的 NapCat，以及可用的对话和视觉模型。在 Windows PowerShell 中执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item QQBot/.env.example QQBot/.env
Copy-Item QQBot/panel_config.example.json QQBot/panel_config.json
```

编辑 `QQBot/.env`，填写模型和 OneBot 连接，并设置自己的群白名单。然后执行 `.\.venv\Scripts\python.exe -X utf8 bot.py`。也可以从 `QQBot` 内运行它自己的 `bot.py`。需要调模型时按各网关配置设置对应的 `*_BASE_URL`、`*_API_KEY` 和 `*_MODEL`。语音、Live2D、点歌、外部卡片及第三方机器人联动需要相应本地服务或素材。

## 常用入口

- 群聊用 @、点名或引用机器人发言触发。群里引用合并转发后说「读一下这份聊天记录里的图」，私聊可直接发送合并转发。多图记录最多抽读 6 张，回复列出实际读到的张数。
- 发截图后问「这题怎么做」可先提取题面。可用「记住」写入本群经验。
- 私聊可用「明天下午三点提醒我交作业」「每天八点提醒我」或「取消提醒」。
- 下载助手和电脑任务要求配置单一 `MUTSUMI_DESKTOP_OWNER_QQ`，且仅在主人好友私聊中启用。文件整理使用预览、确认和撤回编号。

## 离线检查

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/check.py
.\.venv\Scripts\python.exe -X utf8 tools/test.py
```

仓库提供若叶睦的源代码、共用模块、样例配置及离线测试。账号绑定、群成员自定义梗、聊天记录、经验库、密钥、机器人素材及运行数据都由部署者在本机管理。
