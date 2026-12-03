"""QQ 机器人控制面板 - 局域网 HTTP 接口 + 网页。

API:
  GET  /            -> 网页控制台
  GET  /api/status  -> 状态
  POST /api/start_bot / /api/stop_bot / /api/restart_bot
  POST /api/start_napcat / /api/stop_napcat
  GET  /api/config  -> 读取配置
  POST /api/config  -> 保存配置 (JSON body)
  GET  /api/log     -> 日志
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).parent))
import panel_core as core

PAGE = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QQ 机器人控制面板</title>
<style>
body{font-family:sans-serif;background:#1e1e2e;color:#eee;margin:0;padding:16px}
h1{font-size:20px}.card{background:#2a2a3c;border-radius:8px;padding:16px;margin-bottom:12px}
button{background:#4a4ae0;color:#fff;border:0;border-radius:6px;padding:8px 14px;margin:4px;cursor:pointer}
button.red{background:#d04040}.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.tag{background:#3a3a55;padding:4px 10px;border-radius:12px;font-size:13px}
.switch{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #333}
pre{background:#111;padding:10px;border-radius:6px;max-height:260px;overflow:auto;font-size:12px}
label{font-size:13px}
</style></head><body>
<h1>QQ 机器人控制面板</h1>
<div class="card row">
  <span class="tag" id="bot">机器人：--</span>
  <span class="tag" id="napcat">NapCat：--</span>
  <button onclick="act('start_bot')">启动机器人</button>
  <button class="red" onclick="act('stop_bot')">停止机器人</button>
  <button onclick="act('restart_bot')">重启机器人</button>
  <button onclick="act('start_napcat')">启动NapCat</button>
  <button class="red" onclick="act('stop_napcat')">停止NapCat</button>
</div>
<div class="card">
  <h1>功能开关</h1>
  <div class="switch"><span>总发言开关</span><input type="checkbox" id="sw_enable_speaking"></div>
  <div id="switches"></div>
  <button onclick="saveSwitches()">保存开关</button>
</div>
<div class="card">
  <h1>QQ 群白名单</h1>
  <div id="whitelist"></div>
  <input id="wl_input" placeholder="输入群号" style="width:130px">
  <button onclick="addWl()">添加</button>
  <button onclick="saveWl()">保存白名单</button>
</div>
<div class="card">
  <h1>参数</h1>
  <label>接话概率</label><input id="reply_rate" type="range" min="0" max="1" step="0.05"><span id="reply_rate_v"></span><br>
  <label>图片回复概率</label><input id="image_reply_rate" type="range" min="0" max="1" step="0.05"><span id="image_reply_rate_v"></span><br>
  <label>冷却秒数</label><input id="cooldown" type="number" min="1" max="120" style="width:70px"><br>
  <label>历史轮数</label><input id="history" type="number" min="2" max="50" style="width:70px"><br>
  <button onclick="saveParams()">保存参数</button>
</div>
<div class="card"><h1>日志</h1><button onclick="loadLog()">刷新</button><pre id="log">--</pre></div>
<script>
async function api(path, body){
  const r = await fetch(path, body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  return r.json();
}
async function act(name){ const r = await api('/api/'+name); alert(r.msg); refresh(); }
async function refresh(){
  const s = await api('/api/status');
  document.getElementById('bot').textContent = '机器人：'+(s.bot_running?'运行中':'已停止');
  document.getElementById('napcat').textContent = 'NapCat：'+(s.napcat_running?'运行中':'已停止');
}
const SW_KEYS = [['enable_special','固定接梗'],['enable_meme','原作梗接梗'],['enable_homework','解题'],['enable_image','图片识别'],['enable_summary','群聊摘要']];
async function loadConfig(){
  const c = await api('/api/config');
  // 发言开关：默认开（只有显式 false 才关）
  document.getElementById('sw_enable_speaking').checked = (c.enable_speaking !== false);
  const box = document.getElementById('switches'); box.innerHTML='';
  SW_KEYS.forEach(([k,label])=>{
    const d=document.createElement('div'); d.className='switch';
    d.innerHTML = '<span>'+label+'</span><input type="checkbox" id="sw_'+k+'" '+(c[k]?'checked':'')+'>';
    box.appendChild(d);
  });
  const wl=document.getElementById('whitelist'); wl.innerHTML='';
  (c.allowed_groups||[]).forEach(g=>{
    const d=document.createElement('div'); d.className='switch';
    d.innerHTML='<span>群 '+g+'</span><button class="red" onclick="rmWl('+g+')">删除</button>';
    wl.appendChild(d);
  });
  const set=(id,v)=>{const el=document.getElementById(id);el.value=v;
    const vv=document.getElementById(id+'_v'); if(vv) vv.textContent=v;}
  set('reply_rate', c.reply_rate); set('image_reply_rate', c.image_reply_rate);
  document.getElementById('cooldown').value = c.cooldown_seconds;
  document.getElementById('history').value = c.history_turns;
  document.getElementById('reply_rate').oninput=e=>document.getElementById('reply_rate_v').textContent=e.target.value;
  document.getElementById('image_reply_rate').oninput=e=>document.getElementById('image_reply_rate_v').textContent=e.target.value;
  window._wl = c.allowed_groups || [];
}
let _pendingRm = [];
function rmWl(g){ _pendingRm.push(g); loadConfig(); }
async function addWl(){
  const v=document.getElementById('wl_input').value.trim();
  if(!/^\d+$/.test(v)){ alert('请输入纯数字群号'); return; }
  const cur=window._wl||[];
  if(!cur.includes(Number(v))) cur.push(Number(v));
  window._wl=cur; loadConfig();
}
async function saveWl(){
  let cur=window._wl||[];
  _pendingRm.forEach(g=>{ cur=cur.filter(x=>x!==g); });
  _pendingRm=[];
  await api('/api/config', {allowed_groups:cur}); alert('白名单已保存');
  loadConfig();
}
async function saveSwitches(){
  const body={ enable_speaking: document.getElementById('sw_enable_speaking').checked };
  SW_KEYS.forEach(([k])=> body[k]=document.getElementById('sw_'+k).checked);
  await api('/api/config', body); alert('已保存');
}
async function saveParams(){
  await api('/api/config', {
    reply_rate: parseFloat(document.getElementById('reply_rate').value),
    image_reply_rate: parseFloat(document.getElementById('image_reply_rate').value),
    cooldown_seconds: parseInt(document.getElementById('cooldown').value),
    history_turns: parseInt(document.getElementById('history').value),
  }); alert('已保存');
}
async function loadLog(){
  const r = await fetch('/api/log'); document.getElementById('log').textContent = await r.text();
}
refresh(); loadConfig(); loadLog();
setInterval(refresh, 3000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length:
            return json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        return {}

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html")
        elif path == "/api/status":
            self._send(200, json.dumps(core.get_status()))
        elif path == "/api/config":
            self._send(200, json.dumps(core.load_config(), ensure_ascii=False))
        elif path == "/api/log":
            self._send(200, core.tail_log(300), "text/plain")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = urlparse(self.path).path
        action = path.rsplit("/", 1)[-1]
        if action in ("start_bot", "stop_bot", "restart_bot", "start_napcat", "stop_napcat"):
            fn = getattr(core, action)
            r = fn()
            self._send(200, json.dumps(r, ensure_ascii=False))
        elif path == "/api/config":
            body = self._read_body()
            cfg = core.save_config({k: v for k, v in body.items()})
            self._send(200, json.dumps({"ok": True, "config": cfg}, ensure_ascii=False))
        else:
            self._send(404, json.dumps({"error": "not found"}))


def start_http_server(port: int = 8765, host: str = "127.0.0.1"):
    # 🔴 2026-10-01 主AI 安全修复：原默认值为 "0.0.0.0"（监听所有网卡）。
    #    实测后果：同网段**任何设备**都可在**无凭据**的情况下打开面板 ——
    #    能启停/重启 bot 与 NapCat、读写配置、并拉取含**登录二维码**的日志。
    #    面板是本机运维工具，没有任何理由对局域网开放，故收紧为仅本机回环。
    #    如需远程访问，请改用 SSH 隧道 / 带鉴权的反向代理，**不要**把本行改回 0.0.0.0。
    server = ThreadingHTTPServer((host, port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


if __name__ == "__main__":
    import socket

    srv = start_http_server()
    print("HTTP 面板已启动: http://127.0.0.1:8765  （仅本机；局域网访问已按安全修复关闭）")
    threading.Event().wait()
