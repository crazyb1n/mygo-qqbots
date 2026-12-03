"""LLM 降级通道（2026-10-10；2026-11-07 修复"脑子坏了"）。

背景：两只 bot 共用同一把 commandcode key，它的 5 小时额度一满，两只一起哑掉，
群里表现为刷 "[AI异常] 大脑开小差了：RateLimitError"。

接法（调用方一行不用改，chat.completions.create 签名兼容）：
    from .llm_fallback import build_client
    client = build_client(AsyncOpenAI(api_key=..., base_url=...))

备用网关：默认科大 AI 网关（Qwen3.6-35B-A3B，用户自己的学校额度；2026-10-10 实测可用。
付费模型余额为 0，不要用）。用 .env 覆盖：
    FALLBACK_BASE_URL / FALLBACK_API_KEY / FALLBACK_MODEL
未配置 FALLBACK_API_KEY 时回退读 AGENT_API_KEY（薇欧拉侧直接复用她的 agent 配置）。


================================ 2026-11-07 修复 ================================

用户原话：「为什么脑子坏了，一直出问题」。查下来是**三个独立故障叠在一起**，
每一个都能单独让她哑掉，所以表现成"时不时抽一下"。

【故障 1：备用网关太慢，被调用方的超时砍掉】
    Qwen3.6 是**思考型**模型：一句 5 个字的回答也要先想 11~17 秒（实测）。
    而 `_proactive_gate` 的超时是 **10 秒**（PROACTIVE_GATE_TIMEOUT 默认值）。
    → 主网关一挂、切到备用，备用还没想完就被 `asyncio.wait_for` 掐死，
      日志里是 `[PROACTIVE GATE] 调用失败 TimeoutError`，**按不回处理**。
    全日志共 135 次，其中 55 次紧跟在主网关失败之后 —— 也就是"降级了但没兜住"。
    修法：给备用请求加 `chat_template_kwargs.enable_thinking = False`。
    实测 12~17 秒 → **0.3~1.7 秒**（同一问题、同一模型）。

【故障 2：额度类错误不触发降级】
    主网关在并发打满时返回 400 `tier_limit_exceeded`
    （原文 `membership concurrency limit exceeded: 21/20`）。
    它是 `BadRequestError`，状态码 400 不在 `_RETRY_STATUS`、类名也不在 `_RETRY_ERRORS`
    → `_should_fallback()` 返回 False → **直接抛给调用方，连备用都不试**。
    修法：按错误码文本识别 `tier_limit_exceeded` / `insufficient_balance` 这类
    "这个网关现在不行"，一并走降级。

【故障 3：三只 bot 共用一个 key，没人管并发】
    若叶睦 / 薇欧拉 / 千早爱音共用同一把 key（实测 key 指纹一致），
    主网关的会员并发上限是 **20**。群聊一热闹，三只 bot 的
    "主对话 + 主动搭话门 + 摘要 + ORCH" 同时打过去，很轻松超过 20。
    实测：并发 20 以内 20/20 成功；一到 25 就有 5 个 400。
    修法：进程内加信号量（默认主 8 / 备 4），把单进程峰值压到安全区。
"""
import asyncio
import os
from typing import Optional

import httpx2
from openai import AsyncOpenAI

FALLBACK_BASE_URL = os.getenv("FALLBACK_BASE_URL", "https://ai-apigateway.must.edu.mo/openhub/v1")
FALLBACK_API_KEY = (os.getenv("FALLBACK_API_KEY", "")
                    or os.getenv("AGENT_API_KEY", ""))
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "Qwen3.6-35B-A3B")

# 这些情况下认为"主网关不可用"，值得切备用：额度限流 / 网关 5xx / 连不上 / 超时
_RETRY_STATUS = {429, 500, 502, 503, 504}
_RETRY_ERRORS = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}

#: 400 里**其实该降级**的业务错误码（状态码是 4xx，但性质是"这个网关现在不行"）。
#: 🔴 2026-11-07 实锤：主网关并发打满时返回
#:    ``400 tier_limit_exceeded / membership concurrency limit exceeded: 21/20``，
#:    而 400 既不在 _RETRY_STATUS 也不在 _RETRY_ERRORS → 降级链根本没触发。
_RETRY_ERROR_CODES = ("tier_limit_exceeded", "insufficient_balance",
                      "coding_plan_exhausted", "concurrency limit")

#: 备用网关的"关思考"开关。
#:
#: 🔴 这是本次最关键的一行：Qwen3.6-35B-A3B 默认会把思考过程跑完再出正文，
#:    实测一句 5 个字的回答要 11~17 秒；关掉之后 0.3~1.7 秒。
#:    备用被当作"兜底"用，慢就等于没兜住（调用方的 wait_for 会先掐断它）。
#:    走 extra_body 是因为这是 vLLM/SGLang 风格的扩展参数，不在 OpenAI 标准里。
_FALLBACK_EXTRA_BODY = {
    "chat_template_kwargs": {"enable_thinking": False},
}

#: 单进程同时打到主/备网关的请求数上限。
#:
#: 🔴 为什么要管：三只 bot 共用一把 key，主网关会员并发上限 **20**。
#:    实测并发 ≤20 全成功，25 就开始 400（`membership concurrency limit exceeded: 21/20`）。
#:    三只 bot 各 6 → 最坏 18，压在阈值下面；备用走学校网关，与主网关额度无关，给 4。
#:    要调整用 .env 的 LLM_PRIMARY_CONCURRENCY / LLM_FALLBACK_CONCURRENCY。
PRIMARY_CONCURRENCY = max(1, int(os.getenv("LLM_PRIMARY_CONCURRENCY", "6") or 6))
FALLBACK_CONCURRENCY = max(1, int(os.getenv("LLM_FALLBACK_CONCURRENCY", "4") or 4))

#: 信号量**按事件循环**分开存。
#:
#: 🔴 为什么不在模块级直接建 `asyncio.Semaphore`：3.10+ 的 Semaphore 一旦进入
#:    等待状态就会绑定当前 event loop，之后换一个 loop 再用会抛
#:    ``RuntimeError: ... is bound to a different event loop``。
#:    NoneBot 正常只有一个 loop，但测试里每个 `asyncio.run` 都是一个新 loop ——
#:    这种"只在换 loop 时炸"的坑最难查，所以一开始就按 loop 分开。
_SLOTS: dict[tuple[int, str], asyncio.Semaphore] = {}


def _slots(kind: str, limit: int) -> asyncio.Semaphore:
    key = (id(asyncio.get_running_loop()), kind)
    sem = _SLOTS.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _SLOTS[key] = sem
    return sem



def _should_fallback(exc: BaseException) -> bool:
    if getattr(exc, "status_code", None) in _RETRY_STATUS:
        return True
    if type(exc).__name__ in _RETRY_ERRORS:
        return True
    # 额度/并发类 4xx：状态码看着"不该重试"，但性质是网关侧容量问题，切备用是对的
    text = str(exc).lower()
    return any(code in text for code in _RETRY_ERROR_CODES)


def _quiet_body(body: dict) -> dict:
    """给备用请求塞上"别思考"的开关，保留调用方原有的 extra_body。"""
    merged = dict(body or {})
    template = dict(merged.get("chat_template_kwargs") or {})
    template.setdefault("enable_thinking", False)
    merged["chat_template_kwargs"] = template
    return merged


class _Completions:
    def __init__(self, primary: AsyncOpenAI, fallback: Optional[AsyncOpenAI],
                 fallback_model: str):
        self._primary = primary
        self._fallback = fallback
        self._fallback_model = fallback_model

    async def create(self, **kwargs):
        try:
            async with _slots("primary", PRIMARY_CONCURRENCY):
                return await self._primary.chat.completions.create(**kwargs)
        except Exception as e:
            if self._fallback is None or not _should_fallback(e):
                raise
            # 400 只打一行摘要：正文可能很长，日志里刷屏反而看不清。
            # 2026-11-07：补上底层原因（ConnectError/超时/代理…），否则只剩
            # "Connection error." 这一句，线上根本分不清是网关挂了还是进程被代理环境坑了。
            cause = getattr(e, "__cause__", None)
            detail = f"{type(cause).__name__}: {str(cause)[:100]}" if cause is not None else "-"
            print(f"[LLM-FALLBACK] 主网关失败({type(e).__name__}: {str(e)[:80]}) cause={detail} "
                  f"-> 切备用模型 {self._fallback_model}", flush=True)
            kw = dict(kwargs)
            kw["model"] = self._fallback_model
            # 备用网关不保证吃 reasoning_effort；去掉它（顶层与 extra_body 里都清）
            kw.pop("reasoning_effort", None)
            body = dict(kw.get("extra_body") or {})
            body.pop("reasoning_effort", None)
            # ★ 关思考：否则 5 个字的回答也要 11~17 秒，被调用方超时砍掉
            kw["extra_body"] = _quiet_body(body)
            # 备用模型是思考型：调用点给的预算（如 2048）常被思考吃光导致正文为空，
            # 统一垫到至少 4096（只抬高上限，不额外计费）。
            try:
                if int(kw.get("max_tokens") or 0) < 4096:
                    kw["max_tokens"] = 4096
            except Exception:
                kw["max_tokens"] = 4096
            async with _slots("fallback", FALLBACK_CONCURRENCY):
                resp = await self._fallback.chat.completions.create(**kw)
            print(f"[LLM-FALLBACK] 备用网关响应成功", flush=True)
            return resp


class _Chat:
    def __init__(self, completions: _Completions):
        self.completions = completions


class FallbackClient:
    """鸭子类型包装：.chat.completions.create 走降级链，其余属性透传给主客户端。"""

    def __init__(self, primary: AsyncOpenAI, fallback: Optional[AsyncOpenAI],
                 fallback_model: str):
        self._primary = primary
        self.chat = _Chat(_Completions(primary, fallback, fallback_model))

    def __getattr__(self, name):
        return getattr(self._primary, name)


def build_client(primary: AsyncOpenAI,
                 fallback_model: str = "") -> AsyncOpenAI:
    """给主客户端套上降级链。未配置备用 key 时原样返回主客户端（不改变行为）。"""
    if not FALLBACK_API_KEY or not FALLBACK_BASE_URL:
        return primary
    # max_retries=1：客户端自带的指数退避会悄悄把一次调用拖到几十秒，
    # 而调用方（主动搭话门 10s、摘要 90s、主对话 150s）各有自己的预算。
    # 少重试、快点把控制权交回降级链，比在同一个坏网关上死磕更划算。
    fallback = AsyncOpenAI(api_key=FALLBACK_API_KEY, base_url=FALLBACK_BASE_URL,
                           max_retries=1,
                           http_client=httpx2.AsyncClient(trust_env=False))
    return FallbackClient(primary, fallback, fallback_model or FALLBACK_MODEL)
