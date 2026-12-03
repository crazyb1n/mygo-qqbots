# -*- coding: utf-8 -*-
"""LLM 降级链的回归测试（2026-11-07「脑子坏了」）。

这三条断言对应三个**各自都能让她哑掉**的故障，任何一条回退都会在群里表现成
"时不时不回话"，而日志里只留一行不起眼的 `TimeoutError` —— 所以必须钉在这里。

1. 备用网关必须**关思考**：Qwen3.6 不关思考时一句 5 个字的回答要 11~17 秒，
   而主动搭话门的预算是 10 秒 → 备用还没想完就被掐死。
2. 额度/并发类 400 必须**触发降级**：主网关并发打满返回
   `400 tier_limit_exceeded`，原来它既不在状态码白名单也不在异常名白名单，
   于是直接抛给调用方，连备用都不试。
3. 主/备两路都要**限流**：三只 bot 共用一把 key，主网关会员并发上限 20，
   实测并发 25 就开始 400。
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
from openai import (  # noqa: E402
    APIConnectionError,
    APIStatusError,
    BadRequestError,
)

from src.plugins import llm_fallback as lf  # noqa: E402


def _status_error(cls, status, body: str):
    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status, request=request, json={"error": {"message": body}})
    return cls(body, response=response, body={"error": {"message": body}})


class _Recorder:
    """假的主客户端：记下调用参数，按需抛指定异常。"""

    def __init__(self, exc=None):
        self.exc = exc
        self.calls: list[dict] = []

        rec = self

        class _C:
            async def create(self, **kwargs):
                rec.calls.append(kwargs)
                if rec.exc is not None:
                    raise rec.exc
                return _FakeResponse("ok")

        self.chat = type("X", (), {"completions": _C()})()


class _FakeResponse:
    def __init__(self, text):
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]


def _client(primary_exc=None):
    """一个主网关必挂、备用必通的客户端（备用换成 Recorder 以便验参数）。"""
    primary = _Recorder(primary_exc or APIConnectionError(
        request=httpx.Request("POST", "http://x")))
    fallback = _Recorder()
    client = lf._Completions(primary, fallback, "Qwen3.6-35B-A3B")
    return client, primary, fallback


class FallbackTriggerTest(unittest.TestCase):
    """第 2 条故障：哪些错误该降级。"""

    def test_connection_error_falls_back(self):
        self.assertTrue(lf._should_fallback(APIConnectionError(
            request=httpx.Request("POST", "http://x"))))

    def test_rate_limit_falls_back(self):
        self.assertTrue(lf._should_fallback(_status_error(BadRequestError, 429, "rate limited")))

    def test_tier_limit_400_falls_back(self):
        """🔴 主网关并发打满时是 400，不是 429 —— 原来这条不降级。"""
        exc = _status_error(
            BadRequestError, 400,
            "[code=tier_limit_exceeded] membership concurrency limit exceeded: 21/20",
        )
        self.assertTrue(lf._should_fallback(exc))

    def test_insufficient_balance_falls_back(self):
        exc = _status_error(
            BadRequestError, 402,
            "[code=insufficient_balance] coding_plan_exhausted",
        )
        self.assertTrue(lf._should_fallback(exc))

    def test_plain_400_does_not_fall_back(self):
        """普通参数错误不该切备用：那是调用方写错了，换网关也一样错。"""
        exc = _status_error(BadRequestError, 400, "messages is required")
        self.assertFalse(lf._should_fallback(exc))

    def test_auth_error_does_not_fall_back(self):
        exc = _status_error(APIStatusError, 401, "invalid api key")
        self.assertFalse(lf._should_fallback(exc))


class QuietFallbackTest(unittest.TestCase):
    """第 1 条故障：备用网关必须关思考，否则慢到被超时砍掉。"""

    def test_fallback_request_disables_thinking(self):
        client, _primary, fallback = _client()

        async def go():
            return await client.create(
                model="deepseek-v4.1-flash",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=900,
                extra_body={"reasoning_effort": "low"},
            )

        asyncio.run(go())
        self.assertEqual(len(fallback.calls), 1)
        sent = fallback.calls[0]
        self.assertEqual(sent["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)
        # reasoning_effort 对备用网关无意义，且真值会盖过 enable_thinking
        self.assertNotIn("reasoning_effort", sent.get("extra_body") or {})
        self.assertNotIn("reasoning_effort", sent)
        self.assertEqual(sent["model"], "Qwen3.6-35B-A3B")

    def test_fallback_budget_is_raised(self):
        """思考型模型会把小预算吃光，正文变空 → 必须垫到 4096。"""
        client, _primary, fallback = _client()

        async def go():
            return await client.create(model="m", messages=[], max_tokens=900)

        asyncio.run(go())
        self.assertGreaterEqual(fallback.calls[0]["max_tokens"], 4096)

    def test_quiet_body_keeps_caller_extras(self):
        merged = lf._quiet_body({"top_p": 0.9})
        self.assertEqual(merged["top_p"], 0.9)
        self.assertFalse(merged["chat_template_kwargs"]["enable_thinking"])


class ConcurrencyTest(unittest.TestCase):
    """第 3 条故障：三只 bot 共用一把 key，必须给并发上限。"""

    def test_semaphores_exist_and_are_positive(self):
        self.assertGreaterEqual(lf.PRIMARY_CONCURRENCY, 1)
        self.assertGreaterEqual(lf.FALLBACK_CONCURRENCY, 1)

    def test_concurrency_is_capped(self):
        """一次发 40 个请求，同时在飞的主网关请求数不得超过上限。"""
        client, primary, _fallback = _client()
        in_flight = {"now": 0, "max": 0}

        class _Slow:
            async def create(self, **kwargs):
                in_flight["now"] += 1
                in_flight["max"] = max(in_flight["max"], in_flight["now"])
                try:
                    await asyncio.sleep(0.02)
                    return _FakeResponse("ok")
                finally:
                    in_flight["now"] -= 1

        primary.chat = type("X", (), {"completions": _Slow()})()

        async def go():
            return await asyncio.gather(*[
                client.create(model="m", messages=[]) for _ in range(40)
            ])

        asyncio.run(go())
        self.assertLessEqual(in_flight["max"], lf.PRIMARY_CONCURRENCY)


class BuildClientTest(unittest.TestCase):
    def test_without_key_returns_primary(self):
        """没配备用 key 时原样返回主客户端（不改行为）。"""
        saved = lf.FALLBACK_API_KEY
        try:
            lf.FALLBACK_API_KEY = ""
            primary = _Recorder()
            self.assertIs(lf.build_client(primary), primary)
        finally:
            lf.FALLBACK_API_KEY = saved


class GateBudgetTest(unittest.TestCase):
    """备用网关闭思考后的真实耗时，必须落在主动搭话门的预算内。

    这条不是"测网关"，是测**配置自洽**：门给 10 秒，备用就得能在 10 秒内答完。
    """

    def test_gate_timeout_is_enough_for_quiet_fallback(self):
        src = (pathlib.Path(__file__).resolve().parents[1]
               / "src" / "plugins" / "chat.py").read_text(encoding="utf-8")
        self.assertIn('os.getenv("PROACTIVE_GATE_TIMEOUT", "10")', src,
                      "主动搭话门的超时默认值变了，请重新核对备用网关的耗时")


if __name__ == "__main__":
    unittest.main()
