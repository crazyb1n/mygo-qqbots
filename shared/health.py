"""Local aggregate business counters. Never inspect prompts, responses or API data."""
from __future__ import annotations

import asyncio
import functools
import time
from pathlib import Path

from .json_store import atomic_write_json, JsonStoreError


class BusinessHealth:
    def __init__(self, path=None, *, clock=time.monotonic, wall_clock=time.time):
        self.path = Path(path) if path else None
        self.clock, self.wall_clock = clock, wall_clock
        self.connected = None
        self.pending = 0
        self.model_pending = 0
        self.model_started = self.model_ok = self.model_failed = self.model_cancelled = 0
        self.send_ok = self.send_failed = 0
        self.model_seconds_total = self.model_seconds_last = 0.0
        self.last_failure = self.last_success = None
        self.last_send_failure = self.last_send_success = None
        self.persist_failed = 0
        self._last_persisted_pending = 0

    def snapshot(self):
        recent_failure = (self.last_failure is not None and
                          self.clock() - self.last_failure < 300 and
                          (self.last_success is None or self.last_failure > self.last_success))
        recent_failure = recent_failure or (self.last_send_failure is not None and
                         self.clock() - self.last_send_failure < 300 and
                         (self.last_send_success is None or self.last_send_failure > self.last_send_success))
        business = "working" if self.pending or self.model_pending else "idle"
        if recent_failure:
            business = "degraded"
        return {
            "version": 1, "updated_at": self.wall_clock(),
            "connection": "unknown" if self.connected is None else
                          ("connected" if self.connected else "disconnected"),
            "business": business, "pending": self.pending, "model_pending": self.model_pending,
            "model_started": self.model_started, "model_ok": self.model_ok,
            "model_failed": self.model_failed, "model_cancelled": self.model_cancelled,
            "model_seconds_last": round(self.model_seconds_last, 3),
            "model_seconds_total": round(self.model_seconds_total, 3),
            "send_ok": self.send_ok, "send_failed": self.send_failed,
            "persist_failed": self.persist_failed,
        }

    def persist(self):
        if self.path is None:
            return
        try:
            atomic_write_json(self.path, self.snapshot())
            self._last_persisted_pending = self.pending
        except JsonStoreError:
            self.persist_failed += 1

    def handler(self, function):
        @functools.wraps(function)
        async def tracked(*args, **kwargs):
            before = (self.model_started, self.send_ok, self.send_failed)
            self.pending += 1
            # Passive group events need no disk write on each message. Models,
            # outbound APIs and completion persist the current aggregate state.
            try:
                return await function(*args, **kwargs)
            finally:
                self.pending -= 1
                if (before != (self.model_started, self.send_ok, self.send_failed)
                        or (self.pending == 0 and self._last_persisted_pending > 0)):
                    self.persist()
        return tracked

    def model(self, create):
        @functools.wraps(create)
        async def measured(*args, **kwargs):
            start = self.clock()
            self.model_started += 1
            self.model_pending += 1
            self.persist()
            try:
                result = await create(*args, **kwargs)
            except asyncio.CancelledError:
                self.model_cancelled += 1
                raise
            except Exception:
                self.model_failed += 1
                self.last_failure = self.clock()
                raise
            else:
                self.model_ok += 1
                self.last_success = self.clock()
                return result
            finally:
                self.model_pending -= 1
                self.model_seconds_last = max(0.0, self.clock() - start)
                self.model_seconds_total += self.model_seconds_last
                self.persist()
        return measured

    def wrap_client(self, client):
        if client is not None:
            client.chat.completions.create = self.model(client.chat.completions.create)
        return client

    def api_result(self, api, exception):
        if api.startswith("send_"):
            if exception is None:
                self.send_ok += 1
                self.last_send_success = self.clock()
            else:
                self.send_failed += 1
                self.last_send_failure = self.clock()
            self.persist()

    def install_nonebot(self):
        from nonebot import get_driver
        from nonebot.adapters import Bot
        try:
            driver = get_driver()
        except ValueError:
            return  # Pure offline imports have no initialized runtime.

        @driver.on_bot_connect
        async def connected(bot):
            self.connected = True
            self.persist()

        @driver.on_bot_disconnect
        async def disconnected(bot):
            self.connected = False
            self.persist()

        @Bot.on_called_api
        async def called(bot, exception, api, data, result):
            self.api_result(api, exception)  # Never inspect or retain data/result.
