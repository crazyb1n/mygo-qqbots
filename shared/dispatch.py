"""Small bounded dispatch helpers. No network, configuration or bot imports."""
from __future__ import annotations

import asyncio
import functools
import time
from collections import defaultdict
from contextlib import asynccontextmanager


class BusyError(RuntimeError):
    pass


@asynccontextmanager
async def bounded_lock(lock, counts, scope, *, max_waiting=8, wait_timeout=120):
    if counts.get(scope, 0) >= max_waiting:
        yield False
        return
    counts[scope] = counts.get(scope, 0) + 1
    acquired = False
    try:
        try:
            await asyncio.wait_for(lock.acquire(), timeout=wait_timeout)
            acquired = True
        except TimeoutError:
            yield False
            return
        yield True
    finally:
        counts[scope] -= 1
        if acquired:
            lock.release()


class CapacityLimiter:
    def __init__(self, running=2, waiting=4, wait_timeout=120):
        self.capacity, self.max_waiting = running, waiting
        self.wait_timeout = wait_timeout
        self.active, self.waiting = 0, 0
        self._semaphore = asyncio.Semaphore(running)

    @asynccontextmanager
    async def slot(self):
        if self.active + self.waiting >= self.capacity + self.max_waiting:
            raise BusyError("request capacity reached")
        self.waiting += 1
        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.wait_timeout)
            except TimeoutError as exc:
                raise BusyError("capacity wait expired") from exc
        finally:
            self.waiting -= 1
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            self._semaphore.release()

    async def run(self, factory):
        async with self.slot():
            return await factory()


def serial_private(*, stale_seconds=120, max_waiting=8, clock=time.monotonic):
    locks, queued = defaultdict(asyncio.Lock), defaultdict(int)
    def decorate(function):
        @functools.wraps(function)
        async def guarded(*args, **kwargs):
            event = kwargs.get("event", args[1] if len(args) > 1 else None)
            scope = str(event.user_id)
            received = clock()
            if queued[scope] >= max_waiting:
                return
            queued[scope] += 1
            try:
                acquired = False
                try:
                    await asyncio.wait_for(locks[scope].acquire(), timeout=stale_seconds)
                    acquired = True
                    if clock() - received >= stale_seconds:
                        return
                    return await function(*args, **kwargs)
                except TimeoutError:
                    if acquired:
                        raise
                    return
                finally:
                    if acquired:
                        locks[scope].release()
            finally:
                queued[scope] -= 1
        return guarded
    return decorate


async def completion_with_retries(create, kwargs, *, must_answer, is_silence,
                                  allowed, record, timeout=150, clock=time.monotonic):
    """All attempts share a single monotonic deadline; exceptions reach one caller."""
    deadline = clock() + timeout
    for attempt in range(2 if must_answer else 1):
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("reply budget exhausted")
        if not allowed():
            return ""
        options = dict(kwargs)
        if attempt:
            options["messages"] = kwargs["messages"] + [
                {"role": "system", "content": "再试一次：直接正面回答对方的话，不要沉默。"}]
        reply = await asyncio.wait_for(create(**options), timeout=remaining)
        record(reply.usage)
        text = (reply.choices[0].message.content or "").strip()
        if text and not is_silence(text):
            return text
    return ""
