"""Bounded summary queues: retain four batches, evict oldest on overload.

A snapshot is consumed only after a nonempty result; object identity ensures new
arrivals survive even if their text is identical to the processed batch.
"""
import asyncio

overflow_dropped = 0

def trim_pending(items, interval):
    global overflow_dropped
    overflow_dropped += max(0, len(items) - max(3, interval * 4))
    del items[:-max(3, interval * 4)]


def consume_snapshot(buffers, scope, snapshot):
    done = {id(item) for item in snapshot}
    buffers[scope] = [item for item in buffers.get(scope, []) if id(item) not in done]


def schedule_summary(scope, refresh, tasks, pending, buffers=None, interval=30):
    if scope in pending:
        return
    pending.add(scope)
    async def drain():
        while True:
            succeeded = await refresh(scope)
            # Failures/empty results wait for a later message trigger. Successes
            # drain full batches even when the group falls quiet meanwhile.
            if not succeeded or buffers is None or len(buffers.get(scope, [])) < interval:
                return
    try:
        task = asyncio.create_task(drain())
    except BaseException:
        pending.discard(scope)
        raise
    tasks.add(task)
    def finished(task):
        tasks.discard(task)
        pending.discard(scope)
    task.add_done_callback(finished)
