import asyncio
import hashlib
import time
from contextlib import contextmanager

from ._helpers import _partner_token_lineage, _retry_after_wait, is_processing_interrupted
from .common_exceptions import ProcessingInterrupted


class _CredentialQueue:
    def __init__(self):
        self.requests = []
        self.probe = None
        self.blocked = False
        self.retry_at = 0.0
        self.delay = 1.0
        self.changed = asyncio.Event()


class _RetrySlot:
    def __init__(self, queue):
        self.queue = queue
        self.queued = queue.blocked
        queue.requests.append(self)

    @property
    def waiting(self):
        return self.queue.blocked and self.queue.probe is not self

    async def wait(self):
        queue = self.queue
        while self.waiting:
            if is_processing_interrupted():
                raise ProcessingInterrupted("Task cancelled")
            self.queued = True
            remaining = queue.retry_at - time.monotonic()
            first = next(request for request in queue.requests if request.queued)
            if queue.probe is None and first is self and remaining <= 0:
                queue.probe = self
                self.queued = False
                return
            queue.changed.clear()
            try:
                await asyncio.wait_for(queue.changed.wait(), timeout=min(1.0, remaining) if remaining > 0 else 1.0)
            except asyncio.TimeoutError:
                pass

    def defer(self, retry_after):
        queue = self.queue
        self.queued = True
        # Several requests may already be in flight when the first 429 arrives.
        # Only the retry owner advances the shared backoff.
        if not queue.blocked or queue.probe is self:
            delay = max(queue.delay, _retry_after_wait(retry_after, queue.delay, 5.0))
            queue.retry_at = time.monotonic() + delay
            queue.delay = min(queue.delay * 2, 5.0)
            queue.probe = None
        queue.blocked = True
        queue.changed.set()

    def close(self):
        queue = self.queue
        queue.requests.remove(self)
        if queue.probe is self:
            queue.probe = None
            queue.retry_at = 0.0
            queue.delay = 1.0
        if queue.probe is None and not any(request.queued for request in queue.requests):
            queue.blocked = False
            queue.retry_at = 0.0
            queue.delay = 1.0
        queue.changed.set()


_queues = {}


@contextmanager
def retry_slot(base_url, headers):
    """Coordinate throttled submissions, without retaining idle credentials."""
    headers = {name.lower(): value for name, value in headers.items()}
    authorization = headers.get("authorization")
    api_key = headers.get("x-api-key")
    if authorization:
        kind = "authorization"
        credential = (
            _partner_token_lineage(authorization[len("Bearer "):])
            if authorization.startswith("Bearer ")
            else authorization
        )
    elif api_key:
        kind, credential = "x-api-key", api_key
    else:
        yield None
        return
    key = (asyncio.get_running_loop(), base_url, kind, hashlib.sha256(credential.encode()).digest())
    queue = _queues.setdefault(key, _CredentialQueue())
    slot = _RetrySlot(queue)
    try:
        yield slot
    finally:
        slot.close()
        if not queue.requests:
            del _queues[key]
