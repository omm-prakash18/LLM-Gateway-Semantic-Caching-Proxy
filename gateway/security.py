"""HTTP hardening shared by the gateway and the admin API.

- ``SecurityMiddleware`` (pure ASGI, so SSE streams pass through untouched):
  * rejects request bodies over ``max_body_bytes`` with 413 before they are buffered in memory,
    whether the client sends Content-Length or a chunked body;
  * adds defensive response headers (nosniff, no framing, no referrer, no caching of API answers).
- ``FailedAuthThrottle``: per-client lockout after repeated bad credentials, so a token cannot be
  guessed online. While a client is locked out its attempts are not even checked.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Mapping

import orjson
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
)


class _BodyTooLarge(Exception):
    pass


def _error_body(message: str, error_type: str) -> bytes:
    return orjson.dumps({"error": {"message": message, "type": error_type, "code": None}})


class SecurityMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int = 10 * 1024 * 1024) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self.max_body_bytes
        for name, value in scope.get("headers", ()):
            if name == b"content-length":
                try:
                    too_big = int(value) > limit
                except ValueError:
                    await self._reject(send, 400, "invalid Content-Length", "invalid_request_error")
                    return
                if too_big:
                    await self._reject(
                        send, 413, f"request body exceeds {limit} bytes", "invalid_request_error"
                    )
                    return

        received = 0
        too_large = False  # set once the streamed body passes the limit
        replaced = False  # the app's own response was swapped for our 413

        async def limited_receive() -> Message:
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Frameworks may turn this into their own 400 ("error parsing the body");
                    # send_with_headers replaces whatever response follows with a 413.
                    too_large = True
                    raise _BodyTooLarge
            return message

        async def send_with_headers(message: Message) -> None:
            nonlocal replaced
            if replaced:
                return
            if message["type"] == "http.response.start":
                if too_large:
                    replaced = True
                    await self._reject(
                        send, 413, f"request body exceeds {limit} bytes", "invalid_request_error"
                    )
                    return
                headers = list(message.get("headers", ()))
                present = {k.lower() for k, _ in headers}
                headers += [(k, v) for k, v in SECURITY_HEADERS if k not in present]
                if b"cache-control" not in present:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, limited_receive, send_with_headers)
        except _BodyTooLarge:
            if not replaced:
                await self._reject(
                    send, 413, f"request body exceeds {limit} bytes", "invalid_request_error"
                )

    @staticmethod
    async def _reject(send: Send, status: int, message: str, error_type: str) -> None:
        body = _error_body(message, error_type)
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"connection", b"close"),
            *SECURITY_HEADERS,
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def client_ip(headers: Mapping[str, str], peer: str | None) -> str:
    """Best-effort client address behind Cloudflare / Envoy.

    Cloudflare sets ``cf-connecting-ip`` itself (clients cannot override it through the tunnel).
    Otherwise the right-most ``x-forwarded-for`` entry is the one our own proxy appended; entries
    to its left are client-controlled and ignored.
    """
    if cf := headers.get("cf-connecting-ip"):
        return cf.strip()
    if xff := headers.get("x-forwarded-for"):
        return xff.rsplit(",", 1)[-1].strip() or (peer or "unknown")
    return peer or "unknown"


class FailedAuthThrottle:
    """Lock a client out for ``lockout_s`` after ``max_failures`` bad attempts in ``window_s``."""

    def __init__(
        self,
        *,
        max_failures: int = 10,
        window_s: float = 60.0,
        lockout_s: float = 300.0,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_failures = max_failures
        self.window_s = window_s
        self.lockout_s = lockout_s
        self.max_clients = max_clients
        self.clock = clock
        # client -> (window start, failures in window, locked until)
        self._state: OrderedDict[str, tuple[float, int, float]] = OrderedDict()

    def retry_after(self, client: str) -> float:
        """Seconds the client must still wait, or 0 if it may try."""
        entry = self._state.get(client)
        if entry is None:
            return 0.0
        return max(0.0, entry[2] - self.clock())

    def failure(self, client: str) -> None:
        now = self.clock()
        start, count, locked = self._state.get(client, (now, 0, 0.0))
        if now - start > self.window_s:
            start, count = now, 0
        count += 1
        if count >= self.max_failures:
            locked, start, count = now + self.lockout_s, now, 0
        self._state[client] = (start, count, locked)
        self._state.move_to_end(client)
        while len(self._state) > self.max_clients:
            self._state.popitem(last=False)

    def success(self, client: str) -> None:
        self._state.pop(client, None)
