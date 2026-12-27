from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from http.cookiejar import CookieJar
import threading
from typing import Any, AsyncIterator, Iterator
from weakref import WeakKeyDictionary

import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_ASYNC_REQUEST = httpx.AsyncClient.request
_REAL_ASYNC_STREAM = httpx.AsyncClient.stream
_REAL_SYNC_CLIENT = httpx.Client

_LOOP_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()
_LOOP_SSE_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()
_SYNC_CLIENT: httpx.Client | None = None
_SYNC_LOCK = threading.Lock()


class _NoOpCookieJar(CookieJar):
    """Stateless CookieJar that never stores or replays Set-Cookie headers across pooled requests."""

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None

    def set_cookie(self, cookie: Any) -> None:
        return None

    def set_cookie_if_ok(self, cookie: Any, request: Any) -> None:
        return None

    def add_cookie_header(self, request: Any) -> None:
        return None


def is_async_client_mocked() -> bool:
    """Return True when tests have monkeypatched httpx.AsyncClient or its request/stream methods."""
    return (
        httpx.AsyncClient is not _REAL_ASYNC_CLIENT
        or httpx.AsyncClient.request is not _REAL_ASYNC_REQUEST
        or httpx.AsyncClient.stream is not _REAL_ASYNC_STREAM
    )


class _PooledAsyncClientView:
    """Thin per-call timeout facade over a shared loop-scoped httpx.AsyncClient."""

    def __init__(self, client: httpx.AsyncClient, timeout: httpx.Timeout | float) -> None:
        self._client = client
        self._timeout = timeout

    def _with_timeout(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if "timeout" not in kwargs:
            return {**kwargs, "timeout": self._timeout}
        return kwargs

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._client.get(url, **self._with_timeout(kwargs))

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._client.post(url, **self._with_timeout(kwargs))

    async def put(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._client.put(url, **self._with_timeout(kwargs))

    async def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self._client.delete(url, **self._with_timeout(kwargs))

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        return await self._client.request(method, url, **self._with_timeout(kwargs))

    def stream(self, method: str, url: str, **kwargs: Any) -> Any:
        return self._client.stream(method, url, **self._with_timeout(kwargs))


class _PooledSyncClientView:
    """Thin per-call timeout facade over a shared thread-safe httpx.Client."""

    def __init__(self, client: httpx.Client, timeout: httpx.Timeout | float) -> None:
        self._client = client
        self._timeout = timeout

    def _with_timeout(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if "timeout" not in kwargs:
            return {**kwargs, "timeout": self._timeout}
        return kwargs

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._client.get(url, **self._with_timeout(kwargs))

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._client.post(url, **self._with_timeout(kwargs))


@asynccontextmanager
async def borrow_async_client(
    timeout: httpx.Timeout | float = 30.0,
) -> AsyncIterator[Any]:
    """Borrow a shared event-loop-scoped httpx.AsyncClient, respecting test monkeypatches."""
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
        async with httpx.AsyncClient(timeout=timeout) as mocked_client:
            yield mocked_client
        return

    loop = asyncio.get_running_loop()
    client = _LOOP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = _REAL_ASYNC_CLIENT(
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20, keepalive_expiry=30.0),
            timeout=httpx.Timeout(connect=3.0, read=40.0, write=5.0, pool=3.0),
            cookies=_NoOpCookieJar(),
        )
        _LOOP_CLIENTS[loop] = client
    yield _PooledAsyncClientView(client, timeout)


@asynccontextmanager
async def borrow_async_sse_client(
    timeout: httpx.Timeout | float = 35.0,
) -> AsyncIterator[Any]:
    """Borrow a dedicated event-loop-scoped httpx.AsyncClient for long-lived SSE proxy streams."""
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
        async with httpx.AsyncClient(timeout=timeout) as mocked_client:
            yield mocked_client
        return

    loop = asyncio.get_running_loop()
    client = _LOOP_SSE_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = _REAL_ASYNC_CLIENT(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=8, keepalive_expiry=15.0),
            timeout=httpx.Timeout(connect=3.0, read=35.0, write=5.0, pool=3.0),
            cookies=_NoOpCookieJar(),
        )
        _LOOP_SSE_CLIENTS[loop] = client
    yield _PooledAsyncClientView(client, timeout)


@contextmanager
def borrow_sync_client(
    timeout: httpx.Timeout | float = 10.0,
) -> Iterator[Any]:
    """Borrow a shared process-wide httpx.Client, respecting test monkeypatches."""
    global _SYNC_CLIENT
    if httpx.Client is not _REAL_SYNC_CLIENT:
        with httpx.Client(timeout=timeout) as mocked_client:
            yield mocked_client
        return

    with _SYNC_LOCK:
        client = _SYNC_CLIENT
        if client is None or client.is_closed:
            client = _REAL_SYNC_CLIENT(
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=30.0),
                timeout=httpx.Timeout(connect=2.5, read=10.0, write=3.0, pool=2.5),
                cookies=_NoOpCookieJar(),
            )
            _SYNC_CLIENT = client
    yield _PooledSyncClientView(client, timeout)


async def close_shared_async_clients() -> None:
    """Close the pooled async clients (standard + SSE) for the current running event loop."""
    loop = asyncio.get_running_loop()
    for pool in (_LOOP_CLIENTS, _LOOP_SSE_CLIENTS):
        client = pool.pop(loop, None)
        if client is not None and not client.is_closed:
            await client.aclose()


def close_shared_sync_client() -> None:
    """Close the shared sync httpx.Client if initialized."""
    global _SYNC_CLIENT
    with _SYNC_LOCK:
        client = _SYNC_CLIENT
        _SYNC_CLIENT = None
    if client is not None and not client.is_closed:
        client.close()
