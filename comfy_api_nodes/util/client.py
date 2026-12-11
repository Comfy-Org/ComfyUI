import asyncio
import contextlib
import json
import logging
import math
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from typing import Any, Literal, TypeVar
from urllib.parse import urljoin, urlparse

import aiohttp
from aiohttp.client_exceptions import ClientConnectorError, ClientError, ContentTypeError
from pydantic import BaseModel

from comfy import utils
from comfy.model_management import (
    InterruptProcessingException,
    interrupt_current_processing,
    throw_exception_if_processing_interrupted,
)
from comfy_api.latest import IO
from comfy_execution.utils import pending_async_yield, set_async_pending
from server import PromptServer

from . import request_logger
from ._concurrency import retry_slot
from ._helpers import (
    _retry_after_wait,
    default_base_url,
    diagnose_connectivity,
    get_auth_header,
    get_comfy_api_headers,
    get_node_id,
    is_processing_interrupted,
    refresh_partner_token,
    renew_rejected_partner_token,
    sleep_with_interrupt,
)
from .common_exceptions import ApiServerError, LocalNetworkError, ProcessingInterrupted
from .download_helpers import download_url_to_bytesio

M = TypeVar("M", bound=BaseModel)


class PollingTimeoutError(Exception):
    """The polling budget ended before the provider task reached a terminal state."""


class ApiEndpoint:
    def __init__(
        self,
        path: str,
        method: Literal["GET", "POST", "PUT", "DELETE", "PATCH"] = "GET",
        *,
        query_params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.path = path
        self.method = method
        self.query_params = query_params or {}
        self.headers = headers or {}


@dataclass
class _RequestConfig:
    node_cls: type[IO.ComfyNode]
    endpoint: ApiEndpoint
    timeout: float
    content_type: str
    data: dict[str, Any] | None
    files: dict[str, Any] | list[tuple[str, Any]] | None
    multipart_parser: Callable | None
    max_retries: int
    max_retries_on_rate_limit: int
    retry_delay: float
    retry_backoff: float
    wait_label: str = "Waiting"
    monitor_progress: bool = True
    final_label_on_success: str | None = "Completed"
    progress_origin_ts: float | None = None
    price_extractor: Callable[[dict[str, Any]], float | None] | None = None
    is_rate_limited: Callable[[int, Any], bool] | None = None
    response_header_validator: Callable[[dict[str, str]], None] | None = None
    idempotency_key: str | None = None
    asset_urls: bool = False


@dataclass
class _PollUIState:
    started: float
    status_label: str = "Queued"
    is_queued: bool = True
    price: float | None = None
    estimated_duration: int | None = None
    estimated_p90: int | None = None
    estimate_includes_queue: bool = False
    base_processing_elapsed: float = 0.0  # sum of completed active intervals
    active_since: float | None = None  # start time of current active interval (None if queued)


_RETRY_STATUS = {408, 500, 502, 503, 504}  # status 429 is handled separately
_MAX_RETRY_AFTER_WAIT = 150.0  # Cap a server Retry-After at this many seconds so a large hint can't block execution

IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"
ASSET_FORMAT_HEADER = "Comfy-Asset-Format"
ASSET_FORMAT_URL = "url"
_IDEMPOTENT_REPLAYED_HEADER = "Idempotent-Replayed"
_ERROR_TYPE_HEADER = "X-Comfy-Error-Type"
_IDEMPOTENCY_IN_FLIGHT = frozenset({"idempotency_in_flight", "concurrency_limit_exceeded"})
_IDEMPOTENCY_TERMINAL = frozenset({"idempotency_consumed", "idempotency_mismatch", "invalid_input"})
_IDEMPOTENCY_IN_FLIGHT_WAIT = 2.0
_IDEMPOTENCY_IN_FLIGHT_MAX_WAIT = 30.0
_ROUTER_QUEUE_STATUS = {"IN_QUEUE": "queued", "IN_PROGRESS": "processing", "COMPLETED": "completed"}
_ROUTER_POLL_INTERVAL = 2.0
_ROUTER_MAX_POLL_INTERVAL = 10.0
_ROUTER_MAX_POLL_ATTEMPTS = 720

PRICE_CREDITS_HEADER = "X-Comfy-Credits-Used"
"""Proxy response header with the actual cost in Comfy credits. When present on any successful proxied response,
it takes precedence over ``price_extractor``."""

ESTIMATED_DURATION_HEADER = "X-Comfy-Estimated-Duration-Seconds"
ESTIMATED_DURATION_P90_HEADER = "X-Comfy-Estimated-Duration-P90-Seconds"
ESTIMATE_SOURCE_HEADER = "X-Comfy-Estimate-Source"

_credits_used_by_execution: "weakref.WeakKeyDictionary[type, float]" = weakref.WeakKeyDictionary()
"""Last PRICE_CREDITS_HEADER value per node execution, keyed by the node's per-execution class clone."""


@dataclass
class _ServerEstimate:
    p50_seconds: int
    p90_seconds: int | None
    source: str | None


_server_estimates_by_execution: "weakref.WeakKeyDictionary[type, _ServerEstimate]" = weakref.WeakKeyDictionary()
COMPLETED_STATUSES = ["succeeded", "succeed", "success", "completed", "finished", "done", "complete"]
FAILED_STATUSES = ["cancelled", "canceled", "canceling", "fail", "failed", "error"]
QUEUED_STATUSES = ["created", "queued", "queueing", "submitted", "initializing", "wait", "in_queue"]


def _maybe_remember_credits_used(node_cls: type[IO.ComfyNode], header_value: str | None) -> None:
    """Remember a PRICE_CREDITS_HEADER value from a successful proxied response."""
    if not header_value:
        return
    try:
        credits_used = float(header_value)
    except (TypeError, ValueError):
        logging.debug("Ignoring malformed %s header: %r", PRICE_CREDITS_HEADER, header_value)
        return
    if not math.isfinite(credits_used) or credits_used < 0:
        logging.debug("Ignoring out-of-range %s header: %r", PRICE_CREDITS_HEADER, header_value)
        return
    _credits_used_by_execution[node_cls] = credits_used + 0.0  # normalize -0.0


def _get_remembered_credits_used(node_cls: type[IO.ComfyNode]) -> float | None:
    return _credits_used_by_execution.get(node_cls)


def _parse_estimate_seconds(header_value: str | None) -> int | None:
    if not header_value:
        return None
    try:
        seconds = int(header_value.strip())
    except ValueError:
        logging.debug("Ignoring malformed estimate header value: %r", header_value)
        return None
    if not 1 <= seconds <= 86400:
        logging.debug("Ignoring out-of-range estimate header value: %r", header_value)
        return None
    return seconds


def _maybe_remember_server_estimate(node_cls: type[IO.ComfyNode], headers: Mapping[str, str]) -> None:
    p50 = _parse_estimate_seconds(headers.get(ESTIMATED_DURATION_HEADER))
    if p50 is None:
        return
    p90 = _parse_estimate_seconds(headers.get(ESTIMATED_DURATION_P90_HEADER))
    if p90 is not None and p90 < p50:
        p90 = p50
    source = headers.get(ESTIMATE_SOURCE_HEADER) or None
    _server_estimates_by_execution[node_cls] = _ServerEstimate(p50, p90, source)
    logging.debug("Server duration estimate: p50=%ss, p90=%s, source=%s", p50, p90, source)


async def sync_op(
    cls: type[IO.ComfyNode],
    endpoint: ApiEndpoint,
    *,
    response_model: type[M],
    price_extractor: Callable[[M | Any], float | None] | None = None,
    data: BaseModel | None = None,
    files: dict[str, Any] | list[tuple[str, Any]] | None = None,
    content_type: str = "application/json",
    timeout: float = 3600.0,
    multipart_parser: Callable | None = None,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    retry_backoff: float = 2.0,
    wait_label: str = "Waiting for server",
    final_label_on_success: str | None = "Completed",
    progress_origin_ts: float | None = None,
    monitor_progress: bool = True,
    max_retries_on_rate_limit: int = 16,
    is_rate_limited: Callable[[int, Any], bool] | None = None,
    asset_urls: bool = False,
) -> M:
    raw = await sync_op_raw(
        cls,
        endpoint,
        price_extractor=_wrap_model_extractor(response_model, price_extractor),
        data=data,
        files=files,
        content_type=content_type,
        timeout=timeout,
        multipart_parser=multipart_parser,
        max_retries=max_retries,
        retry_delay=retry_delay,
        retry_backoff=retry_backoff,
        wait_label=wait_label,
        as_binary=False,
        final_label_on_success=final_label_on_success,
        progress_origin_ts=progress_origin_ts,
        monitor_progress=monitor_progress,
        max_retries_on_rate_limit=max_retries_on_rate_limit,
        is_rate_limited=is_rate_limited,
        asset_urls=asset_urls,
    )
    if not isinstance(raw, dict):
        raise Exception("Expected JSON response to validate into a Pydantic model, got non-JSON (binary or text).")
    return _validate_or_raise(response_model, raw)


async def poll_op(
    cls: type[IO.ComfyNode],
    poll_endpoint: ApiEndpoint,
    *,
    response_model: type[M],
    status_extractor: Callable[[M | Any], str | int | None],
    progress_extractor: Callable[[M | Any], int | None] | None = None,
    price_extractor: Callable[[M | Any], float | None] | None = None,
    completed_statuses: list[str | int] | None = None,
    failed_statuses: list[str | int] | None = None,
    queued_statuses: list[str | int] | None = None,
    data: BaseModel | None = None,
    poll_interval: float = 5.0,
    max_poll_attempts: int = 480,
    timeout_per_poll: float = 120.0,
    max_retries_per_poll: int = 10,
    retry_delay_per_poll: float = 1.0,
    retry_backoff_per_poll: float = 1.4,
    estimated_duration: int | None = None,
    cancel_endpoint: ApiEndpoint | None = None,
    cancel_timeout: float = 10.0,
    extra_text: str | None = None,
) -> M:
    raw = await poll_op_raw(
        cls,
        poll_endpoint=poll_endpoint,
        status_extractor=_wrap_model_extractor(response_model, status_extractor),
        progress_extractor=_wrap_model_extractor(response_model, progress_extractor),
        price_extractor=_wrap_model_extractor(response_model, price_extractor),
        completed_statuses=completed_statuses,
        failed_statuses=failed_statuses,
        queued_statuses=queued_statuses,
        data=data,
        poll_interval=poll_interval,
        max_poll_attempts=max_poll_attempts,
        timeout_per_poll=timeout_per_poll,
        max_retries_per_poll=max_retries_per_poll,
        retry_delay_per_poll=retry_delay_per_poll,
        retry_backoff_per_poll=retry_backoff_per_poll,
        estimated_duration=estimated_duration,
        cancel_endpoint=cancel_endpoint,
        cancel_timeout=cancel_timeout,
        extra_text=extra_text,
    )
    if not isinstance(raw, dict):
        raise Exception("Expected JSON response to validate into a Pydantic model, got non-JSON (binary or text).")
    return _validate_or_raise(response_model, raw)


async def sync_op_raw(
    cls: type[IO.ComfyNode],
    endpoint: ApiEndpoint,
    *,
    price_extractor: Callable[[dict[str, Any]], float | None] | None = None,
    data: dict[str, Any] | BaseModel | None = None,
    files: dict[str, Any] | list[tuple[str, Any]] | None = None,
    content_type: str = "application/json",
    timeout: float = 3600.0,
    multipart_parser: Callable | None = None,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    retry_backoff: float = 2.0,
    wait_label: str = "Waiting for server",
    as_binary: bool = False,
    final_label_on_success: str | None = "Completed",
    progress_origin_ts: float | None = None,
    monitor_progress: bool = True,
    max_retries_on_rate_limit: int = 16,
    is_rate_limited: Callable[[int, Any], bool] | None = None,
    response_header_validator: Callable[[dict[str, str]], None] | None = None,
    idempotent: bool = True,
    asset_urls: bool = False,
) -> dict[str, Any] | bytes:
    """
    Make a single network request.
      - Authenticated partner submissions share a FIFO retry slot on HTTP 429 until accepted or interrupted.
      - If as_binary=False (default): returns JSON dict (or {'_raw': '<text>'} if non-JSON).
      - If as_binary=True: returns bytes.
      - response_header_validator: optional callback receiving response headers dict
      - asset_urls=True: asks the proxy for Comfy-hosted URLs in place of inline media; a JSON {"url": ...}
        answer to an as_binary request is downloaded and returned as the bytes.
    """
    if isinstance(data, BaseModel):
        data = data.model_dump(exclude_none=True)
        for k, v in list(data.items()):
            if isinstance(v, Enum):
                data[k] = v.value
    cfg = _RequestConfig(
        node_cls=cls,
        endpoint=endpoint,
        timeout=timeout,
        content_type=content_type,
        data=data,
        files=files,
        multipart_parser=multipart_parser,
        max_retries=max_retries,
        retry_delay=retry_delay,
        retry_backoff=retry_backoff,
        wait_label=wait_label,
        monitor_progress=monitor_progress,
        final_label_on_success=final_label_on_success,
        progress_origin_ts=progress_origin_ts,
        price_extractor=price_extractor,
        max_retries_on_rate_limit=max_retries_on_rate_limit,
        is_rate_limited=is_rate_limited,
        response_header_validator=response_header_validator,
        idempotency_key=uuid.uuid4().hex if idempotent and endpoint.method != "GET" else None,
        asset_urls=asset_urls,
    )
    return await _request_base(cfg, expect_binary=as_binary)


async def poll_op_raw(
    cls: type[IO.ComfyNode],
    poll_endpoint: ApiEndpoint,
    *,
    status_extractor: Callable[[dict[str, Any]], str | int | None],
    progress_extractor: Callable[[dict[str, Any]], int | None] | None = None,
    price_extractor: Callable[[dict[str, Any]], float | None] | None = None,
    completed_statuses: list[str | int] | None = None,
    failed_statuses: list[str | int] | None = None,
    queued_statuses: list[str | int] | None = None,
    data: dict[str, Any] | BaseModel | None = None,
    poll_interval: float = 5.0,
    max_poll_attempts: int = 480,
    timeout_per_poll: float = 120.0,
    max_retries_per_poll: int = 10,
    retry_delay_per_poll: float = 1.0,
    retry_backoff_per_poll: float = 1.4,
    estimated_duration: int | None = None,
    cancel_endpoint: ApiEndpoint | None = None,
    cancel_timeout: float = 10.0,
    extra_text: str | None = None,
    max_poll_interval: float | None = None,
    queue_position_extractor: Callable[[dict[str, Any]], int | None] | None = None,
    server_estimate_includes_queue: bool = True,
    initial_status: str | int | None = None,
) -> dict[str, Any]:
    """
    Polls an endpoint until the task reaches a terminal state. Displays time while queued/processing,
    checks interruption every second, and calls Cancel endpoint (if provided) on interruption.

    Uses default complete, failed and queued states assumption.

    Returns the final JSON response from the poll endpoint.
    """
    completed_states = _normalize_statuses(COMPLETED_STATUSES if completed_statuses is None else completed_statuses)
    failed_states = _normalize_statuses(FAILED_STATUSES if failed_statuses is None else failed_statuses)
    queued_states = _normalize_statuses(QUEUED_STATUSES if queued_statuses is None else queued_statuses)
    started = time.monotonic()
    consumed_attempts = 0  # counts only non-queued polls

    progress_bar = utils.ProgressBar(100) if progress_extractor else None
    last_progress: int | None = None

    state = _PollUIState(started=started, estimated_duration=estimated_duration)
    estimate_bar: utils.ProgressBar | None = None

    def _adopt_server_estimate():
        nonlocal estimate_bar
        server_estimate = _server_estimates_by_execution.pop(cls, None)
        if server_estimate is None:
            return
        if not server_estimate_includes_queue and state.estimated_duration is None:
            state.base_processing_elapsed = 0.0
            state.active_since = time.monotonic()
        state.estimated_duration = server_estimate.p50_seconds
        state.estimated_p90 = server_estimate.p90_seconds
        state.estimate_includes_queue = server_estimate_includes_queue
        if progress_bar is None and estimate_bar is None:
            estimate_bar = utils.ProgressBar(100)

    _adopt_server_estimate()
    stop_ticker = asyncio.Event()

    async def _cancel():
        if cancel_endpoint:
            with contextlib.suppress(Exception):
                await sync_op_raw(
                    cls,
                    cancel_endpoint,
                    timeout=cancel_timeout,
                    max_retries=0,
                    max_retries_on_rate_limit=0,
                    wait_label="Cancelling task",
                    as_binary=False,
                    final_label_on_success=None,
                    monitor_progress=False,
                    idempotent=False,
                )

    async def _ticker():
        """Emit a UI update every second while polling is in progress."""
        last_estimate_pct = -1
        try:
            while not stop_ticker.is_set():
                if is_processing_interrupted():
                    break
                now = time.monotonic()
                proc_elapsed = state.base_processing_elapsed + (
                    (now - state.active_since) if state.active_since is not None else 0.0
                )
                if estimate_bar is not None:
                    estimate_elapsed = now - state.started if state.estimate_includes_queue else proc_elapsed
                    pct = _estimate_progress_pct(estimate_elapsed, state.estimated_duration, state.estimated_p90)
                    if pct != last_estimate_pct:
                        try:
                            estimate_bar.update_absolute(pct, total=100)
                        except InterruptProcessingException:
                            interrupt_current_processing()
                            break
                        last_estimate_pct = pct
                _display_time_progress(
                    cls,
                    status=state.status_label,
                    elapsed_seconds=int(now - state.started),
                    estimated_total=state.estimated_duration,
                    price=state.price,
                    is_queued=state.is_queued,
                    processing_elapsed_seconds=int(proc_elapsed),
                    extra_text=extra_text,
                    estimated_p90=state.estimated_p90,
                    estimate_includes_queue=state.estimate_includes_queue,
                )
                await asyncio.sleep(1.0)
        except Exception as exc:
            logging.debug("Polling ticker exited: %s", exc)

    ticker_task = asyncio.create_task(_ticker())
    interval = poll_interval
    last_status: str | int | None = None
    try:
        set_async_pending(_normalize_status_value(initial_status) in queued_states)
        while consumed_attempts < max_poll_attempts:
            try:
                resp_json = await sync_op_raw(
                    cls,
                    poll_endpoint,
                    data=data,
                    timeout=timeout_per_poll,
                    max_retries=max_retries_per_poll,
                    retry_delay=retry_delay_per_poll,
                    retry_backoff=retry_backoff_per_poll,
                    wait_label="Checking",
                    as_binary=False,
                    final_label_on_success=None,
                    monitor_progress=False,
                    idempotent=False,
                )
                if not isinstance(resp_json, dict):
                    raise Exception("Polling endpoint returned non-JSON response.")
            except ProcessingInterrupted:
                await _cancel()
                raise
            except (LocalNetworkError, ApiServerError):
                raise
            except Exception:
                await _cancel()
                raise

            _adopt_server_estimate()
            try:
                status = _normalize_status_value(status_extractor(resp_json))
            except Exception as e:
                logging.error("Status extraction failed: %s", e)
                status = None

            if price_extractor:
                try:
                    new_price = price_extractor(resp_json)
                except Exception as e:
                    logging.error("Price extraction failed: %s", e)
                    new_price = None
                if new_price is not None:
                    state.price = new_price

            if progress_extractor:
                try:
                    new_progress = progress_extractor(resp_json)
                except Exception as e:
                    logging.error("Progress extraction failed: %s", e)
                    new_progress = None
                if new_progress is not None and last_progress != new_progress:
                    try:
                        progress_bar.update_absolute(new_progress, total=100)
                        last_progress = new_progress
                    except InterruptProcessingException:
                        interrupt_current_processing()

            now_ts = time.monotonic()
            is_queued = status in queued_states
            set_async_pending(is_queued)

            if is_queued:
                if state.active_since is not None:  # If we just moved from active -> queued, close the active interval
                    state.base_processing_elapsed += now_ts - state.active_since
                    state.active_since = None
            else:
                if state.active_since is None:  # If we just moved from queued -> active, open a new active interval
                    state.active_since = now_ts

            state.is_queued = is_queued
            state.status_label = status or ("Queued" if is_queued else "Processing")
            if is_queued and queue_position_extractor:
                position = queue_position_extractor(resp_json)
                if position is not None:
                    state.status_label = f"{state.status_label} ({position} ahead)"
            if status in completed_states:
                if state.active_since is not None:
                    state.base_processing_elapsed += now_ts - state.active_since
                    state.active_since = None
                stop_ticker.set()
                with contextlib.suppress(Exception):
                    await ticker_task

                if progress_bar and last_progress != 100:
                    progress_bar.update_absolute(100, total=100)
                if estimate_bar is not None:
                    estimate_bar.update_absolute(100, total=100)

                _display_time_progress(
                    cls,
                    status=status if status else "Completed",
                    elapsed_seconds=int(now_ts - started),
                    estimated_total=None,
                    price=state.price,
                    is_queued=False,
                    processing_elapsed_seconds=int(state.base_processing_elapsed),
                    extra_text=extra_text,
                )
                return resp_json

            if status in failed_states:
                throw_exception_if_processing_interrupted()
                msg = f"Task failed: {json.dumps(resp_json)}"
                logging.error(msg)
                raise Exception(msg)

            if max_poll_interval is not None:
                interval = poll_interval if status != last_status else min(interval + 1.0, max_poll_interval)
                last_status = status
            try:
                await sleep_with_interrupt(interval, cls, None, None)
            except ProcessingInterrupted:
                await _cancel()
                raise
            if not is_queued:
                consumed_attempts += 1

        await _cancel()
        raise PollingTimeoutError(
            f"Polling aborted due to error: Polling timed out after {max_poll_attempts} non-queued attempts "
            f"(~{int(max_poll_attempts * (max_poll_interval or poll_interval))}s of active polling)."
        )
    except (ProcessingInterrupted, PollingTimeoutError):
        raise
    except asyncio.CancelledError:
        await _cancel()
        raise
    except (LocalNetworkError, ApiServerError):
        raise
    except Exception as e:
        raise Exception(f"Polling aborted due to error: {e}") from e
    finally:
        set_async_pending(False)
        stop_ticker.set()
        with contextlib.suppress(Exception):
            await ticker_task


async def router_op_raw(
    cls: type[IO.ComfyNode],
    model: str,
    *,
    data: dict[str, Any] | BaseModel,
) -> dict[str, Any]:
    requests_path = f"/v2/models/{model}/requests"
    submit = await sync_op_raw(
        cls, ApiEndpoint(path=requests_path, method="POST"), data=data, final_label_on_success=None
    )
    path = f"{requests_path}/{submit['request_id']}"
    started = time.monotonic()
    status = await poll_op_raw(
        cls,
        ApiEndpoint(path=f"{path}/status"),
        status_extractor=lambda r: _ROUTER_QUEUE_STATUS.get(r["status"], "processing"),
        queue_position_extractor=lambda r: r.get("queue_position"),
        completed_statuses=["completed"],
        failed_statuses=[],
        queued_statuses=["queued"],
        poll_interval=_ROUTER_POLL_INTERVAL,
        max_poll_interval=_ROUTER_MAX_POLL_INTERVAL,
        max_poll_attempts=_ROUTER_MAX_POLL_ATTEMPTS,
        server_estimate_includes_queue=False,
        initial_status=_ROUTER_QUEUE_STATUS.get(submit.get("status")),
        cancel_endpoint=ApiEndpoint(path=f"{path}/cancel", method="PUT"),
    )
    failed = bool(status.get("error_type"))
    return await sync_op_raw(
        cls,
        ApiEndpoint(path=path),
        timeout=120.0,
        max_retries=0 if failed else 10,
        retry_backoff=1.4,
        max_retries_on_rate_limit=0 if failed else 16,
        progress_origin_ts=started,
    )


async def router_op(
    cls: type[IO.ComfyNode],
    model: str,
    *,
    response_model: type[M],
    data: dict[str, Any] | BaseModel,
) -> M:
    return _validate_or_raise(response_model, await router_op_raw(cls, model, data=data))


async def router_sync_op(
    cls: type[IO.ComfyNode],
    model: str,
    *,
    response_model: type[M],
    data: dict[str, Any] | BaseModel,
) -> M:
    return _validate_or_raise(
        response_model,
        await sync_op_raw(cls, ApiEndpoint(path=f"/v2/models/{model}", method="POST"), data=data),
    )


def _display_text(
    node_cls: type[IO.ComfyNode],
    text: str | None,
    *,
    status: str | int | None = None,
    price: float | None = None,
) -> None:
    display_lines: list[str] = []
    if status:
        display_lines.append(f"Status: {status.capitalize() if isinstance(status, str) else status}")
    server_credits = _get_remembered_credits_used(node_cls)
    if server_credits is not None:
        p = f"{server_credits:,.2f}".rstrip("0").rstrip(".")
    elif price is not None:
        p = f"{float(price) * 211:,.1f}".rstrip("0").rstrip(".")
    else:
        p = None
    if p is not None and p != "0":
        display_lines.append(f"Price: {p} credits")
    if text is not None:
        display_lines.append(text)
    if display_lines:
        PromptServer.instance.send_progress_text("\n".join(display_lines), get_node_id(node_cls))


def _display_time_progress(
    node_cls: type[IO.ComfyNode],
    status: str | int | None,
    elapsed_seconds: int,
    estimated_total: int | None = None,
    *,
    price: float | None = None,
    is_queued: bool | None = None,
    processing_elapsed_seconds: int | None = None,
    extra_text: str | None = None,
    estimated_p90: int | None = None,
    estimate_includes_queue: bool = False,
) -> None:
    time_line = f"Time elapsed: {int(elapsed_seconds)}s"
    if estimated_total is not None and estimated_total > 0:
        if estimate_includes_queue:
            if elapsed_seconds < estimated_total:
                time_line += f" (~{int(estimated_total) - int(elapsed_seconds)}s remaining)"
            elif estimated_p90 is not None and elapsed_seconds < estimated_p90:
                time_line += " (should finish soon)"
            else:
                time_line += " (taking longer than usual)"
        elif is_queued is False:
            pe = processing_elapsed_seconds if processing_elapsed_seconds is not None else elapsed_seconds
            if estimated_p90 is None or pe < estimated_total:
                time_line += f" (~{max(0, int(estimated_total) - int(pe))}s remaining)"
            elif pe < estimated_p90:
                time_line += " (should finish soon)"
            else:
                time_line += " (taking longer than usual)"
    text = f"{time_line}\n\n{extra_text}" if extra_text else time_line
    _display_text(node_cls, text, status=status, price=price)


def _estimate_progress_pct(elapsed_seconds: float, p50_seconds: int | None, p90_seconds: int | None) -> int:
    if not p50_seconds or p50_seconds <= 0 or elapsed_seconds <= 0:
        return 0
    if elapsed_seconds < p50_seconds:
        return int(90.0 * elapsed_seconds / p50_seconds)
    horizon = p90_seconds if p90_seconds is not None and p90_seconds > p50_seconds else p50_seconds
    if elapsed_seconds >= horizon:
        return 95
    return 90 + int(5.0 * (elapsed_seconds - p50_seconds) / (horizon - p50_seconds))


def _normalize_files(files: dict[str, Any] | list[tuple[str, Any]]) -> list[tuple[str, str, Any, str]]:
    """Flatten `files` into (field_name, filename, value, content_type) once per request.

    File-like values are read into bytes here because aiohttp closes IOBase payloads
    after sending, which would break re-sending the same body on retry.
    """
    out = []
    file_iter = files if isinstance(files, list) else files.items()
    for field_name, file_obj in file_iter:
        if file_obj is None:
            continue
        if isinstance(file_obj, tuple):
            filename, file_value, content_type = _unpack_tuple(file_obj)
        else:
            filename = getattr(file_obj, "name", field_name)
            file_value = file_obj
            content_type = "application/octet-stream"
        if hasattr(file_value, "read"):
            with contextlib.suppress(Exception):
                file_value.seek(0)
            data = file_value.read()
            if not isinstance(file_value, BytesIO):
                with contextlib.suppress(Exception):
                    file_value.close()
            file_value = data
        out.append((field_name, filename, file_value, content_type))
    return out


def _build_multipart_form(cfg: _RequestConfig, files: list[tuple[str, str, Any, str]]) -> aiohttp.FormData:
    if cfg.multipart_parser and cfg.data:
        form = cfg.multipart_parser(cfg.data)
        if not isinstance(form, aiohttp.FormData):
            raise ValueError("multipart_parser must return aiohttp.FormData")
    else:
        form = aiohttp.FormData(default_to_multipart=True)
        if cfg.data:
            for k, v in cfg.data.items():
                if v is None:
                    continue
                form.add_field(k, str(v) if not isinstance(v, (bytes, bytearray)) else v)
    for field_name, filename, file_value, content_type in files:
        form.add_field(field_name, file_value, filename=filename, content_type=content_type)
    return form


def _unpack_tuple(t: tuple) -> tuple[str, Any, str]:
    """Normalize (filename, value, content_type)."""
    if len(t) == 2:
        return t[0], t[1], "application/octet-stream"
    if len(t) == 3:
        return t[0], t[1], t[2]
    raise ValueError("files tuple must be (filename, file[, content_type])")


def _merge_params(endpoint_params: dict[str, Any], method: str, data: dict[str, Any] | None) -> dict[str, Any]:
    params = dict(endpoint_params or {})
    if method.upper() == "GET" and data:
        for k, v in data.items():
            if v is not None:
                params[k] = v
    return params


# 5xx codes that mean "switched off", not "try again": retrying only makes the
# user wait through the backoff for the same answer.
_TERMINAL_SERVICE_REFUSALS = frozenset({"comfy_cloud_provider_disabled"})


def _is_terminal_service_refusal(body: Any) -> bool:
    if not isinstance(body, dict):
        return False
    err = body.get("error")
    return isinstance(err, str) and err in _TERMINAL_SERVICE_REFUSALS


def _response_detail(body: Any) -> str:
    if isinstance(body, dict):
        for key in ("detail", "message"):
            if isinstance(body.get(key), str) and body[key]:
                upstream = body.get("upstream_detail")
                if isinstance(upstream, str) and upstream:
                    return f"{body[key].rstrip('.')}: {upstream}"
                return body[key]
        if isinstance(body.get("detail"), list):
            return "; ".join(
                f"{'.'.join(str(p) for p in e.get('loc', [])[1:]) or 'body'}: {e.get('msg')}"
                for e in body["detail"]
                if isinstance(e, dict)
            )
    return ""


def _provider_error_detail(metadata: Any) -> str | None:
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("raw")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw.strip()[:500]
        if isinstance(parsed, dict):
            inner = parsed.get("error")
            if isinstance(inner, dict) and isinstance(inner.get("message"), str):
                return inner["message"]
            if isinstance(parsed.get("message"), str):
                return parsed["message"]
        return raw.strip()[:500]
    code = metadata.get("provider_error_code")
    return code if isinstance(code, str) and code else None


def _friendly_http_message(status: int, body: Any) -> str:
    if status == 401:
        return "Unauthorized: Please login first to use this node."
    if status == 402:
        if isinstance(body, dict) and body.get("error_type") == "budget_exceeded":
            for key in ("detail", "message"):
                if isinstance(body.get(key), str) and body[key]:
                    return body[key]
            return "Payment Required: a workspace budget has been reached."
        return "Payment Required: Please add credits to your account to use this node."
    if status == 409 and not (isinstance(body, dict) and body.get("error_type")):
        return "There is a problem with your account. Please contact support@comfy.org."
    if status == 429:
        return "Rate Limit Exceeded: The server returned 429 after all retry attempts. Please wait and try again."
    if isinstance(body, dict) and body.get("error_type") == "service_unavailable":
        return "The API server could not verify this request right now. Please try again in a moment."
    try:
        if isinstance(body, dict):
            err = body.get("error")
            # comfy-api's envelope is flat: {"error": code, "message": text}.
            if isinstance(err, str):
                msg = body.get("message")
                if isinstance(msg, str) and msg:
                    return msg
            if isinstance(err, dict):
                msg = err.get("message")
                if msg is not None and not isinstance(msg, str):
                    msg = str(msg)
                typ = err.get("type")
                detail = _provider_error_detail(err.get("metadata"))
                if detail and not msg:
                    msg = detail
                elif msg and detail and detail not in msg:
                    msg = f"{msg}: {detail}"
                if msg and typ:
                    return f"API Error: {msg} (Type: {typ})"
                if msg:
                    return f"API Error: {msg}"
            detail = _response_detail(body)
            if detail:
                return f"API Error: {detail}"
            return f"API Error: {json.dumps(body)}"
        else:
            txt = str(body)
            if len(txt) <= 200:
                return f"API Error (raw): {txt}"
            return f"API Error (status {status})"
    except Exception:
        return f"HTTP {status}: Unknown error"


def _idempotency_error_message(error_type: str, body: Any) -> str:
    if error_type == "idempotency_consumed":
        return (
            "The server could not return the result of the previous attempt of this request. "
            f"Run the node again. ({error_type})"
        )
    detail = _response_detail(body)
    if error_type == "invalid_input" and detail:
        return f"{detail} ({error_type})"
    suffix = f"{error_type}: {detail}" if detail else error_type
    return f"The server rejected the retry of this request as different from the original attempt. ({suffix})"


def _generate_operation_id(method: str, path: str, attempt: int) -> str:
    slug = path.strip("/").replace("/", "_") or "op"
    return f"{method}_{slug}_try{attempt}_{uuid.uuid4().hex[:8]}"


def _snapshot_request_body_for_logging(
    content_type: str,
    method: str,
    data: dict[str, Any] | None,
    files: dict[str, Any] | list[tuple[str, Any]] | None,
) -> dict[str, Any] | str | None:
    if method.upper() == "GET":
        return None
    if content_type == "multipart/form-data":
        form_fields = sorted([k for k, v in (data or {}).items() if v is not None])
        file_fields: list[dict[str, str]] = []
        if files:
            file_iter = files if isinstance(files, list) else list(files.items())
            for field_name, file_obj in file_iter:
                if file_obj is None:
                    continue
                if isinstance(file_obj, tuple):
                    filename = file_obj[0]
                else:
                    filename = getattr(file_obj, "name", field_name)
                file_fields.append({"field": field_name, "filename": str(filename or "")})
        return {"_multipart": True, "form_fields": form_fields, "file_fields": file_fields}
    if content_type == "application/x-www-form-urlencoded":
        return data or {}
    return data or {}


async def _read_binary_body(resp: aiohttp.ClientResponse, cfg: _RequestConfig, start_time: float) -> bytes:
    buff = bytearray()
    last_tick = time.monotonic()
    async for chunk in resp.content.iter_chunked(64 * 1024):
        buff.extend(chunk)
        now = time.monotonic()
        if now - last_tick >= 1.0:
            last_tick = now
            if is_processing_interrupted():
                raise ProcessingInterrupted("Task cancelled")
            if cfg.monitor_progress:
                _display_time_progress(cfg.node_cls, cfg.wait_label, int(now - start_time))
    return bytes(buff)


def _asset_url_from_envelope(resp: aiohttp.ClientResponse, body: bytes) -> str | None:
    if resp.content_type != "application/json":
        return None
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    asset_url = payload.get("url") if isinstance(payload, dict) else None
    return asset_url if isinstance(asset_url, str) and asset_url else None


async def _download_asset(asset_url: str, cfg: _RequestConfig) -> bytes:
    buf = BytesIO()
    try:
        await download_url_to_bytesio(asset_url, buf, timeout=None, cls=cfg.node_cls)
    except (ProcessingInterrupted, LocalNetworkError, ApiServerError):
        raise
    except Exception as e:
        raise Exception(f"The request completed, but its result could not be downloaded: {e}") from e
    return buf.getvalue()


async def _request_base(cfg: _RequestConfig, expect_binary: bool):
    path = urlparse(cfg.endpoint.path)
    # Polls and cancellation omit the idempotency key and must not queue behind submissions.
    if (
        not path.scheme
        and not path.netloc
        and path.path.lstrip("/").startswith(("proxy/", "v2/models/"))
        and cfg.idempotency_key
    ):
        headers = {**get_auth_header(cfg.node_cls), **cfg.endpoint.headers}
        with retry_slot(default_base_url(), headers) as slot:
            return await _request_with_retries(cfg, expect_binary, slot)
    return await _request_with_retries(cfg, expect_binary)


async def _request_with_retries(cfg: _RequestConfig, expect_binary: bool, slot=None):
    """Core request with retries, per-second interruption monitoring, true cancellation, and friendly errors."""
    url = cfg.endpoint.path
    parsed_url = urlparse(url)
    is_comfy_api_request = not parsed_url.scheme and not parsed_url.netloc  # is URL relative?
    if is_comfy_api_request:
        url = urljoin(default_base_url().rstrip("/") + "/", url.lstrip("/"))

    method = cfg.endpoint.method
    params = _merge_params(cfg.endpoint.query_params, method, cfg.data if method == "GET" else None)
    keyed = is_comfy_api_request and bool(cfg.idempotency_key)
    multipart_files = _normalize_files(cfg.files) if cfg.content_type == "multipart/form-data" and method != "GET" and cfg.files else []

    async def _monitor(stop_evt: asyncio.Event, start_ts: float):
        """Every second: update elapsed time and signal interruption."""
        try:
            while not stop_evt.is_set():
                if is_processing_interrupted():
                    return
                if cfg.monitor_progress:
                    _display_time_progress(cfg.node_cls, cfg.wait_label, int(time.monotonic() - start_ts))
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return  # normal shutdown

    start_time = cfg.progress_origin_ts if cfg.progress_origin_ts is not None else time.monotonic()
    first_attempt_ts = time.monotonic()
    attempt = 0
    retries_used = 0
    delay = cfg.retry_delay
    rate_limit_attempts = 0
    rate_limit_delay = cfg.retry_delay
    in_flight_waits = 0
    auth_renewed = False
    operation_succeeded: bool = False
    final_elapsed_seconds: int | None = None
    extracted_price: float | None = None
    while True:
        if slot is not None and slot.waiting:
            if cfg.monitor_progress:
                _display_text(cfg.node_cls, "Waiting for an API request slot", status="Queued")
            with pending_async_yield():
                await slot.wait()
        attempt += 1
        attempt_ts = time.monotonic()
        stop_event = asyncio.Event()
        monitor_task: asyncio.Task | None = None
        req_task: asyncio.Task | None = None
        sess: aiohttp.ClientSession | None = None

        operation_id = _generate_operation_id(method, cfg.endpoint.path, attempt)
        logging.debug("[DEBUG] HTTP %s %s (attempt %d)", method, url, attempt)

        payload_headers = {"Accept": "*/*"} if expect_binary else {"Accept": "application/json"}
        if is_comfy_api_request:
            await refresh_partner_token(cfg.node_cls)
            payload_headers.update(get_comfy_api_headers(cfg.node_cls))
        if cfg.endpoint.headers:
            payload_headers.update(cfg.endpoint.headers)
        if keyed:
            payload_headers[IDEMPOTENCY_KEY_HEADER] = cfg.idempotency_key
        if cfg.asset_urls and is_comfy_api_request:
            payload_headers[ASSET_FORMAT_HEADER] = ASSET_FORMAT_URL

        payload_kw: dict[str, Any] = {"headers": payload_headers}
        if method == "GET":
            payload_headers.pop("Content-Type", None)
        request_body_log = (
            _snapshot_request_body_for_logging(cfg.content_type, method, cfg.data, cfg.files)
            if in_flight_waits == 0
            else None
        )
        try:
            if cfg.monitor_progress:
                monitor_task = asyncio.create_task(_monitor(stop_event, start_time))

            timeout = aiohttp.ClientTimeout(total=cfg.timeout)
            sess = aiohttp.ClientSession(timeout=timeout, trust_env=True)

            if cfg.content_type == "multipart/form-data" and method != "GET":
                payload_headers.pop("Content-Type", None)
                payload_kw["data"] = _build_multipart_form(cfg, multipart_files)
            elif cfg.content_type == "application/x-www-form-urlencoded" and method != "GET":
                payload_headers["Content-Type"] = "application/x-www-form-urlencoded"
                payload_kw["data"] = cfg.data or {}
            elif method != "GET":
                payload_headers["Content-Type"] = "application/json"
                payload_kw["json"] = cfg.data or {}

            request_logger.log_request_response(
                operation_id=operation_id,
                request_method=method,
                request_url=url,
                request_headers=dict(payload_headers) if payload_headers else None,
                request_params=dict(params) if params else None,
                request_data=request_body_log,
            )

            req_coro = sess.request(method, url, params=params, **payload_kw)
            req_task = asyncio.create_task(req_coro)

            # Race: request vs. monitor (interruption)
            tasks = {req_task}
            if monitor_task:
                tasks.add(monitor_task)
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

            if monitor_task and monitor_task in done:
                # Interrupted – cancel the request and abort
                if req_task in pending:
                    req_task.cancel()
                raise ProcessingInterrupted("Task cancelled")

            # Otherwise, request finished
            resp = await req_task
            async with resp:
                if keyed and resp.headers.get(_IDEMPOTENT_REPLAYED_HEADER):
                    logging.info("Server replayed the response of a previous attempt for %s %s", method, url)
                if resp.status >= 400:
                    try:
                        body = await resp.json()
                    except (ContentTypeError, json.JSONDecodeError):
                        body = await resp.text()
                    error_type = resp.headers.get(_ERROR_TYPE_HEADER) or (body.get("error_type") if isinstance(body, dict) else "")
                    error_type = error_type.strip().lower() if isinstance(error_type, str) else ""
                    if resp.status == 429 and slot is not None:
                        slot.defer(resp.headers.get("Retry-After"))
                        if keyed and resp.headers.get(_IDEMPOTENT_REPLAYED_HEADER):
                            cfg.idempotency_key = uuid.uuid4().hex
                        request_logger.log_request_response(
                            operation_id=operation_id,
                            request_method=method,
                            request_url=url,
                            response_status_code=resp.status,
                            response_headers=dict(resp.headers),
                            response_content=body,
                            error_message="HTTP 429 (queued for a shared retry slot)",
                        )
                        continue
                    if keyed and resp.status == 409 and error_type in _IDEMPOTENCY_TERMINAL:
                        msg = _idempotency_error_message(error_type, body)
                        request_logger.log_request_response(
                            operation_id=operation_id,
                            request_method=method,
                            request_url=url,
                            response_status_code=resp.status,
                            response_headers=dict(resp.headers),
                            response_content=body,
                            error_message=msg,
                        )
                        raise Exception(msg)
                    # A request rejected by comfy-api authentication never reached a provider, so resending it is safe.
                    if (
                        resp.status == 401
                        and is_comfy_api_request
                        and not auth_renewed
                        and await renew_rejected_partner_token(payload_headers.get("Authorization"))
                    ):
                        auth_renewed = True
                        request_logger.log_request_response(
                            operation_id=operation_id,
                            request_method=method,
                            request_url=url,
                            response_status_code=resp.status,
                            response_headers=dict(resp.headers),
                            response_content=body,
                            error_message="HTTP 401 (sign-in token renewed, resending once)",
                        )
                        continue
                    should_retry = False
                    in_flight = False
                    wait_time = 0.0
                    remaining = 0.0
                    retry_label = ""
                    is_rl = resp.status == 429 or (
                        cfg.is_rate_limited is not None and cfg.is_rate_limited(resp.status, body)
                    )
                    if keyed and resp.status == 409 and error_type in _IDEMPOTENCY_IN_FLIGHT:
                        remaining = cfg.timeout - (time.monotonic() - first_attempt_ts)
                        if remaining <= 0:
                            msg = (
                                "The server is still processing the previous attempt of this request "
                                "and did not finish within the node's timeout."
                            )
                            request_logger.log_request_response(
                                operation_id=operation_id,
                                request_method=method,
                                request_url=url,
                                response_status_code=resp.status,
                                response_headers=dict(resp.headers),
                                response_content=body,
                                error_message=msg,
                            )
                            raise Exception(msg)
                        in_flight_waits += 1
                        in_flight = True
                        retries_used = 0
                        delay = cfg.retry_delay
                        wait_time = min(
                            _IDEMPOTENCY_IN_FLIGHT_MAX_WAIT,
                            _IDEMPOTENCY_IN_FLIGHT_WAIT * 1.5 ** (in_flight_waits - 1),
                        )
                        retry_label = f"previous attempt still in progress, check {in_flight_waits}"
                        should_retry = True
                    elif is_rl and rate_limit_attempts < cfg.max_retries_on_rate_limit:
                        rate_limit_attempts += 1
                        wait_time = min(rate_limit_delay, 30.0)
                        rate_limit_delay *= cfg.retry_backoff
                        retry_label = f"rate-limit retry {rate_limit_attempts} of {cfg.max_retries_on_rate_limit}"
                        should_retry = True
                    elif (
                        resp.status in _RETRY_STATUS
                        and not _is_terminal_service_refusal(body)
                        and retries_used < cfg.max_retries
                    ):
                        retries_used += 1
                        wait_time = delay
                        delay *= cfg.retry_backoff
                        retry_label = f"retry {retries_used} of {cfg.max_retries}"
                        should_retry = True

                    if should_retry:
                        retry_after = _retry_after_wait(resp.headers.get("Retry-After"), wait_time, _MAX_RETRY_AFTER_WAIT)
                        if in_flight:
                            wait_time = min(max(wait_time, retry_after), remaining)
                        else:
                            wait_time = retry_after
                            if keyed and resp.headers.get(_IDEMPOTENT_REPLAYED_HEADER):
                                cfg.idempotency_key = uuid.uuid4().hex
                        (logging.info if in_flight else logging.warning)(
                            "HTTP %s %s -> %s. Waiting %.2fs (%s).",
                            method,
                            url,
                            resp.status,
                            wait_time,
                            retry_label,
                        )
                        request_logger.log_request_response(
                            operation_id=operation_id,
                            request_method=method,
                            request_url=url,
                            response_status_code=resp.status,
                            response_headers=dict(resp.headers),
                            response_content=body,
                            error_message=f"HTTP {resp.status} ({retry_label}, will retry in {wait_time:.1f}s)",
                        )
                        await sleep_with_interrupt(
                            wait_time,
                            cfg.node_cls,
                            cfg.wait_label if cfg.monitor_progress else None,
                            start_time if cfg.monitor_progress else None,
                            display_callback=_display_time_progress if cfg.monitor_progress else None,
                        )
                        continue
                    msg = _friendly_http_message(resp.status, body)
                    request_logger.log_request_response(
                        operation_id=operation_id,
                        request_method=method,
                        request_url=url,
                        response_status_code=resp.status,
                        response_headers=dict(resp.headers),
                        response_content=body,
                        error_message=msg,
                    )
                    raise Exception(msg)

                if expect_binary:
                    bytes_payload = await _read_binary_body(resp, cfg, start_time)
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    asset_url = _asset_url_from_envelope(resp, bytes_payload) if cfg.asset_urls else None
                    if is_comfy_api_request:
                        _maybe_remember_credits_used(cfg.node_cls, resp.headers.get(PRICE_CREDITS_HEADER))
                        _maybe_remember_server_estimate(cfg.node_cls, resp.headers)
                    if cfg.price_extractor:
                        with contextlib.suppress(Exception):
                            extracted_price = cfg.price_extractor(resp_headers)
                    if cfg.response_header_validator:
                        cfg.response_header_validator(resp_headers)
                    request_logger.log_request_response(
                        operation_id=operation_id,
                        request_method=method,
                        request_url=url,
                        response_status_code=resp.status,
                        response_headers=resp_headers,
                        response_content=bytes_payload,
                    )
                    if asset_url:
                        bytes_payload = await _download_asset(asset_url, cfg)
                    operation_succeeded = True
                    final_elapsed_seconds = int(time.monotonic() - start_time)
                    return bytes_payload
                else:
                    try:
                        payload = await resp.json()
                        response_content_to_log: Any = payload
                    except (ContentTypeError, json.JSONDecodeError):
                        text = await resp.text()
                        try:
                            payload = json.loads(text) if text else {}
                        except json.JSONDecodeError:
                            payload = {"_raw": text}
                        response_content_to_log = payload if isinstance(payload, dict) else text
                    if is_comfy_api_request:
                        _maybe_remember_credits_used(cfg.node_cls, resp.headers.get(PRICE_CREDITS_HEADER))
                        _maybe_remember_server_estimate(cfg.node_cls, resp.headers)
                    with contextlib.suppress(Exception):
                        extracted_price = cfg.price_extractor(payload) if cfg.price_extractor else None
                    operation_succeeded = True
                    final_elapsed_seconds = int(time.monotonic() - start_time)
                    request_logger.log_request_response(
                        operation_id=operation_id,
                        request_method=method,
                        request_url=url,
                        response_status_code=resp.status,
                        response_headers=dict(resp.headers),
                        response_content=response_content_to_log,
                    )
                    return payload

        except ProcessingInterrupted:
            logging.debug("Polling was interrupted by user")
            raise
        except (ClientError, OSError, asyncio.TimeoutError) as e:
            if retries_used < cfg.max_retries:
                retries_used += 1
                logging.warning(
                    "Connection error calling %s %s after %.1fs. Retrying in %.2fs (%d/%d): %s: %s",
                    method,
                    url,
                    time.monotonic() - attempt_ts,
                    delay,
                    retries_used,
                    cfg.max_retries,
                    type(e).__name__,
                    str(e),
                )
                request_logger.log_request_response(
                    operation_id=operation_id,
                    request_method=method,
                    request_url=url,
                    request_headers=dict(payload_headers) if payload_headers else None,
                    request_params=dict(params) if params else None,
                    request_data=request_body_log,
                    error_message=f"{type(e).__name__}: {str(e)} (will retry)",
                )
                await sleep_with_interrupt(
                    delay,
                    cfg.node_cls,
                    cfg.wait_label if cfg.monitor_progress else None,
                    start_time if cfg.monitor_progress else None,
                    display_callback=_display_time_progress if cfg.monitor_progress else None,
                )
                delay *= cfg.retry_backoff
                continue
            diag = await diagnose_connectivity()
            if not diag["internet_accessible"]:
                request_logger.log_request_response(
                    operation_id=operation_id,
                    request_method=method,
                    request_url=url,
                    request_headers=dict(payload_headers) if payload_headers else None,
                    request_params=dict(params) if params else None,
                    request_data=request_body_log,
                    error_message=f"LocalNetworkError: {str(e)}",
                )
                raise LocalNetworkError(
                    "Unable to connect to the API server due to local network issues. "
                    "Please check your internet connection or proxy settings and try again."
                ) from e
            request_logger.log_request_response(
                operation_id=operation_id,
                request_method=method,
                request_url=url,
                request_headers=dict(payload_headers) if payload_headers else None,
                request_params=dict(params) if params else None,
                request_data=request_body_log,
                error_message=f"ApiServerError: {str(e)}",
            )
            if rate_limit_attempts and isinstance(e, ClientConnectorError):
                throttling_host = urlparse(url)
                raise ApiServerError(
                    f"Rate Limit Exceeded: The server at {throttling_host.scheme}://{throttling_host.netloc} "
                    f"rate-limited this request, then the connection to it failed. "
                    f"Too many API requests are probably running at once. "
                    f"Run fewer API nodes at the same time, wait a minute, and try again."
                ) from e
            raise ApiServerError(
                f"The API server at {default_base_url()} is currently unreachable. "
                f"The service may be experiencing issues."
            ) from e
        finally:
            stop_event.set()
            if monitor_task:
                monitor_task.cancel()
                with contextlib.suppress(Exception):
                    await monitor_task
            if req_task and not req_task.done():
                req_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await req_task
            if sess:
                with contextlib.suppress(Exception):
                    await sess.close()
            if operation_succeeded and cfg.monitor_progress and cfg.final_label_on_success:
                _display_time_progress(
                    cfg.node_cls,
                    status=cfg.final_label_on_success,
                    elapsed_seconds=(
                        final_elapsed_seconds
                        if final_elapsed_seconds is not None
                        else int(time.monotonic() - start_time)
                    ),
                    estimated_total=None,
                    price=extracted_price,
                    is_queued=False,
                    processing_elapsed_seconds=final_elapsed_seconds,
                )


def _validate_or_raise(response_model: type[M], payload: Any) -> M:
    try:
        return response_model.model_validate(payload)
    except Exception as e:
        logging.error(
            "Response validation failed for %s: %s",
            getattr(response_model, "__name__", response_model),
            e,
        )
        raise Exception(
            f"Response validation failed for {getattr(response_model, '__name__', response_model)}: {e}"
        ) from e


def _wrap_model_extractor(
    response_model: type[M],
    extractor: Callable[[M], Any] | None,
) -> Callable[[dict[str, Any]], Any] | None:
    """Wrap a typed extractor so it can be used by the dict-based poller.
    Validates the dict into `response_model` before invoking `extractor`.
    Uses a small per-wrapper cache keyed by `id(dict)` to avoid re-validating
    the same response for multiple extractors in a single poll attempt.
    """
    if extractor is None:
        return None
    _cache: dict[int, M] = {}

    def _wrapped(d: dict[str, Any]) -> Any:
        try:
            key = id(d)
            model = _cache.get(key)
            if model is None:
                model = response_model.model_validate(d)
                _cache[key] = model
            return extractor(model)
        except Exception as e:
            logging.error("Extractor failed (typed -> dict wrapper): %s", e)
            raise

    return _wrapped


def _normalize_statuses(values: Iterable[str | int] | None) -> set[str | int]:
    if not values:
        return set()
    out: set[str | int] = set()
    for v in values:
        nv = _normalize_status_value(v)
        if nv is not None:
            out.add(nv)
    return out


def _normalize_status_value(val: str | int | None) -> str | int | None:
    if isinstance(val, str):
        return val.strip().lower()
    return val
