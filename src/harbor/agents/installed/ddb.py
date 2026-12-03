r"""Deepdiver-Builder (DDB) agent.

DDB is an app-building service fronted by the DeepDiver Headless API
(REST + webhooks) — either DDB's cloud or a local deployment of the same stack
(web-demo backend + MCP server on this host); which one is purely ``--agent-env``
configuration. Its agent pipeline and tool executor run on the DDB deployment,
and the workspace lives there — not in the Harbor task container.

Step 1: Submit the task instruction to DDB (``POST /api/v1/tasks``), registering
        this process's webhook listener as the ``callback_url``,
Step 2: Wait for DDB's terminal webhook (``task.success`` / ``task.failed`` /
        ``task.cancelled``), then fetch the full task record once
        (``GET /api/v1/tasks/{task_id}``) for the event history,
Step 3: Publish DDB's preview URL into the Harbor sandbox so a URL-based verifier
        can score the remote app, and pull the workspace over the files API
        (``/api/files/{app_id}``) into the sandbox so a verifier can boot
        or inspect the generated sources locally.

One HTTP listener is shared by every concurrent DDB trial in this process. DDB
delivers each webhook exactly once per terminal task.

Example:
run harbor run -d webgen-bench/webgen-bench \
    -a ddb \
    -m <model-id> \
    --agent-env DDB_BASE_URL=http://<ddb-host>:8000 \
    --agent-env DDB_API_KEY=sk-hdls-... \
    --agent-env DDB_CALLBACK_URL=https://<public-host>/deepdiver/hook

run harbor run -d webgen-bench/webgen-bench \
    -a ddb \
    -m <model-id> \
    --agent-env DDB_BASE_URL=http://127.0.0.1:8000 \
    --agent-env DDB_API_KEY=<headless-key> \
    --agent-env DDB_PREVIEW_BASE_URL=http://172.17.0.1:8000 \
    --agent-kwarg training=true \
    --agent-kwarg proxy_url=http://127.0.0.1:9400
"""

import asyncio
import base64
import binascii
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import socket
import tarfile
import threading
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, override
from urllib.parse import parse_qs, urlsplit

import httpx

from harbor.agents.base import BaseAgent
from harbor.agents.ddb_judge_copies import create_judge_copy
from harbor.agents.ddb_handoff import (
    WorkspaceTransferError,
    completed_build,
    download_complete_workspace,
    extract_workspace_archive,
    make_handoff,
)
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.utils.logger import logger as global_logger
from harbor.utils.trajectory_utils import (
    DEFAULT_TRAJECTORY_SCORE_TYPE,
    TRAJECTORY_SCORE_TYPES,
    get_source_codes_from_trajectories,
    get_trajectory_score,
)

# ``GET /tasks/{id}`` vocabulary; the webhook body says "success" where the
# task record says "completed".
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
WEBHOOK_TO_TASK_STATUS = {"success": "completed"}
# The webhook only ever fires on a terminal state, so nothing here should match.
# It stays as a forward-compat guard, and stays a deny list on purpose:
# an unrecognised status counts as terminal, because dropping a real result
# costs the whole trial while accepting a stray one costs a single wasted fetch.
NON_TERMINAL_WEBHOOK_STATUSES = {
    "running",
    "paused",
    "waiting_interaction",
    "pending",
    "queued",
}
CALLBACK_PATH = "/deepdiver/hook"
SIGNATURE_HEADER = "x-deepdiver-signature"
WEBHOOK_SCHEMA_VERSION = "2026-04-23"
MAX_CALLBACK_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_CALLBACK_PORT = 8977
# Neutral sandbox paths where the agent publishes what DDB produced.
PREVIEW_URL_SANDBOX_PATH = "/tmp/harbor_preview_url"
SOURCE_CODES_SANDBOX_PATH = "/tmp/DDB_App_source_codes.txt"
TRAJECTORY_SANDBOX_PATH = "/tmp/harbor_trajectory.json"
WORKSPACE_SANDBOX_PATH = "/app/workspace"


logger: logging.Logger = global_logger.getChild(__name__)

_HTTP_REASONS = {
    200: "OK",
    400: "Bad Request",
    401: "Unauthorized",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    411: "Length Required",
    413: "Payload Too Large",
}


def _http_response(status: int, body: bytes) -> bytes:
    head = (
        f"HTTP/1.1 {status} {_HTTP_REASONS.get(status, 'Error')}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    )
    return head.encode("ascii") + body


def _local_ip_towards(host: str) -> str:
    """The local address this process routes to ``host`` from (a UDP connect sends no packets)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((host, 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


class _WebhookListener:
    """Process-wide HTTP listener for DDB's terminal-task webhooks.

    One listener serves every concurrent DDB trial in this process (they all
    share one ``--agent-env`` configuration): a delivery is routed to its
    trial's waiter by ``task_id``, or buffered until that trial registers, so
    a webhook racing the submit response is never lost. Deliveries are
    HMAC-verified against ``secret`` — harbor always submits one, so a
    delivery arriving unsigned is not from DDB and is rejected.

    Lifecycle is refcounted through :func:`_acquire_listener` / :func:`_release_listener`;
    the server socket closes when the last trial releases it.
    """

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        advertised_url: str | None,
        secret: str,
        probe_host: str,
    ) -> None:
        self.secret = secret
        # Compared across trials by _acquire_listener; holds the configured
        # advertised URL (None until derived) so late joiners with the same
        # config match even after derivation filled it in.
        self.config = (bind_host, bind_port, advertised_url, secret)
        self._bind_host = bind_host
        self._bind_port = bind_port
        self._advertised_url = advertised_url
        self._probe_host = probe_host
        self._server: asyncio.Server | None = None
        self._start_lock = asyncio.Lock()
        self._waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending: dict[str, dict[str, Any]] = {}

    @property
    def advertised_url(self) -> str:
        """The callback URL submitted to DDB; final once the listener is started."""
        if self._advertised_url is None:
            raise RuntimeError("DDB webhook listener has not been started")
        return self._advertised_url

    async def ensure_started(self) -> None:
        async with self._start_lock:
            if self._server is not None:
                return
            try:
                self._server = await asyncio.start_server(
                    self._handle_connection, self._bind_host, self._bind_port
                )
            except OSError as exc:
                raise RuntimeError(
                    f"DDB webhook listener cannot bind {self._bind_host}:{self._bind_port}: {exc}. "
                    f"Set DDB_CALLBACK_PORT to a free port (0 binds an ephemeral one)."
                ) from exc
            port = self._server.sockets[0].getsockname()[1]
            if self._advertised_url is None:
                # Best-effort default for deployments that can reach this host
                # directly; anything behind NAT, or a cloud DDB requiring
                # HTTPS, needs an explicit DDB_CALLBACK_URL front.
                self._advertised_url = f"http://{_local_ip_towards(self._probe_host)}:{port}{CALLBACK_PATH}"
            logger.debug(
                f"DDB webhook listener on {self._bind_host}:{port}, advertised as {self._advertised_url}"
            )

    async def stop(self) -> None:
        async with self._start_lock:
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()
                self._server = None
        # Every register() is paired with a discard(), so these are empty by
        # the time the refcount hits zero -- clearing is defensive.
        for future in self._waiters.values():
            if not future.done():
                future.cancel()
        self._waiters.clear()
        self._pending.clear()

    def register(self, task_id: str) -> asyncio.Future[dict[str, Any]]:
        """Future resolving to the webhook payload for ``task_id``.

        A delivery that arrived before registration resolves it immediately.
        Pair every register with :meth:`discard` so an abandoned trial does
        not leave its waiter — or a late delivery — behind.
        """
        if task_id in self._waiters:
            raise RuntimeError(
                f"A webhook waiter for DDB task {task_id} is already registered"
            )
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        payload = self._pending.pop(task_id, None)
        if payload is not None:
            future.set_result(payload)
        else:
            self._waiters[task_id] = future
        return future

    def discard(self, task_id: str) -> None:
        self._waiters.pop(task_id, None)
        self._pending.pop(task_id, None)

    def _record(self, payload: dict[str, Any]) -> None:
        status = str(payload.get("status") or "").lower()
        if status in NON_TERMINAL_WEBHOOK_STATUSES:
            logger.debug(f"Ignoring non-terminal DDB webhook (status {status!r})")
            return
        task_id = payload.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            logger.debug("Ignoring DDB webhook with no task_id")
            return
        future = self._waiters.pop(task_id, None)
        if future is not None and not future.done():
            future.set_result(payload)
            return
        # No live waiter (not registered yet, or its wait already timed out):
        # keep the payload for register()/discard() to claim or purge. A
        # retried delivery just overwrites its predecessor: idempotent.
        self._pending[task_id] = payload

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            status, body = await asyncio.wait_for(
                self._handle_request(reader), timeout=30
            )
        except TimeoutError:
            status, body = 408, b'{"error": "request timeout"}'
        except Exception as exc:
            logger.debug(f"DDB webhook connection error: {exc}")
            status, body = 400, b'{"error": "bad request"}'
        try:
            writer.write(_http_response(status, body))
            await writer.drain()
        except OSError:
            pass  # sender hung up; a recorded payload still counts as delivered
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _handle_request(self, reader: asyncio.StreamReader) -> tuple[int, bytes]:
        request_line = (await reader.readline()).decode("latin-1").strip()
        parts = request_line.split()
        if len(parts) != 3:
            return 400, b'{"error": "malformed request line"}'
        method, target = parts[0].upper(), parts[1]
        headers: dict[str, str] = {}
        while True:
            line = await reader.readline()
            if line in (b"\r\n", b"\n", b""):
                break
            if len(headers) >= 100:
                return 400, b'{"error": "too many headers"}'
            name, sep, value = line.decode("latin-1").partition(":")
            if sep:
                headers[name.strip().lower()] = value.strip()
        if method == "GET":
            return (
                200,
                b'{"ok": true}',
            )  # endpoint-liveness probes some webhook senders make first
        if method != "POST":
            return 405, b'{"error": "method not allowed"}'
        if target.split("?", 1)[0].rstrip("/") != CALLBACK_PATH:
            return 404, b'{"error": "not found"}'
        # DDB builds the payload up front and sends it with a Content-Length;
        # chunked framing is not worth supporting here.
        if "chunked" in headers.get("transfer-encoding", "").lower():
            return 411, b'{"error": "length required"}'
        try:
            length = int(headers.get("content-length", ""))
        except ValueError:
            return 411, b'{"error": "length required"}'
        if length < 0 or length > MAX_CALLBACK_BODY_BYTES:
            return 413, b'{"error": "payload too large"}'
        body = await reader.readexactly(length)
        # The signature covers the raw body bytes -- verify before parsing.
        received = headers.get(SIGNATURE_HEADER, "").strip()
        expected = (
            "sha256=" + hmac.new(self.secret.encode(), body, hashlib.sha256).hexdigest()
        )
        if not hmac.compare_digest(received, expected):
            logger.warning(
                "Rejecting DDB webhook delivery with a missing or invalid signature"
            )
            return 401, b'{"error": "bad signature"}'
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return 400, b'{"error": "invalid JSON"}'
        if not isinstance(payload, dict):
            return 400, b'{"error": "unexpected payload shape"}'
        version = payload.get("version") or headers.get("x-deepdiver-schema-version")
        if version and version != WEBHOOK_SCHEMA_VERSION:
            logger.warning(
                f"DDB webhook schema version {version!r} != expected {WEBHOOK_SCHEMA_VERSION!r}; field names or types may have changed"
            )
        logger.debug(
            f"DDB webhook delivery {headers.get('x-deepdiver-delivery-id', '?')}: "
            f"event={payload.get('event')} task={payload.get('task_id')}"
        )
        self._record(payload)
        return 200, b'{"ok": true}'


_listener: _WebhookListener | None = None
_listener_refs = 0
# Generated once per process so every concurrent trial signs with the same
# secret (the listener is shared) without requiring DDB_CALLBACK_SECRET.
_generated_secret: str | None = None
# Cloud app deletion asks the orchestrator to enumerate and tear down sandboxes.
_app_delete_lock: asyncio.Lock | None = None


def _default_callback_secret() -> str:
    global _generated_secret
    if _generated_secret is None:
        _generated_secret = uuid.uuid4().hex
    return _generated_secret


async def _acquire_listener(
    bind_host: str,
    bind_port: int,
    advertised_url: str | None,
    secret: str,
    probe_host: str,
) -> _WebhookListener:
    """Start (or join) the process-wide webhook listener.

    The bookkeeping is synchronous — no await between check and set — so
    concurrent trials cannot race it; only the idempotent socket bind awaits.
    """
    global _listener, _listener_refs
    if _listener is None:
        _listener = _WebhookListener(
            bind_host, bind_port, advertised_url, secret, probe_host
        )
    elif _listener.config != (bind_host, bind_port, advertised_url, secret):
        raise RuntimeError(
            "All concurrent DDB trials in one process must share the same "
            "DDB_CALLBACK_URL / DDB_CALLBACK_HOST / DDB_CALLBACK_PORT / DDB_CALLBACK_SECRET configuration"
        )
    _listener_refs += 1
    try:
        await _listener.ensure_started()
    except BaseException:
        await _release_listener()
        raise
    return _listener


async def _release_listener() -> None:
    global _listener, _listener_refs
    _listener_refs -= 1
    if _listener_refs > 0 or _listener is None:
        return
    listener = _listener
    _listener = None
    _listener_refs = 0
    await listener.stop()


def _decode_workspace_content(payload: dict[str, Any], path: str) -> bytes:
    """Decode explicit API encodings; detect legacy Base64 gzip archives only."""
    content = payload.get("content")
    if not isinstance(content, str):
        raise TypeError(f"Workspace file {path}: expected string content")
    encoding = str(payload.get("encoding") or "utf-8").lower()
    if encoding == "base64":
        try:
            return base64.b64decode(content, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError(f"Workspace file {path}: invalid base64") from exc
    if encoding not in {"utf-8", "utf8", "text"}:
        raise ValueError(f"Workspace file {path}: unsupported encoding {encoding}")
    # Older file-read responses can omit encoding for binary package archives.
    # Never guess for text files: ordinary source text may itself look like Base64.
    if path.endswith((".tgz", ".tar.gz")):
        try:
            decoded = base64.b64decode(content, validate=True)
            if decoded.startswith(b"\x1f\x8b"):
                with tarfile.open(fileobj=BytesIO(decoded), mode="r:gz") as archive:
                    archive.getmembers()
                return decoded
        except (ValueError, binascii.Error, tarfile.TarError, EOFError, OSError):
            pass
    return content.encode("utf-8")


class DDB(BaseAgent):
    """Drives a remote Deepdiver-Builder deployment over its Headless API.

    Configuration is read from ``--agent-env`` (``os.environ`` fallback):

    - ``DDB_BASE_URL`` / ``DEEPDIVER_BASE_URL``: deployment root (required)
    - ``DDB_API_KEY`` / ``DEEPDIVER_API_KEY``: Headless API key (required)
    - ``DDB_PREVIEW_BASE_URL``: base URL under which the verifier container
      reaches DDB's preview, when that differs from ``DDB_BASE_URL`` when
      the agent talks to the cloud through an internal host, or
      ``http://172.17.0.1:8000`` (Docker's bridge gateway) for a local deployment.
      Defaults to the base URL, i.e. no rewrite.
    - ``DDB_CALLBACK_URL``: URL under which the DDB deployment reaches this
      process's webhook listener — a public HTTPS front (ngrok, cloudflared, a
      TLS reverse proxy) that forwards to ``DDB_CALLBACK_HOST:DDB_CALLBACK_PORT``.
      Defaults to ``http://<local ip towards DDB>:<port>/deepdiver/hook``, which
      only works when the deployment can reach this host directly and runs with
      ``HEADLESS_WEBHOOK_ALLOW_HTTP=1`` (plus ``HEADLESS_WEBHOOK_ALLOW_PRIVATE=1``
      on private networks).
    - ``DDB_CALLBACK_HOST`` / ``DDB_CALLBACK_PORT``: bind address of the webhook
      listener (default ``0.0.0.0:8977``). Port ``0`` binds an ephemeral port,
      usable only with the derived default URL — an explicit ``DDB_CALLBACK_URL``
      front needs a fixed port to forward to.
    - ``DDB_CALLBACK_SECRET``: HMAC secret for webhook signature verification;
      a random per-process secret is generated when unset.

    ``--model`` is forwarded verbatim as the per-task ``model`` field
    (server default when omitted).

    When ``publish_preview_url`` is set (default), DDB's preview URL is written to
    ``PREVIEW_URL_SANDBOX_PATH`` in the sandbox so a URL-based verifier can target
    the remote app. Graded remote previews default to a pinned static revision;
    use ``--agent-kwarg preview_mode=auto`` for DDB's automatic selection.
    Pass ``--agent-kwarg publish_preview_url=false`` to disable it.
    """

    def __init__(
        self,
        platform: str | None = None,
        task_timeout_sec: float = 7200,
        publish_preview_url: bool = True,
        log_preview_state: bool = False,
        training: bool = True,
        proxy_url: str | None = None,
        trajectory_score_type: str = DEFAULT_TRAJECTORY_SCORE_TYPE,
        *args: Any,
        preview_mode: str = "auto",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._platform = platform
        self._task_timeout_sec = task_timeout_sec
        if preview_mode not in ("auto", "static"):
            raise ValueError("DDB preview_mode must be auto or static")
        self._preview_mode = preview_mode
        self._publish_preview_url = publish_preview_url
        self._log_preview_state = log_preview_state
        self.training = training
        self.proxy_url = proxy_url
        self.trajectory_score_type = trajectory_score_type.lower()
        if self.trajectory_score_type not in TRAJECTORY_SCORE_TYPES:
            raise ValueError(
                "Unexpected DDB trajectory_score_type: " + trajectory_score_type
            )
        self._base_url = (
            self._config_value("DDB_BASE_URL", "DEEPDIVER_BASE_URL") or ""
        ).rstrip("/")
        self._api_key = self._config_value("DDB_API_KEY", "DEEPDIVER_API_KEY") or ""
        self._preview_base_url = (
            self._config_value("DDB_PREVIEW_BASE_URL") or self._base_url
        ).rstrip("/")
        self._callback_url = self._config_value("DDB_CALLBACK_URL")
        self._callback_bind_host = self._config_value("DDB_CALLBACK_HOST") or "0.0.0.0"
        self._callback_bind_port = int(
            self._config_value("DDB_CALLBACK_PORT") or DEFAULT_CALLBACK_PORT
        )
        self._callback_secret = (
            self._config_value("DDB_CALLBACK_SECRET") or _default_callback_secret()
        )
        self._app_id_to_delete: str | None = None
        self._copy_ids: set[str] = set()
        self._judge_template: tuple[str, str, str] | None = None

    def _config_value(self, *keys: str) -> str | None:
        """First value found for any key in extra_env, then os.environ."""
        for key in keys:
            if self._extra_env.get(key):
                return self._extra_env[key]
        for key in keys:
            if os.environ.get(key):
                return os.environ[key]
        return None

    def _absolute_url(self, url: str | None) -> str | None:
        """Prefix a server-relative DDB URL with the base URL.

        DDB returns ``preview_url`` either absolute or as a server-relative path (e.g. ``/preview/ws_abc/...``).
        """
        if url and url.startswith("/"):
            return f"{self._base_url}{url}"
        return url

    def _public_preview_url(self, url: str | None) -> str | None:
        """Map DDB's preview URL onto the host the verifier reaches it under.

        DDB reports the preview under the base URL the agent talks to; the
        verifier runs inside the task container, which may only reach the
        deployment under a different host (``DDB_PREVIEW_BASE_URL``). With the
        default (preview base == base URL) this is a no-op beyond validation.
        """
        if self._preview_mode == "static":
            # Keep CN's signed revision URL byte-for-byte, including query escaping.
            if isinstance(url, str) and url.startswith(
                (self._base_url + "/", self._preview_base_url + "/")
            ):
                return url
            return None
        url = self._absolute_url(url)
        if not url:
            return None
        if not url.startswith(self._base_url + "/"):
            self._preview_publication_error = (
                "Preview URL does not match the configured DDB origin"
            )
            return None
        return f"{self._preview_base_url}/{url[len(self._base_url) + 1 :]}"

    def _static_preview_error(
        self, task: dict[str, Any], app_id: str | None
    ) -> str | None:
        build = completed_build(task)
        mode = build.get("mode")
        if mode in ("draft_failed", "draft_unavailable"):
            return f"{mode}: {build.get('error') or 'No graded artifact available'}"
        if task.get("status") != "completed":
            # Model failures and cancellations can precede the build entirely.
            return None
        result = task.get("result") or {}
        if result.get("success") is not True or result.get("mode") != "static":
            return "DDB did not confirm a successful static preview"
        if build.get("success") is not True or mode != "static":
            return "DDB build did not confirm a successful static preview"
        revision = result.get("revision_id")
        if not isinstance(revision, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", revision
        ):
            return "Static preview is missing a valid revision ID"
        url = self._public_preview_url(result.get("preview_url"))
        if not url:
            return "Static preview URL is missing or outside the configured DDB origins"
        if build.get("revision_id", revision) != revision:
            return "Static build event and terminal result disagree on the revision"
        expected_path = f"/preview-static/{app_id}/__revision/{revision}"
        parsed = urlsplit(url)
        if (
            not app_id
            or parsed.path.rstrip("/") != expected_path
            or not parse_qs(parsed.query).get("token")
        ):
            return "Static preview URL must identify this app and revision and include its token"
        return None

    @staticmethod
    @override
    def name() -> str:
        return "ddb"

    @override
    def version(self) -> str | None:
        return "0.1.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        # DDB runs on its own cloud; there is nothing to install in the Harbor sandbox. Just fail fast on missing configuration.
        if not self._base_url:
            raise RuntimeError(
                "DDB base URL is not configured. Set DDB_BASE_URL (or DEEPDIVER_BASE_URL) via --agent-env or the environment."
            )
        if not self._api_key:
            raise RuntimeError(
                "DDB API key is not configured. Set DDB_API_KEY (or DEEPDIVER_API_KEY) via --agent-env or the environment."
            )

    async def _get_session(
        self,
        proxy_url: str,
        session_id: str,
        timeout: float = 30,
    ) -> dict[str, Any] | None:
        """Fetch a rollout session record from the proxy by session ID.

        Returns the ``SessionRecord`` as a dict — ``model_name``, ``completed``,
        and per-turn token IDs / logprobs / tool calls.
        """
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{proxy_url.rstrip('/')}/sessions/{session_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def _end_session(
        self,
        proxy_url: str,
        session_id: str,
        delete: bool = True,
        timeout: float = 30,
    ) -> None:
        """End a rollout session in the proxy by session ID.

        Marks the session completed, which stamps ``completed: true`` into the
        persisted record, then — unless ``delete=False`` — deletes it so the
        proxy frees the in-memory record, releases the sticky worker binding,
        and fires its ``on_session_deleted`` cleanup hook.
        """
        base = proxy_url.rstrip("/")
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base}/sessions/{session_id}/complete")
            if resp.status_code == 404:
                return
            resp.raise_for_status()
            if delete:
                resp = await client.delete(f"{base}/sessions/{session_id}")
                if resp.status_code != 404:
                    resp.raise_for_status()

    async def judge_urls(self, judges: list[str]) -> list[str]:
        if self._judge_template is None:
            raise RuntimeError(
                "Judge copies require a completed, validated static DDB preview"
            )
        template, revision, template_url = self._judge_template
        urls = []
        async with httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=30,
        ) as client:
            for judge in judges:
                # Finish an in-flight allocation before cancellation enters teardown.
                pending = asyncio.create_task(
                    create_judge_copy(
                        client,
                        template=template,
                        revision=revision,
                        template_url=template_url,
                        judge=judge,
                        journal=self.logs_dir / "judge-copies.jsonl",
                        owned=self._copy_ids,
                    )
                )
                try:
                    url = await asyncio.shield(pending)
                except asyncio.CancelledError:
                    while not pending.done():
                        try:
                            await asyncio.shield(pending)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if not pending.cancelled() and pending.exception() is not None:
                        self.logger.warning(
                            "DDB copy allocation failed during cancellation: %s",
                            pending.exception(),
                        )
                    raise
                if url in urls:
                    raise RuntimeError("DDB assigned the same preview to two judges")
                urls.append(url)
        return urls

    @override
    async def teardown(self) -> None:
        """Delete the DDB app only now, after verification: the verifier's VLM
        leg judges the app through its preview URL, which the deletion tears
        down. Deleting inside ``run()`` left the verifier judging a dead URL.
        """
        for copy_id in self._copy_ids:
            await self._delete_ddb_app(copy_id)
        self._copy_ids.clear()
        await self._delete_ddb_app(self._app_id_to_delete)
        self._app_id_to_delete = None

    async def _delete_ddb_app(self, app_id: str | None) -> None:
        """Hard-delete a completed DDB app on the server."""
        if app_id is None:
            return
        global _app_delete_lock
        if _app_delete_lock is None:
            _app_delete_lock = asyncio.Lock()

        async with _app_delete_lock:
            try:
                async with httpx.AsyncClient(
                    base_url=self._base_url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    # DDB permits 60 s per runtime teardown; leave room for an
                    # nginx proxy whose documented read timeout is 630 s.
                    timeout=httpx.Timeout(660),
                ) as client:
                    response = await client.post(
                        "/api/v1/apps/delete",
                        json={"app_id": app_id},
                    )
                    response.raise_for_status()
                    result = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                self.logger.warning(f"Failed to delete DDB app {app_id}: {exc}")
                return

        if result.get("deleted") is not True:
            self.logger.warning(f"DDB did not delete app {app_id}: {result}")
            return
        if result.get("runtime_cleanup") == "deferred":
            self.logger.warning(
                f"DDB deleted app {app_id}, but deferred runtime cleanup to its orchestrator"
            )
        else:
            self.logger.debug(f"Deleted DDB app {app_id}")

    def _parse_record(
        self, record: dict[str, Any]
    ) -> tuple[
        dict[str, list[int]],
        dict[str, list[int]],
        dict[str, list[float]],
        dict[str, dict[str, Any]],
        dict[str, float],
        dict[str, str | None],
        dict[str, list[str]],
    ]:
        token_ids = {}
        masks = {}
        logprobs = {}
        trajectories = {}
        trajectory_scores = {}
        finish_reasons = {}
        weight_versions = {}
        for turn in record["turns"]:
            agent_id = turn["agent_id"]
            # Auxiliary summaries quote historical assistant text as input;
            # they are not task-policy trajectories and must never train.
            if agent_id.startswith("compaction"):
                continue
            if agent_id not in token_ids:
                token_ids[agent_id] = []
                masks[agent_id] = []
                logprobs[agent_id] = []
                trajectories[agent_id] = {"messages": [], "model": record["model_name"]}
                weight_versions[agent_id] = []
            # Overwritten every turn so the recorded value is the last turn's finish reason (e.g. to detect end-of-rollout truncation).
            finish_reasons[agent_id] = turn["finish_reason"]
            weight_version = turn.get("weight_version")
            if (
                weight_version is not None
                and weight_version not in weight_versions[agent_id]
            ):
                weight_versions[agent_id].append(weight_version)
            prompt_token_ids = turn["prompt_token_ids"]
            completion_token_ids = turn["completion_token_ids"]
            completion_logprobs = turn["completion_logprobs"]
            prompt_len = len(prompt_token_ids)
            completion_len = len(completion_token_ids)
            if completion_len != len(completion_logprobs):
                raise RuntimeError(
                    f"Agent {agent_id}: turn has {completion_len} completion "
                    f"tokens but {len(completion_logprobs)} logprobs"
                )
            # system/user prompt
            token_ids[agent_id].extend(prompt_token_ids)
            masks[agent_id].extend([0 for _ in range(prompt_len)])
            logprobs[agent_id].extend([0 for _ in range(prompt_len)])
            # assistant completion
            token_ids[agent_id].extend(completion_token_ids)
            masks[agent_id].extend([1 for _ in range(completion_len)])
            logprobs[agent_id].extend(completion_logprobs)
            # trajectories
            trajectories[agent_id]["messages"].extend(turn["request_messages"])
            assistant_turn = {"role": "assistant"}
            for k in ["content", "reasoning_content", "tool_calls"]:
                if k in turn:
                    assistant_turn[k] = turn[k]
            if len(assistant_turn) > 1:
                trajectories[agent_id]["messages"].append(assistant_turn)
        for agent_id in (
            trajectories
            if os.environ.get("TRAJECTORY_REWARD_ENABLED", "1") != "0"
            else {}
        ):
            trajectory_scores[agent_id] = get_trajectory_score(
                trajectories[agent_id]["messages"],
                self.trajectory_score_type,
                reward_cap=1000,
            )["score"]
        return (
            token_ids,
            masks,
            logprobs,
            trajectories,
            trajectory_scores,
            finish_reasons,
            weight_versions,
        )

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        # A timeout must not let the verifier mistake a partial transfer for
        # missing actor output. Only the final validated handoff replaces this.
        handoff_path = self.logs_dir / "judge-handoff.json"
        handoff_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "execution": {"status": "running"},
                    "source_transfer": {"complete": False},
                }
            )
            + "\n"
        )
        await environment.upload_file(handoff_path, "/tmp/harbor_ddb_handoff.json")
        listener = await _acquire_listener(
            bind_host=self._callback_bind_host,
            bind_port=self._callback_bind_port,
            advertised_url=self._callback_url,
            secret=self._callback_secret,
            probe_host=urlsplit(self._base_url).hostname or "127.0.0.1",
        )
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=httpx.Timeout(60),
            ) as client:
                session_id = uuid.uuid4().hex if self.training else None
                task_id: str | None = None
                try:
                    submission = await self.submit_task(
                        client,
                        instruction,
                        callback_url=listener.advertised_url,
                        callback_secret=listener.secret,
                        session_id=session_id,
                    )
                    task_id = submission["task_id"]
                    app_id = submission.get("app_id")
                    # Deleted in teardown(), after the verifier has finished with the app's preview URL.
                    self._app_id_to_delete = app_id
                    # Populate as we go so a timeout mid-trial still leaves a trace.
                    context.metadata = {
                        "ddb_task_id": task_id,
                        "ddb_app_id": app_id,
                        "ddb_base_url": self._base_url,
                        "ddb_callback_url": listener.advertised_url,
                        "proxy_session_id": session_id,
                    }
                    self.logger.debug(
                        f"Submitted DDB task {task_id} (app {app_id}); awaiting webhook at {listener.advertised_url}"
                    )

                    task = await self.wait_for_webhook(client, listener, task_id)
                    # Preserve the complete diagnostic response before validation.
                    (self.logs_dir / "task.json").write_text(
                        json.dumps(task, indent=4, ensure_ascii=False)
                    )

                    if not app_id:
                        app_id = task.get("app_id")
                        self._app_id_to_delete = app_id
                    result = task.get("result")
                    success = (
                        result.get("success") if isinstance(result, dict) else False
                    )
                    artifact_error = None
                    if self._preview_mode == "static":
                        artifact_error = self._static_preview_error(task, app_id)
                    if self._log_preview_state and not artifact_error:
                        await self._record_output_state(task, context)
                    if task.get("status") != "completed" or artifact_error:
                        failure = await self._capture_failure(
                            task, session_id, artifact_error=artifact_error
                        )
                        context.metadata["ddb_failure"] = failure
                        error = failure["error"]
                        status = task.get("status")
                        raise RuntimeError(
                            f"DDB task {task.get('task_id')} did not succeed: "
                            f"status={status!r}, result.success={success!r}, error={error}"
                        )
                except BaseException:
                    # Leaving without a terminal webhook: cancelled (harbor's
                    # surplus early-stop via ``Job.cancel_trials_for_task``, or
                    # the agent phase's ``asyncio.wait_for``). The DDB task does
                    # not stop because we stopped listening -- it keeps building.
                    await self._abandon(task_id, session_id)
                    raise

                # For RL training, we fetch token IDs and logprobs from the proxy server
                if self.training:
                    proxy_url = self.proxy_url
                    if proxy_url is None or session_id is None:
                        raise RuntimeError(
                            "training=True requires proxy_url (the rollout proxy recording token IDs and logprobs)."
                        )
                    try:
                        record = await self._get_session(proxy_url, session_id)
                        if record is None:
                            raise RuntimeError(
                                f"Proxy at {self.proxy_url} has no session {session_id}; no token IDs, masks, and logprobs are recorded for DDB task {task_id}"
                            )
                        (
                            token_ids,
                            masks,
                            logprobs,
                            trajectories,
                            trajectory_scores,
                            finish_reasons,
                            weight_versions,
                        ) = self._parse_record(record)
                    finally:
                        await self._end_session(proxy_url, session_id)
                    context.metadata["token_ids"] = token_ids
                    context.metadata["masks"] = masks
                    context.metadata["logprobs"] = logprobs
                    context.metadata["trajectories"] = trajectories
                    context.metadata["trajectory_scores"] = trajectory_scores
                    context.metadata["finish_reasons"] = finish_reasons
                    context.metadata["weight_versions"] = weight_versions
                else:
                    trajectories: dict[str, Any] = {}  # dummy
        finally:
            await _release_listener()

        # Publish complete training trajectories before the verifier starts.
        # This is independent of preview URL publication.
        if self.training:
            trajectory_file = self.logs_dir / "trajectory.json"
            trajectory_file.write_text(
                json.dumps(
                    {"schema_version": 1, "trajectories": trajectories},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            await environment.upload_file(
                trajectory_file,
                TRAJECTORY_SANDBOX_PATH,
            )
            self.logger.debug(
                f"Published DDB trajectories to sandbox {TRAJECTORY_SANDBOX_PATH}"
            )

        # Sources are needed even when preview publication is disabled or unavailable.
        preview_url = (
            self._public_preview_url((task.get("result") or {}).get("preview_url"))
            if self._publish_preview_url
            else None
        )
        source_codes = get_source_codes_from_trajectories(trajectories)
        await self.push_data_to_sandbox(environment, app_id, preview_url, source_codes)

        self.logger.debug(
            f"Finally prepare meta-data for verifier {task_id} (app {app_id})"
        )
        self.populate_context(context, task)

        # A completed execution may have produced a broken app. That is judge
        # evidence, not a reason to discard the actor's work before verification.
        handoff = make_handoff(task, self._workspace_transfer, secret=self._api_key)
        handoff["preview_publication_error"] = getattr(
            self, "_preview_publication_error", None
        )
        handoff_path = self.logs_dir / "judge-handoff.json"
        handoff_path.write_text(
            json.dumps(handoff, ensure_ascii=False, indent=2) + "\n"
        )
        await environment.upload_file(handoff_path, "/tmp/harbor_ddb_handoff.json")
        context.metadata["judge_handoff"] = handoff
        if self._preview_mode == "static" and app_id and preview_url:
            self._judge_template = (app_id, task["result"]["revision_id"], preview_url)

    # ------------------------------------------------------------------
    # Headless API
    # ------------------------------------------------------------------

    async def _record_output_state(
        self, task: dict[str, Any], context: AgentContext
    ) -> None:
        """One bounded, non-gating HTTP observation before remote app cleanup."""
        from harbor.slime_bridge.preview_state import observe_output_state

        state = await observe_output_state(task, self._public_preview_url)
        context.metadata["output_state"] = state
        (self.logs_dir / "output-state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n"
        )
        self.logger.info(
            "DDB final output state: %s", json.dumps(state, ensure_ascii=False)
        )

    SUBMIT_READ_TIMEOUT_SEC = 300.0
    SUBMIT_ATTEMPTS = 4
    SUBMIT_RETRY_DELAY_SEC = 5.0  # doubled each retry: 5, 10, 20...
    RETRYABLE_SUBMIT_STATUSES = frozenset({502, 503, 504})

    async def submit_task(
        self,
        client: httpx.AsyncClient,
        instruction: str,
        callback_url: str,
        callback_secret: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": instruction,
            "interaction_mode": "auto",  # Auto mode answers ask_question interactions itself; a headless trial must never block waiting for a human.
            "skip_rewriter": False,
            "screenshot": False,
            "effort_mode": "high",
            "callback_url": callback_url,
            "callback_secret": callback_secret,
        }
        if self._preview_mode == "static":
            payload["preview_mode"] = "static"
        if self.model_name:
            payload["model"] = self.model_name
        if self._platform:
            payload["platform"] = self._platform
        headers = {"UUID": session_id} if session_id is not None else None
        for attempt in range(self.SUBMIT_ATTEMPTS):
            if attempt:
                await asyncio.sleep(self.SUBMIT_RETRY_DELAY_SEC * 2 ** (attempt - 1))
            try:
                response = await client.post(
                    "/api/v1/tasks",
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(60, read=self.SUBMIT_READ_TIMEOUT_SEC),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt + 1 == self.SUBMIT_ATTEMPTS:
                    raise RuntimeError(f"DDB task submission failed: {exc}") from exc
                self.logger.debug(
                    f"DDB task submission failed ({attempt + 1}/{self.SUBMIT_ATTEMPTS}): {exc}"
                )
                continue
            if (
                response.status_code in self.RETRYABLE_SUBMIT_STATUSES
                and attempt + 1 < self.SUBMIT_ATTEMPTS
            ):
                self.logger.debug(
                    f"DDB task submission failed ({attempt + 1}/{self.SUBMIT_ATTEMPTS}): "
                    f"HTTP {response.status_code}"
                )
                continue
            if response.status_code >= 400:
                raise RuntimeError(
                    f"DDB task submission failed: HTTP {response.status_code}: {response.text}"
                )
            return response.json()
        raise RuntimeError("DDB task submission failed: retries exhausted")

    async def wait_for_webhook(
        self, client: httpx.AsyncClient, listener: _WebhookListener, task_id: str
    ) -> dict[str, Any]:
        """Wait for the terminal webhook, then fetch the task record once.

        The webhook payload only carries the final ``result``; the record from
        ``GET /tasks/{task_id}`` adds the event history that ``task.json`` and
        token accounting rely on. DDB updates its task registry before firing
        the webhook, so the record fetched here is already terminal. The API
        keeps ``status == "running"`` until ``build_complete``, so "completed"
        already includes the static build phase.
        """
        waiter = listener.register(task_id)
        try:
            payload = await asyncio.wait_for(waiter, timeout=self._task_timeout_sec)
        except TimeoutError:
            return await self._recover_without_webhook(client, task_id)
        finally:
            listener.discard(task_id)
        # The payload is the only artifact that cannot be re-fetched -- keep
        # it even when the record fetch below succeeds.
        (self.logs_dir / "callback.json").write_text(
            json.dumps(payload, indent=4, ensure_ascii=False)
        )
        task = await self._fetch_task(client, task_id)
        if task is None or (
            self._preview_mode == "static"
            and task.get("status") not in TERMINAL_STATUSES
        ):
            self.logger.warning(
                f"No terminal record available for DDB task {task_id}; using its terminal webhook"
            )
            task = self._task_from_webhook(payload)
        return task

    async def _recover_without_webhook(
        self, client: httpx.AsyncClient, task_id: str
    ) -> dict[str, Any]:
        """No webhook within ``task_timeout_sec``: lost delivery, or overrun?

        One diagnostic fetch: if DDB says the task already finished, the webhook was dropped in
        transit (DDB gives up after 4 delivery attempts) and the fetched record is the result.
        Otherwise the task genuinely overran the timeout and is cancelled.
        """
        task = await self._fetch_task(client, task_id)
        if task is not None and task.get("status") in TERMINAL_STATUSES:
            self.logger.warning(
                f"DDB task {task_id} finished but its webhook never arrived; recovered the result with a direct fetch. "
                f"Check that the callback URL is reachable from the DDB deployment."
            )
            return task
        self.logger.warning(
            f"DDB task {task_id} exceeded {self._task_timeout_sec}s; cancelling"
        )
        await self.cancel_task(client, task_id)
        task = task or {"task_id": task_id}
        task["status"] = "timeout"
        return task

    async def _capture_failure(
        self,
        task: dict[str, Any],
        session_id: str | None,
        *,
        artifact_error: str | None = None,
    ) -> dict[str, Any]:
        """Keep the actual DDB error and proxy progress before cleanup."""
        result = task.get("result") or {}
        events = []
        for event in task.get("events") or []:
            if event.get("type") not in {"error", "complete"}:
                continue
            data = event.get("data") or {}
            events.append(
                {
                    "timestamp": event.get("timestamp"),
                    **{
                        key: data[key]
                        for key in (
                            "iteration",
                            "error_code",
                            "retryable",
                            "error",
                            "message",
                            "detail",
                        )
                        if key in data
                    },
                }
            )
        candidates = [artifact_error, task.get("error"), result.get("error")]
        for event in reversed(events):
            candidates.extend(event.get(key) for key in ("error", "detail", "message"))
        failure = {
            "task_id": task.get("task_id"),
            "status": task.get("status"),
            "error": next(
                (str(value) for value in candidates if value),
                "No error detail returned by DDB",
            ),
            "events": events[-6:],
        }
        if artifact_error:
            build = completed_build(task)
            failure.update(
                kind="artifact",
                mode=build.get("mode"),
                revision_id=build.get("revision_id"),
            )
        proxy_url = self.proxy_url
        if session_id is not None and proxy_url is not None:
            try:
                record = await self._get_session(proxy_url, session_id, timeout=10)
                turns = (record or {}).get("turns") or []
                failure["proxy_progress"] = {
                    "session_id": session_id,
                    "record_found": record is not None,
                    "completed_turns": len(turns),
                    "completion_tokens": sum(
                        len(turn.get("completion_token_ids") or []) for turn in turns
                    ),
                    "last_agent_id": turns[-1].get("agent_id") if turns else None,
                    "last_finish_reason": turns[-1].get("finish_reason")
                    if turns
                    else None,
                }
            except Exception as exc:
                self.logger.debug("Could not capture proxy progress", exc_info=True)
                failure["proxy_diagnostic_error"] = type(exc).__name__
        # Error details can contain provider URLs/credentials; never persist
        # those into the concise diagnostic artifact or exception message.
        encoded = json.dumps(failure, ensure_ascii=False)
        if self._api_key:
            encoded = encoded.replace(self._api_key, "[REDACTED]")
        encoded = re.sub(
            r"Bearer\s+[^\s\"\\]+", "Bearer [REDACTED]", encoded, flags=re.IGNORECASE
        )
        encoded = re.sub(
            r"([?&](?:token|api_key)=)[^\s\"&\\]+", r"\1[REDACTED]", encoded
        )
        failure = json.loads(encoded)
        failure["error"] = failure["error"][:2000]
        (self.logs_dir / "failure.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2) + "\n"
        )
        return failure

    async def _fetch_task(
        self, client: httpx.AsyncClient, task_id: str, attempts: int = 3
    ) -> dict[str, Any] | None:
        """Best-effort ``GET /api/v1/tasks/{task_id}`` with a couple of retries.

        One flaky request must not discard a build the trial waited on for
        hours, so transport errors are retried and the final failure returns
        ``None`` for the caller to fall back on.
        """
        for attempt in range(attempts):
            try:
                response = await client.get(f"/api/v1/tasks/{task_id}")
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as exc:
                self.logger.debug(
                    f"Fetching DDB task {task_id} failed ({attempt + 1}/{attempts}): {exc}"
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(2 * (attempt + 1))
        return None

    def _task_from_webhook(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Rebuild a minimal task record from the webhook payload."""
        status = payload.get("status")
        return {
            "task_id": payload.get("task_id"),
            "app_id": payload.get("app_id"),
            "status": WEBHOOK_TO_TASK_STATUS.get(status, status),
            "result": payload.get("result"),
            "error": payload.get("error"),
        }

    # A cancel DDB does not acknowledge means the build keeps running, so failed
    # attempts are retried; the delay is a class attribute so tests can zero it.
    CANCEL_ATTEMPTS = 3
    CANCEL_RETRY_DELAY_SEC = 2.0
    # Cleanup calls get short per-request timeouts.
    ABANDON_TIMEOUT_SEC = 10.0

    @staticmethod
    def _cancel_acknowledged(status_code: int) -> bool:
        # 404/409: unknown or already terminal -- either way it is not running.
        return status_code < 400 or status_code in (404, 409)

    async def cancel_task(self, client: httpx.AsyncClient, task_id: str) -> bool:
        """Ask DDB to stop a task; return whether the stop was acknowledged.

        The response status is checked: an unacknowledged cancel means the
        build keeps running (and keeps calling the rollout proxy), so failed
        attempts are retried and the final failure is loud.
        """
        for attempt in range(self.CANCEL_ATTEMPTS):
            try:
                response = await client.post(f"/api/v1/tasks/{task_id}/cancel")
                if self._cancel_acknowledged(response.status_code):
                    return True
                self.logger.debug(
                    f"Cancelling DDB task {task_id} failed ({attempt + 1}/{self.CANCEL_ATTEMPTS}): "
                    f"HTTP {response.status_code}: {response.text}"
                )
            except httpx.HTTPError as exc:
                self.logger.debug(
                    f"Cancelling DDB task {task_id} failed ({attempt + 1}/{self.CANCEL_ATTEMPTS}): {exc}"
                )
            if attempt + 1 < self.CANCEL_ATTEMPTS:
                await asyncio.sleep(self.CANCEL_RETRY_DELAY_SEC * (attempt + 1))
        self.logger.warning(
            f"DDB did not acknowledge cancelling task {task_id}; it may still be running"
        )
        return False

    async def _abandon(self, task_id: str | None, session_id: str | None) -> None:
        """Release the remote work of a trial that will not finish.

        This coroutine runs inside a task that has just been cancelled. Cleanup
        done with in-loop awaits would be snapped mid-request, leaving the DDB
        build running and its proxy session alive, so DDB would keep occupying
        the rollout engines with turns nobody will train on.

        The cleanup therefore runs in a plain non-daemon thread with its own
        short-timeout synchronous clients: asyncio cancellation cannot reach
        it, SIGINT is only ever delivered to the main thread, and the
        interpreter joins the thread on exit -- once started, the cancel and
        the session deletion get their chance to land no matter how the loop
        comes down. The wait below is cooperative only.
        """
        cleanup = threading.Thread(
            target=self._abandon_sync,
            args=(task_id, session_id),
            name=f"ddb-abandon-{task_id}",
        )
        cleanup.start()
        while cleanup.is_alive():
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                self.logger.warning(
                    f"Trial teardown interrupted; DDB task {task_id} cleanup continues in the background"
                )
                return

    def _abandon_sync(self, task_id: str | None, session_id: str | None) -> None:
        """Synchronous remote cleanup of an abandoned trial; never raises.

        Runs in a worker thread (see :meth:`_abandon`), so it builds its own
        clients instead of borrowing ``run()``'s, whose lifetime it outlives.
        The two steps stay independent: the proxy session must still be ended
        when the cancel fails.  A ``task_id`` of ``None`` means the submit
        itself was interrupted: there is no task to cancel by name, and the
        session deletion below is the only cutoff for a build DDB may have
        committed anyway.
        """
        if task_id is not None:
            cancelled = False
            try:
                with httpx.Client(
                    base_url=self._base_url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=self.ABANDON_TIMEOUT_SEC,
                ) as client:
                    for attempt in range(self.CANCEL_ATTEMPTS):
                        try:
                            response = client.post(f"/api/v1/tasks/{task_id}/cancel")
                            if self._cancel_acknowledged(response.status_code):
                                cancelled = True
                                break
                            self.logger.debug(
                                f"Cancelling abandoned DDB task {task_id} failed ({attempt + 1}/{self.CANCEL_ATTEMPTS}): "
                                f"HTTP {response.status_code}: {response.text}"
                            )
                        except httpx.HTTPError as exc:
                            self.logger.debug(
                                f"Cancelling abandoned DDB task {task_id} failed ({attempt + 1}/{self.CANCEL_ATTEMPTS}): {exc}"
                            )
                        if attempt + 1 < self.CANCEL_ATTEMPTS:
                            time.sleep(self.CANCEL_RETRY_DELAY_SEC * (attempt + 1))
            except Exception as exc:
                self.logger.warning(
                    f"Could not cancel abandoned DDB task {task_id}: {exc}"
                )
            if not cancelled:
                self.logger.warning(
                    f"DDB did not acknowledge cancelling abandoned task {task_id}; it may still be running"
                )

        # Ending (completing + deleting) the proxy session is the hard
        # cutoff: the proxy refuses every later completion of a deleted
        # session with HTTP 410, so even a cancel-deaf DDB build stops
        # reaching the rollout engines. It also frees the in-memory record,
        # releases the sticky worker binding, and fires ``on_session_deleted``.
        if self.training and self.proxy_url and session_id:
            base = self.proxy_url.rstrip("/")
            try:
                with httpx.Client(timeout=self.ABANDON_TIMEOUT_SEC) as client:
                    response = client.post(f"{base}/sessions/{session_id}/complete")
                    if response.status_code != 404:
                        response.raise_for_status()
                        response = client.delete(f"{base}/sessions/{session_id}")
                        if response.status_code != 404:
                            response.raise_for_status()
            except Exception as exc:
                self.logger.warning(
                    f"Could not end proxy session {session_id} of abandoned DDB task {task_id}: {exc}"
                )

    # ------------------------------------------------------------------
    # Sandbox publishing
    # ------------------------------------------------------------------

    async def push_data_to_sandbox(
        self,
        environment: BaseEnvironment,
        app_id: str | None,
        preview_url: str | None,
        source_codes: list[str],
    ) -> None:
        """Publish what DDB produced into the sandbox for the verifier.

        The preview URL goes to ``PREVIEW_URL_SANDBOX_PATH``: a URL-based
        verifier reads that file and exports it as ``APP_BASE_URL`` so the UI
        tests run against DDB's remote preview instead of a locally-booted app.
        The list of files DDB wrote goes to ``SOURCE_CODES_SANDBOX_PATH``, and
        the workspace itself -- the app's sources, which live on the DDB deployment
        -- is pulled over the files API and unpacked into ``WORKSPACE_SANDBOX_PATH``.
        """
        # 1. Publish a preview only when enabled and available.
        if preview_url is not None and preview_url != "":
            marker = self.logs_dir / "preview_url.txt"
            marker.write_text(preview_url)
            try:
                await environment.upload_file(marker, PREVIEW_URL_SANDBOX_PATH)
                self.logger.debug(
                    f"Published DDB preview URL to sandbox {PREVIEW_URL_SANDBOX_PATH}"
                )
            except Exception as exc:
                self._preview_publication_error = (
                    f"Preview URL publication failed: {type(exc).__name__}"
                )
                if self._preview_mode == "static":
                    raise RuntimeError(self._preview_publication_error) from exc
                self.logger.warning(self._preview_publication_error)
        # 2. Upload source code list
        marker = self.logs_dir / "source_codes.txt"
        marker.write_text("\n".join(source_codes))
        try:
            await environment.upload_file(marker, SOURCE_CODES_SANDBOX_PATH)
            self.logger.debug(
                f"Published DDB source code list to sandbox {SOURCE_CODES_SANDBOX_PATH}"
            )
        except Exception as exc:
            self.logger.warning(
                f"Failed to publish DDB source code list to sandbox: {exc}"
            )
        # 3. Upload workspace
        if not app_id:
            raise WorkspaceTransferError(
                "Completed DDB task has no app id for source retrieval"
            )
        local_dir = self.logs_dir / "workspace"
        await self.pull_workspace(app_id, local_dir)
        await environment.ensure_dirs([WORKSPACE_SANDBOX_PATH])
        await environment.upload_dir(local_dir, WORKSPACE_SANDBOX_PATH)
        receipt = self.logs_dir / "workspace-transfer.json"
        receipt.write_text(json.dumps(self._workspace_transfer, indent=2) + "\n")
        await environment.upload_file(receipt, "/tmp/harbor_workspace_transfer.json")

    # ------------------------------------------------------------------
    # Workspace export
    # ------------------------------------------------------------------

    # A verified pull checks inventories before/after, with retried per-file reads.
    WORKSPACE_TIMEOUT_SEC = 300.0
    WORKSPACE_LIST_DEPTH = 32
    WORKSPACE_READ_CONCURRENCY = 8

    async def pull_workspace(self, app_id: str, local_dir: Path) -> bool:
        """Download the complete exported workspace, or report a transfer error.

        Use the existing saved archive when available, otherwise existing file
        APIs. Preserve product paths and record upstream visibility limitations.
        A completed transfer is not a claim of exhaustive remote visibility.
        """
        files_url = f"/api/files/{app_id}"
        shutil.rmtree(local_dir, ignore_errors=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                # A DDB behind Cloudflare answers the default client UA with 403; any named UA gets through.
                "User-Agent": f"harbor-ddb/{self.version()}",
            },
            timeout=httpx.Timeout(self.WORKSPACE_TIMEOUT_SEC),
            follow_redirects=True,
        ) as client:
            async with asyncio.timeout(self.WORKSPACE_TIMEOUT_SEC):
                if await self._pull_workspace_archive(client, files_url, local_dir):
                    return True
                return await self._pull_workspace_files(client, files_url, local_dir)

    async def _pull_workspace_archive(
        self, client: httpx.AsyncClient, files_url: str, local_dir: Path
    ) -> bool:
        """Fast path: the ``.tar.zst`` snapshot, unpacked into ``local_dir``."""
        try:
            response = await client.get(f"{files_url}/download")
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}")
            self._workspace_transfer = extract_workspace_archive(
                response.content, local_dir
            )
        except Exception as exc:
            self.logger.debug(f"No DDB workspace archive ({exc}); pulling file by file")
            shutil.rmtree(local_dir, ignore_errors=True)
            local_dir.mkdir(parents=True, exist_ok=True)
            return False
        self.logger.debug(f"Pulled the DDB workspace archive to {local_dir}")
        return True

    async def _pull_workspace_files(
        self, client: httpx.AsyncClient, files_url: str, local_dir: Path
    ) -> bool:
        self._workspace_transfer = await download_complete_workspace(
            client,
            files_url,
            local_dir,
            self._read_workspace_file,
            max_depth=self.WORKSPACE_LIST_DEPTH,
            concurrency=self.WORKSPACE_READ_CONCURRENCY,
        )
        self.logger.debug(
            "Completed source transfer: %d files",
            self._workspace_transfer["files_downloaded"],
        )
        return True  # An authoritative empty workspace is also a complete export.

    async def _read_workspace_file(
        self,
        client: httpx.AsyncClient,
        files_url: str,
        path: str,
        *,
        source: str | None = None,
    ) -> bytes | None:
        """Return original file bytes, honoring the files API encoding."""
        for params in (
            {
                "path": path,
                "mode": "edit" if source == "live" else "browse",
            },
        ):
            try:
                response = await client.get(f"{files_url}/read", params=params)
                if response.status_code >= 400:
                    continue
                payload = response.json()
                if payload.get("degraded") or payload.get("source") in {
                    "live_stale",
                    "deferred",
                }:
                    continue
                if source in {"live", "snapshot"} and payload.get("source") != source:
                    continue  # Do not mix live files with an older snapshot.
                content = payload.get("content")
            except (httpx.HTTPError, ValueError) as exc:
                self.logger.debug(f"Reading DDB workspace file {path} failed: {exc}")
                continue
            if content is not None:
                return _decode_workspace_content(payload, path)
        return None

    # ------------------------------------------------------------------
    # Context reporting
    # ------------------------------------------------------------------

    def populate_context(self, context: AgentContext, task: dict[str, Any]) -> None:
        result = task.get("result") or {}
        metadata = dict(context.metadata or {})
        preview_url = self._public_preview_url(result.get("preview_url"))
        metadata.update(
            {
                "ddb_status": task.get("status"),
                "ddb_revision_id": result.get("revision_id"),
                "iterations": result.get("iterations"),
                "execution_time": result.get("execution_time"),
                "final_answer": (result.get("final_answer") or ""),
                "preview_url": preview_url,
                "project_name": result.get("project_name"),
            }
        )
        # The last `iteration` event carries DDB's cumulative token count;
        # DDB does not report an input/output split, so it stays in metadata.
        for event in reversed(task.get("events") or []):
            if event.get("type") == "iteration":
                token_count = (event.get("data") or {}).get("token_count")
                if token_count is not None:
                    metadata["ddb_token_count"] = token_count
                break
        context.metadata = metadata
