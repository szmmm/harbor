"""Apply a judge's screenshot policy to outbound Claude Code Messages requests."""
from contextlib import asynccontextmanager, contextmanager
import json
import socket
import threading


def tool_result_contents(messages):
    """Yield tool result content lists, newest first, retaining parallel call order."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            continue
        for block in reversed(content):
            if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                yield block["content"]


def omit_image(block, label):
    block.pop("source")
    block.update(type="text", text=label)


@contextmanager
def filtered_messages(env, compact):
    """Point this CLI process at a loopback relay for the duration of one trial."""
    import httpx
    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import Response, StreamingResponse
    from starlette.routing import Route
    from starlette.background import BackgroundTask

    upstream = env["ANTHROPIC_BASE_URL"].rstrip("/")

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=15)) as client:
            yield {"client": client}

    def headers(raw):
        excluded = {b"connection", b"keep-alive", b"proxy-connection", b"proxy-authenticate",
                    b"proxy-authorization", b"te", b"trailer", b"transfer-encoding", b"upgrade",
                    b"content-length", b"host"}
        for key, value in raw:
            if key.lower() == b"connection":
                excluded.update(v.strip().lower() for v in value.split(b","))
        return [(k, v) for k, v in raw if k.lower() not in excluded]

    async def forward(request):
        body = await request.body()
        path = request.url.path
        if request.method == "POST" and path in ("/v1/messages", "/v1/messages/count_tokens"):
            data = json.loads(body)
            compact(data.get("messages", []))
            body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        url = upstream + request.scope["raw_path"].decode("ascii")
        if request.url.query:
            url += "?" + request.url.query
        client = request.state.client
        outgoing = client.build_request(request.method, url, headers=headers(request.headers.raw), content=body)
        try:
            reply = await client.send(outgoing, stream=True)
        except httpx.RequestError:
            return Response("Judge gateway unavailable", status_code=502)
        response = StreamingResponse(reply.aiter_raw(), status_code=reply.status_code,
                                     background=BackgroundTask(reply.aclose))
        response.raw_headers = headers(reply.headers.raw)
        return response

    app = Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST"])], lifespan=lifespan)
    config = uvicorn.Config(app, log_config=None, access_log=False, ws="none", timeout_graceful_shutdown=1)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{sock.getsockname()[1]}"
        bypass = env.get("no_proxy") or env.get("NO_PROXY", "")
        env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, (bypass, "127.0.0.1")))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.should_exit = True
            thread.join()


def compact_screenshots(messages):
    """Keep the three most recently presented images, including evidence rereads."""
    remaining = 3
    for blocks in tool_result_contents(messages):
        for block in reversed(blocks):
            if block.get("type") == "image":
                if remaining:
                    remaining -= 1
                else:
                    omit_image(block, "Saved image. Use read_evidence with its evidence ID to view it again.")
