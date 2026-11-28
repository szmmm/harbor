"""One stdio MCP server, Playwright profile and evidence ledger per verifier trial."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

from browser_env import PlaywrightEnv, resolve_device
from judge import (
    BROWSER_NAMES,
    BROWSER_TOOLS,
    EVIDENCE_TOOL,
    FINISH_TOOL,
    PAGE_TOOLS,
    RECORD_TOOL,
    RENDER_DOWNLOAD,
    SCORING,
    SOURCE_NAMES,
    SOURCE_TOOLS,
    RubricJudge,
    _judge_handoff,
    _safe_preview_error,
)
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from probe import ProbeConfig, _device_block, _fn
from rubric_score import flatten, score_tree

START = _fn(
    "start_review",
    "Get the request, rubric, device, delivery evidence, initial "
    "observation and current verdicts. Safe to repeat after compaction.",
    {},
)
TOOLS = [
    START,
    *BROWSER_TOOLS,
    *SOURCE_TOOLS,
    EVIDENCE_TOOL,
    RENDER_DOWNLOAD,
    RECORD_TOOL,
    FINISH_TOOL,
]
PAGE_NAMES = {tool["function"]["name"] for tool in PAGE_TOOLS}


def text_block(value):
    return {"type": "text", "text": json.dumps(value, ensure_ascii=False)}


def mcp_blocks(blocks):
    result = []
    for block in blocks:
        if block["type"] == "text":
            result.append(types.TextContent(type="text", text=block["text"]))
        else:
            header, pixels = block["image_url"]["url"].split(",", 1)
            if header != "data:image/png;base64":
                raise ValueError("Expected a PNG observation")
            result.append(
                types.ImageContent(type="image", mimeType="image/png", data=pixels)
            )
    return result


class Review:
    def __init__(self, context, private):
        self.private = private
        self.context = context
        self.output = Path(context["output"])
        self.rubric = json.loads(Path(context["rubric"]).read_text())
        self.leaves = flatten(self.rubric["tree"])
        self.by_id = {leaf["id"]: leaf for leaf in self.leaves}
        name = context["device"]
        self.device = None if name.casefold() == "desktop" else resolve_device(name)
        self.browser = PlaywrightEnv(
            headless=True,
            has_touch=bool(self.device),
            device=self.device,
            viewport=None if self.device else {"width": 1024, "height": 1000},
        )
        self.judge = RubricJudge(
            self.browser,
            ProbeConfig(context["model"], ""),
            self.output / "evidence",
            deadline_s=context["deadline_s"],
            source_root=Path(context["workspace"]),
            trace_sink=self.trace,
        )
        self.judge._app_url = context["url"]
        transfer = (context["handoff"] or {}).get("source_transfer") or {}
        self.judge.source.verified_complete = bool(
            transfer.get("sandbox_hashes_verified")
            and transfer.get("inventory_complete") is True
        )
        self.initial = None
        self.finished = False
        self.step = 0

    def trace(self, event):
        with (self.output / "explore.trace.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"time": time.time(), **event}, ensure_ascii=False) + "\n"
            )

    async def start(self):
        if self.initial is None:
            await self.browser.start()
            self.browser.reset_runtime_log()
            try:
                if not self.context["url"]:
                    raise ValueError("No preview URL was published")
                await self.browser.goto(self.context["url"])
                observation = await self.judge._observe("open", {}, {"success": True})
            except Exception as exc:  # noqa: BLE001 - preserve failed browser observations
                error = _safe_preview_error(exc)
                self.context["preview_error"] = self.context["preview_error"] or error
                observation = self.judge._observe_source(
                    "open", {}, {"success": False, "error": error}
                )
            self.initial = observation
            handoff = self.context["handoff"]
            if handoff:
                self.initial += self.judge._observe_source(
                    "delivery_status",
                    {},
                    {"success": True, "metadata": _judge_handoff(handoff)},
                )
            if self.context["preview_error"]:
                for path in ("package.json", ".deepdiver/artifact.json"):
                    outcome = self.judge.source.read(path)
                    if outcome.get("success") and outcome.get("exists") is not False:
                        self.initial += self.judge._observe_source(
                            "read_source_file", {"path": path}, outcome
                        )
        spec = self.rubric.get("spec") or {}
        task = {
            "request": self.rubric["prompt"],
            "leaves": self.leaves,
            "user_today": (spec.get("time_frame") or {}).get("date")
            or self.rubric.get("as_of"),
            "evaluation_date": datetime.datetime.now(datetime.UTC).date().isoformat(),
            "ui_language": spec.get("ui_language"),
            "device": _device_block(self.device),
            "preview_readiness_error": self.context["preview_error"],
            "verdicts": self.judge.verdicts,
        }
        return [text_block(task), *self.initial]

    def finish(self, summary):
        missing = self.judge._missing(self.leaves)
        if missing:
            return [
                text_block(
                    {
                        "finished": False,
                        "pending_leaf_ids": missing,
                        "instruction": "Record remaining leaves, including explicit UNKNOWN when warranted.",
                    }
                )
            ]
        verdicts = self.judge.verdicts
        score = score_tree(self.leaves, {k: v["verdict"] for k, v in verdicts.items()})
        report = {
            **score,
            "scoring": SCORING,
            "summary": summary,
            "preview_readiness_error": self.context["preview_error"],
            "rubric_id": self.rubric.get("id"),
            "rubric_sha256": hashlib.sha256(
                Path(self.context["rubric"]).read_bytes()
            ).hexdigest(),
            "leaves": [{**leaf, **verdicts[leaf["id"]]} for leaf in self.leaves],
            "evidence": [
                {k: row[k] for k in ("id", "action", "success", "screenshot")}
                for row in self.judge.evidence
            ],
        }
        tmp = self.private / "finished.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False))
        tmp.replace(self.private / "finished.json")
        self.finished = True
        return [text_block({"finished": True})]

    async def call(self, name, args):
        if self.finished:
            raise ValueError("Review finished. End this session.")
        self.step += 1
        self.trace({"kind": "tool", "step": self.step, "name": name})
        if name == "start_review":
            return await self.start()
        if self.initial is None:
            raise ValueError("Call start_review first")
        j = self.judge
        if name == "finish":
            return self.finish(args["summary"])
        if name == "record_verdicts":
            reply = j._record(args, self.by_id, self.step)
            self.trace({"kind": "recorded_verdicts", "verdicts": j.verdicts})
            return [
                text_block(
                    {"result": reply, "pending_leaf_ids": j._missing(self.leaves)}
                )
            ]
        if name == "read_evidence":
            return j._read_evidence(args)
        if name in SOURCE_NAMES:
            return j._observe_source(name, args, j._source_tool(name, args))
        if name == "render_download_page":
            return await j._render_download(args)
        if name in BROWSER_NAMES:
            try:
                if name == "take_screenshot":
                    outcome = {"success": True}
                elif name in PAGE_NAMES:
                    outcome = await j._page_tool(name, args)
                else:
                    outcome = await j._dispatch(name, args)
                return await j._observe(name, args, outcome)
            except Exception as exc:  # noqa: BLE001 - preserve failed browser observations
                return j._observe_source(
                    name, args, {"success": False, "error": _safe_preview_error(exc)}
                )
        raise ValueError(f"Unknown tool {name}")


async def serve(path):
    review = Review(json.loads(path.read_text()), path.parent)
    server = Server("rubric")
    lock = (
        asyncio.Lock()
    )  # Parallel CLI calls share browser refs and monotonic evidence IDs.

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name=f["name"],
                description=f["description"],
                inputSchema=f["parameters"],
            )
            for f in (t["function"] for t in TOOLS)
        ]

    @server.call_tool()
    async def call(name: str, arguments: dict):
        async with lock:
            return mcp_blocks(await review.call(name, arguments))

    try:
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())
    finally:
        await review.browser.stop()


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1])))
