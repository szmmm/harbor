"""Exercise MCP evidence validation and Harbor failure handling in the verifier image."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def check_image_window():
    sys.path.insert(0, "/tests")
    from screenshot_window import compact_screenshots

    results = []
    for index in range(5):
        results.append({"type": "tool_result", "tool_use_id": str(index), "content": [
            {"type": "text", "text": f"e{index}"}, {"type": "image", "source": {"data": str(index)}}]})
    compact_screenshots([{"role": "user", "content": results[:3]},
                         {"role": "user", "content": results[3:]}])
    assert [r["content"][0]["text"] for r in results] == [f"e{i}" for i in range(5)]
    assert [r["content"][1]["source"]["data"] for r in results if r["content"][1]["type"] == "image"] == ["2", "3", "4"]


async def check_mcp(root):
    rubric = root / "rubric.json"
    tree = {k: {"children": []} for k in ("intention", "content", "static", "dynamic")}
    tree["dynamic"]["children"] = [
        {
            "id": "action",
            "description": "Changing a value works",
            "critical": True,
            "verify_by": "interaction",
        }
    ]
    rubric.write_text(json.dumps({"tree": tree, "prompt": "Provide a form."}))
    src = root / "source"
    src.mkdir()
    (src / "app.js").write_text("const title = 'Example';")
    context = root / "context.json"
    context.write_text(
        json.dumps(
            {
                "rubric": str(rubric),
                "workspace": str(src),
                "output": str(root),
                "model": "fixture",
                "url": "",
                "preview_error": "No preview",
                "device": "desktop",
                "handoff": None,
                "deadline_s": 30,
            }
        )
    )
    server = StdioServerParameters(
        command=sys.executable, args=["/tests/cc_tools.py", str(context)]
    )
    async with (
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()

        async def call(name, args):
            result = await session.call_tool(name, args)
            assert not result.isError, result.content
            return json.loads(result.content[0].text)

        await call("start_review", {})
        src_obs = await call("read_source_file", {"path": "app.js"})
        assert src_obs["success"] and "Example" in str(src_obs["outcome"])
        verdict = {
            "leaf_id": "action",
            "verdict": "PASS",
            "reason": "Observed",
            "evidence_ids": ["fake"],
        }
        for ref in ("fake", src_obs["evidence_id"]):
            verdict["evidence_ids"] = [ref]
            response = await call("record_verdicts", {"verdicts": [verdict]})
            assert (
                response["pending_leaf_ids"] == ["action"]
                and "Rejected" in response["result"]
            )
        assert not (await call("finish", {"summary": "partial"}))["finished"]
        assert not (root / "finished.json").exists()
        await call(
            "record_verdicts",
            {
                "verdicts": [
                    {
                        **verdict,
                        "evidence_ids": [],
                        "verdict": "UNKNOWN",
                        "reason": "No preview was available for the interaction.",
                    }
                ]
            },
        )
        assert (await call("finish", {"summary": "unobservable"}))["finished"]
        report = json.loads((root / "finished.json").read_text())
        assert report["score"] == 0 and report["scoring_status"] == "all_unknown"
        assert (await session.call_tool("take_screenshot", {})).isError


def check_failure(root):
    # Start with stale rewards and simulate a CLI that exits successfully without submitting verdicts.
    fake = root / "claude"
    fake.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' \'{"subtype":"success","is_error":false}\'\n'
    )
    fake.chmod(0o755)
    out = Path("/logs/verifier")
    out.mkdir(exist_ok=True, parents=True)
    (out / "reward.txt").write_text("0.75")
    (out / "reward.json").write_text('{"reward":0.75}')
    env = {
        **os.environ,
        "PATH": str(root) + ":" + os.environ["PATH"],
        "TRAJECTORY_REWARD_ENABLED": "0",
        "VLM_API_BASE_URL": "http://localhost:9/v1",
        "VLM_API_KEY": "fixture",
        "VLM_MODEL": "fixture",
    }
    result = subprocess.run(
        ["bash", "/tests/test.sh"], env=env, capture_output=True, check=False
    )
    assert result.returncode != 0
    report = json.loads((out / "evaluation-result.json").read_text())
    assert report["status"] == "evaluator_failed" and report["probe"]["score"] is None
    assert "validated finish" in report["probe"]["error"]
    assert not (out / "reward.txt").exists() and not (out / "reward.json").exists()


if __name__ == "__main__":
    check_image_window()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(check_mcp(Path(tmp)))
        check_failure(Path(tmp))
    print(
        "MCP evidence checks, explicit all-UNKNOWN zero and missing-reward path passed."
    )
