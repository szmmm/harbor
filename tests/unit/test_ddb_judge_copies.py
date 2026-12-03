import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest

from harbor.agents.installed.ddb import DDB
from harbor.trial.single_step import SingleStepTrial

ROOT = Path(__file__).resolve().parents[2]


def response_for(app, revision="baseline"):
    return {
        "app_id": app,
        "source_revision_id": revision,
        "revision_id": "rev",
        "preview_url": f"https://preview.test/{app}?token=x%2By&sig=a%3D",
    }


def agent_for(tmp_path, monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw)
    )
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    agent = object.__new__(DDB)
    agent._base_url = "https://ddb.test"
    agent._api_key = "owner"
    agent._judge_template = ("template", "baseline", "https://preview.test/template")
    agent._app_id_to_delete = "template"
    agent._copy_ids = set()
    agent.logs_dir = tmp_path
    return agent


def test_reference_pair_gets_two_copies_of_one_revision(tmp_path, monkeypatch):
    def handler(req):
        assert req.url.path == "/api/v1/apps/template/copy"
        return httpx.Response(201, json=response_for(str(UUID(req.headers["Idempotency-Key"]))))

    agent = agent_for(tmp_path, monkeypatch, handler)
    trial = object.__new__(SingleStepTrial)
    trial.agent = agent
    trial.task = SimpleNamespace(
        config=SimpleNamespace(
            metadata={"ddb_judge_copies": "reference"},
            verifier=SimpleNamespace(env={}),
        )
    )
    trial.config = SimpleNamespace(verifier=SimpleNamespace(env={}))
    env = asyncio.run(trial._judge_copy_env())
    records = [json.loads(line) for line in (tmp_path / "judge-copies.jsonl").read_text().splitlines()]
    created = [r for r in records if r["event"] == "created"]
    assert [r["judge"] for r in created] == ["pass-1", "pass-2"]
    assert len(agent._copy_ids) == 2
    assert json.loads(env["DDB_JUDGE_URLS"]) == [
        response_for(r["app_id"])["preview_url"] for r in created
    ]
    trial.agent = object()
    assert asyncio.run(trial._judge_copy_env()) == {}


def test_separate_ui_checks_and_replayed_creation(tmp_path, monkeypatch):
    keys = []

    def handler(req):
        assert req.method == "POST" and req.url.path == "/api/v1/apps/template/copy"
        assert not req.content and req.headers["Authorization"] == "Bearer owner"
        keys.append(req.headers["Idempotency-Key"])
        if len(keys) == 1:
            raise httpx.ReadError("response lost", request=req)
        if len(keys) in (2, 3):
            return httpx.Response(409 if len(keys) == 2 else 503)
        return httpx.Response(201, json=response_for("a" if len(keys) == 4 else "b"))

    agent = agent_for(tmp_path, monkeypatch, handler)
    (tmp_path / "ui_instruct.json").write_text('{"ui_instruct":[{},{}]}')
    trial = object.__new__(SingleStepTrial)
    trial.agent = agent
    trial.task = SimpleNamespace(
        paths=SimpleNamespace(tests_dir=tmp_path),
        config=SimpleNamespace(
            metadata={"ddb_judge_copies": "webvoyager"},
            verifier=SimpleNamespace(env={"VLM_STATIC_EVAL": "trajectory"}),
        ),
    )
    trial.config = SimpleNamespace(verifier=SimpleNamespace(env={}))
    assert asyncio.run(trial._judge_copy_env()) == {} and not keys
    trial.config.verifier.env["VLM_STATIC_EVAL"] = "vlm"
    env = asyncio.run(trial._judge_copy_env())
    urls = json.loads(env["DDB_JUDGE_URLS"])
    assert list(env) == ["DDB_JUDGE_URLS"]
    assert keys[:4] == [keys[0]] * 4 and UUID(keys[4]) != UUID(keys[0])
    assert urls == [response_for(app)["preview_url"] for app in ("a", "b")]
    records = [
        json.loads(line)
        for line in (tmp_path / "judge-copies.jsonl").read_text().splitlines()
    ]
    assert [
        (r["judge"], r["copy_id"]) for r in records if r["event"] == "requested"
    ] == [("1_0", keys[0]), ("1_1", keys[4])]
    path = ROOT / "adapters/ddb_rubrics/src/ddb_rubrics/task-template/tests/test_ui.py"
    spec = importlib.util.spec_from_file_location("webgen_ui", path)
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    ui.WORK_DIR = tmp_path
    data = {"ui_instruct": [{"task": "click", "expected_result": "saved"}] * 2}
    tasks = [
        json.loads(line)
        for line in ui.create_tasks_jsonl(data, urls).read_text().splitlines()
    ]
    assert [(t["id"], t["web"]) for t in tasks] == list(zip(["1_0", "1_1"], urls))
    deleted = []
    agent._delete_ddb_app = AsyncMock(side_effect=deleted.append)
    asyncio.run(agent.teardown())
    assert set(deleted[:-1]) == {"a", "b"} and deleted[-1] == "template"


@pytest.mark.parametrize("failure", ["410", "422", "revision", "template", "503"])
def test_copy_failure_and_replacement(tmp_path, monkeypatch, failure):
    keys = []

    def handler(req):
        keys.append(req.headers["Idempotency-Key"])
        if failure == "410" and len(keys) == 1:
            return httpx.Response(410)
        if failure in {"422", "503"}:
            return httpx.Response(int(failure))
        return httpx.Response(
            201,
            json=response_for(
                "template" if failure == "template" else "copy",
                "wrong" if failure == "revision" else "baseline",
            ),
        )

    agent = agent_for(tmp_path, monkeypatch, handler)
    if failure == "410":
        assert asyncio.run(agent.judge_urls(["round-1"])) == [
            response_for("copy")["preview_url"]
        ]
        assert len(set(keys)) == 2
    else:
        with pytest.raises((ValueError, RuntimeError)):
            asyncio.run(agent.judge_urls(["round-1"]))
        assert len(keys) == (6 if failure == "503" else 1)
        assert len(set(keys)) == 1
        assert agent._copy_ids == ({"copy"} if failure == "revision" else set())


@pytest.mark.asyncio
async def test_surplus_cancellation_drains_copy_before_teardown(tmp_path, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(req):
        started.set()
        await release.wait()
        return httpx.Response(201, json=response_for("in-flight"))

    agent = agent_for(tmp_path, monkeypatch, handler)
    work = asyncio.create_task(agent.judge_urls(["round-1", "round-2"]))
    await started.wait()
    work.cancel()
    asyncio.get_running_loop().call_soon(release.set)
    with pytest.raises(asyncio.CancelledError):
        await work
    assert agent._copy_ids == {"in-flight"}
    records = (tmp_path / "judge-copies.jsonl").read_text()
    assert "round-1" in records and "round-2" not in records
    agent._delete_ddb_app = AsyncMock()
    await agent.teardown()
    assert [c.args[0] for c in agent._delete_ddb_app.await_args_list] == [
        "in-flight",
        "template",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_reference_retries_only_missing_pass(tmp_path, recover):
    import logging
    from harbor.verifier.verifier import RewardFileNotFoundError

    seen = []
    async def verify(*, env, **kwargs):
        seen.append((env["REFERENCE_JUDGE_PAIR"], json.loads(env["DDB_JUDGE_URLS"])))
        first = tmp_path / f"pair-{seen[-1][0]}" / "pass-1"
        first.mkdir(parents=True, exist_ok=True)
        (first / "reward.json").write_text('{"reward":0}')
        if recover and len(seen) == 3:
            return 0.35
        raise RewardFileNotFoundError()

    allocate = AsyncMock(side_effect=[["c"], ["d"]])
    trial = SimpleNamespace(
        config=SimpleNamespace(verifier=SimpleNamespace(env={})),
        paths=SimpleNamespace(verifier_dir=tmp_path),
        agent=SimpleNamespace(judge_urls=allocate),
        logger=logging.getLogger(__name__),
        _run_shared_verifier=verify,
        _verifier_timeout_sec=2400,
    )
    run = SingleStepTrial._run_reference_verifier(
        trial, {"DDB_JUDGE_URLS": '["a","b"]'}, None
    )
    if recover:
        assert await run == 0.35
    else:
        with pytest.raises(RewardFileNotFoundError):
            await run
    assert len({pair for pair, _ in seen}) == 1
    assert [urls for _, urls in seen] == [["a", "b"], ["a", "c"], ["a", "d"]]
    assert [c.args[0] for c in allocate.await_args_list] == [
        ["pass-2-attempt-2"], ["pass-2-attempt-3"]
    ]
