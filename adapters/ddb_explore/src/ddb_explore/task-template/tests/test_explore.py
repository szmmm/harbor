#!/usr/bin/env python3
"""Evaluate a running app against the task's rubric tree with the browser judge."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from browser_env import PlaywrightEnv, resolve_device
from combine_rewards import rubric_diagnostics, valid_score
from handoff import load_handoff
from judge import RubricJudge
from local_app import start_local_app
from probe import ProbeConfig

APP_SPEC_PATH = Path("/tests/app_spec.json")
RUBRIC_PATH = Path("/tests/rubric.json")
APP_DIR = Path("/app/workspace")
REPORT_PATH = Path("/logs/verifier/explore-report.json")
APP_READY_TIMEOUT = float(os.environ.get("APP_READY_TIMEOUT", "120"))
DEV_SERVER_STARTUP_TIMEOUT = 60.0

_TRUTHY = {"1", "true", "yes", "on"}


def _truthy(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in _TRUTHY


def _trace_writer(
    path: Path,
) -> tuple[Callable[[dict[str, Any]], None], Callable[[], None]]:
    """Append and flush one JSON object for each multiturn probe event."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8")

    # Retain references so object IDs cannot be reused after history filtering.
    seen_messages: dict[int, dict[str, Any]] = {}

    def sink(event: dict[str, Any]) -> None:
        nonlocal seen_messages
        if event.get("kind") == "judge_request":
            messages = event["request"]["messages"]
            incoming = copy.deepcopy(
                [
                    m
                    for m in messages
                    if id(m) not in seen_messages and m["role"] != "assistant"
                ]
            )
            for message in incoming:
                if not isinstance(message.get("content"), list):
                    continue
                evidence_id = None
                for item in message["content"]:
                    if item.get("type") == "text" and item["text"].startswith("{"):
                        evidence_id = json.loads(item["text"]).get(
                            "evidence_id", evidence_id
                        )
                    elif item.get("type") == "image_url":
                        item.clear()
                        item.update(
                            type="image_reference", path=f"evidence/{evidence_id}.png"
                        )
            event = {k: v for k, v in event.items() if k != "request"}
            event["messages"] = incoming
            seen_messages.update((id(m), m) for m in messages)
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()

    return sink, handle.close


def _write_report(report: dict[str, Any], path: Path | None = None) -> None:
    path = path or REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def start_dev_server():
    """Retained for future local verification; main currently uses previews only."""
    return start_local_app(
        APP_DIR,
        REPORT_PATH.parent / "local-app.log",
        wait_for_app_ready,
        startup_timeout=DEV_SERVER_STARTUP_TIMEOUT,
        install_timeout=float(os.environ.get("APP_INSTALL_TIMEOUT", "300")),
    )


def wait_for_app_ready(url: str, timeout: float) -> str | None:
    """Return the readiness failure reason, or None when ready."""
    deadline = time.monotonic() + timeout
    last_error = "No readiness attempt completed"
    while time.monotonic() < deadline:
        try:
            request = Request(url, headers={"User-Agent": "ddb-exploratory-probe"})
            with urlopen(request, timeout=15) as response:
                body = response.read(65536).decode("utf-8", errors="replace")
                placeholder = (
                    "__deepdiver_ready" in body or "Finalizing your app" in body
                )
                if response.status == 200 and body and not placeholder:
                    return None
                reason = (
                    "publishing placeholder" if placeholder else "empty response body"
                )
                last_error = f"HTTP {response.status}: {reason}"
        except (OSError, ValueError) as exc:
            # URLs can contain preview tokens; keep them out of failure reports.
            detail = re.sub(r"https?://[^\s<>\"']+", "<URL redacted>", str(exc))
            last_error = f"{type(exc).__name__}: {detail[:300]}"
        time.sleep(min(3, max(0, deadline - time.monotonic())))
    error = (
        f"Preview readiness timed out after {timeout:.0f}s; last check: {last_error}"
    )
    print(error, flush=True)
    return error


async def run_probe(
    app_url: str,
    app_spec: dict[str, Any],
    rubric: dict[str, Any],
    *,
    output_dir: Path,
    preview_error: str | None = None,
    handoff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Judge every leaf of the task's rubric tree on the running app."""
    model = os.environ.get("VLM_MODEL", "Qwen/Qwen2.5-VL-32B-Instruct").strip()
    config = ProbeConfig(
        model=model,
        api_key=os.environ.get("VLM_API_KEY", "").strip(),
        base_url=os.environ.get("VLM_API_BASE_URL", "").strip(),
        max_steps=int(os.environ.get("VLM_EXPLORE_MAX_STEPS", "40")),
        request_timeout_s=float(os.environ.get("VLM_REQUEST_TIMEOUT_S", "600")),
        # RubricJudge owns retries and the shared deadline; disable SDK retries.
        max_retries=0,
        temperature=float(os.environ.get("VLM_TEMPERATURE", "1.0")),
        omit_temperature=_truthy("VLM_OMIT_TEMPERATURE", "0"),
    )
    deadline_s = float(os.environ.get("VLM_EXPLORE_DEADLINE_S", "1500"))
    device_name = (
        os.environ.get("VLM_EXPLORE_DEVICE", "").strip() or app_spec["default_device"]
    )
    device = (
        None if device_name.casefold() == "desktop" else resolve_device(device_name)
    )

    trace_path = output_dir / "explore.trace.jsonl"
    sink, close_trace = _trace_writer(trace_path)
    env = PlaywrightEnv(
        headless=True,
        has_touch=device is not None,
        device=device,
        viewport=None if device else {"width": 1024, "height": 1000},
    )
    try:
        await env.start()
        try:
            result = await RubricJudge(
                env,
                config,
                output_dir / "evidence",
                deadline_s=deadline_s,
                source_root=APP_DIR,
                trace_sink=sink,
            ).evaluate(
                app_url,
                rubric,
                device=device,
                preview_error=preview_error,
                handoff=handoff,
            )
        finally:
            await env.stop()
    finally:
        close_trace()

    return {
        **result,
        "model": model,
        "app_url": app_url,
        "device": asdict(device)
        if device
        else {"name": "desktop", "width": 1024, "height": 1000},
        "config": {
            "max_steps": config.max_steps,
            "deadline_s": deadline_s,
            "temperature": None if config.omit_temperature else config.temperature,
        },
        "trace_path": str(trace_path),
    }


async def evaluate_round(app_url, directory, app_spec, rubric, handoff):
    preview_error = (
        await asyncio.to_thread(wait_for_app_ready, app_url, APP_READY_TIMEOUT)
        if app_url
        else "APP_BASE_URL is not set; a remote preview URL is required"
    )
    try:
        if preview_error and "DDB_JUDGE_URLS" in os.environ:
            raise RuntimeError(preview_error)
        report = await run_probe(
            app_url,
            app_spec,
            rubric,
            output_dir=directory,
            preview_error=preview_error,
            handoff=handoff,
        )
    except Exception as exc:
        report = {
            "status": "evaluator_failed",
            "scoring": "disabled",
            "error": re.sub(
                r"https?://[^\s<>\"']+",
                "<URL redacted>",
                f"{type(exc).__name__}: {exc}",
            ),
            "trace_path": str(directory / "explore.trace.jsonl"),
        }
    report["execution_source"] = "remote_preview"
    report.setdefault("preview_readiness_error", preview_error)
    report["handoff"] = handoff
    return report


async def evaluate_all(urls, app_spec, rubric, handoff):
    count = len(urls)
    if count == 1:
        return await evaluate_round(
            urls[0], REPORT_PATH.parent, app_spec, rubric, handoff
        )

    async def run_round(index, url):
        directory = REPORT_PATH.parent / f"round-{index}"
        report = await evaluate_round(url, directory, app_spec, rubric, handoff)
        _write_report(report, directory / REPORT_PATH.name)
        return report

    rounds = await asyncio.gather(*(run_round(i, url) for i, url in enumerate(urls, 1)))
    complete = all(r.get("status") == "completed" for r in rounds)
    return {
        "status": "completed" if complete else "evaluator_failed",
        "score": sum(valid_score(r["score"]) for r in rounds) / count
        if complete
        else None,
        "round_diagnostics": [rubric_diagnostics(r) for r in rounds],
        "rounds": [f"round-{i}/{REPORT_PATH.name}" for i in range(1, count + 1)],
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not _truthy("VLM_EXPLORE_ENABLED", "1") or not _truthy(
        "VLM_REWARD_ENABLED", "1"
    ):
        _write_report(
            {
                "status": "skipped",
                "scoring": "disabled",
                "reason": "Browser rubric evaluation is disabled",
                "findings": [],
            }
        )
        return 0
    if not os.environ.get("VLM_API_KEY", "").strip():
        _write_report(
            {
                "status": "skipped",
                "scoring": "disabled",
                "reason": "VLM_API_KEY is not set",
                "findings": [],
            }
        )
        print("=== Exploratory probe skipped: VLM_API_KEY is not set ===")
        return 0
    for path in (APP_SPEC_PATH, RUBRIC_PATH):
        if not path.is_file():
            _write_report(
                {
                    "status": "evaluator_failed",
                    "scoring": "disabled",
                    "error": f"{path} not found",
                    "findings": [],
                }
            )
            return 1

    app_spec = json.loads(APP_SPEC_PATH.read_text(encoding="utf-8"))
    rubric = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    try:
        handoff = load_handoff(APP_DIR)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        _write_report(
            {
                "status": "evaluator_failed",
                "scoring": "disabled",
                "score": None,
                "failure_category": "source_transfer_incomplete",
                "error": f"Source handoff validation failed: {type(exc).__name__}",
            }
        )
        return 1
    urls = (
        json.loads(os.environ["DDB_JUDGE_URLS"])
        if "DDB_JUDGE_URLS" in os.environ
        else [os.environ.get("APP_BASE_URL", "").strip()]
    )
    count = int(os.environ.get("DDB_JUDGE_ROUNDS", "1"))
    if count < 1 or len(urls) != count or len(set(urls)) != count:
        raise ValueError("Expected a distinct DDB judge URL for every rubric round")

    report = asyncio.run(evaluate_all(urls, app_spec, rubric, handoff))
    _write_report(report)
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
