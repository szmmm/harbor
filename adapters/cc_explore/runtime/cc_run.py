"""Run the headless Claude Code harness and publish its audited Harbor report."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from handoff import load_handoff
from screenshot_window import compact_screenshots, filtered_messages
from test_explore import (
    APP_DIR,
    APP_READY_TIMEOUT,
    APP_SPEC_PATH,
    REPORT_PATH,
    RUBRIC_PATH,
    wait_for_app_ready,
)

HERE = Path(__file__).resolve().parent


def gateway_root(url):
    parts = urlsplit(url.rstrip("/"))
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "VLM_API_BASE_URL must be the judge gateway root or its /v1 base"
        )
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path.removesuffix("/v1"), "", "")
    )


def run_cli(private, context, skill, rules, key, base):
    skill_root = HERE / "skills" / skill
    project = private / "project"
    shutil.copytree(skill_root, project / ".claude" / "skills" / skill)
    home = private / "home"
    home.mkdir()
    ctx_path = private / "context.json"
    ctx_path.write_text(json.dumps(context))
    config = {
        "mcpServers": {
            "rubric": {
                "command": sys.executable,
                "args": [str(HERE / "cc_tools.py"), str(ctx_path)],
            }
        }
    }
    mcp = private / "mcp.json"
    mcp.write_text(json.dumps(config))

    model = context["model"]
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "LANG",
            "LC_ALL",
            "PLAYWRIGHT_BROWSERS_PATH",
            "SSL_CERT_FILE",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "no_proxy",
        }
    }
    # Playwright's browser cache may be under the image user's original home.
    env.setdefault(
        "PLAYWRIGHT_BROWSERS_PATH", str(Path.home() / ".cache/ms-playwright")
    )
    env.update(
        HOME=str(home),
        ANTHROPIC_BASE_URL=base,
        ANTHROPIC_AUTH_TOKEN=key,
        ANTHROPIC_MODEL=model,
        ANTHROPIC_DEFAULT_OPUS_MODEL=model,
        ANTHROPIC_DEFAULT_SONNET_MODEL=model,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=model,
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1",
        ENABLE_TOOL_SEARCH="false",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_ATTACHMENTS="1",
        API_TIMEOUT_MS=str(
            int(1000 * float(os.environ.get("VLM_REQUEST_TIMEOUT_S", "600")))
        ),
    )
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        "mcp__rubric__*",
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--mcp-config",
        str(mcp),
        "--no-session-persistence",
        "--max-turns",
        str(context["max_turns"]),
    ]
    if rules:
        # Materialize the selected text rules deterministically in this CLI session.
        supplement = private / "rule-skills.md"
        supplement.write_text("\n\n".join(rules.values()))
        cmd.extend(["--append-system-prompt-file", str(supplement)])
    cmd.extend(["--", "/" + skill])
    with filtered_messages(env, compact_screenshots), subprocess.Popen(
        cmd,
        cwd=project,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        text=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=context["deadline_s"])
        finally:
            # Include the stdio MCP server and browser on timeout or CLI exit.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        reply = json.loads(stdout)
    except ValueError:
        reply = {}
    if not isinstance(reply, dict):
        raise TypeError("Claude Code returned an invalid result envelope")
    if proc.returncode or reply.get("is_error") or reply.get("subtype") != "success":
        detail = str(
            reply.get("result") or reply.get("subtype") or stderr or "no CLI output"
        )
        detail = re.sub(r"https?://\S+", "<URL>", detail.replace(key, "<redacted>"))
        raise RuntimeError(f"Claude Code exit {proc.returncode}: {detail[:600]}")
    finished = private / "finished.json"
    if not finished.is_file():
        raise RuntimeError("Claude Code exited without a validated finish")
    report = json.loads(finished.read_text())
    used = reply.get("modelUsage") or {}
    if set(used) != {model}:
        raise RuntimeError(f"Unexpected judge model usage: {list(used)}")
    return {
        **report,
        "model_turns": reply.get("num_turns"),
        "usage": reply.get("usage"),
        "model_usage": used,
        "skill_sha256": hashlib.sha256(
            (skill_root / "SKILL.md").read_bytes()
        ).hexdigest(),
    }


def main():
    started = time.monotonic()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    skill = os.environ.get("CC_JUDGE_SKILL", "rubrics-judge")
    model = os.environ.get("VLM_MODEL", "")
    report = {
        "harness": "cc-explore",
        "skill": skill,
        "model": model,
        "execution_source": "remote_preview",
    }
    try:
        if not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", skill):
            raise ValueError("Invalid CC_JUDGE_SKILL")
        if os.environ.get("VLM_EXPLORE_ENABLED", "1") != "1":
            report.update(status="skipped", score=None)
        else:
            names = [
                n.strip()
                for n in os.environ.get("CC_JUDGE_RULE_SKILLS", "").split(",")
                if n.strip()
            ]
            rules = {}
            for name in names:
                if (
                    not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", name)
                    or name == skill
                    or name in rules
                ):
                    raise ValueError(f"Invalid or repeated rule skill: {name!r}")
                rules[name] = (HERE / "skills" / name / "SKILL.md").read_text()
            report["rule_skills"] = [
                {"name": n, "sha256": hashlib.sha256(body.encode()).hexdigest()}
                for n, body in rules.items()
            ]
            key = os.environ["VLM_API_KEY"].strip()
            if not key or not model:
                raise ValueError("VLM_API_KEY and VLM_MODEL are required")
            report["cli_version"] = subprocess.check_output(
                ["claude", "--version"], text=True, timeout=10
            ).strip()
            base = gateway_root(os.environ["VLM_API_BASE_URL"])
            handoff = load_handoff(APP_DIR)
            url = os.environ.get("APP_BASE_URL", "").strip()
            error = (
                wait_for_app_ready(url, APP_READY_TIMEOUT)
                if url
                else "No preview URL published"
            )
            app = json.loads(APP_SPEC_PATH.read_text())
            context = {
                "rubric": str(RUBRIC_PATH),
                "workspace": str(APP_DIR),
                "url": url,
                "output": str(REPORT_PATH.parent),
                "model": model,
                "handoff": handoff,
                "preview_error": error,
                "device": os.environ.get("VLM_EXPLORE_DEVICE") or app["default_device"],
                "deadline_s": float(os.environ.get("VLM_EXPLORE_DEADLINE_S", "1500")),
                "max_turns": int(os.environ.get("VLM_EXPLORE_MAX_STEPS", "40")),
            }
            report.update(
                handoff=handoff,
                preview_readiness_error=error,
                device=context["device"],
                config={k: context[k] for k in ("deadline_s", "max_turns")},
            )
            with tempfile.TemporaryDirectory(prefix="cc-review-") as private:
                report.update(run_cli(Path(private), context, skill, rules, key, base))
    except Exception as exc:  # noqa: BLE001 - persist evaluator failures for Harbor
        report.update(
            status="evaluator_failed", score=None, error=f"{type(exc).__name__}: {exc}"
        )
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    temp = REPORT_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temp.replace(REPORT_PATH)
    print(f"cc-explore: {report['status']}", flush=True)
    return int(report["status"] == "evaluator_failed")


if __name__ == "__main__":
    raise SystemExit(main())
