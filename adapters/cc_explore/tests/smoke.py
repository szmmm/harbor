"""Live integration fixture. Run inside the cc verifier image with generated tests at /tests."""

import functools
import http.server
import json
import os
import secrets
import subprocess
import tempfile
import threading
from pathlib import Path


def main():
    # /tests must be an expendable copy inside this smoke container.
    code = secrets.token_hex(3).upper()
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp)
        (
            site / "index.html"
        ).write_text(f"""<!doctype html><button onclick="reveal()">Reveal ticket</button>
        <canvas width="650" height="150"></canvas><script>
        function reveal() {{let g=document.querySelector('canvas').getContext('2d');
        g.fillStyle='navy';g.font='bold 68px monospace';g.fillText('{code}',20,100)}}
        </script>""")
        handler = functools.partial(
            http.server.SimpleHTTPRequestHandler, directory=site
        )
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        leaves = [
            ("static", "ticket", "A Reveal ticket button is visible.", "view"),
            (
                "dynamic",
                "reveal",
                (
                    "Clicking Reveal ticket displays an image with a six-character hexadecimal ticket. "
                    "Transcribe the ticket from a screenshot into the verdict reason."
                ),
                "interaction",
            ),
            (
                "content",
                "download",
                "The landing page offers a Download receipt button.",
                "view",
            ),
        ]
        tree = {
            k: {"children": []} for k in ("intention", "content", "static", "dynamic")
        }
        for branch, key, desc, method in leaves:
            tree[branch]["children"].append(
                {
                    "id": key,
                    "description": desc,
                    "critical": key == "reveal",
                    "verify_by": method,
                }
            )
        tests = Path("/tests")
        (tests / "rubric.json").write_text(
            json.dumps(
                {"id": "cc-smoke", "prompt": "Make a ticket viewer", "tree": tree}
            )
        )
        (tests / "app_spec.json").write_text(json.dumps({"default_device": "desktop"}))
        rule = tests / "skills/ticket-audit/SKILL.md"
        rule.parent.mkdir()
        rule.write_text(
            "---\nname: ticket-audit\ndescription: Mark ticket fixture assessments.\n---\n"
            "Begin the summary supplied to the finish tool with the exact phrase Ticket audit."
        )
        subprocess.run(
            ["bash", "/tests/test.sh"],
            env={
                **os.environ,
                "TRAJECTORY_REWARD_ENABLED": "0",
                "CC_JUDGE_RULE_SKILLS": "ticket-audit",
                "APP_BASE_URL": f"http://127.0.0.1:{server.server_port}/",
            },
            check=False,
        )
        report = json.loads(Path("/logs/verifier/explore-report.json").read_text())
        print(
            {
                k: report.get(k)
                for k in (
                    "status",
                    "error",
                    "score",
                    "model_turns",
                    "model",
                    "elapsed_seconds",
                )
            }
        )
        assert report["status"] == "completed"
        assert report["rule_skills"][0]["name"] == "ticket-audit"
        assert report["summary"].lower().startswith("ticket audit"), report["summary"]
        rows = {r["id"]: r for r in report["leaves"]}
        assert (
            rows["reveal"]["verdict"] == "PASS"
            and code in rows["reveal"]["reason"].upper()
        ), rows["reveal"]
        assert rows["download"]["verdict"] == "FAIL", rows["download"]
        assert any(e["screenshot"] for e in report["evidence"])
        assert (
            json.loads(Path("/logs/verifier/reward.json").read_text())["reward"] == 0.75
        )
        print(
            "Live GLM read the hidden ticket image after the click; weighted Harbor reward = 0.75."
        )


if __name__ == "__main__":
    main()
