"""Build a five-task Harbor dataset from the installed ddb-explore training data."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "cc-explore:cc2.1.332-v1"
PILOT = ("c134eeaecc62", "740ace6e31ba", "bb44dc58ba02", "e5ec854e658e", "e1956570fa61")


def generate(source, prompts, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    rows = [json.loads(s) for s in prompts.read_text().splitlines() if s.strip()]
    by_id = {r["metadata"]["task_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate source prompt IDs")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".cc-generate-"
    ) as tmp:
        dataset = Path(tmp) / "tasks"
        dataset.mkdir()
        out_rows, manifest = [], []
        for suffix in PILOT:
            old_id, new_id = f"ddb-explore-{suffix}", f"cc-explore-{suffix}"
            original, task = source / old_id, dataset / new_id
            row = by_id[old_id]
            shutil.copytree(
                original, task, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
            tests = task / "tests"
            # Passive observation must leave the application's canvas context unclaimed.
            inspector = (tests / "browser_env/inspector.py").read_text()
            if "c.getContext('webgl')" in inspector:
                subprocess.run(
                    [
                        "patch",
                        "--batch",
                        "--fuzz=0",
                        "-p1",
                        "-i",
                        str(HERE / "patches/passive-canvas.patch"),
                    ],
                    cwd=tests,
                    check=True,
                )
            rubric = json.loads((tests / "rubric.json").read_text())
            app = json.loads((tests / "app_spec.json").read_text())
            if (
                row["instruction"] != app["instruction"]
                or rubric["prompt"] != row["instruction"]
            ):
                raise ValueError(
                    f"Source prompt, app spec and rubric disagree for {old_id}"
                )
            config_path = task / "task.toml"
            config = tomllib.loads(config_path.read_text())
            if config["task"]["name"] != f"ddb-explore/{suffix}" or config[
                "environment"
            ].get("docker_image"):
                raise ValueError(f"Unexpected source configuration in {old_id}")
            config_path.write_text(
                config_path.read_text()
                .replace(f'"ddb-explore/{suffix}"', f'"cc-explore/{suffix}"', 1)
                .replace(
                    "[environment]\n", f'[environment]\ndocker_image = "{IMAGE}"\n', 1
                )
                .replace(
                    "[verifier.env]\n",
                    '[verifier.env]\nCC_JUDGE_SKILL = "${CC_JUDGE_SKILL:-rubrics-judge}"\n'
                    'CC_JUDGE_RULE_SKILLS = "${CC_JUDGE_RULE_SKILLS:-}"\n',
                    1,
                )
            )
            (task / "environment/Dockerfile").write_text(f"FROM {IMAGE}\n")
            entry = tests / "test.sh"
            shell = entry.read_text()
            if shell.count("/tests/test_explore.py") != 1:
                raise ValueError("ddb-explore verifier entry point changed")
            entry.write_text(
                shell.replace("/tests/test_explore.py", "/tests/cc_run.py")
            )
            for module in (HERE / "runtime").glob("*.py"):
                shutil.copy2(module, tests)
            shutil.copytree(HERE / "skills", tests / "skills")
            out_rows.append({**row, "metadata": {**row["metadata"], "task_id": new_id}})
            manifest.append(
                {
                    "task_id": new_id,
                    "source_task_id": old_id,
                    "device": app["default_device"],
                    "rubric_leaves": config["metadata"]["rubric_leaves"],
                    "rubric_sha256": hashlib.sha256(
                        (tests / "rubric.json").read_bytes()
                    ).hexdigest(),
                }
            )
        (dataset / "prompts.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
        )
        (dataset / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        dataset.rename(destination)
