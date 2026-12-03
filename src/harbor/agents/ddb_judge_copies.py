"""Provision DDB previews on the owner-authenticated Harbor host."""

import asyncio
import json
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx


async def create_judge_copy(
    client: httpx.AsyncClient,
    *,
    template: str,
    revision: str,
    template_url: str,
    judge: str,
    journal: Path,
    owned: set[str],
) -> str:
    def record(**fields):
        with journal.open("a", encoding="utf-8") as handle:
            print(
                json.dumps(
                    {
                        "judge": judge,
                        "template_app_id": template,
                        "expected_source_revision_id": revision,
                        "copy_id": key,
                        **fields,
                    }
                ),
                file=handle,
                flush=True,
            )

    key = str(uuid4())
    record(event="requested")
    replaced = False
    for attempt in range(6):
        try:
            response = await client.post(
                f"/api/v1/apps/{quote(template, safe='')}/copy",
                headers={"Idempotency-Key": key},
            )
        except httpx.TransportError as exc:
            reason = type(exc).__name__
        else:
            status = response.status_code
            if status == 201:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("DDB copy response must be an object")
                app = data.get("app_id")
                if (
                    not isinstance(app, str)
                    or not app.strip()
                    or app == template
                    or app in owned
                ):
                    raise ValueError("DDB returned an invalid or reused copy app ID")
                # Register ownership before any remaining validation can fail.
                owned.add(app)
                record(
                    event="created",
                    app_id=app,
                    source_revision_id=data.get("source_revision_id"),
                    revision_id=data.get("revision_id"),
                )
                if data.get("source_revision_id") != revision:
                    raise ValueError("DDB copied a different template revision")
                if (
                    not isinstance(data.get("revision_id"), str)
                    or not data["revision_id"].strip()
                ):
                    raise ValueError("DDB copy has no revision ID")
                url = data.get("preview_url")
                parsed = urlsplit(url) if isinstance(url, str) else None
                if (
                    not parsed
                    or parsed.scheme not in {"http", "https"}
                    or not parsed.hostname
                    or url == template_url
                ):
                    raise ValueError("DDB copy has no independent preview URL")
                return url
            reason = f"HTTP {status}"
            if status == 410 and not replaced and attempt < 5:
                record(event="gone")
                key = str(uuid4())
                record(event="requested")
                replaced = True
                continue
            if status == 422:
                raise RuntimeError(
                    "DDB copy rejected (422): check the UUID and database fields for temporary signed Storage URLs; use logical file paths"
                )
            if status not in {409, 503}:
                raise RuntimeError(f"DDB copy failed ({reason})")
        if attempt < 5:
            await asyncio.sleep(min(2**attempt, 8))
    raise RuntimeError(
        f"DDB copy unavailable after six requests ({reason}); see {journal.name}"
    )
