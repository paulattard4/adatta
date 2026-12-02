"""Alert sink (spec §17.3: "Slack webhook or similar"; P4-a, D86). Logs the first line to stderr;
posts the full text to ALERT_WEBHOOK_URL when set. The body carries both "text" (Slack) and
"content" (Discord, at most 2,000 characters), so either kind of incoming webhook works.

The repo is public, so its Actions logs are too: only the summary line goes to stderr. Detail
lines name matches and go to the webhook; missed windows are also in capture_log."""

from __future__ import annotations

import sys
from typing import Any

import httpx

from adatta.config import Settings

DISCORD_LIMIT = 2000
GITHUB_API = "https://api.github.com"


def send(settings: Settings, text: str, http: httpx.Client | None = None) -> bool:
    print(f"ALERT {text.splitlines()[0]}", file=sys.stderr)
    if not settings.alert_webhook_url:
        return False
    client = http or httpx.Client(timeout=10)
    try:
        body = {"text": text, "content": text[:DISCORD_LIMIT]}
        client.post(settings.alert_webhook_url, json=body).raise_for_status()
        return True
    except httpx.HTTPError as exc:  # an alert failure must not hide the original problem
        print(f"ALERT webhook failed: {type(exc).__name__}", file=sys.stderr)
        return False


# --------------------------------------------------------------------------- P4-a: workflow runs


def failed_jobs(needs: dict[str, Any]) -> list[str]:
    """The jobs of a workflow's `needs` context (as JSON) that failed, in order."""
    return [name for name, v in needs.items() if (v or {}).get("result") == "failure"]


def previous_conclusion(repo: str, run_id: str, token: str, http: httpx.Client) -> str | None:
    """The conclusion of the latest completed run of this run's workflow before this one, or
    None when there is none (or the lookup fails: then the alert is sent, not lost)."""
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        wf = http.get(f"{GITHUB_API}/repos/{repo}/actions/runs/{run_id}", headers=h)
        wf.raise_for_status()
        wf_id = wf.json()["workflow_id"]
        runs = http.get(
            f"{GITHUB_API}/repos/{repo}/actions/workflows/{wf_id}/runs",
            params={"status": "completed", "per_page": 5},
            headers=h,
        )
        runs.raise_for_status()
    except (httpx.HTTPError, KeyError, ValueError):
        return None
    for r in runs.json().get("workflow_runs", []):
        if str(r.get("id")) != str(run_id):
            return str(r.get("conclusion"))
    return None


def run_text(workflow: str, run_url: str, *, failed: list[str] | None = None,
             status: str = "", previous: str | None = None,
             on_change: bool = False) -> str | None:  # fmt: skip
    """The alert for a finished workflow run, or None when there is nothing to say.

    With `failed` (a multi-job workflow): one alert naming the failed jobs. With `status`
    (one job's status): an alert on failure; with `on_change`, only when the previous run did
    not fail too, plus a recovery note when it did and this one succeeded."""
    if failed is not None:
        return (
            f"{workflow}: {len(failed)} job(s) failed: {', '.join(failed)}\n{run_url}"
            if failed
            else None
        )
    if status == "failure":
        if on_change and previous == "failure":
            return None
        return f"{workflow}: run failed\n{run_url}"
    if on_change and status == "success" and previous == "failure":
        return f"{workflow}: recovered (previous run failed)\n{run_url}"
    return None
