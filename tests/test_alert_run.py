"""P4-a (D86): workflow-run alerts through the webhook, Slack and Discord alike."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from adatta import cli
from adatta.capture import alert
from adatta.config import Settings, get_settings

URL = "https://github.com/o/r/actions/runs/7"


def test_the_body_suits_slack_and_discord() -> None:
    sent: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(204)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    long = "serve: 1 job(s) failed: refit\n" + "x" * 3000
    assert alert.send(Settings(alert_webhook_url="https://example.test/hook"), long, http)
    assert sent[0]["text"] == long and len(sent[0]["content"]) == alert.DISCORD_LIMIT


def test_a_multi_job_run_names_its_failed_jobs() -> None:
    needs = {"refit": {"result": "success"}, "cards": {"result": "failure"},
             "c2": {"result": "skipped"}, "share": {"result": "failure"}}  # fmt: skip
    assert alert.failed_jobs(needs) == ["cards", "share"]
    text = alert.run_text("serve", URL, failed=alert.failed_jobs(needs))
    assert text == f"serve: 2 job(s) failed: cards, share\n{URL}"
    assert alert.run_text("serve", URL, failed=[]) is None


@pytest.mark.parametrize(
    ("status", "previous", "expected"),
    [
        ("failure", "success", "capture: run failed"),
        ("failure", None, "capture: run failed"),  # lookup failed: alert, never lose it
        ("failure", "failure", None),  # still broken: alerted already
        ("success", "failure", "capture: recovered (previous run failed)"),
        ("success", "success", None),
        ("cancelled", "success", None),
    ],
)
def test_on_change_alerts_once_per_change(status: str, previous: str | None,
                                          expected: str | None) -> None:  # fmt: skip
    text = alert.run_text("capture", URL, status=status, previous=previous, on_change=True)
    assert (text.splitlines()[0] if text else None) == expected


def test_without_on_change_every_failure_alerts() -> None:
    assert alert.run_text("national_serve", URL, status="failure", previous="failure")
    assert alert.run_text("national_serve", URL, status="success") is None


def _github(runs: list[dict[str, object]], status: int = 200) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == "Bearer t"
        if req.url.path == "/repos/o/r/actions/runs/7":
            return httpx.Response(status, json={"workflow_id": 99})
        assert req.url.path == "/repos/o/r/actions/workflows/99/runs"
        assert req.url.params["status"] == "completed"
        return httpx.Response(200, json={"workflow_runs": runs})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_previous_run_skips_this_one() -> None:
    runs = [{"id": 7, "conclusion": "success"}, {"id": 6, "conclusion": "failure"}]
    assert alert.previous_conclusion("o/r", "7", "t", _github(runs)) == "failure"
    assert alert.previous_conclusion("o/r", "7", "t", _github([])) is None
    assert alert.previous_conclusion("o/r", "7", "t", _github(runs, status=500)) is None


def test_the_cli_reads_needs_and_never_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "")
    monkeypatch.setenv("NEEDS", json.dumps({"refit": {"result": "failure"}}))
    get_settings.cache_clear()  # no webhook: the alert goes to stderr only
    r = CliRunner().invoke(cli.app, ["alert-run", "serve"])
    assert r.exit_code == 0
    assert "ALERT serve: 1 job(s) failed: refit" in r.output + capsys.readouterr().err
    monkeypatch.setenv("NEEDS", json.dumps({"refit": {"result": "success"}}))
    r = CliRunner().invoke(cli.app, ["alert-run", "serve"])
    assert r.exit_code == 0 and "nothing to alert" in r.output
    get_settings.cache_clear()
