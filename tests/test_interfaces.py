from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from fr_pseudonymizer.api import app as api
from fr_pseudonymizer.cli import app as cli


def test_api_pseudonymize_and_restore() -> None:
    client = TestClient(api)
    text = "Écrire à Mme Léa Petit, lea.petit@exemple.fr"
    res = client.post("/pseudonymize", json={"text": text})
    assert res.status_code == 200
    body = res.json()
    assert body["text"] == "Écrire à Mme [PERSON_1], [EMAIL_1]"
    back = client.post("/restore", json={"text": body["text"], "mapping": body["mapping"]})
    assert back.json()["text"] == text


def test_api_rejects_unknown_detector() -> None:
    assert (
        TestClient(api).post("/detect", json={"text": "x", "detector": "nope"}).status_code == 422
    )


def test_cli_generate_and_pseudonymize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(cli, ["generate", "--n", "5"]).exit_code == 0
    assert (tmp_path / "data" / "corpus.jsonl").exists()
    res = runner.invoke(cli, ["pseudonymize", "--mapping", "m.json"], input="Tél. 06 12 34 56 78\n")
    assert res.exit_code == 0
    assert "[PHONE_1]" in res.output
    back = runner.invoke(cli, ["restore", "--mapping", "m.json"], input=res.output)
    assert "06 12 34 56 78" in back.output


def test_cli_eval_report_estimate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    runner.invoke(cli, ["generate", "--n", "20"])
    res = runner.invoke(cli, ["eval", "-c", "rules"])
    assert res.exit_code == 0, res.output
    assert runner.invoke(cli, ["report"]).exit_code == 0
    summary = (tmp_path / "results" / "summary.md").read_text(encoding="utf-8")
    assert "| `rules` |" in summary
    est = runner.invoke(cli, ["estimate", "--config", "claude-opus-5-5"])
    assert est.exit_code == 0
    assert "$" in est.output


def test_cli_rejects_unknown_config() -> None:
    res = CliRunner().invoke(cli, ["detect", "-c", "gpt"], input="x")
    assert res.exit_code != 0
