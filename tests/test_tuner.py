"""Regression tests for monotonic tuner selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from skillab_mcp import tuner
from skillab_mcp.wrapper import generate_wrapper

from .test_pipeline import _sample_agent


def _result(alone: float, chain: float) -> dict[str, Any]:
    return {
        "alone_min": alone,
        "alone_mean": 100.0 if alone < 100 else alone,
        "alone_samples": [alone] * 3,
        "chain_min": chain,
        "chain_mean": chain,
        "chain_samples": [chain] * 3,
        "fails": [],
        "passed": alone >= 80 and chain >= 80,
    }


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline: tuple[float, float],
         scores: dict[str, tuple[float, float]], verify: list[tuple[float, float]] | None = None):
    agent = _sample_agent()
    wdir = Path(generate_wrapper(agent, tmp_path)["wrapper_dir"])
    base = (wdir / "WRAPPER_SPEC.md").read_text(encoding="utf-8")
    monkeypatch.setattr(tuner, "_task_tuning_blocks", lambda *args: [(name, f"BLOCK:{name}:") for name in scores])
    monkeypatch.setattr(tuner, "_tuning_blocks", lambda *args: [(name, f"BLOCK:{name}:") for name in scores])
    seen: list[str] = []
    verification = list(verify or [])

    def fake(wrapper_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
        text = (Path(wrapper_dir) / "WRAPPER_SPEC.md").read_text(encoding="utf-8")
        seen.append(text)
        call = len(seen)
        if call == 1:
            return _result(*baseline)
        if call <= 1 + len(scores):
            name = list(scores)[call - 2]
            return _result(*scores[name])
        if verification:
            return _result(*verification.pop(0))
        # Default verification reproduces the last block's score.
        for name in reversed(list(scores)):
            if f"BLOCK:{name}:" in text:
                return _result(*scores[name])
        return _result(*baseline)

    monkeypatch.setattr(tuner, "qg_check_wrapper", fake)
    rubric = (wdir / "eval_rubric.yaml").read_bytes()
    card = tuner.tune_wrapper(wdir, provider="fake")
    assert (wdir / "eval_rubric.yaml").read_bytes() == rubric
    return card, base, (wdir / "WRAPPER_SPEC.md").read_text(encoding="utf-8")


def test_tuner_rejects_regression_on_either_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card, base, final = _run(
        tmp_path,
        monkeypatch,
        (85.0, 85.0),
        {
            "alone-regression": (83.0, 100.0),
            "chain-regression": (100.0, 82.0),
            "improved": (90.0, 90.0),
            "tie": (90.0, 90.0),
            "later-chain-regression": (99.0, 89.0),
            "chain-improved": (90.0, 95.0),
        },
    )
    assert (card["after"]["alone_min"], card["after"]["chain_min"]) == (90.0, 95.0)
    assert card["applied_blocks"] == ["improved", "chain-improved"]
    assert final.startswith(base.rstrip())
    assert [h["accepted"] for h in card["history"]] == [True, False, False, True, False, False, True]
    assert card["best_iteration"] == 6
    assert card["status"] == "passed"


def test_tuner_keeps_baseline_when_every_candidate_regresses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card, base, final = _run(
        tmp_path, monkeypatch, (91.67, 91.67),
        {"mixed": (83.33, 100.0), "worse": (70.0, 70.0)},
        verify=[(91.67, 91.67), (91.67, 91.67)],
    )
    assert final == base
    assert card["best_iteration"] == 0
    assert (card["after"]["alone_min"], card["after"]["chain_min"]) == (91.67, 91.67)


def test_tuner_verification_falls_back_to_previous_best(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card, base, final = _run(
        tmp_path, monkeypatch, (90.0, 90.0),
        {"candidate": (95.0, 95.0)},
        verify=[(83.33, 100.0), (90.0, 90.0), (90.0, 90.0)],
    )
    assert final == base
    assert (card["after"]["alone_min"], card["after"]["chain_min"]) == (90.0, 90.0)
    assert card["best_iteration"] == 0
    assert card["status"] == "passed"
