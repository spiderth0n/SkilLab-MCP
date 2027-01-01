"""Tests for the deployable-agent discovery filter."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from skillab_mcp import discover, pipeline
from skillab_mcp.agent_filter import classify_agent

FIXTURES = Path(__file__).parent / "fixtures"


def _fixture(name: str) -> dict[str, Any]:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    data.pop("_attribution", None)
    return data


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("posttrainbench", "benchmark"),
        ("alethe-orchestrate-skill", "skill_or_prompt_collection"),
        ("pier", "benchmark"),
    ],
)
def test_real_non_agent_repositories_are_rejected(name: str, category: str) -> None:
    result = classify_agent(**_fixture(name))
    assert result["accepted"] is False
    assert result["category"] == category
    assert result["reasons"]


AGENT = {
    "full_name": "example/research-agent",
    "description": "An autonomous research agent that completes user tasks.",
    "readme": (
        "# Research Agent\n\nAn autonomous research agent that takes a user's task and plans the work.\n\n"
        "## Install\npip install research-agent\n\n"
        "## Usage\nresearch-agent \"find recent papers\"\n\n"
        "In its agent loop, it uses web search tools, reads files and writes a report.\n"
    ),
    "files": ["pyproject.toml", "README.md"],
    "pyproject": '[project]\nname = "research-agent"\n\n[project.scripts]\nresearch-agent = "research_agent.cli:main"\n',
    "topics": [],
}


def test_deployable_agent_is_accepted() -> None:
    result = classify_agent(**AGENT)
    assert result["accepted"] is True, result
    assert result["category"] == "agent"


@pytest.mark.parametrize(
    ("description", "category"),
    [
        ("A dataset of coding agent trajectories.", "dataset"),
        ("A curated collection of prompts for AI agents.", "skill_or_prompt_collection"),
        ("A Python library for building AI agents.", "library"),
    ],
)
def test_other_non_agent_categories_are_rejected(description: str, category: str) -> None:
    data = {**AGENT, "description": description, "readme": f"# Project\n\n{description}\n"}
    result = classify_agent(**data)
    assert result["accepted"] is False
    assert result["category"] == category


def test_agent_without_entrypoint_or_install_path_is_rejected() -> None:
    data = {
        **AGENT,
        "files": ["README.md"],
        "pyproject": "",
        "readme": "# Project\n\nThis agent handles user tasks and uses tools in an autonomous loop.\n",
    }
    result = classify_agent(**data)
    assert result["accepted"] is False
    assert result["checks"]["runnable_entrypoint"] is False
    assert result["checks"]["install_path"] is False


def test_discovery_and_wrap_enforce_filter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repos = {"example/research-agent": AGENT}
    for name in ("posttrainbench", "alethe-orchestrate-skill"):
        f = _fixture(name)
        repos[f["full_name"]] = f

    def encoded(text: str) -> dict[str, str]:
        return {"content": base64.b64encode(text.encode()).decode()}

    def api(endpoint: str) -> Any:
        parts = endpoint.split("/")
        repo = "/".join(parts[1:3])
        f = repos[repo]
        rest = "/".join(parts[3:])
        if not rest:
            return {"description": f["description"], "default_branch": "main", "license": {"spdx_id": "MIT"},
                    "language": "Python", "topics": f["topics"]}
        if rest.startswith("commits/"):
            return {"sha": "a" * 40}
        if rest == "readme":
            return encoded(f["readme"])
        if rest == "license":
            return encoded("MIT License")
        if rest == "contents":
            return [{"name": x} for x in f["files"] if "/" not in x]
        if rest.startswith("contents/pyproject.toml"):
            return encoded(f["pyproject"])
        if rest.startswith("git/trees/"):
            return {"tree": [{"path": x, "type": "blob"} for x in f["files"]]}
        return None

    monkeypatch.setattr(discover, "_gh_api_optional", api)
    monkeypatch.setattr(
        discover,
        "_run_gh_json",
        lambda args: [{"fullName": name, "description": f["description"]} for name, f in repos.items()],
    )
    result = discover.discover_agents(limit=5, report_issues=False)
    assert [a["full_name"] for a in result["eligible"]] == ["example/research-agent"]
    assert {a["full_name"] for a in result["skipped_not_agent"]} == {
        "aisa-group/PostTrainBench",
        "Kc1t/alethe-orchestrate-skill",
    }
    wrapped = pipeline.wrap("aisa-group/PostTrainBench", output_dir=tmp_path, report_issues=False)
    assert wrapped["ok"] is False
    assert wrapped["next_options"]
    assert not list(tmp_path.iterdir())
