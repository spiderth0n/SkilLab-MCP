"""Tests for generated task-specific QG cases."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml

from skillab_mcp.qg import _valid_tool_call
from skillab_mcp.wrapper import generate_wrapper

from .test_pipeline import _sample_agent


def _rubric(tmp_path: Path, agent):
    d = Path(generate_wrapper(agent, tmp_path / agent.slug)["wrapper_dir"])
    return yaml.safe_load((d / "eval_rubric.yaml").read_text(encoding="utf-8")), (d / "WRAPPER_SPEC.md").read_text(
        encoding="utf-8"
    )


def test_cases_are_generated_from_each_agents_documentation(tmp_path: Path) -> None:
    coding = replace(
        _sample_agent("code-agent"),
        readme_excerpt=(
            "# Code Agent\n\n## Features\n"
            "- **Fix failing tests**: Reads tracebacks, edits Python files and reruns pytest.\n"
            "- **Review changes**: Summarizes commits and detects security regressions.\n\n"
            "## Usage\nFix a ticket from the terminal:\n"
            + chr(96) * 3 + "bash\ncode-agent solve --ticket issue-17 --branch hotfix\n" + chr(96) * 3 + "\n"
        ),
    )
    travel = replace(
        _sample_agent("travel-agent"),
        readme_excerpt=(
            "# Travel Agent\n\n## Features\n"
            "- **Find flights**: Searches airlines and compares itinerary prices.\n"
            "- **Reserve hotels**: Books accommodation using availability calendars.\n"
            "- **Cancel reservations**: Contacts providers and requests customer refunds.\n"
        ),
    )
    a, spec_a = _rubric(tmp_path, coding)
    b, spec_b = _rubric(tmp_path, travel)
    for rubric in (a, b):
        kinds = [i["type"] for i in rubric["inputs"]]
        assert kinds.count("core") >= 3
        assert "edge" in kinds
        assert "next_options" in kinds
        assert rubric["tool_schemas"]
    text_a = yaml.safe_dump(a["inputs"])
    text_b = yaml.safe_dump(b["inputs"])
    assert "code-agent solve --ticket" in text_a or "tracebacks" in text_a
    assert "airlines" in text_b and "airlines" in spec_b
    assert "airlines" not in text_a and "airlines" not in spec_a
    assert a["inputs"][0]["prompt"] != b["inputs"][0]["prompt"]


def test_tool_call_check_validates_schema(tmp_path: Path) -> None:
    rubric, _ = _rubric(tmp_path, _sample_agent())
    spec = {"tool": "demo_agent_run", "required": ["task"], "properties": {"task": "string", "dry_run": "boolean"},
            "expect": {"dry_run": True}}
    assert rubric["inputs"]
    assert _valid_tool_call(spec, '{"tool":"demo_agent_run","arguments":{"task":"fix","dry_run":true}}')
    assert not _valid_tool_call(spec, '{"tool":"demo_agent_run","arguments":{"dry_run":true}}')
    assert not _valid_tool_call(spec, '{"tool":"demo_agent_run","arguments":{"task":"fix","dry_run":"true"}}')
    assert not _valid_tool_call(spec, '{"tool":"other_run","arguments":{"task":"fix","dry_run":true}}')
