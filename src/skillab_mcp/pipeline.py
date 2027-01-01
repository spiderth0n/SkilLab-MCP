"""Conversational Python library facade for SkilLab-MCP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .conversation import make_response
from .deploy import deploy_check_wrapper
from .discover import DiscoveredAgent, discover_agents, inspect_repo
from .importer import import_wrapper
from .qg import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_SEEDS, qg_check_wrapper
from .tuner import tune_wrapper
from .wrapper import generate_wrapper


def discover(
    query: str = "cli agent python",
    limit: int = 5,
    min_stars: int = 20,
    language: str = "Python",
    report_issues: bool = True,
) -> dict[str, Any]:
    res = discover_agents(
        query=query,
        limit=limit,
        min_stars=min_stars,
        language=language,
        report_issues=report_issues,
    )
    clean_data = {k: v for k, v in res.items() if k != "eligible_objects"}
    summary = (
        f"Scanned {res['scanned']} repos for '{query}': "
        f"{len(res['eligible'])} eligible, "
        f"{len(res['skipped_license'])} skipped (license), "
        f"{len(res['skipped_has_mcp'])} skipped (already has MCP), "
        f"{len(res.get('skipped_not_agent', []))} skipped (not a deployable agent), "
        f"{len(res['flagged_malicious'])} flagged malicious."
    )
    return make_response(
        step="discover",
        summary=summary,
        data=clean_data,
        next_options=[
            "Run 'wrap' on an eligible repo to generate a standalone MCP server.",
            "Run 'run' to execute discover -> wrap -> tune -> deploy-check -> import end to end.",
            "Narrow the search query or raise --min-stars to target specific agent frameworks.",
        ],
    )


def wrap(
    repo_full_name: str,
    output_dir: str | Path = "./wrappers",
    *,
    agent: DiscoveredAgent | None = None,
    report_issues: bool = True,
) -> dict[str, Any]:
    if agent is None:
        agent = inspect_repo({"fullName": repo_full_name}, report_issues=report_issues)
    if agent.status == "flagged_malicious":
        return make_response(
            step="wrap",
            summary=f"Blocked wrapping {agent.full_name}: flagged by security scanner.",
            data={"agent": agent.to_dict()},
            next_options=[
                "Inspect the MalSkill issue created for spiderth0n.",
                "Pick another eligible repository from 'discover'.",
            ],
            ok=False,
        )
    if agent.license_decision != "allow":
        return make_response(
            step="wrap",
            summary=f"Skipped wrapping {agent.full_name}: {agent.license_reason}",
            data={"agent": agent.to_dict()},
            next_options=[
                "Pick a repository with a permissive license (MIT, Apache-2.0, BSD, ISC).",
            ],
            ok=False,
        )
    if agent.status == "skipped_not_agent" or (agent.agent_check and not agent.agent_check.get("accepted", False)):
        reasons = "; ".join(agent.agent_check.get("reasons", [])) or "not a deployable agent"
        return make_response(
            step="wrap",
            summary=f"Skipped wrapping {agent.full_name}: {reasons}",
            data={"agent": agent.to_dict()},
            next_options=["Run 'discover' and pick a repository that provides a runnable agent."],
            ok=False,
        )
    res = generate_wrapper(agent, output_dir)
    return make_response(
        step="wrap",
        summary=f"Generated MCP wrapper for {agent.full_name} at {res['wrapper_dir']} ({len(res['tools'])} tools).",
        data=res,
        next_options=[
            f"Run 'qg-check {res['wrapper_dir']}' to score the baseline wrapper.",
            f"Run 'tune {res['wrapper_dir']}' to fine-tune the wrapper to >=80 (target 100).",
            f"Run 'deploy-check {res['wrapper_dir']}' to smoke-test the stdio MCP server.",
        ],
    )


def qg_check(
    wrapper_dir: str | Path,
    *,
    provider: str = "ollama",
    model: str = DEFAULT_MODEL,
    threshold: float = 80.0,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    res = qg_check_wrapper(
        wrapper_dir,
        provider=provider,
        model=model,
        seeds=DEFAULT_SEEDS,
        threshold=threshold,
        ollama_url=ollama_url,
    )
    summary = (
        f"QG check ({res['alone']['model']}): alone min={res['alone_min']} (samples {res['alone_samples']}), "
        f"chain min={res['chain_min']} (samples {res['chain_samples']}) -> "
        f"{'PASS' if res['passed'] else 'NEEDS TUNING'}."
    )
    return make_response(
        step="qg_check",
        summary=summary,
        data=res,
        next_options=[
            f"Run 'tune {wrapper_dir}' to improve failing criteria ({', '.join(res['fails']) or 'none'})."
            if not res["passed"]
            else f"Run 'deploy-check {wrapper_dir}' to verify the MCP server starts and responds.",
            f"Run 'import {wrapper_dir} <imported_repo>' once deploy-check passes.",
        ],
        ok=res["passed"],
    )


def tune(
    wrapper_dir: str | Path,
    *,
    threshold: float = 80.0,
    target: float = 100.0,
    max_plateau: int = 6,
    verify_runs: int = 2,
    provider: str = "ollama",
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    sc = tune_wrapper(
        wrapper_dir,
        threshold=threshold,
        target=target,
        max_plateau=max_plateau,
        verify_runs=verify_runs,
        provider=provider,
        model=model,
        seeds=DEFAULT_SEEDS,
        ollama_url=ollama_url,
    )
    b, a = sc["before"], sc["after"]
    summary = (
        f"Tuned {sc['slug']}: before alone/chain={b['alone_min']}/{b['chain_min']} -> "
        f"after alone/chain={a['alone_min']}/{a['chain_min']} ({sc['status']})."
    )
    return make_response(
        step="tune",
        summary=summary,
        data=sc,
        next_options=[
            f"Run 'deploy-check {wrapper_dir}' to smoke-test the tuned MCP server."
            if sc["status"] == "passed"
            else f"Inspect {wrapper_dir}/SCORECARD.md; {sc['slug']} is marked pending after plateau.",
            f"Run 'import {wrapper_dir} <imported_repo>' to store the wrapper with creator credit.",
        ],
        ok=sc["status"] == "passed",
    )


def deploy_check(wrapper_dir: str | Path) -> dict[str, Any]:
    res = deploy_check_wrapper(wrapper_dir)
    summary = (
        f"Deploy smoke check passed for {wrapper_dir}: {len(res['tools'])} tools listed, smoke call '{res.get('smoke_tool')}' OK."
        if res["ok"]
        else f"Deploy smoke check failed for {wrapper_dir}: {res.get('error')}."
    )
    return make_response(
        step="deploy_check",
        summary=summary,
        data=res,
        next_options=[
            f"Run 'import {wrapper_dir} <imported_repo>' to add this verified MCP server to SkilLab-imported."
            if res["ok"]
            else f"Check {wrapper_dir}/server.py stderr and re-run deploy-check.",
        ],
        ok=bool(res["ok"]),
    )


def import_agent(
    wrapper_dir: str | Path,
    imported_repo_dir: str | Path,
    *,
    min_score: float = 80.0,
) -> dict[str, Any]:
    res = import_wrapper(wrapper_dir, imported_repo_dir, min_score=min_score)
    ok = bool(res.get("imported", False))
    summary = (
        f"Imported '{res['slug']}' into {res['dest']} and updated CREDITS.md."
        if ok
        else f"Did not import {wrapper_dir}: {res.get('reason') or res.get('error')}."
    )
    return make_response(
        step="import_agent",
        summary=summary,
        data=res,
        next_options=[
            f"Run pytest in {imported_repo_dir} to verify all imported agents.",
            "Commit to a branch and open a PR into SkilLab-imported main.",
        ],
        ok=ok,
    )
