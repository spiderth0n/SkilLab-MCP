"""Typer CLI for SkilLab-MCP (conversational, cross-platform, always offers next options)."""

from __future__ import annotations

import json
import sys

import typer
import uvicorn

from . import mcp_server, pipeline
from .conversation import format_cli

app = typer.Typer(help="SkilLab-MCP: discover, wrap, QG-check, fine-tune, verify, and import open-source agents as MCP servers.")


def _emit(resp: dict, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(resp, indent=2))
    else:
        typer.echo(format_cli(resp))


@app.command()
def discover(
    query: str = typer.Option("cli agent python", help="GitHub repository search query."),
    limit: int = typer.Option(5, help="Max eligible repositories to return."),
    min_stars: int = typer.Option(20, help="Minimum GitHub star count."),
    language: str = typer.Option("Python", help="Primary language filter."),
    report_issues: bool = typer.Option(True, help="Open a GitHub issue assigned to spiderth0n on malicious flags."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.discover(query=query, limit=limit, min_stars=min_stars, language=language, report_issues=report_issues)
    _emit(resp, as_json)


@app.command()
def wrap(
    repo_full_name: str = typer.Argument(..., help="GitHub repository full name (owner/repo)."),
    output_dir: str = typer.Option("./wrappers", help="Output directory for generated wrapper."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.wrap(repo_full_name=repo_full_name, output_dir=output_dir)
    _emit(resp, as_json)
    if not resp["ok"]:
        raise typer.Exit(code=1)


@app.command("qg-check")
def qg_check(
    wrapper_dir: str = typer.Argument(..., help="Path to generated wrapper directory."),
    provider: str = typer.Option("ollama", help="Model provider: ollama or fake."),
    model: str = typer.Option("qwen2.5:1.5b", help="Model name (default qwen2.5:1.5b)."),
    threshold: float = typer.Option(80.0, help="Minimum passing score across seeds."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.qg_check(wrapper_dir=wrapper_dir, provider=provider, model=model, threshold=threshold)
    _emit(resp, as_json)


@app.command()
def tune(
    wrapper_dir: str = typer.Argument(..., help="Path to generated wrapper directory."),
    threshold: float = typer.Option(80.0, help="Minimum acceptable QG score."),
    target: float = typer.Option(100.0, help="Target QG score."),
    max_plateau: int = typer.Option(6, help="Stop after this many plateaued iterations."),
    verify_runs: int = typer.Option(2, help="Number of confirmation QG runs when passing."),
    provider: str = typer.Option("ollama", help="Model provider: ollama or fake."),
    model: str = typer.Option("qwen2.5:1.5b", help="Model name."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.tune(
        wrapper_dir=wrapper_dir,
        threshold=threshold,
        target=target,
        max_plateau=max_plateau,
        verify_runs=verify_runs,
        provider=provider,
        model=model,
    )
    _emit(resp, as_json)


@app.command("deploy-check")
def deploy_check(
    wrapper_dir: str = typer.Argument(..., help="Path to generated wrapper directory."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.deploy_check(wrapper_dir=wrapper_dir)
    _emit(resp, as_json)
    if not resp["ok"]:
        raise typer.Exit(code=1)


@app.command("import")
def import_cmd(
    wrapper_dir: str = typer.Argument(..., help="Path to tuned, deploy-checked wrapper directory."),
    imported_repo_dir: str = typer.Argument(..., help="Path to local SkilLab-imported checkout."),
    min_score: float = typer.Option(80.0, help="Minimum QG score required for import."),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    resp = pipeline.import_agent(wrapper_dir=wrapper_dir, imported_repo_dir=imported_repo_dir, min_score=min_score)
    _emit(resp, as_json)
    if not resp["ok"]:
        raise typer.Exit(code=1)


@app.command()
def mcp(
    once: str | None = typer.Option(None, "--once", help="Call a single MCP tool once and exit."),
    args_json: str = typer.Argument("{}", help="JSON arguments for --once."),
) -> None:
    if once:
        args = json.loads(args_json)
        res = mcp_server.call_tool(once, args)
        typer.echo(json.dumps(res, indent=2))
        if res.get("isError"):
            sys.exit(1)
        return
    mcp_server.serve_stdio()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8790, help="Bind port."),
) -> None:
    uvicorn.run("skillab_mcp.api:app", host=host, port=port, log_level="info")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
