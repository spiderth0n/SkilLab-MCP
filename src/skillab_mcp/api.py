"""FastAPI HTTP API for SkilLab-MCP (including /healthz, /v1/* pipeline routes, and /mcp JSON-RPC)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from . import __version__, mcp_server, pipeline

app = FastAPI(title="SkilLab-MCP API", version=__version__)


class DiscoverReq(BaseModel):
    query: str = "cli agent python"
    limit: int = 5
    min_stars: int = 20
    language: str = "Python"
    report_issues: bool = True


class WrapReq(BaseModel):
    repo_full_name: str
    output_dir: str = "./wrappers"
    report_issues: bool = True


class QgCheckReq(BaseModel):
    wrapper_dir: str
    provider: str = "ollama"
    model: str = "qwen2.5:1.5b"
    threshold: float = 80.0


class TuneReq(BaseModel):
    wrapper_dir: str
    threshold: float = 80.0
    target: float = 100.0
    max_plateau: int = 6
    verify_runs: int = 2
    provider: str = "ollama"
    model: str = "qwen2.5:1.5b"


class DeployCheckReq(BaseModel):
    wrapper_dir: str


class ImportReq(BaseModel):
    wrapper_dir: str
    imported_repo_dir: str
    min_score: float = 80.0


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "skillab-mcp",
        "version": __version__,
        "next_options": [
            "POST /v1/discover to search GitHub for deployable agents without MCP servers.",
            "POST /mcp with JSON-RPC 2.0 (tools/list, tools/call) to drive the MCP server over HTTP.",
        ],
    }


@app.post("/v1/discover")
def api_discover(req: DiscoverReq) -> dict[str, Any]:
    return pipeline.discover(**req.model_dump())


@app.post("/v1/wrap")
def api_wrap(req: WrapReq) -> dict[str, Any]:
    return pipeline.wrap(**req.model_dump())


@app.post("/v1/qg-check")
def api_qg_check(req: QgCheckReq) -> dict[str, Any]:
    return pipeline.qg_check(**req.model_dump())


@app.post("/v1/tune")
def api_tune(req: TuneReq) -> dict[str, Any]:
    return pipeline.tune(**req.model_dump())


@app.post("/v1/deploy-check")
def api_deploy_check(req: DeployCheckReq) -> dict[str, Any]:
    return pipeline.deploy_check(**req.model_dump())


@app.post("/v1/import")
def api_import(req: ImportReq) -> dict[str, Any]:
    return pipeline.import_agent(**req.model_dump())


@app.post("/mcp")
def api_mcp(payload: dict[str, Any]) -> dict[str, Any]:
    resp = mcp_server.handle_rpc(payload)
    return resp or {"jsonrpc": "2.0", "id": payload.get("id"), "result": {}}
