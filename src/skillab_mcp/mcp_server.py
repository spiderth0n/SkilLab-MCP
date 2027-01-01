"""MCP server for SkilLab-MCP (stdio JSON-RPC 2.0 + one-shot --once mode).

Exposes the 6 pipeline tools so any agent can drive SkilLab-MCP:
  discover, wrap, qg_check, tune, deploy_check, import_agent
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__, pipeline

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


S = {"type": "string"}
I = {"type": "integer"}
N = {"type": "number"}
B = {"type": "boolean"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "discover",
        "description": "Search GitHub for public Python/CLI agent repos without an MCP server, check permissive licenses, and run MalSkill security scans.",
        "inputSchema": _obj({"query": S, "limit": I, "min_stars": I, "language": S, "report_issues": B}),
    },
    {
        "name": "wrap",
        "description": "Generate a standalone cross-platform MCP server wrapper (stdio + HTTP), spec, rubric, and attribution files for a GitHub agent repo.",
        "inputSchema": _obj({"repo_full_name": S, "output_dir": S, "report_issues": B}, required=["repo_full_name"]),
    },
    {
        "name": "qg_check",
        "description": "Run SkilLab QG evaluation (alone + chained, min across seeds 42/43/44, local Ollama qwen2.5:1.5b or fake) on a wrapped agent.",
        "inputSchema": _obj({"wrapper_dir": S, "provider": S, "model": S, "threshold": N}, required=["wrapper_dir"]),
    },
    {
        "name": "tune",
        "description": "Iteratively fine-tune a wrapper's spec & prompts until QG >= threshold (target 100), verified twice, or mark pending after 6 plateaued iterations.",
        "inputSchema": _obj(
            {"wrapper_dir": S, "threshold": N, "target": N, "max_plateau": I, "verify_runs": I, "provider": S, "model": S},
            required=["wrapper_dir"],
        ),
    },
    {
        "name": "deploy_check",
        "description": "Start a generated MCP server over stdio and verify initialize, tools/list, and a smoke tools/call.",
        "inputSchema": _obj({"wrapper_dir": S}, required=["wrapper_dir"]),
    },
    {
        "name": "import_agent",
        "description": "Import a passing, deploy-checked MCP wrapper into SkilLab-imported with ORIGINAL.md, original LICENSE, scorecards, and updated CREDITS.md.",
        "inputSchema": _obj({"wrapper_dir": S, "imported_repo_dir": S, "min_score": N}, required=["wrapper_dir", "imported_repo_dir"]),
    },
]


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments or {})
    if name == "discover":
        res = pipeline.discover(**args)
    elif name == "wrap":
        res = pipeline.wrap(**args)
    elif name == "qg_check":
        res = pipeline.qg_check(**args)
    elif name == "tune":
        res = pipeline.tune(**args)
    elif name == "deploy_check":
        res = pipeline.deploy_check(**args)
    elif name == "import_agent":
        res = pipeline.import_agent(**args)
    else:
        return {
            "content": [{"type": "text", "text": json.dumps({"ok": False, "error": f"Unknown tool: {name}"})}],
            "isError": True,
        }
    return {
        "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
        "isError": not bool(res.get("ok", True)),
    }


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        req_ver = params.get("protocolVersion")
        ver = req_ver if req_ver in PROTOCOLS else PROTOCOLS[0]
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "skillab-mcp", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        res = call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
        return {"jsonrpc": "2.0", "id": req_id, "result": res}
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            stdout.flush()
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()


def main() -> None:
    serve_stdio()


if __name__ == "__main__":
    main()
