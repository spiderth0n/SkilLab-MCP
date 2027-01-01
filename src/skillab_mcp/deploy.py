"""Deploy smoke check for a generated MCP server wrapper."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def deploy_check_wrapper(wrapper_dir: str | Path, timeout: int = 15) -> dict[str, Any]:
    """Start wrapper_dir/server.py over stdio, verify initialize, tools/list, and a smoke tools/call."""
    wdir = Path(wrapper_dir)
    server = wdir / "server.py"
    if not server.is_file():
        return {"ok": False, "error": f"server.py not found in {wdir}", "tools": []}

    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "skillab-mcp-deploy-check", "version": "0.1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    proc = subprocess.run(
        [sys.executable, str(server)],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        return {"ok": False, "error": f"server exited {proc.returncode}: {proc.stderr.strip()}", "tools": []}

    msgs = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {m["id"]: m for m in msgs if "id" in m}
    if 1 not in by_id or 2 not in by_id:
        return {"ok": False, "error": "Missing initialize or tools/list response", "tools": []}

    tools = by_id[2].get("result", {}).get("tools", [])
    if not tools:
        return {"ok": False, "error": "tools/list returned 0 tools", "tools": []}

    first_tool = tools[0]["name"]
    call_reqs = [
        reqs[0],
        reqs[1],
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": first_tool, "arguments": {"query": "smoke test"}},
        },
    ]
    proc2 = subprocess.run(
        [sys.executable, str(server)],
        input="\n".join(json.dumps(r) for r in call_reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc2.returncode != 0:
        return {"ok": False, "error": f"smoke call exited {proc2.returncode}: {proc2.stderr.strip()}", "tools": [t["name"] for t in tools]}

    msgs2 = [json.loads(line) for line in proc2.stdout.splitlines() if line.strip()]
    by_id2 = {m["id"]: m for m in msgs2 if "id" in m}
    call_res = by_id2.get(3, {}).get("result", {})
    is_err = bool(call_res.get("isError", True))
    return {
        "ok": not is_err,
        "server": str(server),
        "tools": [t["name"] for t in tools],
        "smoke_tool": first_tool,
        "smoke_ok": not is_err,
        "error": None if not is_err else "Smoke tool call returned isError=True",
    }
