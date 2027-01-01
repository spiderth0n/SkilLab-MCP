"""Conversational response helpers so every CLI, library, HTTP, and MCP output ends with next options."""

from __future__ import annotations

from typing import Any


def make_response(
    step: str,
    summary: str,
    data: dict[str, Any],
    next_options: list[str],
    ok: bool = True,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "step": step,
        "summary": summary,
        "data": data,
        "next_options": next_options,
    }


def format_cli(resp: dict[str, Any]) -> str:
    lines = [
        f"[{resp.get('step', 'skillab-mcp')}] {resp.get('summary', '')}",
    ]
    opts = resp.get("next_options") or []
    if opts:
        lines.append("")
        lines.append("Next options:")
        for i, opt in enumerate(opts, 1):
            lines.append(f"  {i}. {opt}")
    return "\n".join(lines)
