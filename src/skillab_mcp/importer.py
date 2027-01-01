"""Import passing, deploy-checked MCP wrappers into SkilLab-imported with full creator credit."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

REQUIRED_FILES = (
    "ORIGINAL.md",
    "LICENSE",
    "server.py",
    "WRAPPER_SPEC.md",
    "eval_rubric.yaml",
    "SCORECARD.json",
    "SCORECARD.md",
    "manifest.json",
)


def _rebuild_credits_md(imported_repo: Path) -> None:
    agents_dir = imported_repo / "agents"
    rows: list[str] = []
    if agents_dir.is_dir():
        for d in sorted(p for p in agents_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            m_path = d / "manifest.json"
            s_path = d / "SCORECARD.json"
            if not (m_path.is_file() and s_path.is_file()):
                continue
            m = json.loads(m_path.read_text(encoding="utf-8"))
            s = json.loads(s_path.read_text(encoding="utf-8"))
            b = s["before"]
            a = s["after"]
            sha_short = (m.get("commit_sha") or "unknown")[:10]
            rows.append(
                f"| [`{d.name}`](agents/{d.name}/) "
                f"| [{m['full_name']}]({m['html_url']}) "
                f"| {m['author']} "
                f"| {m['license_spdx']} "
                f"| `{sha_short}` "
                f"| {b['alone_min']} / {b['chain_min']} "
                f"| {a['alone_min']} / {a['chain_min']} "
                f"| {s.get('status', 'imported')} |"
            )

    header = (
        "# Credits — SkilLab-imported\n\n"
        "Every agent wrapped in this repository credits its original creator and preserves its original permissive license. "
        "Our added MCP wrapper code is MIT-licensed.\n\n"
        "| Agent | Original Repo | Author | License | Commit SHA | QG Before (Alone / Chain) | QG After (Alone / Chain) | Status |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    (imported_repo / "CREDITS.md").write_text(header + ("\n".join(rows) + "\n" if rows else ""), encoding="utf-8", newline="\n")


def import_wrapper(
    wrapper_dir: str | Path,
    imported_repo_dir: str | Path,
    *,
    min_score: float = 80.0,
) -> dict[str, Any]:
    """Copy a passing wrapper into SkilLab-imported/agents/<slug>/ and update CREDITS.md."""
    wdir = Path(wrapper_dir)
    repo = Path(imported_repo_dir)
    missing = [f for f in REQUIRED_FILES if not (wdir / f).is_file()]
    if missing:
        return {"imported": False, "error": f"Missing required files: {missing}"}

    scorecard = json.loads((wdir / "SCORECARD.json").read_text(encoding="utf-8"))
    after = scorecard["after"]
    if float(after["alone_min"]) < min_score or float(after["chain_min"]) < min_score:
        return {
            "imported": False,
            "status": "pending",
            "reason": f"QG after scores ({after['alone_min']}/{after['chain_min']}) below threshold {min_score}",
        }

    manifest = json.loads((wdir / "manifest.json").read_text(encoding="utf-8"))
    agent_check = manifest.get("agent_check") or {}
    if agent_check and not agent_check.get("accepted", False):
        return {
            "imported": False,
            "status": "rejected",
            "reason": "Not a deployable agent: " + "; ".join(agent_check.get("reasons", [])),
        }
    slug = str(manifest["slug"])
    dest = repo / "agents" / slug
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_FILES:
        shutil.copy2(wdir / fname, dest / fname)

    _rebuild_credits_md(repo)
    return {
        "imported": True,
        "slug": slug,
        "dest": str(dest),
        "credits_updated": str(repo / "CREDITS.md"),
        "before": scorecard["before"],
        "after": after,
    }
