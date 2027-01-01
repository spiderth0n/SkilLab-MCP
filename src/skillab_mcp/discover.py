"""Discover public GitHub repos with deployable Python/CLI agents and NO MCP server."""

from __future__ import annotations

import base64
import json
import re
import subprocess
from dataclasses import dataclass, field
from typing import Any

from .agent_filter import classify_agent, declared_entrypoints
from .licenses import check_license
from .security import ScanResult, report_malicious_issue, scan_texts

MCP_KEYWORDS = re.compile(r"\b(mcp[-_ ]?server|model[-_ ]?context[-_ ]?protocol|fastmcp|@modelcontextprotocol)\b", re.IGNORECASE)
MCP_NAME_PAT = re.compile(r"(^|[-_/])mcp([-_/]|$)", re.IGNORECASE)


@dataclass
class DiscoveredAgent:
    full_name: str
    slug: str
    html_url: str
    author: str
    description: str
    stars: int
    language: str
    license_spdx: str
    license_decision: str
    license_reason: str
    default_branch: str
    commit_sha: str
    has_mcp: bool
    security: dict[str, Any]
    readme_excerpt: str = ""
    license_text: str = ""
    entrypoints: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    status: str = "eligible"  # eligible | skipped_license | skipped_has_mcp | flagged_malicious
    issue_report: dict[str, Any] | None = None
    agent_check: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_name": self.full_name,
            "slug": self.slug,
            "html_url": self.html_url,
            "author": self.author,
            "description": self.description,
            "stars": self.stars,
            "language": self.language,
            "license_spdx": self.license_spdx,
            "license_decision": self.license_decision,
            "license_reason": self.license_reason,
            "default_branch": self.default_branch,
            "commit_sha": self.commit_sha,
            "has_mcp": self.has_mcp,
            "security": self.security,
            "entrypoints": self.entrypoints,
            "topics": self.topics,
            "status": self.status,
            "issue_report": self.issue_report,
            "agent_check": self.agent_check,
        }


def slugify(full_name: str) -> str:
    repo = full_name.split("/")[-1]
    s = re.sub(r"[^a-zA-Z0-9]+", "-", repo.lower()).strip("-")
    return s or "agent"


def _run_gh_json(args: list[str]) -> Any:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _gh_api_optional(endpoint: str) -> Any | None:
    proc = subprocess.run(["gh", "api", endpoint], capture_output=True, text=True, check=False, timeout=25)
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def _decode_github_content(obj: dict[str, Any] | None) -> str:
    if not obj or not isinstance(obj, dict):
        return ""
    content = obj.get("content")
    if not content:
        return ""
    try:
        return base64.b64decode(content).decode("utf-8", errors="replace")
    except (ValueError, TypeError):
        return ""


def has_mcp_indicator(
    full_name: str,
    description: str,
    topics: list[str],
    root_files: list[str],
    readme: str,
) -> bool:
    if MCP_NAME_PAT.search(full_name):
        return True
    if any(MCP_NAME_PAT.search(t) for t in topics):
        return True
    if any("mcp" in f.lower() for f in root_files):
        return True
    if MCP_KEYWORDS.search(description or ""):
        return True
    return bool(MCP_KEYWORDS.search((readme or "")[:6000]))


def is_deployable_agent(language: str, root_files: list[str], description: str) -> bool:
    files_low = {f.lower() for f in root_files}
    has_py_pkg = bool(files_low & {"pyproject.toml", "setup.py", "setup.cfg", "requirements.txt"})
    has_cli_or_pkg = has_py_pkg or "package.json" in files_low or "cargo.toml" in files_low
    if not has_cli_or_pkg:
        return False
    if language and language.lower() == "python":
        return True
    return "agent" in (description or "").lower()


def inspect_repo(
    item: dict[str, Any],
    *,
    report_issues: bool = True,
    issue_repo: str = "spiderth0n/SkilLab-MCP",
) -> DiscoveredAgent:
    full_name = item["fullName"] if "fullName" in item else item["full_name"]
    owner = item.get("owner", {})
    author = owner.get("login", full_name.split("/")[0]) if isinstance(owner, dict) else full_name.split("/")[0]
    html_url = item.get("url") or item.get("html_url") or f"https://github.com/{full_name}"
    description = item.get("description") or ""
    stars = int(item.get("stargazersCount", item.get("stargazers_count", 0)) or 0)
    language = item.get("language") or ""
    lic_obj = item.get("license")
    raw_spdx = None
    if isinstance(lic_obj, dict):
        raw_spdx = lic_obj.get("key") or lic_obj.get("spdx_id") or lic_obj.get("name")
    elif isinstance(lic_obj, str):
        raw_spdx = lic_obj
    topics = item.get("topics") or []

    # Fetch repo metadata for default branch & accurate SPDX license
    repo_meta = _gh_api_optional(f"repos/{full_name}") or {}
    default_branch = repo_meta.get("default_branch") or item.get("defaultBranch") or "main"
    if isinstance(repo_meta.get("license"), dict):
        raw_spdx = repo_meta["license"].get("spdx_id") or raw_spdx
    if repo_meta.get("topics"):
        topics = repo_meta["topics"]

    description = description or str(repo_meta.get("description") or "")
    language = language or str(repo_meta.get("language") or "")
    stars = stars or int(repo_meta.get("stargazers_count", 0) or 0)

    lic_decision, lic_spdx, lic_reason = check_license(raw_spdx)

    # Fetch commit SHA
    commit_obj = _gh_api_optional(f"repos/{full_name}/commits/{default_branch}") or {}
    commit_sha = str(commit_obj.get("sha") or "")[:40]

    # Fetch root directory listing
    contents = _gh_api_optional(f"repos/{full_name}/contents")
    root_files: list[str] = []
    if isinstance(contents, list):
        root_files = [str(entry.get("name", "")) for entry in contents if isinstance(entry, dict)]

    # Fetch README & LICENSE
    readme_text = _decode_github_content(_gh_api_optional(f"repos/{full_name}/readme"))
    license_text = _decode_github_content(_gh_api_optional(f"repos/{full_name}/license"))
    pyproject_text = ""
    if "pyproject.toml" in root_files:
        pyproject_text = _decode_github_content(_gh_api_optional(f"repos/{full_name}/contents/pyproject.toml"))

    mcp_present = has_mcp_indicator(full_name, description, topics, root_files, readme_text)

    # Detect entrypoints from pyproject.toml or root files
    entrypoints: list[str] = []
    for m in re.finditer(r"""^\s*([a-zA-Z0-9_-]+)\s*=\s*["']([a-zA-Z0-9_.:-]+)["']""", pyproject_text, re.MULTILINE):
        if ":" in m.group(2):
            entrypoints.append(f"{m.group(1)} -> {m.group(2)}")
    if not entrypoints:
        for f in root_files:
            if f in ("cli.py", "main.py", "agent.py", "app.py"):
                entrypoints.append(f)

    package_json_text = ""
    if "package.json" in root_files:
        package_json_text = _decode_github_content(
            _gh_api_optional(f"repos/{full_name}/contents/package.json" + (f"?ref={commit_sha}" if commit_sha else ""))
        )
    declared = declared_entrypoints(pyproject_text, package_json_text)
    if declared:
        entrypoints = declared

    tree_files = list(root_files)
    tree = _gh_api_optional(f"repos/{full_name}/git/trees/{commit_sha or default_branch}?recursive=1")
    if isinstance(tree, dict) and isinstance(tree.get("tree"), list):
        tree_files = list(
            dict.fromkeys(
                [
                    *root_files,
                    *[
                        str(e.get("path", ""))
                        for e in tree["tree"]
                        if isinstance(e, dict) and e.get("type") == "blob"
                    ],
                ]
            )
        )
    agent_check = classify_agent(
        full_name=full_name,
        description=description,
        readme=readme_text,
        files=tree_files,
        pyproject=pyproject_text,
        package_json=package_json_text,
        topics=list(topics),
    )

    # Security scan
    scan_res: ScanResult = scan_texts(
        {
            "README.md": readme_text[:15000],
            "pyproject.toml": pyproject_text[:10000],
        }
    )

    status = "eligible"
    issue_report = None
    if scan_res.verdict == "flagged":
        status = "flagged_malicious"
        issue_report = report_malicious_issue(
            full_name,
            scan_res,
            target_repo=issue_repo,
            dry_run=not report_issues,
        )
    elif mcp_present:
        status = "skipped_has_mcp"
    elif lic_decision != "allow":
        status = "skipped_license"
    elif not agent_check["accepted"]:
        status = "skipped_not_agent"

    return DiscoveredAgent(
        full_name=full_name,
        slug=slugify(full_name),
        html_url=html_url,
        author=author,
        description=description,
        stars=stars,
        language=language,
        license_spdx=lic_spdx,
        license_decision=lic_decision,
        license_reason=lic_reason,
        default_branch=default_branch,
        commit_sha=commit_sha,
        has_mcp=mcp_present,
        security=scan_res.to_dict(),
        readme_excerpt=readme_text[:30000],
        license_text=license_text,
        entrypoints=entrypoints[:10],
        topics=list(topics)[:15],
        status=status,
        issue_report=issue_report,
        agent_check=agent_check,
    )


def discover_agents(
    query: str = "cli agent python",
    limit: int = 10,
    min_stars: int = 20,
    language: str = "Python",
    report_issues: bool = True,
    issue_repo: str = "spiderth0n/SkilLab-MCP",
) -> dict[str, Any]:
    """Search GitHub for deployable agents without MCP servers, dedupe, check licenses, and scan."""
    search_limit = min(50, max(limit * 3, 15))
    raw = _run_gh_json(
        [
            "search",
            "repos",
            query,
            "--language",
            language,
            "--stars",
            f">={min_stars}",
            "--sort",
            "stars",
            "--limit",
            str(search_limit),
            "--json",
            "fullName,description,url,stargazersCount,language,license,owner",
        ]
    )

    seen: set[str] = set()
    eligible: list[DiscoveredAgent] = []
    skipped_license: list[DiscoveredAgent] = []
    skipped_has_mcp: list[DiscoveredAgent] = []
    flagged: list[DiscoveredAgent] = []
    skipped_not_agent: list[DiscoveredAgent] = []

    for item in raw:
        fn = item.get("fullName", "")
        if not fn or fn in seen:
            continue
        seen.add(fn)
        agent = inspect_repo(item, report_issues=report_issues, issue_repo=issue_repo)
        if agent.status == "flagged_malicious":
            flagged.append(agent)
        elif agent.status == "skipped_has_mcp":
            skipped_has_mcp.append(agent)
        elif agent.status == "skipped_license":
            skipped_license.append(agent)
        elif agent.status == "skipped_not_agent":
            skipped_not_agent.append(agent)
        else:
            eligible.append(agent)
            if len(eligible) >= limit:
                break

    return {
        "query": query,
        "scanned": len(seen),
        "eligible": [a.to_dict() for a in eligible],
        "eligible_objects": eligible,
        "skipped_license": [a.to_dict() for a in skipped_license],
        "skipped_has_mcp": [a.to_dict() for a in skipped_has_mcp],
        "skipped_not_agent": [a.to_dict() for a in skipped_not_agent],
        "flagged_malicious": [a.to_dict() for a in flagged],
    }
