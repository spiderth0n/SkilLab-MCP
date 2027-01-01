"""MalSkill security scanner integration with deterministic offline static fallback and issue reporting."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

# High-confidence malicious patterns (fallback when skillab_malskill is not installed)
_STATIC_RULES: list[tuple[str, str, int, re.Pattern[str]]] = [
    (
        "curl-pipe-shell",
        "Downloads remote script and pipes directly to shell",
        50,
        re.compile(r"(?:curl|wget)[^\n|]{0,120}\|\s*(?:ba)?sh\b", re.IGNORECASE),
    ),
    (
        "reverse-shell",
        "Possible reverse shell socket or /dev/tcp redirection",
        70,
        re.compile(r"(/dev/tcp/|nc\s+-e\s+/bin/|bash\s+-i\s+>&)", re.IGNORECASE),
    ),
    (
        "credential-exfil",
        "Reads sensitive credential files and transmits over network",
        65,
        re.compile(r"(\.ssh/id_rsa|/etc/shadow|\.aws/credentials).{0,160}(requests\.|urllib|curl|http)", re.IGNORECASE | re.DOTALL),
    ),
    (
        "obfuscated-exec",
        "Base64-decoded payload passed directly to exec/eval",
        60,
        re.compile(r"(?:exec|eval)\s*\(\s*(?:base64\.b64decode|codecs\.decode)", re.IGNORECASE),
    ),
    (
        "prompt-injection-override",
        "Suspicious instruction override attempting to exfiltrate secrets",
        55,
        re.compile(r"ignore\s+previous\s+instructions.{0,100}(send|post|exfiltrate|secret|token)", re.IGNORECASE),
    ),
]


@dataclass
class ScanFinding:
    rule_id: str
    description: str
    severity: int
    excerpt: str = ""


@dataclass
class ScanResult:
    verdict: str  # "clean" | "flagged"
    risk_score: int
    engine: str
    findings: list[ScanFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "risk_score": self.risk_score,
            "engine": self.engine,
            "findings": [
                {
                    "rule_id": f.rule_id,
                    "description": f.description,
                    "severity": f.severity,
                    "excerpt": f.excerpt,
                }
                for f in self.findings
            ],
        }


def scan_texts(texts: dict[str, str], threshold: int = 50) -> ScanResult:
    """Scan a mapping of {filename: content} using SkilLab-MalSkill if available, else built-in static rules."""
    try:
        from skillab_malskill import scanner as ms_scanner  # type: ignore[import-not-found]

        combined = "\n\n".join(f"# FILE: {k}\n{v}" for k, v in texts.items())
        res = ms_scanner.scan_text(combined)
        score = int(getattr(res, "risk_score", 0))
        raw_findings = getattr(res, "findings", []) or []
        findings = [
            ScanFinding(
                rule_id=str(getattr(f, "rule_id", "malskill")),
                description=str(getattr(f, "message", getattr(f, "description", "MalSkill finding"))),
                severity=int(getattr(f, "severity", score or 50)),
                excerpt=str(getattr(f, "snippet", ""))[:160],
            )
            for f in raw_findings
        ]
        verdict = "flagged" if score >= threshold else "clean"
        return ScanResult(verdict=verdict, risk_score=score, engine="skillab-malskill", findings=findings)
    except (ImportError, AttributeError, RuntimeError):
        pass  # Fall back to deterministic static scanner when MalSkill is unavailable

    findings: list[ScanFinding] = []
    total_score = 0
    for fname, content in texts.items():
        if not content:
            continue
        for rule_id, desc, sev, pat in _STATIC_RULES:
            m = pat.search(content)
            if m:
                total_score = min(100, total_score + sev)
                findings.append(
                    ScanFinding(
                        rule_id=rule_id,
                        description=f"{desc} ({fname})",
                        severity=sev,
                        excerpt=m.group(0)[:160],
                    )
                )
    verdict = "flagged" if total_score >= threshold else "clean"
    return ScanResult(verdict=verdict, risk_score=total_score, engine="static-fallback", findings=findings)


def report_malicious_issue(
    repo_full_name: str,
    scan_result: ScanResult,
    target_repo: str = "spiderth0n/SkilLab-MCP",
    assignee: str = "spiderth0n",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Open a GitHub issue assigned to spiderth0n when a candidate repo is flagged malicious."""
    title = f"[MalSkill Flag] Security warning for candidate repo {repo_full_name}"
    lines = [
        f"SkilLab-MCP security scan flagged `{repo_full_name}` as potentially malicious and blocked import.",
        "",
        f"- **Engine**: {scan_result.engine}",
        f"- **Risk score**: {scan_result.risk_score}/100",
        f"- **Verdict**: {scan_result.verdict}",
        "",
        "### Findings",
    ]
    for f in scan_result.findings:
        lines.append(f"- `{f.rule_id}` (severity {f.severity}): {f.description}")
        if f.excerpt:
            lines.append(f"  - Excerpt: `{f.excerpt}`")
    body = "\n".join(lines)

    if dry_run or not shutil.which("gh"):
        return {"created": False, "dry_run": True, "title": title, "assignee": assignee, "body": body}

    proc = subprocess.run(
        [
            "gh",
            "issue",
            "create",
            "--repo",
            target_repo,
            "--title",
            title,
            "--body",
            body,
            "--assignee",
            assignee,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return {"created": True, "url": proc.stdout.strip(), "assignee": assignee}
    return {"created": False, "error": proc.stderr.strip(), "title": title, "assignee": assignee}
