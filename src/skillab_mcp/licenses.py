"""Permissive license checker for SkilLab-MCP discovery."""

from __future__ import annotations

PERMISSIVE_SPDX = frozenset(
    {
        "MIT",
        "MIT-0",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "ISC",
        "Unlicense",
        "0BSD",
        "CC0-1.0",
        "Zlib",
        "BSL-1.0",
        "Python-2.0",
    }
)

_ALIASES = {
    "mit": "MIT",
    "mit license": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd 2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "unlicense": "Unlicense",
    "0bsd": "0BSD",
    "cc0-1.0": "CC0-1.0",
    "zlib": "Zlib",
}


def normalize_license(spdx: str | None) -> str:
    if not spdx:
        return "NONE"
    raw = spdx.strip()
    if raw in PERMISSIVE_SPDX:
        return raw
    low = raw.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if low in ("noassertion", "other", "none", ""):
        return "UNKNOWN"
    return raw


def check_license(spdx: str | None) -> tuple[str, str, str]:
    """Return (decision, normalized_spdx, reason) where decision is 'allow' or 'skip'."""
    norm = normalize_license(spdx)
    if norm in PERMISSIVE_SPDX:
        return ("allow", norm, f"Permissive license ({norm}) approved for import with creator credit.")
    if norm in ("NONE", "UNKNOWN"):
        return ("skip", norm, "No recognized permissive SPDX license found; skipped.")
    return ("skip", norm, f"Non-permissive or copyleft license ({norm}); skipped.")
