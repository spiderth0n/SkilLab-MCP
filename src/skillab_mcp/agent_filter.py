"""Classify whether a repository is itself a deployable, task-running agent."""

from __future__ import annotations

import json
import re
import tomllib
from typing import Any

from .cases import clean


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


BENCHMARK = _rx(
    r"\b(?:a|an|the|our|new|open[- ]source|comprehensive|unified)?\s*"
    r"(?:benchmark(?:ing)?(?:\s+suite|\s+framework)?|leaderboard)\b"
    r"|\bmeasur(?:e|es|ing)\s+(?:how|the ability|whether|agent)"
    r"|\b(?:framework|harness|platform|tool|suite)\s+for\s+(?:evaluating|benchmarking|testing)\b"
    r"|\bevaluation\s+(?:framework|harness|suite)\b"
    r"|\bevaluat(?:e|es|ing)\s+(?:the\s+)?(?:(?:coding|cli|ai|llm|autonomous)\s+)*agents\b"
)
DATASET = _rx(
    r"\b(?:is|are|provides?|introduc\w*|presents?|release\w*)\b.{0,60}\b(?:data\s*sets?|corpus|corpora)\b"
    r"|\b(?:open[- ]source|curated|large[- ]scale|training|evaluation)\s+(?:data\s*set|corpus)\b"
    r"|^\s*(?:a\s+|an\s+)?(?:data\s*set|corpus)\b"
)
SKILLS = _rx(
    r"\b(?:agent|claude|codex|cursor|reusable)\s+(?:skills?|skill)\b"
    r"|^\s*(?:a\s+|an\s+)?(?:skill|skills)\b"
    r"|\b(?:collection|library|set|repository|catalogue|catalog|curated list)\s+of\s+"
    r"(?:\w+\s+){0,3}(?:skills|prompts|instructions|agents|tools|resources)\b"
    r"|\b(?:skills?|prompts?|prompt)\s+(?:collection|library|pack|marketplace)\b"
    r"|\bawesome\s+(?:list|collection)\b|\bcustom\s+skins\b"
)
LIBRARY = _rx(
    r"\b(?:library|framework|sdk|toolkit)\s+(?:for|to)\s+(?:easily\s+)?(?:building|creating|developing|constructing|writing)\b"
    r"|\b(?:agent|agents|agentic|multi-agent)\s+(?:sdk|library|framework)\b"
    r"|^\s*(?:a\s+|an\s+)?(?:lightweight\s+)?(?:python\s+|typescript\s+)?(?:library|sdk|toolkit)\b"
)

INSTALL = _rx(
    r"(?:^|[\s>])(?:python3?\s+-m\s+pip\s+install|pipx?\s+install|pip3\s+install|uv\s+(?:tool\s+install|pip\s+install|sync|add|run)|"
    r"npm\s+(?:install|i|ci)|pnpm\s+(?:install|add|i)|yarn\s+(?:install|add|global)|bun\s+(?:install|add)|"
    r"cargo\s+(?:install|build)|go\s+install|brew\s+install|docker\s+(?:run|pull|build|compose)|"
    r"docker-compose\s+up|poetry\s+install|conda\s+install|git\s+clone)\b"
)
AGENT_SIGNAL = _rx(
    r"\b(?:ai|autonomous|coding|research|web|browser|terminal|cli|personal|computer[- ]use|general[- ]purpose|"
    r"software|llm|deep[- ]research)[- ](?:agents?|assistants?)\b"
    r"|\bagentic\b|\bagents?\b|\bpair\s+program|\bautonomous(?:ly)?\b"
)
LOOP = _rx(
    r"\bagent(?:ic)?\s+loop\b|\bloop\b|\biterat(?:e|es|ive|ively)\b|\bautonomous(?:ly)?\b|\breact\b|"
    r"\bmulti[- ]step\b|\bstep[- ]by[- ]step\b|\bplans?\s+and\s+(?:executes?|acts?)\b|"
    r"\b(?:plan|plans|planning)\b.{0,80}\b(?:execute|executes|executing|act|acts)\b|"
    r"\breason(?:s|ing)?\b.{0,60}\b(?:act|acts|tools?|actions?)\b|"
    r"\b(?:ask|tell|give|instruct)\s+(?:it|the agent|[a-z0-9_-]+)\b.{0,100}\b(?:will|can|to)\b|"
    r"\b(?:edits?|modif(?:y|ies)|writes?|generates?|fixes|fix)\b.{0,60}\b(?:code|files?)\b.{0,100}\b(?:commit|test|run|execute)"
    r"|\b(?:use|uses|using)\s+(?:its\s+)?tools\b|\btool[- ]calling\b|\bcalls?\s+tools\b|"
    r"\bexecutes?\s+(?:shell\s+)?(?:commands?|code|tasks?)\b"
)
TASK = _rx(r"\b(?:tasks?|prompts?|requests?|instructions?|questions?|goals?|messages?|queries|query|natural language|ask)\b")
ACTION = _rx(
    r"\btools?\b|\bactions?\b|\btool[- ]calling\b|\bweb\s+search|\bsearch(?:es)?\s+the\s+web\b|"
    r"\bbrows(?:e|es|er|ing)\b|\bshell\s+commands?\b|\bexecute[sd]?\s+(?:code|commands?)\b|"
    r"\b(?:edit|edits|modify|modifies|write|writes|read|reads)\b.{0,30}\b(?:files?|code)\b|"
    r"\bcommit(?:s)?\b|\bsandbox(?:es|ed)?\b"
)


def _intro(readme: str) -> list[str]:
    text = re.sub(r"<!--.*?-->", "", readme or "", flags=re.DOTALL)
    text = re.sub(r"(?ms)^\s*(" + chr(96) * 3 + r"|~~~).*?^\s*\1[^\n]*$", "", text)
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        if re.match(r"\s*#{1,6}\s", block):
            block = "\n".join(line for line in block.splitlines() if not re.match(r"\s*#{1,6}\s", line))
        c = clean(block)
        if len(c.split()) >= 5:
            paragraphs.append(c)
        if len(paragraphs) >= 2:
            break
    return paragraphs


def declared_entrypoints(pyproject: str, package_json: str = "") -> list[str]:
    out: list[str] = []
    if pyproject:
        try:
            p = tomllib.loads(pyproject)
        except tomllib.TOMLDecodeError:
            p = {}
        project = p.get("project", {}) or {}
        for key in ("scripts", "gui-scripts"):
            for name, value in (project.get(key, {}) or {}).items():
                if isinstance(value, str):
                    out.append(f"{name} -> {value}")
        poetry = (p.get("tool", {}) or {}).get("poetry", {}) or {}
        for name, value in (poetry.get("scripts", {}) or {}).items():
            if isinstance(value, str):
                out.append(f"{name} -> {value}")
    if package_json:
        try:
            p = json.loads(package_json)
        except json.JSONDecodeError:
            p = {}
        bins = p.get("bin") if isinstance(p, dict) else None
        if isinstance(bins, str):
            out.append(f"{p.get('name', 'cli')} -> {bins}")
        elif isinstance(bins, dict):
            out.extend(f"{name} -> {value}" for name, value in bins.items())
    return list(dict.fromkeys(out))


def classify_agent(
    *,
    full_name: str,
    description: str = "",
    readme: str = "",
    files: list[str] | None = None,
    pyproject: str = "",
    package_json: str = "",
    topics: list[str] | None = None,
) -> dict[str, Any]:
    files = list(files or [])
    topics = [t.lower() for t in (topics or [])]
    name = full_name.split("/")[-1].lower()
    intros = _intro(readme)
    primary = [description or "", *intros]
    text = "\n".join([description or "", readme or "", pyproject or ""])
    reasons: list[str] = []
    category = ""

    # The project's self-description determines its category; incidental mentions later in the README do not.
    for chunk in primary:
        head = " ".join(re.split(r"(?<=[.!?])\s+", chunk)[:2])
        # An actual agent may say that it can work with datasets or run benchmarks.
        self_agent = re.search(
            r"\b(?:is|are)\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,3}(?:agent|assistant)\b"
            r"|^\s*(?:a|an|the)?\s*(?:[\w-]+\s+){0,2}(?:agent|assistant)\s+(?:that|for|which|to)\b",
            head,
            re.IGNORECASE,
        )
        if SKILLS.search(head):
            category = "skill_or_prompt_collection"
        elif BENCHMARK.search(head) and not (
            self_agent and not re.search(r"\b(?:is|are)\s+(?:a|an)\s+benchmark", head, re.IGNORECASE)
        ):
            category = "benchmark"
        elif DATASET.search(head) and not self_agent:
            category = "dataset"
        elif LIBRARY.search(head):
            category = "library"
        if category:
            reasons.append(f"Project describes itself as {category.replace('_', ' ')}: {head[:220]}")
            break

    if not category:
        if re.search(r"(?:^|[-_])(?:skills?|prompts?|skins?)(?:$|[-_])|^awesome[-_]", name):
            category = "skill_or_prompt_collection"
        elif re.search(r"(?:^|[-_])(?:benchmarks?|bench|leaderboard)$", name) or full_name.split("/")[-1].endswith("Bench"):
            category = "benchmark"
        elif re.search(r"(?:^|[-_])(?:datasets?|corpus)$", name):
            category = "dataset"
        elif any(t in topics for t in ("awesome-list",)) :
            category = "skill_or_prompt_collection"
        if category:
            reasons.append(f"Repository name or topics identify it as {category.replace('_', ' ')}.")

    entries = declared_entrypoints(pyproject, package_json)
    for f in files:
        if "/" not in f and f in ("cli.py", "main.py", "agent.py", "app.py", "server.py", "__main__.py", "run.py"):
            entries.append(f)
        elif re.fullmatch(r"(?:src/)?[\w-]+/__main__\.py", f):
            module = f.removeprefix("src/").removesuffix("/__main__.py").replace("/", ".")
            entries.append(f"python -m {module}")
    documented = re.findall(
        r"(?m)^\s*(?:\$\s*)?((?:python3?\s+(?:-m\s+)?[\w./-]+|uvicorn\s+[\w.:]+|node\s+[\w./-]+|"
        r"docker\s+(?:run|compose\s+up)|cargo\s+run|go\s+run)\b[^\n]*)",
        readme or "",
    )
    documented = [
        d for d in documented
        if not re.match(r"(?:python3?\s+-m\s+(?:pip|venv|ensurepip)|docker\s+(?:run\s+--help))\b", d, re.IGNORECASE)
    ]
    entries = list(dict.fromkeys([*entries, *[d.strip()[:120] for d in documented]]))

    root = {f.lower() for f in files if "/" not in f}
    packages = sorted(
        root
        & {
            "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "package.json", "cargo.toml",
            "dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yaml", "go.mod", "pipfile",
        }
    )
    install_doc = INSTALL.search(readme or "")
    explicit_agent = any(
        re.search(
            r"\b(?:coding|autonomous|ai|research|browser|web|personal|terminal)\s+agent\b"
            r"|\bagent\s+that\b",
            p,
            re.IGNORECASE,
        )
        and not re.search(r"\bagents\b.*\b(?:evaluat|benchmark)|\bfor\s+(?:cli\s+)?agents\b", p, re.IGNORECASE)
        for p in primary
    )
    checks = {
        "runnable_entrypoint": bool(entries),
        "takes_tasks": bool(TASK.search(text)),
        "tools_or_actions": bool(ACTION.search(text)),
        "install_path": bool(packages or (install_doc and not re.search(r"^\s*git\s+clone", install_doc.group(0), re.IGNORECASE))),
        "agent_loop": bool((AGENT_SIGNAL.search(text) and LOOP.search(text)) or (explicit_agent and ACTION.search(text))),
    }

    # A framework/library can still qualify if it separately documents its own runnable agent loop.
    if category == "library":
        explicit_loop = re.search(r"\b(?:agent(?:ic)?\s+loop|react\s+loop|autonomous\s+agent)\b", readme or "", re.IGNORECASE)
        if explicit_loop and declared_entrypoints(pyproject, package_json):
            category = ""
            reasons = []

    for key, ok in checks.items():
        if not ok:
            reasons.append(f"Missing evidence of {key.replace('_', ' ')}.")
    accepted = not category and all(checks.values())
    if not category and not accepted:
        category = "not_deployable_agent"
    return {
        "accepted": accepted,
        "category": "agent" if accepted else category,
        "reasons": reasons if not accepted else ["Deployable agent with a runnable entrypoint, tasks, actions and an install path."],
        "checks": checks,
        "entrypoints": entries[:10],
    }
