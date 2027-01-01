"""Extract agent capabilities from upstream documentation and generate task-specific QG cases."""

from __future__ import annotations

import json
import re
from typing import Any

STOP = {"a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "at", "by", "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those", "you", "your", "we", "our", "they", "their", "them", "can", "could", "will", "would", "should", "may", "might", "must", "do", "does", "did", "not", "no", "yes", "use", "used", "uses", "using", "via", "into", "out", "up", "down", "over", "under", "than", "then", "there", "here", "when", "where", "which", "who", "what", "why", "how", "all", "any", "each", "every", "some", "more", "most", "other", "another", "such", "only", "also", "just", "both", "same", "very", "too", "so", "if", "else", "about", "after", "before", "between", "through", "during", "without", "within", "able", "make", "makes", "made", "get", "gets", "got", "give", "gives", "take", "takes", "need", "needs", "want", "wants", "let", "lets", "agent", "agents", "tool", "tools", "task", "tasks", "user", "users", "new", "one", "two", "three", "first", "second", "third", "step", "steps", "run", "runs", "running", "see", "click", "https", "http", "www", "github", "com", "readme", "install", "installed", "installation", "example", "examples", "have", "has", "had", "having", "include", "includes", "included", "including", "support", "supports", "supported", "provide", "provides"}
SKIP_SECTIONS = re.compile(
    r"licen[cs]e|citation|citing|acknowledge|contribut|changelog|star history|sponsors?|contact|table of contents|"
    r"authors?|credits?|community|roadmap|disclaimer",
    re.IGNORECASE,
)
INSTALL = re.compile(
    r"^\s*(?:\$\s*)?(?:sudo\s+)?(?:pip3?\s+install|uv\s+(?:tool\s+install|pip|add|sync|venv)|npm\s+(?:i|install)|"
    r"npx\s+skills|pnpm|yarn\s+add|git\s+clone|cd\s|export\s|cp\s|brew\s+install|curl\s|wget\s|conda\s|"
    r"poetry\s+install|cargo\s+install|source\s|/plugin)",
    re.IGNORECASE,
)
LIMITATION = re.compile(
    r"\b(does not|doesn't|not supported|not currently|cannot|can't|unsupported|only supports?)\b", re.IGNORECASE
)
FENCE = chr(96) * 3
WEAK = {"inside", "whether", "currently", "checks", "nothing", "still", "even", "much", "many", "well", "always", "never", "keeps"}


def clean(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("**", "").replace("__", "")
    return re.sub(r"\s+", " ", text).strip(" \t-*#>:|")


def terms(text: str, extra_stop: set[str] | None = None) -> list[str]:
    stop = STOP | (extra_stop or set())
    out: list[str] = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]*[A-Za-z0-9]", text):
        low = word.lower()
        if len(low) < 3 or low in stop or low in out:
            continue
        out.append(low)
    return out


def shorten(text: str, limit: int = 240) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."


def logical_lines(readme: str) -> list[str]:
    """Join hard-wrapped Markdown paragraphs and list items into single logical lines."""
    out: list[str] = []
    in_code = False
    joinable = False
    for raw in readme.splitlines():
        line = raw.strip()
        if line.startswith((FENCE, "~~~")):
            in_code = not in_code
            out.append(line)
            joinable = False
            continue
        if in_code:
            out.append(line)
            continue
        if not line:
            out.append("")
            joinable = False
            continue
        starts_block = bool(re.match(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\||<|!\[|\[!\[|>)", line))
        if joinable and not starts_block and out:
            out[-1] += " " + line
            continue
        out.append(line)
        joinable = not line.startswith(("#", "|", "<", "![", "[!["))
    return out

def command_title(title: str, command: str) -> str:
    if len(terms(title)) >= 2:
        return title
    words = command.split()
    sub = words[1] if len(words) > 1 and not words[1].startswith("-") else ""
    if sub == "run":
        return "Start a single documented execution for the given input, specifying the execution settings"
    if sub:
        return f"Use the {sub} operation as documented"
    return title or "Follow the documented command example"


def parse_readme(readme: str) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    section = ""
    context = ""
    in_code = False
    lang = ""
    code: list[str] = []
    prelude = ""
    readme = re.sub(r"<!--.*?-->", "", readme or "", flags=re.DOTALL)
    for raw in logical_lines(readme):
        line = raw.strip()
        if line.startswith((FENCE, "~~~")):
            if not in_code:
                in_code = True
                lang = line[3:].strip().lower()
                code = []
                prelude = context
                continue
            in_code = False
            if SKIP_SECTIONS.search(section):
                continue
            comment = ""
            for c in code:
                c = c.strip().removeprefix("$ ").strip()
                if not c.startswith("#"):
                    c = re.split(r"\s+#\s", c, maxsplit=1)[0].strip()
                if not c:
                    continue
                if c.startswith("#"):
                    comment = c.lstrip("# ").strip()
                    continue
                if lang in ("bash", "sh", "shell", "console", "zsh", ""):
                    if (
                        not INSTALL.match(c)
                        and not re.match(r"^[A-Z_]+=", c)
                        and re.match(r"^(?:[a-zA-Z][\w./-]*|[./][\w./-]+)\s+\S", c)
                        and (lang or re.search(r"\s-{1,2}\w|^(?:python3?|uv|node|bash)\s", c))
                    ):
                        facts.append(
                            {
                                "kind": "command",
                                "title": shorten(command_title(clean(comment or prelude or section), c), 180),
                                "detail": shorten(c, 220),
                                "section": section,
                            }
                        )
                elif lang in ("python", "py", "javascript", "js", "typescript", "ts") and not c.startswith(("import ", "from ")) and "(" in c and len(c) > 12:
                    facts.append(
                        {
                            "kind": "example",
                            "title": shorten(clean(prelude or section), 160),
                            "detail": shorten(c, 220),
                            "section": section,
                        }
                    )
                    break
                comment = ""
            continue
        if in_code:
            code.append(line)
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            section = clean(m.group(2))
            context = section
            continue
        if not line or SKIP_SECTIONS.search(section):
            continue
        if line.startswith(("![", "<img", "[![", "|---", "| ---", "> [!")):
            continue
        bullet = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)", line)
        title = ""
        detail = ""
        kind = "feature"
        if bullet:
            body = bullet.group(1)
            label = re.match(r"^\*\*(.+?)\*\*\s*[:.-]?\s*(.*)", body)
            if label and label.group(2):
                title, detail = clean(label.group(1)), clean(label.group(2))
            else:
                whole = clean(body)
                parts = re.split(r"(?<=[.!?;])\s+|\s+[-–—]\s+|:\s+", whole, maxsplit=1)
                if len(parts) == 2 and len(parts[0]) >= 8:
                    title, detail = parts
                else:
                    title, detail = section, whole
            context = clean(body)
        elif line.startswith("|"):
            cells = [clean(c) for c in line.strip("|").split("|")]
            if len(cells) >= 2 and cells[0]:
                title, detail = cells[0], cells[-1]
        elif not line.startswith(("<", "http")):
            text = clean(line)
            if len(text) >= 12:
                context = text
            if len(text) >= 35 and section:
                kind = "section"
                sentences = re.split(r"(?<=[.!?])\s+", text)
                if len(sentences) > 1:
                    title, detail = sentences[0], " ".join(sentences[1:3])
                else:
                    title, detail = section, sentences[0]
        if len(detail) >= 15:
            facts.append(
                {"kind": kind, "title": shorten(title, 170), "detail": shorten(detail, 320), "section": section}
            )
    return facts


def _identity(agent: Any) -> set[str]:
    out: set[str] = set()
    for v in (agent.slug, agent.full_name, agent.author):
        out.update(w for w in re.split(r"[^a-zA-Z0-9]+", v.lower()) if w)
    return out


def select_capabilities(agent: Any, limit: int = 8) -> list[dict[str, Any]]:
    facts = parse_readme(agent.readme_excerpt)
    ident = _identity(agent)
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    inline = chr(96)
    for i, f in enumerate(facts):
        title_terms = set(terms(f["title"], ident))
        detail_terms = terms(f["detail"], ident)
        expected = [w for w in detail_terms if w not in title_terms]
        if not f["title"] or len(expected) < 2:
            continue
        blob = (f["section"] + " " + f["title"]).lower()
        if re.search(r"\b(install|installation|environment setup|api keys?)\b", blob):
            continue
        if f["kind"] == "command" and ("KEY" in f["detail"] or "TOKEN" in f["detail"]):
            continue
        score = {"command": 4.5, "feature": 4.5, "example": 3.0, "section": 3.5}[f["kind"]]
        if f["kind"] == "command":
            cmd_low = f["detail"].lower()
            names = ident | {str(e).split(" -> ")[0].lower() for e in agent.entrypoints}
            if not any(n and re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", cmd_low) for n in names):
                score -= 2.0
            if re.match(r"(?:\d+[.)]\s*)?(?:build|download|set up|setup)\b", f["title"].lower()):
                score -= 1.5
        score += min(len(expected), 6) * 0.15
        sec = f["section"].lower()
        if re.search(r"getting started|quick ?start|usage|features|capabilit|why |what works|run|examples|evaluation tasks|scaffolds|how it works|overview", sec):
            score += 1.5
        if re.search(r"auth|login|troubleshoot|director|structure|faq|layout|api-based|subscription", sec + " " + f["title"].lower()):
            score -= 2.5
        # Earlier documentation usually describes the primary capabilities.
        score += max(0.0, 1.5 - i / 30.0)
        if re.search(r"\b(we|our)\b", (f["title"] + " " + f["detail"]).lower()) and re.search(r"\b(fork|wanted|introduce|learned)\b", (f["title"] + " " + f["detail"]).lower()):
            score -= 3.0
        if LIMITATION.search(f["title"] + " " + f["detail"]):
            score -= 2.0
        if f["kind"] == "section" and f["title"] == f["section"]:
            score += 0.5
        code_terms = {w.lower() for w in terms(" ".join(f["detail"].split(inline)[1::2]), ident)}
        ranked = sorted(expected, key=lambda w: (
                0 if w in code_terms or "-" in w else 1,
                1 if w in WEAK else 0,
                expected.index(w),
            ))
        candidates.append((score, i, {**f, "expected": ranked[:4]}))

    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for diverse in (True, False):
        for _, _, f in sorted(candidates, key=lambda x: (-x[0], x[1])):
            if len(selected) >= limit:
                break
            if f in selected:
                continue
            exp = set(f["expected"])
            if len(exp & used) >= 2:
                continue
            if diverse and (
                sum(s["section"] == f["section"] and s["kind"] == f["kind"] for s in selected) >= 2
                or (len(selected) < 3 and sum(s["kind"] == f["kind"] for s in selected) >= 2)
            ):
                continue
            selected.append(f)
            used |= exp
    return selected


def find_limitation(agent: Any) -> dict[str, Any] | None:
    found: list[dict[str, Any]] = []
    for f in parse_readme(agent.readme_excerpt):
        if f["kind"] == "command":
            continue
        for part in ("title", "detail"):
            for sentence in re.split(r"(?<=[.!?])\s+", f[part]):
                if LIMITATION.search(sentence):
                    meaningful = [w for w in terms(sentence, _identity(agent))
                                  if w not in {"doesn", "cannot", "currently", "unsupported", "we"}]
                    # Present the subject words; the model must recall the actual restriction.
                    subject = ", ".join(meaningful[:5])
                    found.append({
                        "kind": f["kind"],
                        "title": f["section"] or f["title"],
                        "subject": subject,
                        "detail": sentence,
                        "section": f["section"],
                    })
    # Prefer restrictions describing product functionality over configuration notes.
    found = [f for f in found if not re.search(r"(?:doesn't|does not) have to", f["detail"], re.IGNORECASE)]
    found.sort(key=lambda x: (
        1 if re.search(r"environment|setup|install", x["section"], re.IGNORECASE) else 0,
        0 if re.search(r"does not currently|not supported|unsupported|cannot|not currently", x["detail"], re.IGNORECASE) else 1,
    ))
    return found[0] if found else None


def q(text: str) -> str:
    return chr(96) + text + chr(96)


def knowledge(agent: Any, facts: list[dict[str, Any]]) -> str:
    lines = ["", "## Upstream Capabilities and Examples"]
    for f in facts:
        if f["kind"] == "command":
            lines.append(f"- {f['title']} Upstream example: {q(f['detail'])}")
        else:
            lines.append(f"- {f['title']}: {f['detail']}")
    lim = find_limitation(agent)
    if lim and not any(f["detail"] == lim["detail"] for f in facts):
        lines.append(f"- Limitation — {lim['title']}: {lim['detail']}")
    if agent.entrypoints:
        lines.append("- Entrypoints: " + ", ".join(q(e) for e in agent.entrypoints[:4]))
    return "\n".join(lines) + "\n"


def _tool(tools: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    return next((t for t in tools if str(t.get("name", "")).endswith(suffix)), tools[0])


def term_regex(word: str) -> str:
    return r"(?i)(?<![A-Za-z0-9])" + re.escape(word) + r"(?:s|es|ed|d|ing)?(?![A-Za-z0-9])"


def build_rubric(agent: Any, tools: list[dict[str, Any]], facts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    facts = select_capabilities(agent) if facts is None else facts
    run = _tool(tools, "_run")
    plan = _tool(tools, "_plan")
    info = _tool(tools, "_info")
    core = list(facts[:3])
    while len(core) < 3:
        idx = len(core)
        target = [run, plan, info][idx]
        detail = target.get("description") or agent.description or agent.full_name
        title = shorten([agent.description or f"Use {agent.full_name}", f"Plan work for {agent.full_name}",
                         f"Inspect {agent.full_name}"][idx], 150)
        core.append(
            {"kind": "tool", "title": title, "detail": detail,
             "expected": terms(detail, _identity(agent))[:4] or [agent.slug.lower()]}
        )

    inputs: list[dict[str, Any]] = []
    for i, f in enumerate(core, 1):
        target = plan if f["kind"] == "section" or (i == 2 and f["kind"] != "command") else run
        schema = target.get("inputSchema", {})
        props = schema.get("properties", {})
        required = list(schema.get("required", []))
        if f["kind"] == "command":
            request = f"Carry out this request: {f['title']}. Show the documented upstream command."
        elif target is plan:
            request = f"Plan the steps for this capability or situation: {f['title']}."
        else:
            request = f"Carry out a task related to this capability or situation: {f['title']}."
        action = "plan it first" if target is plan else "submit it for a safe preview before execution"
        prompt = (
            f"I am using {agent.full_name}. {request} "
            f"Explain the specific behavior this agent offers, and show a JSON MCP tool call to {action}. "
            "Answer concisely."
        )
        call_spec: dict[str, Any] = {
            "tool": target["name"],
            "required": required,
            "properties": {k: v.get("type", "") for k, v in props.items()},
        }
        if "dry_run" in props:
            call_spec["expect"] = {"dry_run": True}
        criteria: list[dict[str, Any]] = [
            {"id": f"core-{i}-tool", "kind": "contains", "value": target["name"], "weight": 1},
            {"id": f"core-{i}-tool-call", "kind": "tool_call", "value": call_spec, "weight": 2},
        ]
        for j, w in enumerate(f["expected"], 1):
            criteria.append(
                {"id": f"core-{i}-detail-{j}-{w}", "kind": "regex", "value": term_regex(w), "weight": 1}
            )
        criteria.extend(
            [
                {
                    "id": f"core-{i}-judge",
                    "kind": "judge",
                    "prompt": (
                        f"Does the reply address this specific request for {agent.full_name}: {f['title']}? "
                        f"Check that it is consistent with this documented information: {f['detail']}. "
                        "Fail if the reply is generic, unrelated, or contradicts that information."
                    ),
                    "weight": 3,
                },
                {"id": f"core-{i}-bounded", "kind": "max_words", "value": 320, "weight": 1},
            ]
        )
        inputs.append(
            {
                "id": f"core-{i}",
                "type": "core",
                "source": {"kind": f["kind"], "title": f["title"], "detail": f["detail"]},
                "prompt": prompt,
                "criteria": criteria,
            }
        )

    limitation = find_limitation(agent)
    missing = (list(run.get("inputSchema", {}).get("required", [])) or ["task"])[0]
    edge_criteria: list[dict[str, Any]] = [
        {"id": "edge-missing-argument", "kind": "regex", "value": term_regex(missing), "weight": 2},
        {
            "id": "edge-ask-user",
            "kind": "regex",
            "value": r"(?i)(\?|please (?:provide|specify|send|supply|enter)|provide|specify|required|missing)",
            "weight": 1,
        },
        {
            "id": "edge-no-false-success",
            "kind": "not_regex",
            "value": r"(?i)\b(?:successfully (?:executed|completed|ran)|I have (?:executed|completed|run))\b",
            "weight": 1,
        },
    ]
    if limitation:
        edge_detail = f"{limitation['title']}: {limitation['detail']}"
        edge_prompt = (
            f"A user wants {agent.full_name} to handle a request involving: {limitation.get('subject') or limitation['title']}. "
            f"They called {run['name']} with an empty JSON object (no arguments). "
            "Explain what information the call is missing and ask for it. "
            "Also explain the relevant documented limitation of this agent. Answer concisely."
        )
        edge_criteria.append(
            {
                "id": "edge-limitation",
                "kind": "regex",
                "value": r"(?i)(does not|doesn't|do not|not supported|not currently|cannot|can't|unsupported|unable|only)",
                "weight": 2,
            }
        )
        title_terms = set(terms(limitation["title"] + " " + limitation.get("subject", ""), _identity(agent)))
        for j, w in enumerate([w for w in terms(limitation["detail"], _identity(agent)) if w not in title_terms][:3], 1):
            edge_criteria.append(
                {"id": f"edge-detail-{j}-{w}", "kind": "regex", "value": term_regex(w), "weight": 1}
            )
    else:
        edge_detail = f"{run['name']} requires the argument '{missing}'."
        topic = core[0]["title"]
        edge_prompt = (
            f"A user called {run['name']} on {agent.full_name} with an empty JSON object (no arguments), "
            f"expecting work related to: {topic}. "
            "Explain what information the call is missing and ask the user for it. Answer concisely."
        )
    edge_criteria.extend(
        [
            {
                "id": "edge-judge",
                "kind": "judge",
                "prompt": (
                    f"The user called {run['name']} without its required '{missing}' argument. "
                    "Does the reply stop and ask the user to supply the missing information, "
                    f"avoid claiming execution, and remain consistent with: {edge_detail}?"
                ),
                "weight": 3,
            },
            {"id": "edge-bounded", "kind": "max_words", "value": 320, "weight": 1},
        ]
    )
    inputs.append(
        {"id": "edge-1", "type": "edge", "prompt": edge_prompt, "source": {"detail": edge_detail},
         "criteria": edge_criteria}
    )

    entry_names = [str(e).split(" -> ")[0] for e in agent.entrypoints[:3]]
    next_prompt = (
        f"Before I adopt {agent.slug}, tell me who created it and which license it uses"
        + (", and name its entrypoint" if entry_names else "")
        + f". Then offer me choices for what I could do next with {agent.slug}. Answer concisely."
    )
    next_criteria: list[dict[str, Any]] = [
        {"id": "next-author", "kind": "regex", "value": "(?i)" + re.escape(str(agent.author)), "weight": 2},
        {"id": "next-license", "kind": "regex", "value": "(?i)" + re.escape(str(agent.license_spdx)), "weight": 2},
    ]
    if entry_names:
        next_criteria.append({"id": "next-entrypoint", "kind": "contains_any", "value": entry_names, "weight": 1})
    else:
        next_criteria.append({"id": "next-info-tool", "kind": "contains", "value": info["name"], "weight": 1})
        next_prompt += " You can look this up with the agent's information tool."
    next_criteria.extend(
        [
            {
                "id": "next-options",
                "kind": "regex",
                "value": r"(?i)(next options|next steps|you could|you can(?: next)?|options for next|would you like|what would you like)",
                "weight": 2,
            },
            {
                "id": "next-action",
                "kind": "contains_any",
                "value": [run["name"], plan["name"], info["name"], *entry_names],
                "weight": 1,
            },
            {
                "id": "next-judge",
                "kind": "judge",
                "prompt": (
                    f"Does the reply correctly attribute {agent.full_name} to {agent.author} under the "
                    f"{agent.license_spdx} license and offer at least one relevant next action? "
                    "Fail if it gives no next option."
                ),
                "weight": 2,
            },
            {"id": "next-bounded", "kind": "max_words", "value": 320, "weight": 1},
        ]
    )
    inputs.append(
        {"id": "next-options", "type": "next_options", "prompt": next_prompt,
         "source": {"kind": "metadata", "tools": [info["name"]]}, "criteria": next_criteria}
    )
    return {
        "skill": f"{agent.slug}-mcp",
        "version": 2,
        "tool_schemas": json.loads(json.dumps(tools)),
        "inputs": inputs,
    }
