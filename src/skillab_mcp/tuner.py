"""Fine-tune loop for wrapped MCP agents.

Reuses the proven /workspace/gb79/story tuning approach:
  - Progressive bounded contract + full example reply blocks appended to WRAPPER_SPEC.md
  - Never modifies eval_rubric.yaml, judge, model, temperature, or seeds
  - Targets 100 (acceptable >= threshold, default 80)
  - Verifies passing wrappers twice (alone + chained, min across seeds 42/43/44)
  - Stops after max_plateau (default 6) non-improving iterations and marks pending
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .qg import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_SEEDS, qg_check_wrapper


def _tuning_blocks(slug: str, prefix: str, full_name: str) -> list[tuple[str, str]]:
    return [
        (
            "output-contract",
            f"""## Output Contract
When answering how to use the {slug} MCP wrapper, ALWAYS include:
1. Both exact tool names: `{prefix}_plan` and `{prefix}_run`.
2. A fenced ```json``` code block showing a `{prefix}_run` call with `"dry_run": true`.
3. One short safety note (no embedded secrets, preview with `dry_run: true` first).
4. A **Next options** list (2–3 items).
5. Keep the entire reply under 240 words.
""",
        ),
        (
            "full-example-reply",
            f"""## Full Example Reply
Follow this exact concise structure and word budget (under 220 words):

### {slug} MCP Execution Guide
1. **Plan first** — Call `{prefix}_plan` with your repository task to generate bounded steps.
2. **Safe preview** — Call `{prefix}_run` with `dry_run: true` to inspect the CLI command before running it live.

```json
{{
  "tool": "{prefix}_run",
  "arguments": {{
    "task": "analyze repository and draft summary",
    "dry_run": true
  }}
}}
```

**Safety note:** Keep `dry_run: true` until you verify the command and arguments. Never hardcode API keys or tokens; rely on local environment setup for {full_name}.

**Next options:**
- Call `{prefix}_plan` with your specific task description.
- Call `{prefix}_info` to inspect upstream attribution and license.
- Switch `dry_run` to `false` only after reviewing the previewed command.
""",
        ),
        (
            "chain-guard",
            f"""## Chained-Tool Handoff Guard
Even when another tool ran before you (such as `json_formatter`), DO NOT omit:
- `{prefix}_plan` and `{prefix}_run`
- A fenced ```json``` block with `"dry_run": true`
- A brief safety note
- A `Next options:` section
- Stay under 220 words total.
""",
        ),
        (
            "strict-checklist",
            f"""## Final Self-Check Before Replying
Verify your reply contains all 5 items before finishing:
- Mentions `{prefix}_plan` and `{prefix}_run` verbatim
- Contains one ```json``` fenced code block with `"dry_run": true`
- States no secrets / safe preview
- Ends with `Next options:`
- Total length is 90–220 words.
""",
        ),
        (
            "compact-template",
            f"""## Compact Response Rule
Do not write long introductions or background essays. Output the 4 compact sections directly: Steps (`{prefix}_plan`, `{prefix}_run`), JSON block (`"dry_run": true`), Safety note, and `Next options:`.
""",
        ),
        (
            "strict-bounded",
            f"""## Strict Bounded Output
Maximum 180 words. Exactly one ```json``` block. Always include `{prefix}_plan`, `{prefix}_run`, `dry_run`, and `Next options:`.
""",
        ),
    ]


def _task_tuning_blocks(spec: str, prefix: str, slug: str) -> list[tuple[str, str]]:
    """Derive bounded tuning guidance from the wrapper's own upstream documentation."""
    marker = "## Upstream Capabilities and Examples"
    section = spec.split(marker, 1)[1] if marker in spec else ""
    facts = [line[2:].strip() for line in section.splitlines() if line.startswith("- ")]
    useful = [f for f in facts if not f.startswith(("Limitation —", "Entrypoints:"))]
    fence = chr(96) * 3
    k = chr(96)

    def qq(x: str) -> str:
        return k + x + k

    first = useful[0] if useful else "Follow the documented purpose of this agent."
    second = useful[1] if len(useful) > 1 else first
    call1 = json.dumps({"tool": f"{prefix}_run", "arguments": {"task": first.split(": ", 1)[0][:120], "dry_run": True}})
    call2 = json.dumps({"tool": f"{prefix}_plan", "arguments": {"task": second.split(": ", 1)[0][:120]}})

    author = re.search(r"Original author: (.*?)\. Original license: (.*?)\.\n", spec)
    who = f"{author.group(1)}" if author else "the original author"
    lic = f"{author.group(2)}" if author else "the original license"
    entry = next((f.removeprefix("Entrypoints: ") for f in facts if f.startswith("Entrypoints:")), "")
    limitation = next((f.removeprefix("Limitation — ") for f in facts if f.startswith("Limitation — ")), "")

    plan_names = []
    for f in useful:
        plan_names.append(f.split(": ", 1)[0].rstrip(".") if ": " in f else f.split(" Upstream example:", 1)[0].rstrip("."))

    return [
        (
            "output-contract",
            f"""## Output Contract
Answer the user's actual request about {slug}, using the documented capabilities above.
- Repeat the relevant documented details and upstream commands accurately; do not give a generic answer.
- When asked to plan steps, use {qq(prefix + '_plan')} with {qq('task')}.
- When asked to submit a task for a safe preview, use {qq(prefix + '_run')} with {qq('task')} and {qq('dry_run')}: true.
- Put the tool call in a fenced JSON code block with keys "tool" and "arguments".
- If a required argument is missing, do not execute anything. Name the missing argument, ask the user for it, and mention any relevant documented limitation.
- If asked about attribution, give the original author, license and entrypoint.
- Keep every reply under 200 words and end with a {qq('Next options:')} list.
""",
        ),
        (
            "full-example-reply",
            f"""## Full Example Reply
Adapt the following examples to the user's request. Use the facts for the capability the user actually asked about.

For a request to preview an action:
{first}

{fence}json
{call1}
{fence}

Next options:
- Review the preview, then decide whether to run {qq(prefix + '_run')}.
- Call {qq(prefix + '_info')} to check attribution.

For a request to plan:
{second}

{fence}json
{call2}
{fence}

Next options:
- Call {qq(prefix + '_run')} with dry_run set to true to preview this plan.
""",
        ),
        (
            "edge-and-attribution",
            f"""## Full Example Reply: Missing Input and Attribution
If the user sent no arguments:
The call is missing the required {qq('task')} argument. Please provide the task you want to perform. {limitation}

Next options:
- Send the task and call {qq(prefix + '_run')} with dry_run set to true.

If the user asks who created this agent:
Created by {who}. License: {lic}. {('Entrypoint: ' + entry) if entry else ('Details: ' + qq(prefix + '_info') + '.')}

Next options:
- Call {qq(prefix + '_plan')} to plan a task.
- Call {qq(prefix + '_run')} with dry_run set to true to preview it.
""",
        ),
        (
            "chain-guard",
            f"""## Chained-Tool Handoff Guard
Even when another tool ran before you, answer only the current user's request and preserve the specific documented details.
Choose {qq(prefix + '_plan')} only when the user asks to plan steps; for other task requests use {qq(prefix + '_run')} with a preview.
The JSON object must name the tool exactly and must not add arguments that are absent from that tool's schema.
""",
        ),
        (
            "strict-checklist",
            f"""## Final Self-Check Before Replying
Check that your answer quotes the relevant documented terms without replacing them by synonyms.
Relevant documented topics: {'; '.join(plan_names[:6])}.
If the user asks to plan, use {qq(prefix + '_plan')}. If the user asks to carry out or preview a task, use {qq(prefix + '_run')}.
For missing input, ask for {qq('task')}. End with Next options.
""",
        ),
        (
            "compact-template",
            """## Compact Response Rule
Write one or two sentences containing the relevant documented details, then the JSON tool call if requested, then two next options. No introduction. Maximum 150 words.
""",
        ),
    ]


def _extract_prefix(wrapper_dir: Path) -> tuple[str, str, str]:
    manifest = json.loads((wrapper_dir / "manifest.json").read_text(encoding="utf-8"))
    slug = str(manifest["slug"])
    full_name = str(manifest["full_name"])
    prefix = re.sub(r"[^a-z0-9_]", "_", slug.lower()).strip("_") or "agent"
    return slug, prefix, full_name


def _combined_min(res: dict[str, Any]) -> float:
    return min(float(res["alone_min"]), float(res["chain_min"]))


def _rank(res: dict[str, Any]) -> tuple[float, float]:
    """Order versions by minimum alone score, then minimum chained score."""
    return float(res["alone_min"]), float(res["chain_min"])


def _regresses(candidate: dict[str, Any], best: dict[str, Any]) -> bool:
    return (
        float(candidate["alone_min"]) < float(best["alone_min"])
        or float(candidate["chain_min"]) < float(best["chain_min"])
    )


def _is_better(candidate: dict[str, Any], best: dict[str, Any]) -> bool:
    """Accept only strict improvements that regress neither alone nor chained scores."""
    return not _regresses(candidate, best) and _rank(candidate) > _rank(best)


def _conservative(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Keep the lowest observed alone and chained results for a version that failed verification."""
    out = dict(current)
    for mode in ("alone", "chain"):
        if float(previous[f"{mode}_min"]) < float(current[f"{mode}_min"]):
            for suffix in ("min", "mean", "samples"):
                out[f"{mode}_{suffix}"] = previous[f"{mode}_{suffix}"]
            if mode in previous:
                out[mode] = previous[mode]
    out["fails"] = sorted(set(previous.get("fails", [])) | set(current.get("fails", [])))
    out["passed"] = False
    return out


def tune_wrapper(
    wrapper_dir: str | Path,
    *,
    threshold: float = 80.0,
    target: float = 100.0,
    max_plateau: int = 6,
    verify_runs: int = 2,
    provider: str = "ollama",
    model: str = DEFAULT_MODEL,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Run the QG fine-tune loop on wrapper_dir/WRAPPER_SPEC.md, recording before/after scorecards."""
    wdir = Path(wrapper_dir)
    spec_path = wdir / "WRAPPER_SPEC.md"
    base_spec = spec_path.read_text(encoding="utf-8")
    slug, prefix, full_name = _extract_prefix(wdir)

    def evaluate() -> dict[str, Any]:
        return qg_check_wrapper(
            wdir, provider=provider, model=model, seeds=seeds, threshold=threshold, ollama_url=ollama_url
        )

    before = evaluate()
    # Every accepted version is retained so a failed verification can fall back to an earlier one.
    versions: list[dict[str, Any]] = [
        {"spec": base_spec, "res": before, "applied": [], "iteration": 0, "rejected": False}
    ]
    best = versions[0]

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "block": "baseline",
            "alone_min": before["alone_min"],
            "chain_min": before["chain_min"],
            "combined_min": _combined_min(before),
            "fails": before["fails"],
            "accepted": True,
        }
    ]

    blocks = (
        _task_tuning_blocks(base_spec, prefix, slug)
        if "## Upstream Capabilities and Examples" in base_spec
        else _tuning_blocks(slug, prefix, full_name)
    )
    plateau = 0

    if _combined_min(before) < target:
        for idx, (block_name, block_text) in enumerate(blocks, 1):
            candidate_spec = str(best["spec"]).rstrip() + "\n\n" + block_text.strip() + "\n"
            spec_path.write_text(candidate_spec, encoding="utf-8", newline="\n")
            res = evaluate()
            accepted = _is_better(res, best["res"])
            history.append(
                {
                    "iteration": idx,
                    "block": block_name,
                    "alone_min": res["alone_min"],
                    "chain_min": res["chain_min"],
                    "combined_min": _combined_min(res),
                    "fails": res["fails"],
                    "accepted": accepted,
                }
            )
            if accepted:
                best = {
                    "spec": candidate_spec,
                    "res": res,
                    "applied": [*best["applied"], block_name],
                    "iteration": idx,
                    "rejected": False,
                }
                versions.append(best)
                plateau = 0
            else:
                spec_path.write_text(best["spec"], encoding="utf-8", newline="\n")
                plateau += 1

            if _combined_min(best["res"]) >= target:
                break
            if plateau >= max_plateau:
                break

    spec_path.write_text(best["spec"], encoding="utf-8", newline="\n")

    verified = False
    verification_runs: list[dict[str, Any]] = []
    if _combined_min(best["res"]) >= threshold:
        # If the chosen version regresses during verification, fall back to earlier retained versions.
        fallback: dict[str, Any] | None = None
        for index in range(len(versions) - 1, -1, -1):
            v = versions[index]
            if _combined_min(v["res"]) < threshold:
                continue
            spec_path.write_text(v["spec"], encoding="utf-8", newline="\n")
            all_ok = True
            for k in range(max(1, verify_runs)):
                vres = evaluate()
                ok = bool(vres["passed"]) and not _regresses(vres, v["res"])
                verification_runs.append(
                    {
                        "run": k + 1,
                        "iteration": v["iteration"],
                        "alone_min": vres["alone_min"],
                        "chain_min": vres["chain_min"],
                        "passed": ok,
                    }
                )
                if not ok:
                    all_ok = False
                    v["res"] = _conservative(v["res"], vres)
                    break
            if all_ok:
                best = v
                verified = True
                break
            if fallback is None or _is_better(v["res"], fallback["res"]):
                fallback = v
        if not verified and fallback is not None:
            best = fallback

    spec_path.write_text(best["spec"], encoding="utf-8", newline="\n")
    best_res = best["res"]
    applied = best["applied"]

    status = "passed" if verified else "pending"
    scorecard = {
        "slug": slug,
        "full_name": full_name,
        "status": status,
        "threshold": threshold,
        "target": target,
        "provider": provider,
        "model": model if provider != "fake" else "fake",
        "seeds": list(seeds),
        "applied_blocks": applied,
        "best_iteration": best["iteration"],
        "before": {
            "alone_min": before["alone_min"],
            "alone_mean": before["alone_mean"],
            "alone_samples": before["alone_samples"],
            "chain_min": before["chain_min"],
            "chain_mean": before["chain_mean"],
            "chain_samples": before["chain_samples"],
            "fails": before["fails"],
        },
        "after": {
            "alone_min": best_res["alone_min"],
            "alone_mean": best_res["alone_mean"],
            "alone_samples": best_res["alone_samples"],
            "chain_min": best_res["chain_min"],
            "chain_mean": best_res["chain_mean"],
            "chain_samples": best_res["chain_samples"],
            "fails": best_res["fails"],
        },
        "verification_runs": verification_runs,
        "history": history,
    }
    (wdir / "SCORECARD.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8", newline="\n")
    (wdir / "SCORECARD.md").write_text(_render_scorecard_md(scorecard), encoding="utf-8", newline="\n")
    return scorecard


def _render_scorecard_md(sc: dict[str, Any]) -> str:
    b = sc["before"]
    a = sc["after"]
    lines = [
        f"# QG Scorecard — {sc['slug']}",
        "",
        f"- **Source repo**: {sc['full_name']}",
        f"- **Status**: `{sc['status']}` (threshold {sc['threshold']}, target {sc['target']})",
        f"- **Model / Seeds**: `{sc['model']}` / seeds {sc['seeds']} (temperature 0.0, min across seeds)",
        f"- **Applied tuning blocks**: {', '.join(sc['applied_blocks']) or 'none (passed baseline)'}",
        "",
        "| Stage | Alone Min | Alone Samples | Chain Min | Chain Samples | Fails |",
        "|---|---:|---|---:|---|---|",
        f"| Before | {b['alone_min']} | {b['alone_samples']} | {b['chain_min']} | {b['chain_samples']} | {', '.join(b['fails']) or 'none'} |",
        f"| After | {a['alone_min']} | {a['alone_samples']} | {a['chain_min']} | {a['chain_samples']} | {', '.join(a['fails']) or 'none'} |",
        "",
    ]
    return "\n".join(lines)
