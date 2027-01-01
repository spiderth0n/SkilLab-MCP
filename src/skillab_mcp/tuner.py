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


def _extract_prefix(wrapper_dir: Path) -> tuple[str, str, str]:
    manifest = json.loads((wrapper_dir / "manifest.json").read_text(encoding="utf-8"))
    slug = str(manifest["slug"])
    full_name = str(manifest["full_name"])
    prefix = re.sub(r"[^a-z0-9_]", "_", slug.lower()).strip("_") or "agent"
    return slug, prefix, full_name


def _combined_min(res: dict[str, Any]) -> float:
    return min(float(res["alone_min"]), float(res["chain_min"]))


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

    before = qg_check_wrapper(wdir, provider=provider, model=model, seeds=seeds, threshold=threshold, ollama_url=ollama_url)
    best_spec = base_spec
    best_res = before
    best_score = _combined_min(before)

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "block": "baseline",
            "alone_min": before["alone_min"],
            "chain_min": before["chain_min"],
            "combined_min": best_score,
            "fails": before["fails"],
        }
    ]

    blocks = _tuning_blocks(slug, prefix, full_name)
    applied: list[str] = []
    plateau = 0

    if best_score < target:
        for idx, (block_name, block_text) in enumerate(blocks, 1):
            candidate_spec = best_spec.rstrip() + "\n\n" + block_text.strip() + "\n"
            spec_path.write_text(candidate_spec, encoding="utf-8", newline="\n")
            res = qg_check_wrapper(
                wdir, provider=provider, model=model, seeds=seeds, threshold=threshold, ollama_url=ollama_url
            )
            cmin = _combined_min(res)
            history.append(
                {
                    "iteration": idx,
                    "block": block_name,
                    "alone_min": res["alone_min"],
                    "chain_min": res["chain_min"],
                    "combined_min": cmin,
                    "fails": res["fails"],
                }
            )
            if cmin > best_score or (cmin == best_score and res["alone_mean"] + res["chain_mean"] > best_res["alone_mean"] + best_res["chain_mean"]):
                best_spec = candidate_spec
                best_res = res
                best_score = cmin
                applied.append(block_name)
                plateau = 0
            else:
                spec_path.write_text(best_spec, encoding="utf-8", newline="\n")
                plateau += 1

            if best_score >= target:
                break
            if plateau >= max_plateau:
                break

    # Restore best spec and run double-verification if >= threshold
    spec_path.write_text(best_spec, encoding="utf-8", newline="\n")

    verified = False
    verification_runs: list[dict[str, Any]] = []
    if best_score >= threshold:
        all_ok = True
        for k in range(max(1, verify_runs)):
            vres = qg_check_wrapper(
                wdir, provider=provider, model=model, seeds=seeds, threshold=threshold, ollama_url=ollama_url
            )
            verification_runs.append(
                {
                    "run": k + 1,
                    "alone_min": vres["alone_min"],
                    "chain_min": vres["chain_min"],
                    "passed": vres["passed"],
                }
            )
            if not vres["passed"]:
                all_ok = False
                best_res = vres
                break
            best_res = vres
        verified = all_ok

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
