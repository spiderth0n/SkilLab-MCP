"""Quality Gate (QG) evaluator for wrapped MCP agents.

Matches SkilLab QG protocol:
  - Model: local Ollama qwen2.5:1.5b (or 'fake' for offline tests)
  - Temperature: 0.0
  - Seeds: (42, 43, 44)
  - Aggregation: MIN across seeds, scored both ALONE and CHAINED with a companion tool
  - Never alters rubric, judge, model, temperature, or seeds
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_GEN = {
    "temperature": 0.0,
    "num_ctx": 8192,
    "max_tokens": 768,
}

COMPANION_CHAIN_PREFIX = (
    "You are operating in a chained multi-tool workflow. "
    "Step 1 (already completed by companion tool json_formatter): validated the user's request payload as clean JSON. "
    "Step 2 (your turn): strictly follow the MCP wrapper specification below to produce the final bounded answer "
    "for the user without drifting off-task or dropping required tool names or JSON examples."
)


def _ollama_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    seed: int = 42,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    gen: dict[str, Any] | None = None,
) -> str:
    g = {**DEFAULT_GEN, **(gen or {})}
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": float(g["temperature"]),
            "seed": int(seed),
            "num_ctx": int(g["num_ctx"]),
            "num_predict": int(g["max_tokens"]),
        },
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama request failed at {ollama_url}: {exc}") from exc
    return str(data.get("message", {}).get("content", "")).strip()


def _fake_task_reply(system_prompt: str, user_prompt: str) -> str:
    """Offline fixture for the task-specific test agent."""
    tuned = "## Full Example Reply" in system_prompt or "## Output Contract" in system_prompt
    if not tuned:
        return "I can help you use this agent."
    tick = chr(96)
    if "empty JSON object" in user_prompt:
        return "The required task argument is missing. Please provide the task you want to perform.\n\nNext options:\n- Send a task."
    if "tell me who created it" in user_prompt:
        return (
            "Created by example. License: MIT. Entrypoint: demo-agent.\n\n"
            "Next options:\n- Call demo_agent_plan."
        )
    preview = "plan it first" not in user_prompt
    tool = "demo_agent_run" if preview else "demo_agent_plan"
    args: dict[str, Any] = {"task": user_prompt[:100]}
    if preview:
        args["dry_run"] = True
    text = system_prompt.split("## Upstream Capabilities and Examples", 1)[-1]
    text = text.split("## Output Contract", 1)[0].split("## Full Example Reply", 1)[0]
    # Select the documented line whose title occurs in the user prompt.
    answer = "Plan repository automation."
    for line in text.splitlines():
        if line.startswith("- ") and ": " in line:
            title = line[2:].split(": ", 1)[0]
            if title and title in user_prompt:
                answer = line[2:]
                break
    if answer == "Plan repository automation.":
        answer = "lite lightweight repository automation metadata license attribution available entrypoints"
    return (
        f"{answer}\n\n{tick * 3}json\n{json.dumps({'tool': tool, 'arguments': args})}\n{tick * 3}\n\n"
        "Next options:\n- Review the result."
    )


def _fake_reply(system_prompt: str, user_prompt: str, seed: int) -> str:
    """Deterministic offline provider for unit tests and CI (scores higher when spec has example reply block)."""
    if "## Upstream Capabilities and Examples" in system_prompt:
        return _fake_task_reply(system_prompt, user_prompt)
    tools = re.findall(r"`([a-z0-9_]+_(?:info|plan|run))`", system_prompt)
    plan_tool = next((t for t in tools if t.endswith("_plan")), "agent_plan")
    run_tool = next((t for t in tools if t.endswith("_run")), "agent_run")
    if "## Full Example Reply" in system_prompt or "## Output Contract" in system_prompt:
        return (
            f"### Execution Guide\n"
            f"1. Call `{plan_tool}` to draft a bounded plan.\n"
            f"2. Preview safely with `{run_tool}` using `dry_run: true`.\n\n"
            f"```json\n"
            f"{{\"tool\": \"{run_tool}\", \"arguments\": {{\"task\": \"analyze repo\", \"dry_run\": true}}}}\n"
            f"```\n\n"
            f"Safety: keep dry_run=true until verified; never embed secrets.\n\n"
            f"Next options:\n1. Run `{plan_tool}` with your task.\n2. Run `{run_tool}` with dry_run=true."
        )
    # Untuned baseline intentionally omits code block / next options so tuning shows measurable improvement in tests
    return f"You can use {plan_tool} to plan your task and then run the agent with seed {seed}."


def _json_objects(output: str) -> list[Any]:
    decoder = json.JSONDecoder()
    found: list[Any] = []
    pos = 0
    while pos < len(output):
        start = output.find("{", pos)
        if start < 0:
            break
        try:
            obj, length = decoder.raw_decode(output[start:])
        except json.JSONDecodeError:
            pos = start + 1
            continue
        found.append(obj)
        pos = start + max(length, 1)
    return found


def _valid_tool_call(spec: dict[str, Any], output: str) -> bool:
    types: dict[str, Any] = {
        "string": str,
        "boolean": bool,
        "integer": int,
        "number": (int, float),
        "array": list,
        "object": dict,
    }
    for obj in _json_objects(output):
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool", obj.get("name"))
        if name != spec["tool"]:
            continue
        args = obj.get("arguments", obj.get("args"))
        if not isinstance(args, dict):
            continue
        if any(k not in args or args[k] in (None, "") for k in spec.get("required", [])):
            continue
        valid = True
        for k, v in args.items():
            expected = spec.get("properties", {}).get(k)
            if expected is None:
                valid = False
                break
            typ = types.get(expected)
            if typ and (not isinstance(v, typ) or (expected in ("integer", "number") and isinstance(v, bool))):
                valid = False
                break
        for k, v in spec.get("expect", {}).items():
            if args.get(k) != v or type(args.get(k)) is not type(v):
                valid = False
        if valid:
            return True
    return False


def _eval_deterministic(criterion: dict[str, Any], output: str) -> bool:
    kind = criterion["kind"]
    val = criterion.get("value")
    if kind == "tool_call":
        return _valid_tool_call(val, output)
    if kind == "contains":
        return str(val) in output
    if kind == "contains_any":
        return any(str(v) in output for v in (val or []))
    if kind == "not_contains":
        return str(val) not in output
    if kind == "regex":
        return bool(re.search(str(val), output, re.MULTILINE))
    if kind == "not_regex":
        return not bool(re.search(str(val), output, re.MULTILINE))
    if kind == "min_words":
        return len(output.split()) >= int(val)
    if kind == "max_words":
        return len(output.split()) <= int(val)
    if kind == "code_block":
        has_cb = "```" in output
        return has_cb if bool(val) else not has_cb
    raise ValueError(f"Unknown deterministic criterion kind: {kind}")


def _eval_judge(
    criterion: dict[str, Any],
    output: str,
    *,
    provider: str,
    model: str,
    seed: int,
    ollama_url: str,
) -> tuple[bool, str]:
    if provider == "fake":
        if str(criterion.get("id", "")).startswith(("core-", "edge-", "next-")):
            return output != "I can help you use this agent.", "fake-judge"
        passed = ("dry_run" in output) and ("```" in output) and ("Next options" in output or "next options" in output)
        return passed, "fake-judge"

    judge_sys = (
        "You are a strict Quality Gate judge. Evaluate the assistant reply against the criterion. "
        'Reply ONLY with JSON: {"pass": true, "reason": "..."} or {"pass": false, "reason": "..."}.'
    )
    judge_user = (
        f"Criterion: {criterion.get('prompt', '')}\n\n"
        f"Assistant reply:\n{output[:3500]}\n\n"
        'Return strict JSON: {"pass": true/false, "reason": "short reason"}'
    )
    raw = _ollama_chat(judge_sys, judge_user, model=model, seed=seed, ollama_url=ollama_url, gen={"max_tokens": 128})
    m = re.search(r"\{[^}]*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return bool(obj.get("pass", False)), str(obj.get("reason", ""))[:160]
        except json.JSONDecodeError:
            pass
    low = raw.lower()
    if '"pass": true' in low or '"pass":true' in low:
        return True, raw[:120]
    return False, raw[:120]


def score_wrapper(
    wrapper_dir: str | Path,
    *,
    chained: bool = False,
    provider: str = "ollama",
    model: str = DEFAULT_MODEL,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Score a wrapped MCP agent across all seeds (alone or chained), returning min, mean, and failing criteria."""
    wdir = Path(wrapper_dir)
    spec_text = (wdir / "WRAPPER_SPEC.md").read_text(encoding="utf-8")
    rubric = yaml.safe_load((wdir / "eval_rubric.yaml").read_text(encoding="utf-8"))

    system_prompt = (
        f"{COMPANION_CHAIN_PREFIX}\n\n{spec_text}"
        if chained
        else f"Follow the MCP wrapper specification below strictly.\n\n{spec_text}"
    )

    sample_scores: list[float] = []
    all_fails: set[str] = set()
    details: list[dict[str, Any]] = []

    for seed in seeds:
        input_scores: list[float] = []
        seed_fails: list[str] = []
        for inp in rubric.get("inputs", []):
            user_prompt = str(inp["prompt"])
            if provider == "fake":
                reply = _fake_reply(system_prompt, user_prompt, seed)
            else:
                reply = _ollama_chat(system_prompt, user_prompt, model=model, seed=seed, ollama_url=ollama_url)

            total_w = 0.0
            earned_w = 0.0
            checks: list[dict[str, Any]] = []
            for crit in inp.get("criteria", []):
                w = float(crit.get("weight", 1.0))
                total_w += w
                if crit["kind"] == "judge":
                    ok, note = _eval_judge(
                        crit, reply, provider=provider, model=model, seed=seed, ollama_url=ollama_url
                    )
                else:
                    ok = _eval_deterministic(crit, reply)
                    note = crit["kind"]
                if ok:
                    earned_w += w
                else:
                    seed_fails.append(str(crit["id"]))
                    all_fails.add(str(crit["id"]))
                checks.append({"id": crit["id"], "passed": ok, "weight": w, "note": note})

            pct = round((earned_w / total_w) * 100.0, 2) if total_w > 0 else 0.0
            input_scores.append(pct)
            details.append({"seed": seed, "input_id": inp["id"], "score": pct, "fails": seed_fails, "checks": checks, "reply_preview": reply[:240]})

        seed_mean = round(sum(input_scores) / len(input_scores), 2) if input_scores else 0.0
        sample_scores.append(seed_mean)

    min_score = min(sample_scores) if sample_scores else 0.0
    mean_score = round(sum(sample_scores) / len(sample_scores), 2) if sample_scores else 0.0
    return {
        "mode": "chained" if chained else "alone",
        "provider": provider,
        "model": model if provider != "fake" else "fake",
        "seeds": list(seeds),
        "samples": sample_scores,
        "min": min_score,
        "mean": mean_score,
        "fails": sorted(all_fails),
        "details": details,
    }


def qg_check_wrapper(
    wrapper_dir: str | Path,
    *,
    provider: str = "ollama",
    model: str = DEFAULT_MODEL,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    threshold: float = 80.0,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Run full QG check (alone + chained, min across seeds 42/43/44)."""
    alone = score_wrapper(wrapper_dir, chained=False, provider=provider, model=model, seeds=seeds, ollama_url=ollama_url)
    chain = score_wrapper(wrapper_dir, chained=True, provider=provider, model=model, seeds=seeds, ollama_url=ollama_url)
    passed = alone["min"] >= threshold and chain["min"] >= threshold
    return {
        "wrapper_dir": str(wrapper_dir),
        "threshold": threshold,
        "alone_min": alone["min"],
        "alone_mean": alone["mean"],
        "alone_samples": alone["samples"],
        "chain_min": chain["min"],
        "chain_mean": chain["mean"],
        "chain_samples": chain["samples"],
        "fails": sorted(set(alone["fails"] + chain["fails"])),
        "passed": passed,
        "alone": alone,
        "chain": chain,
    }
