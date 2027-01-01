# SkilLab-MCP

Discover open-source agents on GitHub that ship without an MCP server, security-scan and license-check them, generate standalone MCP server wrappers (stdio + HTTP), Quality-Gate (QG) check and fine-tune them in a loop (local Ollama `qwen2.5:1.5b`, temperature 0, seeds 42/43/44, min across seeds, alone and chained), verify deployment, and import passing wrappers into [SkilLab-imported](https://github.com/spiderth0n/SkilLab-imported) with full creator credit.

## Pipeline

1. **Discover** — Search public GitHub repos via `gh` for deployable Python/CLI agents without an MCP server, dedupe, filter to permissive licenses (MIT, Apache-2.0, BSD, ISC, etc.), and run a MalSkill security scan (flagging malicious repos via GitHub issues assigned to `spiderth0n`).
2. **Wrap** — Generate a cross-platform standalone MCP server (`server.py`, stdio JSON-RPC 2.0 + HTTP `/mcp`), `WRAPPER_SPEC.md`, `eval_rubric.yaml`, and `manifest.json`.
3. **QG Check** — Score the wrapped agent alone and chained using local Ollama `qwen2.5:1.5b`, temperature `0.0`, seeds `42/43/44`, taking the **minimum** across seeds. Rubric, judge, model, temperature, and seeds are never altered.
4. **Fine-tune Loop** — Iteratively refine tool descriptions, usage contracts, output bounding, and concrete bounded example replies until reaching 100 (or ≥80), verified twice. Stops after 6 plateaued iterations and marks `pending`.
5. **Deploy Check** — Launch `server.py` over stdio, verify `initialize`, `tools/list`, and a smoke `tools/call`.
6. **Import** — Write `agents/<slug>/` into `SkilLab-imported` with `ORIGINAL.md`, original `LICENSE`, improved MCP wrapper, before/after QG scorecards, and updated `CREDITS.md`.

## Interfaces (every OS, conversational with next options)

- **CLI**: `skillab-mcp discover|wrap|qg-check|tune|deploy-check|import|run|mcp|serve`
- **MCP Server**: `skillab-mcp mcp` (stdio JSON-RPC 2.0) or `skillab-mcp mcp --once discover '{"query":"python cli agent"}'`
- **HTTP API**: `skillab-mcp serve --port 8790` (`/healthz`, `/v1/discover`, `/v1/wrap`, `/v1/qg-check`, `/v1/tune`, `/v1/deploy-check`, `/v1/import`, `/mcp`)
- **Python Library**: `from skillab_mcp import pipeline`

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q

# Run CLI
skillab-mcp discover --query "python cli agent" --limit 5

# Run as MCP server (stdio)
skillab-mcp mcp

# Run HTTP API
skillab-mcp serve --port 8790
```

## License

MIT — see [LICENSE](LICENSE).

## Evaluation and filtering details

- Discovery accepts only deployable agents: a runnable CLI or server that takes tasks, uses tools or actions, has an agent loop, and can be installed. Benchmarks and evaluation harnesses, datasets, skill or prompt collections, and libraries without an agent loop are listed under `skipped_not_agent`.
- Each wrapper gets its own QG cases derived from the upstream README, tool schemas and documented examples: at least three core tasks, one edge case and one next-options check. The rubric is fixed before tuning and remains unchanged throughout the tuning loop.
- The tuner keeps a new version only when it improves the score, comparing minimum alone score first and then minimum chained score, without reducing either score. If verification regresses, it falls back to an earlier retained version.
