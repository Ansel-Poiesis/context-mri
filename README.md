# ContextMRI v3.1

**Offline LLM Agent Context MRI, KV Prompt Cache Economics, Sync/Async & LangGraph `ContextGuard` SDK, Thread-Safe Auto-Restart `mcp-proxy` Gateway, Regression `diff`, SARIF 2.1.0 Code Scanning & Zero-Dependency Local Cockpit.**

[中文文档 (README.zh-CN.md)](README.zh-CN.md) | [Architecture](docs/ARCHITECTURE.md) | [Reproducible Benchmarks](docs/BENCHMARKS.md) | [Prior Art & Research](docs/RESEARCH_AND_BENCHMARKS.md)

---

## Visual Tour (Zero-CDN Local HTML & Live Cockpit)

![ContextMRI v3.1 Interactive Surgery Workbench](docs/assets/mri-surgery-workbench.png)

| Local Live Web Cockpit (`context-mri serve`) | MCP Fleet Schema Tax & Collision Audit (`audit-mcp --html`) |
| :---: | :---: |
| ![ContextMRI Local Web Cockpit](docs/assets/local-cockpit.png) | ![ContextMRI MCP Fleet Audit](docs/assets/mcp-fleet-audit.png) |

---

## Why ContextMRI?

Long-horizon AI coding and ops agents (Claude Code, Codex CLI, Gemini CLI, LangGraph, OpenTelemetry/Langfuse pipelines, multi-MCP loops) fail in two expensive, invisible ways:

1. **Before turn 1 even starts — MCP Schema Token Tax**: Connecting 6–8 MCP servers injects **40,000–80,000+ tokens/turn** of verbose tool JSON schemas and semantically colliding descriptions before the user types a single word.
2. **Mid-session — Context Rot vs. The KV Cache Trap**: Naive context pruning deletes early tool outputs or rewrites `messages[0]`, boasting "45% fewer tokens" while silently **busting a 95%+ warm KV prompt cache** and triggering a `1.25x` cache-write rebuild penalty that loses money unless the session continues past its **break-even horizon**.

**ContextMRI v3.1** is a pure-Python, zero-proxy, zero-CDN diagnostic, CI-gate, runtime-guard, and MCP-gateway toolkit spanning the full agent lifecycle:

- **5-Ecosystem Trace Ingestion (Streaming & Auto-Sniff)**: Native adapters for **OpenAI / Codex CLI**, **Anthropic / Claude Code**, **Google Gemini API / Vertex AI / CLI** (`contents[]`, `functionCall`/`functionResponse`, `thought`, `usageMetadata`), **LangGraph / LangChain**, and **OpenTelemetry GenAI (`gen_ai.*` OTLP spans/events) / Langfuse / Phoenix**. Binary streaming JSONL reader with C-speed base64 image stripping parses a **198.6 MB** real Codex trace in **794 ms**.
- **Deferred-Loading & Output-Capping MCP Gateway (`context-mri mcp-proxy`)**: Wrap 1..N bloated `stdio` MCP servers behind **2 ultra-compact meta-tools (~237 tokens/turn total, 100/100 health)** — `mcp_search_tools` (BM25/TF-IDF on-demand discovery) + `mcp_call_tool` (live passthrough with head+salient+tail output capping). Hardened with parallel multi-server cold boot, thread-safe `stdin` write locks, daemon `stderr` ring-buffer drain (deadlock-free), per-request RPC timeouts, transparent child **auto-restart** with sliding-window **circuit breaker**, and live `runtime_stats()`.
- **Sync, Async & LangGraph Production Middleware (`ContextGuard`)**: Wrap sync or async clients (`wrap_openai_client`, `wrap_async_openai_client`, `wrap_anthropic_client`, `wrap_async_anthropic_client`) or drop `make_langgraph_context_guard_node()` straight into any LangGraph `StateGraph`. Automatically repairs dangling `tool_call`s pre-flight, avoids `CACHE_TRAP` regressions via zero-bust `cache_safe` anchoring, and triggers full surgery only when cached ROI turns positive or emergency budget thresholds trip.
- **CI Regression Diff & SARIF 2.1.0 Code Scanning (`diff` & `--sarif`)**: Compare before/after traces or MCP tool catalogs (`context-mri diff base.json cand.json --mcp --fail-on-regression`) with PR Markdown summaries and exit code `2` on regressions; export standards-compliant **SARIF 2.1.0** (`--sarif`) from both `scan` (`CTX001`–`CTX008`) and `audit-mcp` (`MCP001`–`MCP005`) for GitHub Code Scanning.
- **Zero-Dependency Local Live Web Cockpit (`context-mri serve`)**: Stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1` (opaque session allowlist, zero path traversal, LRU + singleflight `<5ms` repeat cache, security headers) — browse discovered Codex/Claude sessions (`j`/`k` & `/` shortcuts), run visual **Compare Diff**, one-click **Export SARIF**, inspect your MCP fleet, or drag-and-drop/paste any trace in light or dark mode.
- **High-Speed Surgery & Compact Native-Gzip HTML**: Shared trim caching, untouched-block reuse, and browser-native `DecompressionStream("gzip")` cut 198.6 MB trace HTML rendering from **3.57s -> 0.44s (8.1× faster)** and shrink HTML size from **4.77 MB -> 1.10 MB (-76.9%)**, with `Ctrl+Z` / `Ctrl+Y` undo/redo and atomic crash-safe file writes (`tmp + fsync + os.replace`).
- **KV Prompt Cache Economics & `--cache-safe` Surgery**: Reads real `cached_input_tokens` / `cache_read_input_tokens` telemetry, computes exact **prefix preservation %**, **cache rebuild penalty**, and **break-even turns**, flags **`CACHE_TRAP`**, and provides a **zero-prefix-bust `--cache-safe` recency anchor** plus provider-native Anthropic `context_management` configs.
- **Zero-Proxy Live Session Watcher (`context-mri watch --latest`)**: Tails active Codex CLI / Claude Code JSONL transcripts via lightweight `(mtime, size)` polling with zero MITM SSL intrusion.
- **Multi-Protocol Replay-Ready Export & Deep Redaction**: Exports strictly validated payloads for **OpenAI Chat**, **Anthropic Messages** (top-level `system` with `cache_control: ephemeral`, guaranteed `messages[0].role == "user"`, strict `user`/`assistant` alternation), and **OpenAI Responses API**, plus recursive `--redact` across blocks, findings, evidence, and tool arguments.

---

## Measured Numbers (Real & Reproducible)

### 1. Reproducible Bundled Workloads (`benchmarks/run_benchmarks.py`)

| Workload | Format | Tokens (Before -> After) | Health | Protocol Pairing (OAI / Anth / Resp) | KV Cache Hit | Cache Verdict (Break-Even) | Latency |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| 20-Turn Billing Audit (Claude Code) | `anthropic_jsonl` | 10,858 -> 4,258 (-60.8%) | 40 -> 98 | True->True / True / True | 85.0% | `NET_WIN_FAST` (3t) | 26.4 ms |
| ChaosLLM Attack Trace (OpenAI) | `openai_trace` | 3,495 -> 1,658 (-52.6%) | 46 -> 100 | True->True / True / True | 85.0% | `NET_WIN_FAST` (2t) | 10.3 ms |
| Interrupted Codex CLI (96.5% Cache Hit) | `openai_trace` | 550 -> 262 (-52.4%) | 44 -> 99 | **False->True** / True / True | 96.1% | `AMORTIZES_IN_HORIZON` (5t) | 3.8 ms |

### 2. Multi-Server MCP Fleet, Large-Trace Speed & Real-World Dogfooding

- **198.6 MB Real Codex Session (1,259 blocks, 307k tokens)**: End-to-end load + analyze + surgery + interactive HTML completes in **1.33s** (`load_trace` 794 ms, `render_html` **443 ms** — **8.1× faster** than v3.0), while native-gzip HTML shrinks from **4.77 MB -> 1.10 MB (-76.9%)** and cockpit repeat loads hit LRU cache in **<5 ms**.
- **Synthetic 4-Server / 28-Tool Fleet (`benchmarks/run_benchmarks.py`)**: `1,977` eager tokens/turn -> `563` deferred (`-71.5%`) -> **`237` via `context-mri mcp-proxy` (`-88.0%`)**, detecting intra-server & cross-server semantic collisions in `6.9 ms`.
- **Real 184-Call Codex Session (4.86 MB, 98.38% measured KV cache hit)**: Standard pruning shrinks tokens by `-42.6%`, yet ContextMRI flags it as a **`CACHE_TRAP`** (`$0.251` rebuild penalty, 11-turn break-even > 10-turn horizon) and recommends `--cache-safe` (100% prefix preserved, `$0` rebuild cost).
- **Real 8-Server Local MCP Fleet (223 tools)**: Eager loading burned **81,087 tokens/turn** (**40.5%** of a 200k window); Deferred Tool Search cut fixed overhead to **578 tokens/turn (-99.3%)**.
- **Self-Audit Dogfooding**: `context-mri audit-mcp` scores ContextMRI's own `stdio` MCP server at **501 tokens/turn, 0 collisions, 100/100 health**.

---

## Quick Start

```bash
pip install -e .

# 1. Launch the zero-dependency Local Web Cockpit (Sessions + MCP Fleet + Drag-and-Drop Inspector)
context-mri serve

# 2. End-to-end demo (interactive HTML MRI simulator + JSON + OpenAI/Anthropic exports + A/B proof)
context-mri demo

# 3. Auto-discover your heaviest local Codex CLI / Claude Code sessions
context-mri discover --sort size --deep 3

# 4. Scan any OpenAI / Claude / Gemini / LangGraph / OTel GenAI trace + export SARIF 2.1.0
context-mri scan examples/bloated_agent_session.jsonl --redact --sarif .runtime/scan.sarif --fail-below 70

# 5. Regression diff two traces or two MCP tool catalogs in CI (exit code 2 on regression)
context-mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --markdown .runtime/diff.md

# 6. Audit local MCP fleet or live stdio/HTTP MCP server -> HTML + deferred_manifest.json + SARIF
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json
context-mri audit-mcp --max-schema-tokens 1000 --max-collisions 0 --min-health 95 --sarif .runtime/mcp.sarif -- python -B -X utf8 -m context_mri mcp

# 7. Wrap 1..N bloated stdio MCP servers behind 2 deferred-loading meta-tools + output cap + auto-restart
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp_server

# 8. Zero-proxy live watcher on your active Codex CLI / Claude Code session
context-mri watch --latest --interval 2.0

# 9. Run ContextMRI as a compact read-only stdio MCP server (501 tok/turn, 100/100 health)
context-mri mcp
```

### Drop-In Python Runtime Middleware (`ContextGuard` — Sync, Async & LangGraph)

```python
from openai import AsyncOpenAI
from context_mri import ContextGuard, make_langgraph_context_guard_node, wrap_async_openai_client

# 1) Non-blocking AsyncOpenAI / AsyncAnthropic wrapper
client = wrap_async_openai_client(
    AsyncOpenAI(),
    model="gpt-5",
    policy="auto",                # Auto-avoids CACHE_TRAP via cache_safe recency anchor
    emergency_utilization_pct=70, # Forces full surgical pruning only past emergency threshold
)
resp = await client.chat.completions.create(model="gpt-5", messages=agent_messages)

# 2) Drop-in LangGraph StateGraph pre-LLM guard node
guard_node = make_langgraph_context_guard_node(ContextGuard(model="gpt-5", policy="auto"))
# workflow.add_node("context_guard", guard_node)
```

---

## GitHub Action (MCP Schema CI Gate + Regression Diff + SARIF)

```yaml
- name: Audit MCP Schema Token Tax & Upload SARIF
  uses: Ansel-Poiesis/context-mri@v3.1.0
  with:
    tools-json: "schemas/mcp_tools.json"
    diff-baseline: "schemas/mcp_tools.baseline.json"
    max-schema-tokens: "3000"
    max-collisions: "0"
    min-health: "80"
    sarif-out: "artifacts/context-mri-mcp.sarif"
    html-out: "artifacts/mcp_audit.html"
```

---

## Development & Verification

```bash
# Run full unit & integration test suite (59 tests, 0 warnings)
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v

# Regenerate reproducible benchmark report (docs/BENCHMARKS.md)
python -B -X utf8 benchmarks/run_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
