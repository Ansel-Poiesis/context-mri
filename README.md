<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="ContextMRI v3.1 — Offline Agent Context MRI, KV Prompt Cache Economics, ContextGuard SDK & Deferred MCP Proxy" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br />

[![CI](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml/badge.svg)](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ansel-Poiesis/context-mri?style=flat-square&color=2563eb)](https://github.com/Ansel-Poiesis/context-mri/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3b82f6?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981?style=flat-square)](LICENSE)
[![MCP Self-Audit](https://img.shields.io/badge/MCP%20self--audit-100%2F100%20(501%20tok)-059669?style=flat-square)](docs/BENCHMARKS.md)
[![Offline](https://img.shields.io/badge/runtime-100%25%20offline%20%7C%20zero--CDN-334155?style=flat-square)](SECURITY.md)

<p>
  <a href="README.zh-CN.md"><strong>中文文档</strong></a> &nbsp;|&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &nbsp;|&nbsp;
  <a href="docs/BENCHMARKS.md">Benchmarks</a> &nbsp;|&nbsp;
  <a href="CHANGELOG.md">Changelog</a> &nbsp;|&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;|&nbsp;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

</div>

---

## Why ContextMRI?

Long-horizon AI coding and ops agents (**Claude Code**, **Codex CLI**, **Gemini CLI**, **LangGraph**, **OpenTelemetry/Langfuse** pipelines, multi-MCP loops) silently bleed budget and reliability in two ways traditional token counters miss:

1. **Before Turn 1 — The MCP Schema Tax**: Connecting 6–8 MCP servers injects **40,000–80,000+ tokens/turn** of verbose tool JSON schemas and overlapping tool descriptions before the user types a single word.
2. **Mid-Session — Context Rot vs. The KV Cache Trap**: Naive context pruning deletes early tool outputs or rewrites `messages[0]`, boasting "45% fewer tokens" while silently **busting a 95%+ warm KV prompt cache** and triggering a `1.25x` cache-write rebuild penalty that costs *more* unless the session outlives its **break-even horizon**.

| Pillar | What It Solves | Entrypoints |
| :--- | :--- | :--- |
| **1. Diagnose & Simulate** | Spot stale reads, retry spirals, buried constraints, dangling `tool_call`s, and KV `CACHE_TRAP` across **5 ecosystems**. | `context-mri scan` / `surgery` / `replay` / `serve` |
| **2. Guard at Runtime** | Pre-flight repair dangling calls, avoid `CACHE_TRAP` via zero-bust `cache_safe` anchoring, and tail live sessions with zero MITM proxy. | `wrap_async_openai_client`, `wrap_async_anthropic_client`, `make_langgraph_context_guard_node`, `watch --latest` |
| **3. Slim & Gate MCP** | Audit fleet schema tax & TF-IDF collisions in CI (`diff` + **SARIF 2.1.0**), or wrap 1..N bloated MCP servers into **2 compact meta-tools (~237 tok/turn)**. | `context-mri audit-mcp` / `diff` / `mcp-proxy` / `action.yml` |

---

## Check Remaining Turns Before Pruning

Generate an offline interactive report from the working tree:

```bash
python -m context_mri surgery examples/bloated_agent_session.jsonl --turns 1 --html session.html
```

Open the report and switch between 1 turn and 20 turns first. Adjust the cache hit rate or pricing model on the same trace to see whether per-turn input savings recover the first prefix-rewrite penalty. Zero remaining turns incurs no rebuild fee. The dashed line marks break-even; click the curve or use arrow keys to pick a turn count. Switching models updates built-in reference rates only while keeping tokens from the original analysis. Costs, health scores, and position risks are estimates.

Use the **"Changed only"** filter to expand trimmed outputs and verify evidence you need to keep. The four toggles report marginal token impact holding the other toggles constant. Appending constraints at the tail alone preserves the prefix, while enabling other edits may still rewrite it. Turning off all pruning still closes dangling calls on export, and the budget card reflects the real stub cost and prefix impact. Results arriving after a user turn stay in place and are marked unpaired.

**Reports contain complete messages.** Previews are clipped while exports reference deduplicated complete messages so long sessions stay lossless. Run with `--redact` before sharing, and manually inspect raw text and tool arguments. Built-in pricing, offline format validation, and retention tests do not prove provider billing, live request success, or answer quality.

## Visual Tour (100% Offline, Zero-CDN, Light & Dark Adaptive)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/local-cockpit-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/local-cockpit.png">
  <img alt="ContextMRI v3.1 Local Live Cockpit" src="docs/assets/local-cockpit.png" width="100%">
</picture>

*`context-mri serve` — Zero-dependency `127.0.0.1` Local Cockpit with LRU `<5ms` cache, Compare Diff, one-click SARIF 2.1.0 export, drag-and-drop trace inspector, `j`/`k` keyboard navigation, and automatic light/dark mode.*

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/mri-surgery-workbench.png" alt="ContextMRI Interactive Surgery Workbench" width="100%">
      <br />
      <strong>Interactive Context Surgery &amp; KV Cache ROI</strong><br />
      16-state surgery toggles, <code>Ctrl+Z</code> undo/redo, Lost-in-the-Middle attention curve, break-even turns, and strict OpenAI / Anthropic / Responses export.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-fleet-audit.png" alt="ContextMRI MCP Fleet Audit" width="100%">
      <br />
      <strong>MCP Fleet Schema Tax &amp; Collision Auditor</strong><br />
      Per-server token breakdown, unbounded list alerts, intra/cross-server TF-IDF collisions, Deferred Loading simulator, and <code>deferred_manifest.json</code> export.
    </td>
  </tr>
</table>

---

## Architecture Overview

```mermaid
flowchart LR
    A["5 Ecosystems<br/>OpenAI / Codex · Anthropic / Claude<br/>Gemini · LangGraph · OTel / Langfuse"] --> B["Streaming Binary Loader<br/>198 MB trace in 794 ms"]
    B --> C["Pathology & KV Cache Engine<br/>Stale Reads · Retry Spirals<br/>Dangling Calls · CACHE_TRAP"]
    C --> D["Multi-Protocol Export & CI<br/>OpenAI / Anthropic / Responses<br/>diff Exit 2 · SARIF 2.1.0"]
    C --> E["Local Cockpit & Runtime SDK<br/>serve (127.0.0.1 LRU)<br/>Sync/Async/LangGraph Guard"]
    M["1..N MCP Servers<br/>stdio · HTTP · --discover"] --> P["audit-mcp & mcp-proxy<br/>TF-IDF Collisions · 2 Meta-Tools<br/>Parallel Boot · Circuit Breaker"]
```

---

## Measured Performance & Reproducible Benchmarks

### 1. Real 198.6 MB Codex Trace Speed & Payload Compression (`v3.1.0`)

| Metric (198.60 MB Real Trace — 1,259 Blocks / 307k Tokens) | v3.0.0 | v3.1.0 | Improvement |
| --- | ---: | ---: | --- |
| `load_trace` (binary streaming + C-speed base64 strip) | 2,450.5 ms | **794.3 ms** | **3.1x faster** |
| `render_html` (shared trim cache + untouched-block reuse) | 3,571.8 ms | **443.2 ms** | **8.1x faster** |
| End-to-End Total (`load` + `analyze` + `surgery` + `HTML`) | 6,204.8 ms | **1,331.8 ms** | **4.7x faster** (`<5 ms` cockpit cache hit) |
| Single-File HTML Output (native `DecompressionStream("gzip")`) | 4,767.4 KB | **1,099.8 KB** | **-76.9% smaller** |

### 2. Reproducible Bundled Workloads (`benchmarks/run_benchmarks.py`)

| Workload | Format | Tokens (Before -> After) | Health | Protocol Pairing (OAI / Anth / Resp) | KV Cache Hit | Cache Verdict (Break-Even) |
| --- | --- | --- | --- | --- | ---: | --- |
| 20-Turn Billing Audit (Claude Code) | `anthropic_jsonl` | 10,575 -> 4,296 (-59.4%) | 40 -> 98 | True->True / True / True | 85.0% | `NET_WIN_FAST` (3t) |
| ChaosLLM Attack Trace (OpenAI) | `openai_trace` | 3,495 -> 1,670 (-52.2%) | 47 -> 100 | True->True / True / True | 85.0% | `NET_WIN_FAST` (2t) |
| Interrupted Codex CLI (96.5% Cache Hit) | `openai_trace` | 550 -> 240 (-56.4%) | 44 -> 99 | **False->True** / True / True | 96.1% | `AMORTIZES_IN_HORIZON` (4t) |

### 3. MCP Schema Tax & Real-World Dogfooding

- **Synthetic 4-Server / 28-Tool Fleet**: `1,977` eager tokens/turn -> `563` deferred (`-71.5%`) -> **`237` via `context-mri mcp-proxy` (`-88.0%`)**.
- **Real 8-Server Local MCP Fleet (223 tools)**: Eager loading burned **81,087 tokens/turn** (**40.5%** of a 200k window); Deferred Tool Search cut overhead to **578 tokens/turn (-99.3%)**.
- **Real 184-Call Codex Session (98.38% measured cache hit)**: Standard pruning shrank tokens by `-42.6%`, yet ContextMRI flagged **`CACHE_TRAP`** (`$0.251` rebuild penalty, 11-turn break-even > 10-turn horizon) and recommended zero-bust `--cache-safe`.
- **Self-Audit Dogfooding**: `context-mri audit-mcp` scores ContextMRI's own `stdio` MCP server at **501 tokens/turn, 0 collisions, 100/100 health**.

---

## Quick Start

### Install

```bash
# Install directly from the latest v3.1.0 release tag
pip install git+https://github.com/Ansel-Poiesis/context-mri.git@v3.1.0

# Or install locally from a cloned checkout
git clone https://github.com/Ansel-Poiesis/context-mri.git && cd context-mri
pip install -e .
```

### Core Workflows

```bash
# 1. Launch the zero-dependency Local Web Cockpit (Sessions, Compare Diff, MCP Fleet, Upload)
context-mri serve

# 2. Run the bundled 20-turn demo (HTML workbench + JSON + OpenAI/Anthropic exports + A/B proof)
context-mri demo

# 3. Audit your local MCP fleet -> interactive HTML + deferred_manifest.json + SARIF 2.1.0
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json --sarif .runtime/mcp.sarif

# 4. Wrap 1..N bloated stdio MCP servers behind 2 deferred-loading meta-tools + output cap + circuit breaker
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp_server

# 5. Zero-proxy live watcher on your active Codex CLI / Claude Code session
context-mri watch --latest --interval 2.0
```

### Drop-In Python Runtime Middleware (Sync, Async & LangGraph)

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

<details>
<summary><strong>More CLI Recipes &amp; GitHub Action CI Gate (SARIF 2.1.0 + Regression Diff)</strong></summary>

```bash
# Auto-discover your heaviest local Codex CLI / Claude Code sessions
context-mri discover --sort size --deep 3

# Scan any OpenAI / Claude / Gemini / LangGraph / OTel GenAI trace + redact PII + SARIF 2.1.0
context-mri scan examples/bloated_agent_session.jsonl --redact --sarif .runtime/scan.sarif --fail-below 70

# Compare two traces or MCP catalogs in CI (exits 2 on regression)
context-mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --markdown .runtime/diff.md

# Cache-Safe surgery -> strict Anthropic Messages payload (top-level system + cache_control + user-first)
context-mri surgery examples/bloated_agent_session.jsonl --actions pin_constraints_to_edges --cache-safe --export-format anthropic --out .runtime/cleaned_anthropic.json

# Run ContextMRI as a compact read-only stdio MCP server (501 tok/turn, 100/100 health)
context-mri mcp
```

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

</details>

---

## Development & Verification

```bash
# Run full unit & integration test suite (117 tests, 0 warnings)
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v

# Regenerate reproducible benchmark report (docs/BENCHMARKS.md)
python -B -X utf8 benchmarks/run_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
