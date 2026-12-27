<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="ContextMRI v4.0 — Offline Agent Context MRI, 2026 KV Prompt Cache Physics, Runtime ContextGuard 4.0 & Hardened Deferred MCP Proxy" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br />

[![CI](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml/badge.svg)](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ansel-Poiesis/context-mri?style=flat-square&color=0f766e)](https://github.com/Ansel-Poiesis/context-mri/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0d9488?style=flat-square)](pyproject.toml)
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

1. **Before Turn 1 — The MCP Schema Tax**: Connecting 6–8 MCP servers injects **40,000–80,000+ tokens/turn** of verbose tool JSON schemas, overlapping descriptions, and mid-session rug-pull risks before the user types a single word.
2. **Mid-Session — Context Rot vs. The KV Cache Trap**: Naive context pruning deletes early tool outputs or rewrites `messages[0]`, boasting "45% fewer tokens" while silently **busting a 95%+ warm KV prompt cache** and triggering a `1.25x`–`2.0x` cache-write rebuild penalty that costs *more* unless the session outlives its **break-even horizon**.

| Pillar | What It Solves | Entrypoints |
| :--- | :--- | :--- |
| **1. Diagnose & Simulate** | Spot stale reads, retry spirals, buried constraints, dangling calls, KV `CACHE_TRAP`, cache divergence (`CTX009`), reasoning tax (`CTX010`), chaos amplification (`CTX011`), and multi-agent CAF (`CTX012`) across **5 ecosystems**. | `context-mri scan` / `surgery` / `replay` / `diff --html` / `serve` |
| **2. Guard at Runtime** | Fast 4-protocol `ContextGuard 4.0` (OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini, LangGraph) with **1.17 ms** 100-msg steady-state overhead, zero-drop `--invariants`, Extended Thinking & multimodal preservation. | `wrap_async_openai_client`, `wrap_async_openai_responses_client`, `wrap_async_anthropic_client`, `wrap_async_gemini_client`, `make_langgraph_context_guard_node`, `watch --latest` |
| **3. Slim & Gate MCP** | Audit fleet schema tax, TF-IDF collisions & rug-pull tampering (`MCP006`) in CI (`diff --html` + **SARIF 2.1.0**), or wrap 1..N bloated MCP servers into **2 compact meta-tools (~237 tok/turn)** with zero `TimeoutError` double-charge. | `context-mri audit-mcp` / `diff` / `mcp-proxy` / `action.yml` |

---

## What's New in v4.0.0

- **2026 Multi-Provider KV Cache Physics (`--strict-cache-physics`, `--ttl-tier`)**: exact `Decimal` prefix economics for **OpenAI** (1,024-token minimum prefix & 128-token stride), **Anthropic** (5m `1.25x` vs. 1h `2.0x` TTL break-even & up to 4 `cache_control` breakpoints), **Google Gemini** (Explicit hourly cache storage cost vs. Implicit caching), and **DeepSeek** (90% disk KV read discount).
- **Gen-4 Pathology & Security Diagnostics**: expands SARIF 2.1.0 coverage to `CTX001`–`CTX012` and `MCP001`–`MCP006`, adding `CTX006` (`low_snr_bloat`), `CTX009` (`cache_divergence`), `CTX010` (`reasoning_bloat`), `CTX011` (ToxiLLM `_toxi` `chaos_amplification` with OWASP ASI/MCP tags), `CTX012` (true multi-agent `subagent_amplification` / CAF), and `MCP006` (Rug-Pull schema tampering).
- **Extended Thinking, Multimodal & Invariant-Safe Compaction**: preserves Anthropic `thinking` + `signature` + `redacted_thinking`, OpenAI `developer` role, and multimodal `image_url` / `input_image` parts across HTML reports and 4-protocol exports (`openai`, `responses`, `anthropic`, `gemini`), plus CiteFlow/DriftRadar `--invariants invariants.v1.json` zero-drop constraint protection.
- **Fast 4-Protocol `ContextGuard 4.0`**: covers OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini, and LangGraph — measured at **1.17 ms** on 100-message steady-state payloads and **14x faster** on 500-turn cold passes.
- **Hardened Deferred MCP Proxy 4.0 (`MCP 2025-06-18`)**: strict non-idempotency guard (zero `TimeoutError` double-charge), default-on SHA-256 rug-pull schema pinning & quarantine, full JSON-RPC 2.0 batching & `resources/*`/`prompts/*`/`notifications/cancelled` forwarding, and **0.61 s** bounded parallel teardown.
- **Zero-Trust Local Cockpit 4.0 & Unified `oklch` Surfaces**: `sandbox="allow-scripts allow-downloads"` report iframes with `postMessage` dark/light sync, zero-CDN CSP, DNS-rebinding `Host` & CSRF `Origin` HTTP 403 blocking, fail-closed non-loopback `--control-token`, live SSE `/api/watch/stream`, 8-channel 22+-rule secret redaction, and unified `tokens.css` Deep Surgical Teal styling across all 4 surfaces (Cockpit, MRI Workbench, MCP Fleet Audit, and new Offline Visual Diff HTML).

---

## Check Remaining Turns Before Pruning

Generate an offline interactive report from the working tree:

```bash
python -m context_mri surgery examples/bloated_agent_session.jsonl --turns 1 --html session.html
```

Open the report and switch between 1 turn and 20 turns first. Adjust the cache hit rate or pricing model on the same trace to see whether per-turn input savings recover the first prefix-rewrite penalty. Zero remaining turns incurs no rebuild fee. The dashed line marks break-even; click the curve or use arrow keys to pick a turn count. Switching models updates built-in reference rates only while keeping tokens from the original analysis. Costs, health scores, and position risks are estimates.

Use the **"Changed only"** filter to expand trimmed outputs and verify evidence you need to keep. The four toggles report marginal token impact holding the other toggles constant. Appending constraints at the tail alone preserves the prefix, while enabling other edits may still rewrite it. Turning off all pruning still closes dangling calls on export, and the budget card reflects the real stub cost and prefix impact. Results arriving after a user turn stay in place and are marked unpaired.

**Reports contain complete messages.** Previews are clipped while exports reference deduplicated complete messages so long sessions stay lossless. Run with `--redact` before sharing, and manually inspect raw text and tool arguments. Built-in pricing, offline format validation, and retention tests do not prove provider billing, live request success, or answer quality.

## Visual Tour (100% Offline, Zero-CDN, Unified `oklch` Light & Dark)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/local-cockpit-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/local-cockpit.png">
  <img alt="ContextMRI v4.0 Zero-Trust Local Live Cockpit" src="docs/assets/local-cockpit.png" width="100%">
</picture>

*`context-mri serve` — Zero-trust `127.0.0.1` Local Cockpit 4.0 with `sandbox="allow-scripts allow-downloads"` iframes, live SSE `/api/watch/stream`, LRU `<5ms` cache, Compare Diff, one-click SARIF 2.1.0 export, `j`/`k` navigation, and synchronized light/dark mode.*

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/mri-surgery-workbench.png" alt="ContextMRI v4.0 Interactive Surgery Workbench" width="100%">
      <br />
      <strong>Interactive Context Surgery &amp; KV Cache ROI</strong><br />
      Budget-first decision card, 16-state surgery toggles, <code>Ctrl+Z</code> undo/redo, break-even curve, and strict OpenAI / Responses / Anthropic / Gemini export.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-fleet-audit.png" alt="ContextMRI v4.0 MCP Fleet Audit" width="100%">
      <br />
      <strong>MCP Fleet Schema Tax &amp; Collision Auditor</strong><br />
      Unified Deep Surgical Teal UI, per-server token breakdown, unbounded list alerts, intra/cross-server TF-IDF collisions, Deferred Loading simulator, and <code>deferred_manifest.json</code> export.
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/visual-diff-report.png" alt="ContextMRI v4.0 Offline Visual Diff HTML Report" width="100%">
</p>

*`context-mri diff baseline.jsonl candidate.json --html diff.html` — New v4.0 Offline Visual Diff HTML report showing verdict banner (`IMPROVED` / `改善`), Δ KPI cards (`10,575 → 4,298`, signal density `39.6% → 88.3% (+48.7 pp)`, health `40 → 98`), triage groups, and one-click PR Markdown copy.*

---

## Architecture Overview

```mermaid
flowchart LR
    A["5 Ecosystems<br/>OpenAI / Codex · Anthropic / Claude<br/>Gemini · LangGraph · OTel / Langfuse"] --> B["Streaming Binary Loader<br/>198 MB trace in 794 ms<br/>Thinking · Developer · Multimodal"]
    B --> C["Gen-4 Pathology & 2026 KV Physics<br/>CTX001-CTX012 · OpenAI/Anth/Gemini/DS<br/>DriftRadar Invariants · CACHE_TRAP"]
    C --> D["4-Protocol Export & CI Gate<br/>OpenAI / Responses / Anthropic / Gemini<br/>Visual Diff HTML · SARIF 2.1.0"]
    C --> E["Zero-Trust Cockpit 4.0 & Guard SDK<br/>127.0.0.1 CSP/SSE/Sandbox<br/>1.17 ms 4-Protocol ContextGuard"]
    M["1..N MCP Servers<br/>stdio · HTTP · --discover"] --> P["audit-mcp & mcp-proxy 4.0<br/>MCP001-MCP006 Rug-Pull Pinning<br/>2 Meta-Tools · Zero Timeout Double-Charge"]
```

---

## Measured Performance & Reproducible Benchmarks

### 1. Real 198.6 MB Codex Trace & Runtime `ContextGuard 4.0` Performance

| Metric | Measured Result | Notes |
| --- | ---: | --- |
| `load_trace` (198.6 MB real Codex trace, 1,259 blocks / 307k tok) | **794.3 ms** | **3.1x faster** via binary streaming + C-speed base64 strip |
| `render_html` (198.6 MB trace) | **443.2 ms** | **8.1x faster**; `-76.9%` HTML size via native browser gzip (`1,099.8 KB`) |
| `ContextGuard 4.0` 100-message steady state | **1.17 ms** | 4-protocol fast path (`openai`, `responses`, `anthropic`, `gemini`) |
| `ContextGuard 4.0` 500-turn cold pass | **14x faster** | Eliminated redundant per-turn re-tokenization & O(N²) pairing scans |
| `mcp-proxy 4.0` multi-server parallel teardown | **0.61 s** | Bounded parallel shutdown with zero orphan child processes |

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
- **Self-Audit Dogfooding**: `context-mri audit-mcp` scores ContextMRI's own sandboxed `stdio` MCP server at **501 tokens/turn, 0 collisions, 100/100 health**.

---

## Quick Start

### Install

```bash
# Install locally from a cloned checkout
git clone https://github.com/Ansel-Poiesis/context-mri.git && cd context-mri
pip install -e .

# Or install directly from main
pip install git+https://github.com/Ansel-Poiesis/context-mri.git@main
```

### Core Workflows

```bash
# 1. Launch the Zero-Trust Local Web Cockpit 4.0 (Sessions, SSE Live Watch, Compare Diff, MCP Fleet, Upload)
context-mri serve

# 2. Run the bundled 20-turn demo (HTML workbench + JSON + OpenAI/Anthropic exports + A/B proof)
context-mri demo

# 3. Generate an offline Visual Diff HTML report + PR Markdown summary (exits 2 on regression)
context-mri diff examples/bloated_agent_session.jsonl .runtime/demo/cleaned_messages.json --html .runtime/diff.html --markdown .runtime/diff.md

# 4. Audit your local MCP fleet -> interactive HTML + deferred_manifest.json + SARIF 2.1.0 (MCP001-MCP006)
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json --sarif .runtime/mcp.sarif

# 5. Wrap 1..N bloated stdio MCP servers behind 2 meta-tools + output cap + SHA-256 rug-pull pinning
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp_server

# 6. Zero-proxy live watcher on your active Codex CLI / Claude Code session
context-mri watch --latest --interval 2.0 --redact
```

### Drop-In Python Runtime Middleware (4 Protocols: OpenAI Chat/Responses, Anthropic, Gemini & LangGraph)

```python
from openai import AsyncOpenAI
from context_mri import (
    ContextGuard,
    make_langgraph_context_guard_node,
    wrap_async_openai_client,
    wrap_async_openai_responses_client,
    wrap_async_anthropic_client,
    wrap_async_gemini_client,
)

# 1) Non-blocking AsyncOpenAI Chat / Responses wrapper (1.17 ms 100-msg steady state)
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

# Scan with 2026 provider KV physics, DriftRadar invariants, PII redaction & SARIF 2.1.0 (CTX001-CTX012)
context-mri scan examples/bloated_agent_session.jsonl --strict-cache-physics --ttl-tier 1h --invariants invariants.v1.json --redact --sarif .runtime/scan.sarif --fail-below 70

# Compare two traces or MCP catalogs in CI (exits 2 on regression)
context-mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --html .runtime/mcp_diff.html --markdown .runtime/diff.md

# Cache-Safe surgery -> strict Anthropic / Gemini / Responses / OpenAI payload
context-mri surgery examples/bloated_agent_session.jsonl --actions pin_constraints_to_edges --cache-safe --export-format anthropic --out .runtime/cleaned_anthropic.json

# Run ContextMRI as a sandboxed read-only stdio MCP server (501 tok/turn, 100/100 health)
context-mri mcp
```

```yaml
- name: Audit MCP Schema Token Tax & Upload SARIF
  uses: Ansel-Poiesis/context-mri@main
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
# Run full unit & integration test suite (213 tests, 0 ResourceWarnings)
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v

# Regenerate reproducible benchmark report (docs/BENCHMARKS.md)
python -B -X utf8 benchmarks/run_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
