# ContextMRI v2.5

**Offline LLM Agent Context MRI, KV Prompt Cache Economics, Drop-In `ContextGuard` Runtime SDK, Deferred-Loading `mcp-proxy` Gateway & Zero-Proxy Live Watcher.**

[中文文档 (README.zh-CN.md)](README.zh-CN.md) | [Architecture](docs/ARCHITECTURE.md) | [Reproducible Benchmarks](docs/BENCHMARKS.md) | [Prior Art & Research](docs/RESEARCH_AND_BENCHMARKS.md)

---

## Why ContextMRI?

Long-horizon AI coding and ops agents (Claude Code, Codex CLI, LangGraph, multi-MCP loops) fail in two expensive, invisible ways:

1. **Before turn 1 even starts — MCP Schema Token Tax**: Connecting 6–8 MCP servers injects **40,000–80,000+ tokens/turn** of verbose tool JSON schemas and semantically colliding descriptions before the user types a single word.
2. **Mid-session — Context Rot vs. The KV Cache Trap**: Naive context pruning deletes early tool outputs or rewrites `messages[0]`, boasting "45% fewer tokens" while silently **busting a 95%+ warm KV prompt cache** and triggering a `1.25x` cache-write rebuild penalty that loses money unless the session continues past its **break-even horizon**.

**ContextMRI v2.5** is a pure-Python, zero-proxy, zero-CDN diagnostic, runtime-guard, and MCP-gateway toolkit across the entire agent lifecycle:

- **Deferred-Loading & Output-Capping MCP Gateway (`context-mri mcp-proxy`)**: Wrap 1..N bloated `stdio` MCP servers behind **2 ultra-compact meta-tools (~220–280 tokens/turn total, 100/100 health)** — `mcp_search_tools` (BM25/TF-IDF on-demand discovery) + `mcp_call_tool` (live passthrough with head+salient+tail output capping so unbounded `list_*` tools never blow up your window). Slashes real schema tax by **92%–99%** without waiting for IDE or vendor support.
- **Drop-In Production Runtime Middleware (`ContextGuard`)**: Wrap any `openai.OpenAI` or `anthropic.Anthropic` client (`wrap_openai_client` / `wrap_anthropic_client`). Automatically closes dangling `tool_call`s pre-flight, detects `CACHE_TRAP` under warm KV hit rates, downgrades to zero-bust `cache_safe` anchoring automatically, and executes full surgical pruning only when cached ROI turns positive or window utilization hits emergency thresholds.
- **Zero-Proxy Live Session Watcher (`context-mri watch --latest`)**: Tails active Codex CLI / Claude Code JSONL transcripts via lightweight `(mtime, size)` polling — live health score, token burn velocity, KV cache hit rate, dangling call alerts, and hold-vs-compact guidance with zero MITM SSL intrusion.
- **KV Prompt Cache Economics & `--cache-safe` Surgery**: Reads real `cached_input_tokens` / `cache_read_input_tokens` telemetry from Codex CLI & Claude Code logs, computes exact **prefix preservation %**, **cache rebuild penalty**, and **break-even turns**, warns when mid-session edits create a **`CACHE_TRAP`**, and provides a **zero-prefix-bust `--cache-safe` recency anchor** plus provider-native Anthropic `context_management` configs.
- **First-Class MCP Fleet Auditor (`audit-mcp`)**: Auto-discovers local cached schemas & MCP configs (`--discover`), probes live `stdio` and Streamable HTTP/SSE MCP servers (`--http-url`), detects cross-server semantic tool collisions (name + TF-IDF description + parameter overlap), generates ready-to-use `deferred_manifest.json` (`defer_loading` plans), renders a dedicated **interactive single-file HTML MCP report**, and enforces **CI exit-code gates** (with a reusable GitHub Action in `action.yml`).
- **Real Coding Agent Trace Fidelity**: Parses real Codex CLI (`token_usage_record`, `additional_tools`, `exec`/`Bash` shell read-intent classification, `agent_message`), Claude Code (streaming `message.id` deduplication + `message.usage`), OpenAI Chat/Responses, and LangGraph checkpoints. Automatically detects and closes **dangling `tool_call`s** from interrupted sessions so exported payloads never throw HTTP 400.
- **Multi-Protocol Replay-Ready Export & Non-Circular Verification**: Exports strictly validated payloads for **OpenAI Chat**, **Anthropic Messages** (top-level `system` with `cache_control: ephemeral`, zero mid-array `system` roles, strict `user`/`assistant` alternation), and **OpenAI Responses API**, verified by hard protocol invariants and structured positive/negative live-LLM assertions.

---

## Measured Numbers (Real & Reproducible)

### 1. Reproducible Bundled Workloads (`benchmarks/run_benchmarks.py`)

| Workload | Format | Tokens (Before -> After) | Health | Protocol Pairing (OAI / Anth / Resp) | KV Cache Hit | Cache Verdict (Break-Even) | Latency |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| 20-Turn Billing Audit (Claude Code) | `anthropic_jsonl` | 10,858 -> 4,258 (-60.8%) | 40 -> 98 | True->True / True / True | 85.0% | `NET_WIN_FAST` (3t) | 30.1 ms |
| ChaosLLM Attack Trace (OpenAI) | `openai_trace` | 3,495 -> 1,658 (-52.6%) | 46 -> 100 | True->True / True / True | 85.0% | `NET_WIN_FAST` (2t) | 12.2 ms |
| Interrupted Codex CLI (96% Cache Hit) | `openai_trace` | 550 -> 262 (-52.4%) | 44 -> 99 | **False->True** / True / True | 96.1% | `AMORTIZES_IN_HORIZON` (5t) | 4.2 ms |

### 2. Real-World Dogfooding Highlights

- **Real 184-call Codex session (4.86 MB, 98.38% measured KV cache hit)**: Standard pruning shrinks the window by `-42.6%`, yet ContextMRI flags it as a **`CACHE_TRAP`** (`$0.251` rebuild penalty, 11-turn break-even > 10-turn horizon) and recommends `--cache-safe` (100% prefix preserved, `$0` rebuild cost).
- **Real 8-server local MCP fleet (223 tools)**: Eager loading burns **81,087 tokens/turn** (**40.5%** of a 200k window, 1.62M tokens over 20 turns) with 34 semantic collision pairs; Deferred Tool Search (`defer_loading`) cuts fixed overhead to **578 tokens/turn (-99.3%)**.
- **Self-audit dogfooding**: `context-mri audit-mcp` scores ContextMRI's own `stdio` MCP server at **501 tokens/turn, 0 collisions, 100/100 health**.

---

## Quick Start

```bash
pip install -e .

# 1. End-to-end demo (interactive HTML MRI simulator + JSON + OpenAI/Anthropic exports + A/B proof)
context-mri demo

# 2. Auto-discover your heaviest local Codex CLI / Claude Code sessions
context-mri discover --sort size --deep 3

# 3. Audit your entire local MCP fleet -> interactive HTML + deferred_manifest.json
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json

# 4. Run Cache-Safe surgery and export strict Anthropic Messages payload
context-mri surgery examples/bloated_agent_session.jsonl \
  --actions pin_constraints_to_edges \
  --cache-safe \
  --export-format anthropic \
  --out .runtime/cleaned_anthropic.json

# 5. Live-audit any stdio or Streamable HTTP MCP server with CI gate
context-mri audit-mcp --max-schema-tokens 1000 --max-collisions 0 --min-health 95 -- python -B -X utf8 -m context_mri mcp
context-mri audit-mcp --http-url http://127.0.0.1:8080/mcp --html .runtime/http_mcp.html

# 6. Share-safe PII/secret redaction + CI health gate on a trace
context-mri scan examples/dangling_codex_session.jsonl --redact --html .runtime/safe_mri.html --fail-below 70

# 7. Wrap ANY bloated stdio MCP server behind 2 deferred-loading meta-tools + output cap!
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp_server

# 8. Zero-proxy live watcher on your active Codex CLI / Claude Code session
context-mri watch --latest --interval 2.0

# 9. Run ContextMRI as a compact read-only stdio MCP server (501 tok/turn, 100/100 health)
context-mri mcp
```

### Drop-In Python Runtime Middleware (`ContextGuard`)

```python
from openai import OpenAI
from context_mri import wrap_openai_client

client = wrap_openai_client(
    OpenAI(),
    model="gpt-5",
    policy="auto",                # Auto-avoids CACHE_TRAP via cache_safe recency anchor
    emergency_utilization_pct=70, # Forces full surgical pruning only past emergency threshold
)
resp = client.chat.completions.create(model="gpt-5", messages=agent_messages)
print(client.guard.stats())
```

---

## GitHub Action (MCP Schema CI Gate)

Prevent bloated tool descriptions or unbounded list tools from merging into `main`:

```yaml
- name: Audit MCP Schema Token Tax
  uses: ./
  with:
    stdio-command: "python -m my_mcp_server"
    max-schema-tokens: "3000"
    max-collisions: "0"
    min-health: "80"
    html-out: "artifacts/mcp_audit.html"
```

---

## Development & Verification

```bash
# Run full unit & integration test suite (34 tests)
python -B -X utf8 -m unittest discover -s tests -v

# Regenerate reproducible benchmark report (docs/BENCHMARKS.md)
python -B -X utf8 benchmarks/run_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
