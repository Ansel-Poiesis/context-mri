# ContextMRI v2.0

**Offline LLM Agent Context MRI, KV Prompt Cache Economics, Cache-Safe Surgery & MCP Schema Tax Auditor.**

[中文文档 (README.zh-CN.md)](README.zh-CN.md) | [Architecture](docs/ARCHITECTURE.md) | [Reproducible Benchmarks](docs/BENCHMARKS.md) | [Prior Art & Research](docs/RESEARCH_AND_BENCHMARKS.md)

---

## Why ContextMRI?

Long-horizon AI coding and ops agents (Claude Code, Codex CLI, LangGraph, multi-MCP loops) fail in two expensive, invisible ways:

1. **Before turn 1 even starts — MCP Schema Token Tax**: Connecting 6–8 MCP servers injects **40,000–80,000+ tokens/turn** of verbose tool JSON schemas and semantically colliding descriptions before the user types a single word.
2. **Mid-session — Context Rot vs. The KV Cache Trap**: Naive context pruning deletes early tool outputs or rewrites `messages[0]`, boasting "45% fewer tokens" while silently **busting a 95%+ warm KV prompt cache** and triggering a `1.25x` cache-write rebuild penalty that loses money unless the session continues past its **break-even horizon**.

**ContextMRI v2.0** is a pure-Python, zero-proxy, zero-CDN diagnostic & surgical toolkit that gives engineers ground-truth visibility across both fronts:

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

# 7. Run ContextMRI as a compact read-only stdio MCP server (501 tok/turn, 100/100 health)
context-mri mcp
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
# Run full unit & integration test suite (31 tests)
python -B -X utf8 -m unittest discover -s tests -v

# Regenerate reproducible benchmark report (docs/BENCHMARKS.md)
python -B -X utf8 benchmarks/run_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
