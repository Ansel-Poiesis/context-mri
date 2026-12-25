# ContextMRI v2.0 Reproducible Benchmark Results

> Generated deterministically by `python -B -X utf8 benchmarks/run_benchmarks.py` (zero external API keys, zero synthetic live-LLM claims).

## 1. Agent Session Trace Diagnostics, Surgery & KV Cache Economics

| Workload | Format | Tokens (Before -> After) | Health | Protocol Pairing (OAI / Anth / Resp) | KV Cache Hit | Cache Verdict (Break-Even) | Latency |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| 20-Turn Billing Audit (Claude Code) | `anthropic_jsonl` | 10,858 -> 4,258 (-60.8%) | 40 -> 98 | True->True / True / True | 85.0% | `NET_WIN_FAST` (3t) | 46.4 ms |
| ChaosLLM Attack Trace (OpenAI) | `openai_trace` | 3,495 -> 1,658 (-52.6%) | 46 -> 100 | True->True / True / True | 85.0% | `NET_WIN_FAST` (2t) | 23.8 ms |
| Interrupted Codex CLI (96.5% Cache Hit) | `openai_trace` | 550 -> 262 (-52.4%) | 44 -> 99 | False->True / True / True | 96.1% | `AMORTIZES_IN_HORIZON` (5t) | 5.4 ms |

## 2. Multi-Server MCP Fleet Schema Tax, Deferred Loading & Live `mcp-proxy` Benchmark

| Metric | Value |
| --- | --- |
| Audited Fleet | 4 MCP servers / 28 tools |
| Eager Schema Tax | 3,563 tokens/turn (71,260 tokens / 20 turns) |
| Post-Deferral Tax (`defer_loading`) | 570 tokens/turn (**-84.0%**) |
| Wrapped via `context-mri mcp-proxy` (2 Meta-Tools) | **237 tokens/turn (-93.3%)** |
| Collisions Detected | 92 intra-server + 1 cross-server |
| Audit Latency | 32.8 ms |

## 3. Runtime `ContextGuard` Middleware Auto-Routing Benchmark

| Scenario | Decision | KV Prefix Preserved | Overhead |
| --- | --- | ---: | ---: |
| 20-turn billing trace @ 98% cache hit, 2 remaining turns | `CACHE_SAFE_ANCHOR` | 100.0% | 82.49 ms |
