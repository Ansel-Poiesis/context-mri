# Changelog

All notable changes to **ContextMRI** are documented in this file.

## [Unreleased]

### Added & Improved
- **Budget-first interactive HTML workbench (`context_mri/report_ui/`)**: redesigned top decision card ("Should I prune now?") with live remaining-turns slider/presets, cache hit-rate override, model pricing selector, break-even curve with keyboard navigation, marginal per-toggle token deltas, paginated findings/blocks, side-by-side raw vs. trimmed previews, and `--turns` pass-through on both `surgery` and `scan`.
- **Lossless mega-trace exports**: deduplicated `message_pool` in HTML reports ensures complete, repaired exports for all 16 surgery combinations even on large traces while keeping browser previews clipped and `<` safely escaped inside `<script>`.
- **Exact KV cache economics (`Decimal`)**: prefix preservation and rebuild penalties now compare actual post-repair prompt blocks at exact decimal precision (handling 0 turns, tail appends/deletions, cold cache, 100% hit rate, and sub-microdollar payback cleanly) with zero drift between Python and browser JS.
- **Unified structural tool-pairing repair (`repair_tool_blocks`)**: unclosed calls, colliding IDs, and late/orphan results are repaired once on the block stream before token counting, KV cache economics, `ContextGuard`, and multi-protocol export—eliminating `NO_OP` / `100% prefix` contradictions when repairs insert stubs or rewrite orphan results.
- **Strict per-batch tool pairing & message boundaries**: scoped tool call/result pairing per batch across `analyzer`, `surgeon`, `replay`, and `ContextGuard`; added private `starts_assistant_message` boundary tracking across all 5 adapters (OpenAI/Codex, Anthropic/Claude, Gemini, OTel/Langfuse, LangGraph).
- **Local Cockpit theme alignment**: harmonized `context-mri serve` light/dark palette and icon with the updated deep-teal report design system.
- Expanded unit & integration test suite to **117 tests**.

### Fixed
- Prevented inline `data:image/...;base64,...` stripping from swallowing subsequent user instructions or breaking on escaped quotes.
- Prevented OTel deduplication from dropping distinct long messages sharing the first 300 characters, and added support for Responses string `input` and single-record JSON traces.
- Hardened stale-tool deduplication, retry-spiral collapse, and verbose output trimming so distinct snapshots, parallel successes, rule files, and late receipts are never silently lost.
- Fixed `ContextGuard.optimize_anthropic` to enforce `redact_pii=True` on both `messages` and `system`, and prevented duplicate/orphan tool results from bypassing guard validation.
- Fixed HTML report pagination going blank when switching surgery presets shrank filtered results past the active page, restored monospace + bounded scrollable previews for `.block-detail`, and clipped gain/loss chart fills cleanly at `$0`.

## [3.1.0] - 2026-12-25

### Performance & Payload Size
- **8.1x faster HTML rendering** on 198.6 MB real Codex traces (`3,571.8 ms -> 443.2 ms`) via shared `trim_verbose_text` caching, untouched-block reuse in `finalize_blocks`, no-op surgery mask aliasing, and `AttentionSlot.model_construct`.
- **3.1x faster large JSONL ingestion** (`2,450.5 ms -> 794.3 ms`) via binary `rb` streaming and C-speed `bytes.find()` stripping of giant inline `data:image/` base64 payloads.
- **-76.9% single-file HTML size** (`4,767.4 KB -> 1,099.8 KB`) via browser-native `DecompressionStream("gzip")` hydration for mega traces.
- **<5 ms repeat cockpit loads** via `(session_id, mtime_ns, size, redact, embed)` LRU cache + singleflight lock (`X-ContextMRI-Cache: HIT|MISS`).

### Added & Improved
- Full light/dark `oklch` theme support (`color-scheme: light dark`, `prefers-color-scheme: dark`), `:focus-visible` focus rings, custom `::selection`, `@media (hover: hover)`, mobile responsive layouts, and `?embed=1` zero-double-header iframe embedding.
- Intent-level `Ctrl+Z` / `Ctrl+Y` undo/redo stack on the interactive surgery workbench.
- Local Cockpit (`context-mri serve`): added **Compare Diff** tab (`POST /api/diff`), one-click **Export SARIF** (`/api/session/<id>/sarif`), `aria-busy` loading guard with race cancellation, and keyboard shortcuts (`/` search, `j`/`k` step sessions).
- Atomic crash-safe file writes (`tmp + fsync + os.replace`) via `context_mri.io_utils.atomic_write_text` across all report/manifest/SARIF outputs.
- Parallel multi-server startup and sliding-window crash **circuit breaker** (`max_restarts`) in `mcp-proxy`.
- Added OIDC PyPI Trusted Publishing workflow (`.github/workflows/publish-pypi.yml`) and 59 passing unit/integration tests.

## [3.0.0] - 2026-12-25

### Added
- **5-ecosystem trace adapters**: added **Google Gemini API / Vertex AI / CLI** (`gemini_trace`) and **OpenTelemetry GenAI (`gen_ai.*`) / Langfuse / Phoenix** (`otel_genai`) alongside OpenAI/Codex, Anthropic/Claude Code, and LangGraph.
- **CI regression diff (`context-mri diff`)**: trace-vs-trace and MCP-vs-MCP (`--mcp`) delta engine with PR Markdown summaries and CI exit code `2`.
- **SARIF 2.1.0 exporter (`--sarif`)**: standards-compliant Code Scanning output on `scan` (`CTX001`–`CTX008`) and `audit-mcp` (`MCP001`–`MCP005`), wired into `action.yml`.
- **Async Runtime SDK & LangGraph node**: `wrap_async_openai_client`, `wrap_async_anthropic_client`, and `make_langgraph_context_guard_node`.
- **Zero-dependency local web cockpit (`context-mri serve`)**: loopback-only `ThreadingHTTPServer` with opaque session allowlist and drag-and-drop trace inspector.
- Hardened `mcp-proxy` with thread-safe `stdin` write locks, automatic child crash restart, and `runtime_stats()`.

### Fixed
- Eliminated pagination cap detection false positives (e.g. `account_id` matching `count`) via word/camelCase token boundaries.
- Added cross-server collision fallback in `build_fleet_report()` when raw tool lists are omitted.

## [2.5.0] - 2026-12-24

### Added
- Deferred-loading & output-capping `stdio` MCP gateway (`context-mri mcp-proxy`) shrinking 35–70 tool servers into 2 meta-tools (~237 tokens/turn) with 128 KB `stderr` flood deadlock protection.
- Sync runtime middleware (`ContextGuard`, `wrap_openai_client`, `wrap_anthropic_client`) with automatic `CACHE_TRAP` avoidance.
- Zero-proxy live session watcher (`context-mri watch --latest`).
- Bundled wheel-safe demo trace (`context_mri/data/`), Anthropic `messages[0].role == "user"` guard, and deep recursive PII/secret redaction across 13 rules.

## [2.0.0] - 2026-12-24

### Added
- KV Prompt Cache Economics engine (4-tier pricing, prefix preservation %, break-even turns, `CACHE_TRAP` alerts, `--cache-safe` recency anchoring, Anthropic `context_management` config).
- Multi-server MCP Fleet Auditor (`audit-mcp --discover`, `--http-url`, TF-IDF cross-server collisions, `deferred_manifest.json`, interactive MCP HTML report, CI gates & `action.yml`).
- Real Codex CLI & Claude Code shell intent classification, dangling `tool_call` closure, and OpenAI / Anthropic / Responses multi-protocol export & A/B replay verification.
