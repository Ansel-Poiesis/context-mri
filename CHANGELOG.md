# Changelog

All notable changes to **ContextMRI** are documented in this file.

## [4.0.0] - 2026-12-27

### Added & Improved
- **2026 Multi-Provider KV Cache Physics (`--strict-cache-physics`, `--ttl-tier`)**: exact `Decimal` cache economics with zero Python/JS drift modeling OpenAI 1,024-token minimum prefix & 128-token stride quantization, Anthropic 5m (`1.25x`) vs. 1h (`2.0x`) TTL break-even and up to 4 `cache_control` breakpoints, Google Gemini Explicit hourly storage cost vs. Implicit caching, and DeepSeek 0-token minimum prefix with 90% disk KV read discount.
- **Gen-4 Pathology & Security Diagnostics (`CTX001`–`CTX012`, `MCP001`–`MCP006`)**:
  - Added `CTX006` (`low_snr_bloat`), `CTX009` (`cache_divergence` dynamic system-prefix busting), `CTX010` (`reasoning_bloat` thinking/reasoning token tax), `CTX011` (ToxiLLM `_toxi` `chaos_amplification` with OWASP ASI/MCP SARIF tags), `CTX012` (true multi-agent `subagent_amplification` / CAF & trace-tree fan-out), and `MCP006` (MCP rug-pull schema tampering).
- **Extended Thinking, Developer Role, Multimodal & Invariant-Safe Compaction**:
  - Preserves Anthropic `thinking` + `signature` + `redacted_thinking`, OpenAI `developer` role, and multimodal `image_url` / `input_image` parts across HTML reports and 4-protocol exports (`openai`, `responses`, `anthropic`, `gemini`).
  - Added CiteFlow coordinate extraction and DriftRadar `--invariants invariants.v1.json` zero-drop constraint protection on `scan`, `surgery`, and `replay`.
- **Fast 4-Protocol `ContextGuard 4.0`**: added sync/async wrappers for OpenAI Responses API (`wrap_openai_responses_client` / `wrap_async_openai_responses_client`) and Google Gemini (`wrap_gemini_client` / `wrap_async_gemini_client`) alongside OpenAI Chat, Anthropic Messages, and LangGraph — achieving **1.17 ms** 100-message steady-state latency and **14x faster** 500-turn cold scans.
- **Hardened Deferred MCP Proxy 4.0 (`context-mri mcp-proxy`, MCP 2025-06-18)**:
  - Strict non-idempotency guard: never retries or restarts downstream tool calls on `TimeoutError` (zero double-charge).
  - Default-on SHA-256 rug-pull schema pinning (`--no-pin-schemas` to opt out) with quarantine on mid-session schema tampering.
  - Full JSON-RPC 2.0 batching, `resources/*`, `prompts/*`, and `notifications/cancelled` forwarding, orphan-free parallel startup, and bounded parallel teardown (**0.61 s**).
- **Zero-Trust Local Cockpit 4.0 & Unified `oklch` Design System**:
  - Shared `context_mri/report_ui/tokens.css` Deep Surgical Teal light/dark theme across all 4 surfaces (Local Cockpit, Offline MRI Workbench, MCP Fleet Audit, and new Offline Visual Diff HTML via `context-mri diff --html`).
  - `sandbox="allow-scripts allow-downloads"` report iframes (no `allow-same-origin`) with `postMessage` theme synchronization, zero-CDN CSP, DNS-rebinding `Host` & CSRF `Origin` HTTP 403 blocking, fail-closed non-loopback `--control-token` (`CONTEXT_MRI_CONTROL_TOKEN`), live SSE `/api/watch/stream` with graceful shutdown, 30 s Slowloris socket timeout, and reference-counted singleflight lock eviction.
- **8-Channel Secret/PII Redaction & Sandbox Defenses (`context_mri/redactor.py`, `mcp_server.py`)**:
  - 22+ idempotent scrubbing rules across all 8 output channels (default-on for SARIF 2.1.0, Visual Diff HTML, `context-mri mcp`, and `mcp-proxy`).
  - Stdlib Regex-AST ReDoS guard (`validate_safe_regex`), symlink/NTFS-junction-safe `CONTEXT_MRI_ALLOWED_ROOT` sandbox in `context-mri mcp`, and breakout-proof CommonMark escaping on PR Markdown diffs.
- **Budget-First Interactive HTML Workbench & Unified Structural Tool-Pairing**:
  - Top decision card ("Should I prune now?") with live remaining-turns slider/presets, break-even curve with keyboard navigation, marginal per-toggle token deltas, paginated findings/blocks, side-by-side raw vs. trimmed previews, `--turns` pass-through, and deduplicated `message_pool` lossless mega-trace exports.
  - Unified `repair_tool_blocks` and strict per-batch tool pairing & `starts_assistant_message` boundaries across all 5 trace adapters.
- **5-Matrix Cross-Platform CI & Verification**: Ubuntu (`3.10`, `3.11`, `3.12`), Windows (`3.12`), and isolated zero-optional-deps minimal wheel smoke test; expanded unit & integration suite to **213 tests** (`0 ResourceWarnings`).

### Fixed
- Prevented inline `data:image/...;base64,...` stripping from swallowing subsequent user instructions or breaking on escaped quotes.
- Prevented OTel deduplication from dropping distinct long messages sharing the first 300 characters, and added support for Responses string `input` and single-record JSON traces.
- Hardened stale-tool deduplication, retry-spiral collapse, and verbose output trimming so distinct snapshots, parallel successes, rule files, and late receipts are never silently lost.
- Fixed `ContextGuard.optimize_anthropic` to enforce `redact_pii=True` on both `messages` and `system`, and prevented duplicate/orphan tool results from bypassing guard validation.
- Fixed HTML report pagination going blank when switching surgery presets shrank filtered results past the active page, restored monospace + bounded scrollable previews for `.block-detail`, aligned multiline MCP legend dots, and clipped gain/loss chart fills cleanly at `$0`.
- Fixed auth-locked cockpit disabling Refresh/SARIF/Nav buttons cleanly until unlocked and re-locking without 401 polling storms.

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
