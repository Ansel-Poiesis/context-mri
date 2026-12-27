# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `4.0.x` | Yes |
| `< 4.0.0` | Upgrade to `4.0.x` |

## Zero-Trust Security Posture (v4.0)

ContextMRI is engineered to run **100% locally and offline** on sensitive coding-agent traces, internal prompts, and MCP tool catalogs:

- **Zero Telemetry & Zero-CDN CSP**: No outbound network calls are ever made during scanning, surgery, HTML workbench rendering, Visual Diff rendering, MCP auditing (`--discover` / `stdio`), or cockpit serving. All HTML surfaces enforce strict zero-CDN `Content-Security-Policy` headers (`default-src 'none'`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Frame-Options: SAMEORIGIN`.
- **Hardened Zero-Trust Local Cockpit (`context-mri serve`)**:
  - **Fail-closed non-loopback binding**: Binds strictly to `127.0.0.1` by default and refuses non-loopback hosts unless a non-empty `--control-token` (`CONTEXT_MRI_CONTROL_TOKEN`, verified via constant-time `hmac.compare_digest` on `X-ContextMRI-Token` / `Authorization: Bearer`) or explicit `--allow-insecure-remote` opt-in is supplied.
  - **DNS-rebinding & CSRF defense (HTTP 403)**: Validates `Host` against the loopback allowlist (`127.0.0.1`, `localhost`, `::1`), rejects `Sec-Fetch-Site: cross-site`, and enforces strict `Origin` matching on every `/api/*` endpoint even when `--control-token` is unset.
  - **Sandboxed report iframes**: All embedded MRI / MCP / Upload HTML reports run inside `sandbox="allow-scripts allow-downloads"` (**without** `allow-same-origin`), preventing untrusted trace payloads from reading cockpit DOM, tokens, or APIs; theme state syncs exclusively via `postMessage`.
  - **Opaque allowlist & DoS guards**: Uses opaque session IDs (zero arbitrary filesystem path reads), caps upload payloads at 20 MB, enforces 30 s Slowloris socket timeouts, evicts reference-counted singleflight locks, and returns sanitized 400/500 errors.
- **Zero-Trust MCP Server (`context-mri mcp`) & Hardened Proxy (`context-mri mcp-proxy`)**:
  - **Symlink/NTFS-junction-safe root sandbox**: `context-mri mcp` enforces `os.path.realpath` containment within `CONTEXT_MRI_ALLOWED_ROOT` (defaulting to the current workspace directory) and rejects null bytes and path traversal.
  - **MCP 2025-06-18 Rug-Pull SHA-256 Pinning (`MCP006`)**: `context-mri mcp-proxy` hashes each downstream tool's canonical `title`, `description`, `inputSchema`, `outputSchema`, and `annotations` by default, quarantining any tool whose schema mutates mid-session until explicitly approved.
  - **Zero `TimeoutError` double-charge**: `mcp-proxy` never retries or restarts downstream calls after `TimeoutError`, preventing duplicate execution of non-idempotent tools.
  - **Zero secret reading in MCP discovery**: `audit-mcp --discover` inspects cached tool schemas and server transport metadata only — it never reads or prints `env` variables, API keys, or OAuth tokens from MCP client configs.
- **8-Channel Secret/PII Redaction & AST ReDoS Protection**:
  - Scrubs 22+ categories of PEM private keys, database/URL credentials, provider API tokens (OpenAI, Anthropic, Google, AWS, Stripe, GitHub, HuggingFace, Slack, JWT, Bearer/Basic, Azure SAS), structured JSON/env secrets, emails, phone numbers, and Windows/POSIX host user paths across all 8 output channels (default-on for SARIF 2.1.0, Visual Diff HTML, `context-mri mcp`, and `context-mri mcp-proxy`; opt-in via `--redact` on `scan`, `surgery`, `discover`, `watch`, `diff`, and `serve`).
  - User-supplied regular expressions (e.g., DriftRadar `--invariants`) pass through a stdlib regex-AST ReDoS guard (`validate_safe_regex`) rejecting nested quantifiers, quantified alternations, backreferences, and polynomial backtracking.
  - Untrusted trace text is escaped with breakout-proof CommonMark helpers for PR Markdown and full `<`/`>`/`&`/U+2028/U+2029 escaping inside inline HTML `<script>` JSON payloads.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, path traversal or sandbox bypass in `server.py` / `mcp_server.py`, secret leakage in `redactor.py`, ReDoS bypass, or command/schema injection in `mcp_proxy.py`), please report it privately via [GitHub Security Advisories](https://github.com/Ansel-Poiesis/context-mri/security/advisories/new) rather than opening a public issue.
