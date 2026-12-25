# Security Policy

## Security Posture

ContextMRI is designed to run **100% locally and offline** on sensitive coding-agent logs and MCP schemas:

- **No telemetry or outbound calls** during scanning, surgery, HTML rendering, MCP auditing (`--discover` / `stdio`), or cockpit serving.
- **Loopback-only cockpit**: `context-mri serve` binds strictly to `127.0.0.1` by default, enforces an opaque allowlist for session IDs (zero arbitrary filesystem path reads), caps upload payloads at 20 MB, and sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Frame-Options: SAMEORIGIN`.
- **Zero secret reading in MCP discovery**: `audit-mcp --discover` inspects cached tool schemas and server transport metadata only — it never reads or prints `env` variables, API keys, or OAuth tokens from MCP client configs.
- **Share-safe redaction**: pass `--redact` on `scan`, `surgery`, `discover`, or `serve` to recursively scrub 13 categories of API keys, database URLs, private PEM blocks, JWTs, emails, phone numbers, and local user paths before sharing reports.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, path traversal in `server.py`, secret leakage in `--redact`, or command injection in `mcp-proxy`), please report it privately via [GitHub Security Advisories](https://github.com/Ansel-Poiesis/context-mri/security/advisories/new) rather than opening a public issue.
