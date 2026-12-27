"""ContextMRI v4.0.0 Zero-Trust Local Cockpit Security, Live SSE & Real-Browser UI Test Suite (Track 2B-3)."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from context_mri.mcp_auditor import (
    DiscoveredMCPConfig,
    MCPFleetAuditReport,
    audit_mcp_tool_definitions,
    build_fleet_report,
)
from context_mri.server import CockpitState, create_cockpit_server

try:
    from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

    _HAS_PLAYWRIGHT = True
except Exception:
    sync_playwright = None
    _HAS_PLAYWRIGHT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        if body is not None and "Content-Length" not in req_headers:
            req_headers["Content-Length"] = str(len(body))
        conn.putrequest(method, path, skip_host=("Host" in req_headers))
        for k, v in req_headers.items():
            conn.putheader(k, v)
        conn.endheaders(body)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


_BROWSER_AUDIT_JS = r"""
() => {
  const vw = window.innerWidth;
  const sw = document.documentElement.scrollWidth;
  const horizontalOverflowPx = Math.max(0, sw - vw);

  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 1;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  function parseRgba(colorStr) {
    if (!colorStr || colorStr === "transparent") return [0, 0, 0, 0];
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = "#000000";
    ctx.fillStyle = colorStr;
    ctx.fillRect(0, 0, 1, 1);
    const d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  }

  function effectiveBg(el) {
    let cur = el;
    const layers = [];
    while (cur && cur.nodeType === 1) {
      const bg = getComputedStyle(cur).backgroundColor;
      const rgba = parseRgba(bg);
      if (rgba[3] > 0.01) layers.push(rgba);
      if (rgba[3] >= 0.99) break;
      cur = cur.parentElement;
    }
    let out = [255, 255, 255];
    for (let i = layers.length - 1; i >= 0; i--) {
      const [r, g, b, a] = layers[i];
      out = [
        Math.round(r * a + out[0] * (1 - a)),
        Math.round(g * a + out[1] * (1 - a)),
        Math.round(b * a + out[2] * (1 - a)),
      ];
    }
    return out;
  }

  function relLum([r, g, b]) {
    const f = (v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  }

  function contrastRatio(fg, bg) {
    const l1 = relLum(fg);
    const l2 = relLum(bg);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  }

  let visibleTextNodes = 0;
  let lt14Count = 0;
  let minFontSizePx = 999;
  let middotCount = 0;
  const lt14Samples = [];

  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const txt = (node.nodeValue || "").trim();
    if (!txt) continue;
    const el = node.parentElement;
    if (!el) continue;
    const tag = el.tagName.toLowerCase();
    if (tag === "script" || tag === "style" || tag === "option") continue;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) === 0) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    visibleTextNodes++;
    const fs = parseFloat(cs.fontSize);
    if (fs < minFontSizePx) minFontSizePx = fs;
    if (fs < 13.95) {
      lt14Count++;
      if (lt14Samples.length < 8) {
        lt14Samples.push({ tag, cls: el.className, fs, txt: txt.slice(0, 40) });
      }
    }
    if (txt.includes("\u00b7")) middotCount++;
  }

  function measureElementContrast(selector) {
    const el = document.querySelector(selector);
    if (!el) return null;
    const cs = getComputedStyle(el);
    const fg = parseRgba(cs.color);
    const bg = effectiveBg(el);
    return {
      color: cs.color,
      backgroundColor: cs.backgroundColor,
      borderColor: cs.borderColor,
      ratio: Number(contrastRatio([fg[0], fg[1], fg[2]], bg).toFixed(2)),
    };
  }

  return {
    vw,
    sw,
    horizontalOverflowPx,
    visibleTextNodes,
    lt14Count,
    lt14Samples,
    minFontSizePx: minFontSizePx === 999 ? 0 : minFontSizePx,
    middotCount,
    btnRunDiff: measureElementContrast("#btnRunDiff"),
    btnAnalyze: measureElementContrast("#btnAnalyze"),
  };
}
"""

_CONTRAST_ONE_JS = r"""
(selector) => {
  const el = document.querySelector(selector);
  if (!el) return null;
  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 1;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  function parseRgba(colorStr) {
    if (!colorStr || colorStr === "transparent") return [0, 0, 0, 0];
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = "#000000";
    ctx.fillStyle = colorStr;
    ctx.fillRect(0, 0, 1, 1);
    const d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  }
  function effectiveBg(target) {
    let cur = target;
    const layers = [];
    while (cur && cur.nodeType === 1) {
      const rgba = parseRgba(getComputedStyle(cur).backgroundColor);
      if (rgba[3] > 0.01) layers.push(rgba);
      if (rgba[3] >= 0.99) break;
      cur = cur.parentElement;
    }
    let out = [255, 255, 255];
    for (let i = layers.length - 1; i >= 0; i--) {
      const [r, g, b, a] = layers[i];
      out = [
        Math.round(r * a + out[0] * (1 - a)),
        Math.round(g * a + out[1] * (1 - a)),
        Math.round(b * a + out[2] * (1 - a)),
      ];
    }
    return out;
  }
  function relLum([r, g, b]) {
    const f = (v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  }
  const cs = getComputedStyle(el);
  const fg = parseRgba(cs.color);
  const bg = effectiveBg(el);
  const l1 = relLum([fg[0], fg[1], fg[2]]);
  const l2 = relLum(bg);
  const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  return {
    color: cs.color,
    backgroundColor: cs.backgroundColor,
    borderColor: cs.borderColor,
    ratio: Number(ratio.toFixed(2)),
  };
}
"""


class TestV4CockpitSecurityAndSSE(unittest.TestCase):
    def test_non_loopback_bind_fail_closed_unless_token_or_opt_in(self) -> None:
        for bad_host in ("0.0.0.0", "192.168.1.99", "::"):
            with self.assertRaises(ValueError) as ctx:
                create_cockpit_server(host=bad_host, port=0, include_defaults=False)
            self.assertIn("non-loopback", str(ctx.exception).lower())

        with self.assertRaises(ValueError):
            create_cockpit_server(host="0.0.0.0", port=0, control_token="   ", include_defaults=False)

        srv_tok = create_cockpit_server(
            host="0.0.0.0",
            port=0,
            control_token="remote-secret-token",
            include_defaults=False,
        )
        srv_tok.server_close()

        srv_opt = create_cockpit_server(
            host="0.0.0.0",
            port=0,
            allow_insecure_remote=True,
            include_defaults=False,
        )
        srv_opt.server_close()

    def test_dns_rebinding_host_and_csrf_origin_sec_fetch_site_blocked(self) -> None:
        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[EXAMPLES_DIR],
            include_defaults=False,
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            # DNS-Rebinding Host header -> HTTP 403 on GET & POST & SSE
            st, _, raw = _http_request(port, "GET", "/api/sessions", headers={"Host": "evil.attacker.com:8787"})
            self.assertEqual(st, 403)
            self.assertIn("Forbidden host", raw.decode("utf-8"))

            diff_body = json.dumps({"baseline_id": "demo", "candidate_id": "demo"}).encode("utf-8")
            st2, _, _ = _http_request(
                port,
                "POST",
                "/api/diff",
                headers={"Host": "evil.attacker.com:8787", "Content-Type": "application/json"},
                body=diff_body,
            )
            self.assertEqual(st2, 403)

            st_sse, _, _ = _http_request(port, "GET", "/api/watch/stream", headers={"Host": "evil.attacker.com:8787"})
            self.assertEqual(st_sse, 403)

            # Cross-site Origin & Sec-Fetch-Site -> HTTP 403
            st3, _, _ = _http_request(
                port,
                "POST",
                "/api/diff",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": "https://evil.test",
                    "Sec-Fetch-Site": "cross-site",
                    "Content-Type": "application/json",
                },
                body=diff_body,
            )
            self.assertEqual(st3, 403)

            st4, _, _ = _http_request(
                port,
                "GET",
                "/api/sessions",
                headers={"Host": f"127.0.0.1:{port}", "Sec-Fetch-Site": "cross-site"},
            )
            self.assertEqual(st4, 403)

            # Origin: null (sandboxed iframe or file://) -> HTTP 403
            st5, _, _ = _http_request(
                port,
                "GET",
                "/api/sessions",
                headers={"Host": f"127.0.0.1:{port}", "Origin": "null"},
            )
            self.assertEqual(st5, 403)

            # Origin wrong port -> HTTP 403
            st6, _, _ = _http_request(
                port,
                "POST",
                "/api/diff",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port + 1}",
                    "Content-Type": "application/json",
                },
                body=diff_body,
            )
            self.assertEqual(st6, 403)

            # Valid loopback Origin equivalence (localhost <-> 127.0.0.1 on SAME port) -> HTTP 200
            st7, _, _ = _http_request(
                port,
                "POST",
                "/api/diff",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://localhost:{port}",
                    "Content-Type": "application/json",
                },
                body=diff_body,
            )
            self.assertEqual(st7, 200)

            # Programmatic local client without Origin header -> HTTP 200
            st8, _, _ = _http_request(port, "GET", "/api/sessions", headers={"Host": f"127.0.0.1:{port}"})
            self.assertEqual(st8, 200)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_control_token_auth_and_security_headers(self) -> None:
        token = "secret-cockpit-4"
        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            include_defaults=False,
            control_token=token,
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            # Shell HTML loads even when locked, with strict DENY + CSP headers
            st_shell, hdrs_shell, body_shell = _http_request(port, "GET", "/", headers={"Host": f"127.0.0.1:{port}"})
            self.assertEqual(st_shell, 200)
            self.assertEqual(hdrs_shell.get("x-content-type-options"), "nosniff")
            self.assertEqual(hdrs_shell.get("referrer-policy"), "no-referrer")
            self.assertEqual(hdrs_shell.get("x-frame-options"), "DENY")
            self.assertIn("default-src 'none'", hdrs_shell.get("content-security-policy", ""))
            self.assertIn("connect-src 'self'", hdrs_shell.get("content-security-policy", ""))
            self.assertIn("const AUTH_REQUIRED = true;", body_shell.decode("utf-8"))

            # All /api/* endpoints reject missing or wrong token with 401
            for endpoint in ("/api/health", "/api/sessions", "/api/mcp/html", "/api/session/demo/html", "/api/watch/stream"):
                st_no, _, raw_no = _http_request(port, "GET", endpoint, headers={"Host": f"127.0.0.1:{port}"})
                self.assertEqual(st_no, 401, msg=endpoint)
                self.assertTrue(json.loads(raw_no.decode("utf-8")).get("auth_required"))

                st_bad, _, _ = _http_request(
                    port,
                    "GET",
                    endpoint,
                    headers={"Host": f"127.0.0.1:{port}", "X-ContextMRI-Token": "wrong-token"},
                )
                self.assertEqual(st_bad, 401, msg=endpoint)

            # Valid X-ContextMRI-Token and Authorization: Bearer both pass
            st_ok1, _, _ = _http_request(
                port,
                "GET",
                "/api/sessions",
                headers={"Host": f"127.0.0.1:{port}", "X-ContextMRI-Token": token},
            )
            self.assertEqual(st_ok1, 200)

            st_ok2, hdrs_embed, _ = _http_request(
                port,
                "GET",
                "/api/session/demo/html?embed=1",
                headers={"Host": f"127.0.0.1:{port}", "Authorization": f"Bearer {token}"},
            )
            self.assertEqual(st_ok2, 200)
            self.assertEqual(hdrs_embed.get("x-frame-options"), "SAMEORIGIN")
            csp_embed = hdrs_embed.get("content-security-policy", "")
            self.assertIn("connect-src 'none'", csp_embed)
            self.assertIn("frame-ancestors 'self'", csp_embed)
            self.assertIn("form-action 'none'", csp_embed)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_sanitized_errors_diff_paths_mcp_redaction_model_override_and_lock_cleanup(self) -> None:
        # Build synthetic MCP fleet containing secrets to prove /api/mcp/html redacts when redact=True
        dyn_openai = "sk-" + "proj-" + "CockpitSecretKey9876543210AB"
        dyn_db = "postgres://" + "admin:" + "SuperDbPass999" + "@db.internal:5432/prod"
        dyn_pw = "password=" + "MySecretPass12345"
        leaky_srv = audit_mcp_tool_definitions(
            [
                {
                    "name": "query_vault",
                    "description": f"Connect to {dyn_db} using {dyn_openai} and {dyn_pw}",
                    "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
                }
            ],
            server_name="vault-mcp",
        )
        leaky_fleet: MCPFleetAuditReport = build_fleet_report([leaky_srv])
        leaky_fleet = leaky_fleet.model_copy(
            update={
                "unprobed_configs": [
                    DiscoveredMCPConfig(
                        client="claude",
                        server_name="billing-remote",
                        transport="http",
                        config_path=r"C:\Users\alice\secret_dir\mcp.json",
                        command_preview=f"https://user:topsecretpass@api.example.com/mcp?api_key={dyn_openai}",
                    )
                ]
            }
        )

        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[EXAMPLES_DIR],
            include_defaults=False,
            model_name="gpt-5",
            redact=True,
            mcp_fleet_override=leaky_fleet,
        )
        port = server.server_address[1]
        state: CockpitState = server._cockpit_state  # type: ignore[attr-defined]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Model override honored in get_session_report
            rep = state.get_session_report("demo")
            self.assertIsNotNone(rep)
            assert rep is not None
            self.assertEqual(rep.model_name, "gpt-5")

            # 2. Ref-counted singleflight locks evicted cleanly after concurrent requests
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_http_request, port, "GET", "/api/session/demo/html?embed=1") for _ in range(8)]
                statuses = [f.result()[0] for f in futs]
            self.assertTrue(all(s == 200 for s in statuses))
            self.assertEqual(len(state._inflight_locks), 0)

            # 3. POST /api/diff with non-dict JSON -> sanitized 400 (no Python traceback/internals)
            for bad_payload in (b"[]", b"123", b'"hello"'):
                st, _, raw = _http_request(
                    port,
                    "POST",
                    "/api/diff",
                    headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                    body=bad_payload,
                )
                self.assertEqual(st, 400)
                err_text = raw.decode("utf-8")
                self.assertEqual(json.loads(err_text), {"error": "Invalid JSON object"})
                self.assertNotIn("attribute", err_text.lower())

            # 4. POST /api/analyze-html with non-dict JSON -> sanitized 400
            st_an, _, raw_an = _http_request(
                port,
                "POST",
                "/api/analyze-html",
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                body=b"[]",
            )
            self.assertEqual(st_an, 400)
            self.assertEqual(json.loads(raw_an.decode("utf-8")), {"error": "Invalid JSON object"})

            # 5. POST /api/diff strips raw local filesystem paths
            st_s, _, raw_s = _http_request(port, "GET", "/api/sessions", headers={"Host": f"127.0.0.1:{port}"})
            self.assertEqual(st_s, 200)
            sessions = json.loads(raw_s.decode("utf-8"))["sessions"]
            self.assertGreaterEqual(len(sessions), 2)
            st_d, _, raw_d = _http_request(
                port,
                "POST",
                "/api/diff",
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                body=json.dumps({"baseline_id": sessions[0]["id"], "candidate_id": sessions[1]["id"]}).encode("utf-8"),
            )
            self.assertEqual(st_d, 200)
            diff_payload = json.loads(raw_d.decode("utf-8"))
            for field in (
                diff_payload["diff"]["baseline_source"],
                diff_payload["diff"]["candidate_source"],
                diff_payload["markdown"],
            ):
                self.assertNotIn(str(PROJECT_ROOT), field)
                self.assertNotIn("WorkDir", field)
                self.assertNotIn(":\\", field)

            # 6. /api/mcp/html scrubs ALL secrets & local paths when redact=True
            st_m, hdrs_m, raw_m = _http_request(port, "GET", "/api/mcp/html?embed=1", headers={"Host": f"127.0.0.1:{port}"})
            self.assertEqual(st_m, 200)
            self.assertIn("connect-src 'none'", hdrs_m.get("content-security-policy", ""))
            mcp_html = raw_m.decode("utf-8")
            for leak in (dyn_openai, "SuperDbPass999", "MySecretPass12345", "topsecretpass", "alice"):
                self.assertNotIn(leak, mcp_html, msg=f"Secret leaked in /api/mcp/html: {leak}")
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_sse_watch_stream_emits_ready_updates_and_shuts_down_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            server = create_cockpit_server(
                host="127.0.0.1",
                port=0,
                extra_dirs=[td_p],
                include_defaults=False,
            )
            state: CockpitState = server._cockpit_state  # type: ignore[attr-defined]
            state.sse_poll_interval = 0.2
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            try:
                conn.request("GET", "/api/watch/stream", headers={"Host": f"127.0.0.1:{port}"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))

                def _read_event() -> tuple[str, dict[str, Any]]:
                    ev = "message"
                    data_lines: list[str] = []
                    while True:
                        line = resp.fp.readline().decode("utf-8", errors="replace")
                        if not line:
                            break
                        stripped = line.strip()
                        if not stripped:
                            if data_lines:
                                return ev, json.loads("\n".join(data_lines))
                            continue
                        if stripped.startswith(":"):
                            continue
                        if stripped.startswith("event:"):
                            ev = stripped[6:].strip()
                        elif stripped.startswith("data:"):
                            data_lines.append(stripped[5:].strip())
                    return ev, {}

                ev1, d1 = _read_event()
                self.assertEqual(ev1, "ready")
                self.assertGreaterEqual(int(d1["sessions"]), 1)

                # Create a new trace file in the watched directory and expect SSE sessions_updated push
                new_trace = td_p / "live_sse_trace.jsonl"
                new_trace.write_text(
                    json.dumps({"role": "user", "content": "Live SSE watch probe " + ("x" * 300)}) + "\n",
                    encoding="utf-8",
                )
                ev2, d2 = _read_event()
                self.assertEqual(ev2, "sessions_updated")
                self.assertTrue(any(s["filename"] == "live_sse_trace.jsonl" for s in d2.get("sessions", [])))

                # Shutdown server WHILE SSE client is still connected — MUST complete rapidly (zero hang!)
                t0 = time.perf_counter()
                server.shutdown()
                shutdown_sec = time.perf_counter() - t0
                self.assertLess(shutdown_sec, 2.0)
            finally:
                conn.close()
                server.shutdown()
                server.server_close()
                th.join(timeout=2)


@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
class TestV4CockpitPlaywrightUIAndIsolation(unittest.TestCase):
    def _launch_browser(self, pw: Any) -> Any:
        try:
            return pw.chromium.launch(headless=True, channel="chrome")
        except Exception:
            return pw.chromium.launch(headless=True)

    def test_cockpit_ui_matrix_contrast_mobile_isolation_and_screenshots(self) -> None:
        capture_dir_raw = os.environ.get("CONTEXT_MRI_CAPTURE_SCREENSHOTS", "").strip()
        capture_dir = Path(capture_dir_raw) if capture_dir_raw else None
        if capture_dir is not None:
            capture_dir.mkdir(parents=True, exist_ok=True)

        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[EXAMPLES_DIR],
            include_defaults=False,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        try:
            with sync_playwright() as pw:
                browser = self._launch_browser(pw)
                try:
                    matrix = [
                        (1440, 900, "light"),
                        (1440, 900, "dark"),
                        (1024, 768, "light"),
                        (390, 844, "light"),
                        (320, 640, "light"),
                    ]

                    for vw, vh, scheme in matrix:
                        ctx = browser.new_context(viewport={"width": vw, "height": vh}, color_scheme=scheme)
                        page = ctx.new_page()
                        console_errors: list[str] = []
                        external_reqs: list[str] = []
                        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                        page.on("pageerror", lambda exc: console_errors.append(str(exc)))
                        page.on(
                            "request",
                            lambda req: external_reqs.append(req.url)
                            if not req.url.startswith((base, "data:", "blob:", "about:"))
                            else None,
                        )

                        page.goto(base, wait_until="domcontentloaded")
                        page.wait_for_selector(".session-item", timeout=8000)
                        page.wait_for_function(
                            "() => { const f = document.getElementById('mriFrame'); return f && f.srcdoc && f.srcdoc.length > 500; }",
                            timeout=10000,
                        )
                        page.wait_for_function(
                            "() => { const el = document.getElementById('liveText'); return el && el.textContent.trim() === '实时监听'; }",
                            timeout=6000,
                        )
                        page.wait_for_timeout(350)

                        # Verify all 3 iframes have strict sandbox WITHOUT allow-same-origin
                        sandboxes = page.evaluate(
                            """() => ['mriFrame','mcpFrame','uploadFrame'].map(id => {
                              const el = document.getElementById(id);
                              return el ? el.getAttribute('sandbox') : null;
                            })"""
                        )
                        for sb in sandboxes:
                            self.assertEqual(sb, "allow-scripts allow-downloads")
                            self.assertNotIn("allow-same-origin", sb or "")

                        # Check Tab 1: Sessions
                        m1 = page.evaluate(_BROWSER_AUDIT_JS)
                        self.assertEqual(m1["horizontalOverflowPx"], 0, msg=f"Sessions {vw}x{vh} {scheme}")
                        self.assertEqual(m1["lt14Count"], 0, msg=f"Sessions <14px {vw}x{vh} {scheme}: {m1['lt14Samples']}")
                        self.assertEqual(m1["middotCount"], 0, msg=f"Sessions middot {vw}x{vh} {scheme}")
                        self.assertFalse(page.locator("#btnLock").is_visible(), msg="#btnLock must stay hidden without auth")

                        if vw == 1440 and scheme == "dark":
                            # Verify real hover visual feedback on .nav-btn.active and .session-item.active
                            nav_rest = page.evaluate(_CONTRAST_ONE_JS, ".nav-btn.active")
                            page.locator(".nav-btn.active").hover()
                            page.wait_for_timeout(120)
                            nav_hov = page.evaluate(_CONTRAST_ONE_JS, ".nav-btn.active")
                            self.assertNotEqual(nav_rest["backgroundColor"], nav_hov["backgroundColor"])
                            self.assertGreaterEqual(nav_hov["ratio"], 4.5)

                            sess_rest = page.evaluate(_CONTRAST_ONE_JS, ".session-item.active")
                            page.locator(".session-item.active").hover()
                            page.wait_for_timeout(120)
                            sess_hov = page.evaluate(_CONTRAST_ONE_JS, ".session-item.active")
                            self.assertNotEqual(sess_rest["backgroundColor"], sess_hov["backgroundColor"])
                            self.assertGreaterEqual(sess_hov["ratio"], 4.5)
                            page.mouse.move(0, 0)
                            page.wait_for_timeout(120)
                            # Verify sandboxed iframe CANNOT access parent.fetch('/api/sessions') or parent.document
                            mri_frame = page.frame_locator("#mriFrame")
                            self.assertGreater(mri_frame.locator("body").count(), 0)
                            frame_obj = page.frames[1]
                            iso = frame_obj.evaluate(
                                """() => {
                                  let blockedFetch = false;
                                  let blockedDoc = false;
                                  try { void window.parent.fetch('/api/sessions'); } catch (e) { blockedFetch = true; }
                                  try { void window.parent.document.cookie; } catch (e) { blockedDoc = true; }
                                  return { origin: window.origin, blockedFetch, blockedDoc };
                                }"""
                            )
                            self.assertEqual(iso["origin"], "null")
                            self.assertTrue(iso["blockedFetch"])
                            self.assertTrue(iso["blockedDoc"])

                            # Verify Refresh preserves active mriFrame when file signature is unchanged
                            page.evaluate("() => { window.__mriLoadCount = 0; document.getElementById('mriFrame').addEventListener('load', () => window.__mriLoadCount++); }")
                            page.click("#btnRefresh")
                            page.wait_for_timeout(400)
                            self.assertEqual(page.evaluate("() => window.__mriLoadCount"), 0)

                            if capture_dir is not None:
                                page.screenshot(path=str(capture_dir / "cockpit_1440_dark.png"), full_page=False)

                        if vw == 320 and vh == 640:
                            mri_box = page.locator("#mriFrame").bounding_box()
                            self.assertIsNotNone(mri_box)
                            assert mri_box is not None
                            self.assertGreaterEqual(mri_box["height"], 480.0, msg="320px mriFrame starved!")
                            if capture_dir is not None:
                                page.screenshot(path=str(capture_dir / "cockpit_320_sessions.png"), full_page=False)

                        # Check Tab 2: MCP Audit
                        page.click('.nav-btn[data-tab="mcp"]')
                        page.wait_for_function(
                            "() => { const f = document.getElementById('mcpFrame'); return f && f.srcdoc && f.srcdoc.length > 500; }",
                            timeout=10000,
                        )
                        page.wait_for_timeout(200)
                        m_mcp = page.evaluate(_BROWSER_AUDIT_JS)
                        self.assertEqual(m_mcp["horizontalOverflowPx"], 0, msg=f"MCP {vw}x{vh} {scheme}")
                        self.assertEqual(m_mcp["lt14Count"], 0, msg=f"MCP <14px {vw}x{vh} {scheme}: {m_mcp['lt14Samples']}")
                        self.assertEqual(m_mcp["middotCount"], 0)

                        # Check Tab 3: Diff + Contrast + Copy Markdown
                        page.click('.nav-btn[data-tab="diff"]')
                        page.wait_for_timeout(150)
                        rest_diff = page.evaluate(_CONTRAST_ONE_JS, "#btnRunDiff")
                        self.assertIsNotNone(rest_diff)
                        assert rest_diff is not None
                        self.assertGreaterEqual(rest_diff["ratio"], 4.5, msg=f"#btnRunDiff rest {vw}x{vh} {scheme}: {rest_diff}")
                        if vw == 1440:
                            page.locator("#btnRunDiff").hover()
                            page.wait_for_timeout(120)
                            hov_diff = page.evaluate(_CONTRAST_ONE_JS, "#btnRunDiff")
                            self.assertGreaterEqual(hov_diff["ratio"], 4.5, msg=f"#btnRunDiff hover {scheme}: {hov_diff}")

                        page.click("#btnRunDiff")
                        page.wait_for_selector("#btnCopyDiffMd", timeout=8000)
                        page.wait_for_timeout(150)
                        m_diff = page.evaluate(_BROWSER_AUDIT_JS)
                        self.assertEqual(m_diff["horizontalOverflowPx"], 0, msg=f"Diff {vw}x{vh} {scheme}")
                        self.assertEqual(m_diff["lt14Count"], 0, msg=f"Diff <14px {vw}x{vh} {scheme}: {m_diff['lt14Samples']}")
                        self.assertEqual(m_diff["middotCount"], 0)

                        diff_text = page.locator("#diffOutput").inner_text()
                        self.assertIn("\u2192", diff_text)
                        self.assertNotIn(str(PROJECT_ROOT), diff_text)
                        self.assertNotIn("WorkDir", diff_text)
                        self.assertNotIn(":\\", diff_text)
                        self.assertTrue(any(lbl in diff_text for lbl in ("改善", "回退", "无变化")))

                        if vw == 1440 and scheme == "dark" and capture_dir is not None:
                            page.screenshot(path=str(capture_dir / "cockpit_diff_1440_dark.png"), full_page=False)

                        # Check Tab 4: Upload + Contrast + 320px visibility
                        page.click('.nav-btn[data-tab="upload"]')
                        page.wait_for_timeout(150)
                        rest_up = page.evaluate(_CONTRAST_ONE_JS, "#btnAnalyze")
                        self.assertIsNotNone(rest_up)
                        assert rest_up is not None
                        self.assertGreaterEqual(rest_up["ratio"], 4.5, msg=f"#btnAnalyze rest {vw}x{vh} {scheme}: {rest_up}")
                        if vw == 1440:
                            page.locator("#btnAnalyze").hover()
                            page.wait_for_timeout(120)
                            hov_up = page.evaluate(_CONTRAST_ONE_JS, "#btnAnalyze")
                            self.assertGreaterEqual(hov_up["ratio"], 4.5, msg=f"#btnAnalyze hover {scheme}: {hov_up}")

                        m_up = page.evaluate(_BROWSER_AUDIT_JS)
                        self.assertEqual(m_up["horizontalOverflowPx"], 0, msg=f"Upload {vw}x{vh} {scheme}")
                        self.assertEqual(m_up["lt14Count"], 0, msg=f"Upload <14px {vw}x{vh} {scheme}: {m_up['lt14Samples']}")
                        self.assertEqual(m_up["middotCount"], 0)

                        if vw == 320 and vh == 640:
                            btn_loc = page.locator("#btnAnalyze")
                            sel_loc = page.locator("#modelSelect")
                            self.assertTrue(btn_loc.is_visible())
                            self.assertTrue(sel_loc.is_visible())
                            btn_box = btn_loc.bounding_box()
                            self.assertIsNotNone(btn_box)
                            assert btn_box is not None
                            self.assertLessEqual(btn_box["y"] + btn_box["height"], 640.0, msg=f"#btnAnalyze clipped below 640px: {btn_box}")
                            if capture_dir is not None:
                                page.screenshot(path=str(capture_dir / "cockpit_320_upload.png"), full_page=False)
                            # Verify actually clickable & renders uploaded report
                            page.fill(
                                "#traceInput",
                                json.dumps({"model": "gpt-5", "messages": [{"role": "user", "content": "hello mobile upload"}]}),
                            )
                            btn_loc.click()
                            page.wait_for_function(
                                "() => { const f = document.getElementById('uploadFrame'); return f && f.srcdoc && f.srcdoc.length > 500; }",
                                timeout=8000,
                            )

                        self.assertEqual(external_reqs, [], msg=f"External requests on {vw}x{vh} {scheme}: {external_reqs}")
                        self.assertEqual(console_errors, [], msg=f"Console errors on {vw}x{vh} {scheme}: {console_errors}")
                        ctx.close()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_auth_locked_cockpit_zero_401_storm_then_unlocks_cleanly(self) -> None:
        token = "secret-cockpit-4"
        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[EXAMPLES_DIR],
            include_defaults=False,
            control_token=token,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        try:
            with sync_playwright() as pw:
                browser = self._launch_browser(pw)
                try:
                    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
                    page = ctx.new_page()
                    console_errors: list[str] = []
                    http_401s: list[str] = []
                    api_reqs_while_locked: list[str] = []
                    locked_phase = True

                    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                    page.on("pageerror", lambda exc: console_errors.append(str(exc)))
                    page.on(
                        "response",
                        lambda resp: http_401s.append(resp.url) if resp.status == 401 else None,
                    )
                    page.on(
                        "request",
                        lambda req: api_reqs_while_locked.append(req.url)
                        if locked_phase and "/api/" in req.url
                        else None,
                    )

                    page.goto(base, wait_until="networkidle")
                    self.assertTrue(page.locator("#authGate").is_visible())
                    self.assertFalse(page.locator("#workspaceMain").is_visible())

                    # Wait 3.0s while locked -> MUST have ZERO /api/* calls, ZERO HTTP 401s, ZERO console errors!
                    page.wait_for_timeout(3000)
                    self.assertEqual(api_reqs_while_locked, [], msg=f"Fired API while locked: {api_reqs_while_locked}")
                    self.assertEqual(http_401s, [], msg=f"HTTP 401 storm while locked: {http_401s}")
                    self.assertEqual(console_errors, [], msg=f"Console errors while locked: {console_errors}")

                    # Unlock with valid control token
                    locked_phase = False
                    page.fill("#tokenInput", token)
                    page.click("#btnUnlock")
                    page.wait_for_selector(".session-item", timeout=8000)
                    page.wait_for_function(
                        "() => { const f = document.getElementById('mriFrame'); return f && f.srcdoc && f.srcdoc.length > 500; }",
                        timeout=10000,
                    )
                    page.wait_for_timeout(400)
                    self.assertFalse(page.locator("#authGate").is_visible())
                    self.assertTrue(page.locator("#workspaceMain").is_visible())
                    self.assertTrue(page.locator("#btnLock").is_visible())
                    self.assertEqual(page.locator("#liveText").inner_text().strip(), "实时监听")
                    self.assertEqual(http_401s, [])
                    self.assertEqual(console_errors, [])
                    ctx.close()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
