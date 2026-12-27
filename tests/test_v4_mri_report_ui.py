"""ContextMRI v4.0.0 MRI Offline HTML Workbench UI, WCAG AA Contrast, Gen-4 Insights & Sandbox Tests."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from context_mri.analyzer import analyze_blocks, analyze_trace
from context_mri.cache_economics import compute_cache_economics
from context_mri.models import (
    ChaosCorrelationSummary,
    ContextBlock,
    MRIScanReport,
    TraceTreeNode,
    TraceTreeSummary,
)
from context_mri.reporter import _build_html_payload, render_html_report
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery

try:
    from playwright.sync_api import sync_playwright

    _HAS_PLAYWRIGHT = True
except ImportError:
    _HAS_PLAYWRIGHT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"


def _make_gen4_rich_report(*, include_xss: bool = False) -> MRIScanReport:
    """Build a realistic trace exercising Gen-4 chaos, subagent tree, reasoning tax, cache cliffs, and invariants."""
    xss_tag = '<img src=x onerror="window.__xss=2">' if include_xss else ""
    sid = f'sess_gen4_{"</script><script>window.__xss=1</script>" if include_xss else "20261227"}'
    blocks = [
        ContextBlock(
            block_id="blk_000",
            index=0,
            turn_index=0,
            role="system",
            block_type="system",
            content=f"CRITICAL: Always preserve billing invariants REFUND_POL#p2:T1:R3C2 and INV-2026#p1. {xss_tag}",
            tokens=80,
            char_count=120,
            has_constraint=True,
            constraint_snippets=["Always preserve billing invariants REFUND_POL#p2:T1:R3C2"],
        ),
        ContextBlock(
            block_id="blk_001",
            index=1,
            turn_index=1,
            role="user",
            block_type="user",
            content=f"Audit invoice settlement and keep REFUND_POL#p2:T1:R3C2 intact. {xss_tag}",
            tokens=60,
            char_count=90,
            has_constraint=True,
            constraint_snippets=["keep REFUND_POL#p2:T1:R3C2 intact"],
        ),
        ContextBlock(
            block_id="blk_002",
            index=2,
            turn_index=1,
            role="assistant",
            block_type="tool_call",
            content='read_file({"path": "src/billing.py"})',
            tokens=30,
            char_count=40,
            tool_name=f"read_file{xss_tag}",
            tool_call_id="tc_1",
            tool_target=f"src/billing.py{xss_tag}",
            metadata={"tool_input": {"path": "src/billing.py"}},
        ),
        ContextBlock(
            block_id="blk_003",
            index=3,
            turn_index=1,
            role="tool",
            block_type="tool_result",
            content=("\n".join(f"LOG {i}: verbose billing check line with REFUND_POL#p2:T1:R3C2" for i in range(90))) + xss_tag,
            tokens=1400,
            char_count=5600,
            tool_name=f"read_file{xss_tag}",
            tool_call_id="tc_1",
            tool_target=f"src/billing.py{xss_tag}",
        ),
        ContextBlock(
            block_id="blk_004",
            index=4,
            turn_index=2,
            role="user",
            block_type="user",
            content="MUST NOT drop any audit rows; verify INV-2026#p1 before writing output.",
            tokens=55,
            char_count=95,
            has_constraint=True,
            constraint_snippets=["MUST NOT drop any audit rows"],
        ),
        ContextBlock(
            block_id="blk_005",
            index=5,
            turn_index=2,
            role="assistant",
            block_type="tool_call",
            content='read_file({"path": "src/billing.py"})',
            tokens=30,
            char_count=40,
            tool_name="read_file",
            tool_call_id="tc_2",
            tool_target="src/billing.py",
            metadata={"tool_input": {"path": "src/billing.py"}},
        ),
        ContextBlock(
            block_id="blk_006",
            index=6,
            turn_index=2,
            role="tool",
            block_type="tool_result",
            content="Fresh read result for REFUND_POL#p2:T1:R3C2 and INV-2026#p1.",
            tokens=120,
            char_count=180,
            tool_name="read_file",
            tool_call_id="tc_2",
            tool_target="src/billing.py",
        ),
        ContextBlock(
            block_id="blk_007",
            index=7,
            turn_index=3,
            role="assistant",
            block_type="assistant",
            content="Completed billing audit verification cleanly.",
            tokens=45,
            char_count=60,
        ),
    ]
    rep = analyze_blocks(
        blocks,
        session_id=sid,
        source_path="gen4_test.jsonl",
        source_format="anthropic_jsonl",
        model_name="claude-sonnet-4-5",
    )
    return rep.model_copy(
        update={
            "reasoning_tax_ratio": 0.42,
            "cache_cliffs": [{"call_index": 3, "turn_index": 2, "drop_pp": 62.5}],
            "chaos_correlation": ChaosCorrelationSummary(
                has_chaos_events=True,
                total_fault_events=3,
                fault_types=[f"tool_timeout{xss_tag}", "rate_limit_429"],
                rule_ids=["TOXI-01"],
                owasp_asi=["ASI01", f"ASI05{xss_tag}"],
                owasp_mcp=["MCP02"],
                attributed_retry_tokens=420,
                attributed_dangling_calls=1,
            ),
            "trace_tree": TraceTreeSummary(
                has_tree=True,
                node_count=5,
                branch_count=2,
                context_amplification_factor=2.45,
                shared_prefix_duplicated_tokens=1840,
                nodes=[TraceTreeNode(node_id="root", label="main", block_count=8, tokens=rep.total_tokens)],
            ),
        }
    )


def _make_mega_gzip_report() -> MRIScanReport:
    """Build a >160-block session with verbose & stale tool bloat that triggers gzip + DecompressionStream hydration."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "CRITICAL: Never mutate production billing ledger."}
    ]
    for i in range(60):
        msgs.append({"role": "user", "content": f"Inspect shared_target.py iteration {i}."})
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"tc_{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "shared_target.py"})},
                    }
                ],
            }
        )
        line_count = 140 if i == 5 else 24
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"tc_{i}",
                "name": "read_file",
                "content": f"# shared_target.py read #{i}\n" + ("\n".join(f"INFO row={j}: noisy repeated log payload abcdef0123456789" for j in range(line_count))),
            }
        )
    rep = analyze_trace(
        json.dumps({"model": "claude-sonnet-4-5", "messages": msgs}),
        format_hint="openai",
        is_raw_text=True,
    )
    return rep.model_copy(update={"session_id": "mega_gzip_sandbox_test"})


def _launch_browser(pw: Any) -> Any:
    for kwargs in ({"channel": "chrome"}, {}):
        try:
            return pw.chromium.launch(headless=True, **kwargs)
        except Exception:
            continue
    raise RuntimeError("No Chromium/Chrome executable available for Playwright")


_BROWSER_AUDIT_JS = r"""
() => {
  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 1;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  function parseCssColor(str) {
    if (!str || str === "transparent" || str === "rgba(0, 0, 0, 0)") return [0, 0, 0, 0];
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = "#000000";
    ctx.fillStyle = str;
    ctx.fillRect(0, 0, 1, 1);
    const d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  }

  function composite(fg, bg) {
    const a = fg[3];
    return [
      Math.round(fg[0] * a + bg[0] * (1 - a)),
      Math.round(fg[1] * a + bg[1] * (1 - a)),
      Math.round(fg[2] * a + bg[2] * (1 - a)),
      1,
    ];
  }

  function effectiveBg(el) {
    const chain = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseCssColor(getComputedStyle(cur).backgroundColor);
      if (bg[3] > 0) chain.push(bg);
      cur = cur.parentElement;
    }
    let acc = [255, 255, 255, 1];
    for (let i = chain.length - 1; i >= 0; i--) {
      acc = composite(chain[i], acc);
    }
    return acc;
  }

  function relLum(rgb) {
    const c = [rgb[0], rgb[1], rgb[2]].map(v => {
      const s = v / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }

  function contrast(el) {
    const cs = getComputedStyle(el);
    const bg = effectiveBg(el);
    const fgRaw = parseCssColor(cs.color);
    const fg = composite(fgRaw, bg);
    const l1 = relLum(fg);
    const l2 = relLum(bg);
    return {
      ratio: Number(((Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05)).toFixed(2)),
      fg: cs.color,
      bg: cs.backgroundColor,
      fgRgb: fg.slice(0, 3),
      bgRgb: bg.slice(0, 3),
    };
  }

  // Check visible text sizes (HTML + SVG text)
  const lt14 = [];
  let minFontSize = Infinity;
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
  let node = walker.currentNode;
  while (node) {
    const cs = getComputedStyle(node);
    const hidden = cs.display === "none" || cs.visibility === "hidden" || node.hasAttribute("hidden");
    if (!hidden) {
      const rect = node.getBoundingClientRect();
      const hasDirectText = Array.from(node.childNodes).some(
        n => n.nodeType === 3 && n.textContent.trim().length > 0
      );
      const isControl = ["INPUT", "SELECT", "BUTTON", "TEXTAREA"].includes(node.tagName);
      if ((hasDirectText || isControl) && rect.width > 0 && rect.height > 0) {
        const fs = parseFloat(cs.fontSize);
        if (Number.isFinite(fs)) {
          if (fs < minFontSize) minFontSize = fs;
          if (fs < 13.95) {
            lt14.push({
              tag: node.tagName,
              id: node.id || "",
              cls: typeof node.className === "string" ? node.className : "",
              fs,
              text: (node.textContent || "").trim().slice(0, 40),
            });
          }
        }
      }
    }
    node = walker.nextNode();
  }

  // Also check SVG <text> nodes
  for (const t of document.querySelectorAll("svg text")) {
    const rect = t.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      const fs = parseFloat(getComputedStyle(t).fontSize);
      if (Number.isFinite(fs)) {
        if (fs < minFontSize) minFontSize = fs;
        if (fs < 13.95) {
          lt14.push({ tag: "SVG:TEXT", id: "", cls: "", fs, text: (t.textContent || "").trim().slice(0, 40) });
        }
      }
    }
  }

  // Attention SVG label-vs-curve collision check
  const attnSvg = document.getElementById("attentionSvg");
  let attnCollision = { checked: false, labelOverlapsCurve: false, labelsOverlapEachOther: false };
  if (attnSvg) {
    const poly = attnSvg.querySelector("polyline");
    const texts = Array.from(attnSvg.querySelectorAll("text"));
    const zoneTexts = texts.filter(t => ["开头", "结尾"].includes(t.textContent.trim()) || t.textContent.includes("中段低谷"));
    if (poly && zoneTexts.length === 3) {
      const polyRect = poly.getBoundingClientRect();
      const zRects = zoneTexts.map(t => ({ text: t.textContent.trim(), r: t.getBoundingClientRect() }));
      const labelOverlapsCurve = zRects.some(z => z.r.bottom > polyRect.top + 0.5);
      zRects.sort((a, b) => a.r.left - b.r.left);
      const labelsOverlapEachOther =
        zRects[0].r.right > zRects[1].r.left - 1 || zRects[1].r.right > zRects[2].r.left - 1;
      attnCollision = {
        checked: true,
        labelOverlapsCurve,
        labelsOverlapEachOther,
        zoneBottoms: zRects.map(z => Math.round(z.r.bottom)),
        curveTop: Math.round(polyRect.top),
      };
    }
  }

  // Check mid-word CJK split on "本地估算"
  let localEstRects = 0;
  for (const sp of document.querySelectorAll("#metaStrip .meta-part")) {
    if (sp.textContent.trim() === "本地估算") {
      localEstRects = sp.getClientRects().length;
    }
  }

  // Contrast checks on key elements
  function sampleSelector(sel) {
    const el = document.querySelector(sel);
    return el ? contrast(el) : null;
  }

  const badgeContrasts = {};
  for (const cls of ["b-excised", "b-high", "b-trimmed", "b-keep", "b-critical", "b-collapsed", "b-medium", "b-low", "b-info"]) {
    const el = Array.from(document.querySelectorAll(`.badge.${cls}`)).find(
      node => !node.hidden && node.getBoundingClientRect().width > 0
    );
    if (el) {
      badgeContrasts[cls] = contrast(el);
    }
  }

  return {
    horizontalOverflowPx: Math.max(0, Math.ceil(document.documentElement.scrollWidth - window.innerWidth)),
    lt14Count: lt14.length,
    lt14Sample: lt14.slice(0, 5),
    minFontSizePx: Number.isFinite(minFontSize) ? Number(minFontSize.toFixed(2)) : null,
    middotCount: (document.body.innerText.match(/\u00b7/g) || []).length,
    xssFired: Boolean(window.__xss),
    kpiCount: document.querySelectorAll(".kpi-grid .kpi").length,
    hasKpiCost: Boolean(document.getElementById("kpiCost")),
    surgeryToggleRadius: getComputedStyle(document.querySelector(".surgery-toggle")).borderRadius,
    attnCollision,
    localEstRects,
    badgeContrasts,
    exportBtn: sampleSelector("#exportBtn"),
    filterActive: sampleSelector(".filter-btn.active"),
    filterInactive: sampleSelector(".filter-btn:not(.active)"),
    surgeryActive: sampleSelector(".surgery-toggle.active"),
    undoDisabled: (() => {
      const b = document.getElementById("undoBtn");
      if (!b) return null;
      const cs = getComputedStyle(b);
      return { disabled: b.disabled, opacity: cs.opacity, borderStyle: cs.borderStyle, contrast: contrast(b) };
    })(),
    sevBadges: Array.from(document.querySelectorAll("#findingsList .badge[data-sev]")).map(el => ({
      sev: el.dataset.sev,
      text: el.textContent.trim(),
    })),
  };
}
"""


class TestV4MRIReportStaticContracts(unittest.TestCase):
    def test_inlines_frozen_tokens_css_first_and_hygiene_contracts(self) -> None:
        rep = analyze_trace(DEMO_TRACE)
        doc = render_html_report(rep)

        tok_idx = doc.find("Unified Clinical Design Tokens")
        bud_idx = doc.find("Hero Budget & Workbench Styles")
        self.assertGreater(tok_idx, 0, "tokens.css must be inlined in render_html_report")
        self.assertGreater(bud_idx, tok_idx, "tokens.css must be inlined BEFORE budget.css")

        # Zero CDN, zero U+00B7, zero transition: all, single script block
        self.assertNotIn("https://cdn", doc)
        self.assertNotIn("http://cdn", doc)
        self.assertNotIn("unpkg.com", doc)
        self.assertNotIn("jsdelivr", doc)
        self.assertNotIn("\u00b7", doc)
        self.assertNotIn("transition: all", doc)
        self.assertEqual(doc.lower().count("</script>"), 1)

        # Zero <14px CSS or inline styles
        small_font_matches = re.findall(r"font-size\s*:\s*(?:10|11|12|13)(?:\.\d+)?px", doc)
        self.assertEqual(small_font_matches, [], f"Found sub-14px font sizes: {small_font_matches}")

        # Safe localStorage in try/catch + postMessage theme listener
        self.assertRegex(doc, r"try\s*\{[^}]*localStorage\.getItem\(\"contextmri-theme\"\)")
        self.assertIn('addEventListener("message"', doc)
        self.assertIn("contextmri-theme", doc)

        # Deduplicated 4-tile KPI grid (no duplicate #kpiCost)
        self.assertNotIn('id="kpiCost"', doc)
        self.assertIn('id="kpiTokens"', doc)
        self.assertIn('id="kpiDensity"', doc)
        self.assertIn('id="kpiAttention"', doc)
        self.assertIn('id="kpiHealth"', doc)

        # Theme-aware stripe tokens replace hardcoded light stripes
        self.assertIn("var(--stripe-exc-a)", doc)
        self.assertIn("var(--stripe-col-a)", doc)
        self.assertIn("var(--excised-bg)", doc)
        self.assertIn("var(--excised-ink)", doc)

    def test_gen4_insights_serialized_in_payload(self) -> None:
        rep = _make_gen4_rich_report()
        payload = _build_html_payload(rep)
        meta = payload["meta"]
        self.assertTrue(meta["chaos"]["has_chaos_events"])
        self.assertEqual(meta["chaos"]["total_fault_events"], 3)
        self.assertIn("ASI01", meta["chaos"]["owasp_asi"])
        self.assertIn("MCP02", meta["chaos"]["owasp_mcp"])
        self.assertTrue(meta["trace_tree"]["has_tree"])
        self.assertAlmostEqual(meta["trace_tree"]["context_amplification_factor"], 2.45)
        self.assertEqual(meta["trace_tree"]["shared_prefix_duplicated_tokens"], 1840)
        self.assertAlmostEqual(meta["reasoning_tax_ratio"], 0.42)
        self.assertEqual(meta["cache_cliffs_count"], 1)

        sim_all = payload["matrix"]["1111"]
        self.assertGreater(sim_all["total_invariants_count"], 0)
        self.assertEqual(sim_all["preserved_invariants_count"], sim_all["total_invariants_count"])
        self.assertTrue(sim_all["invariants_intact"])

        doc = render_html_report(rep)
        self.assertIn('id="gen4Strip"', doc)
        self.assertIn('id="invariantsBadge"', doc)


@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
class TestV4MRIReportBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._pw = sync_playwright().start()
        cls._browser = _launch_browser(cls._pw)
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._tmp = Path(cls._tmpdir.name)

        demo_rep = analyze_trace(DEMO_TRACE)
        cls._demo_html = cls._tmp / "mri_demo.html"
        cls._demo_html.write_text(render_html_report(demo_rep), encoding="utf-8")

        gen4_xss_rep = _make_gen4_rich_report(include_xss=True)
        cls._gen4_xss_html = cls._tmp / "mri_gen4_xss.html"
        cls._gen4_xss_html.write_text(render_html_report(gen4_xss_rep), encoding="utf-8")

        clean_rep = analyze_blocks(
            [
                ContextBlock(
                    block_id="blk_000", index=0, turn_index=0, role="system", block_type="system",
                    content="Keep answers brief.", tokens=20, char_count=19,
                ),
                ContextBlock(
                    block_id="blk_001", index=1, turn_index=1, role="user", block_type="user",
                    content="Hello.", tokens=10, char_count=6,
                ),
            ],
            session_id="clean_noop_test",
            model_name="claude-sonnet-4-5",
        )
        cls._clean_html = cls._tmp / "mri_clean.html"
        cls._clean_html.write_text(render_html_report(clean_rep), encoding="utf-8")

        mega_rep = _make_mega_gzip_report()
        cls._mega_html_str = render_html_report(mega_rep, embed=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._browser.close()
        cls._pw.stop()
        cls._tmpdir.cleanup()

    def _open_and_audit(self, html_path: Path, width: int, height: int, scheme: str) -> tuple[Any, Any, dict[str, Any]]:
        ctx = self._browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme)
        page = ctx.new_page()
        external_reqs: list[str] = []
        console_errs: list[str] = []
        page_errs: list[str] = []

        page.on("request", lambda req: external_reqs.append(req.url) if req.url.startswith(("http://", "https://")) else None)
        page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errs.append(str(err)))

        page.goto(html_path.as_uri(), wait_until="load")
        page.wait_for_function("() => document.getElementById('kpiTokens')?.textContent !== '-'")
        page.wait_for_timeout(80)
        metrics = page.evaluate(_BROWSER_AUDIT_JS)
        metrics["externalRequests"] = external_reqs
        metrics["consoleErrors"] = console_errs
        metrics["pageErrors"] = page_errs
        return ctx, page, metrics

    def test_responsive_typography_overflow_and_wcag_aa_across_viewports(self) -> None:
        matrix = [
            (1440, 900, "light"),
            (1440, 900, "dark"),
            (1024, 768, "light"),
            (390, 844, "light"),
            (320, 640, "light"),
        ]
        for w, h, scheme in matrix:
            with self.subTest(viewport=f"{w}x{h}", scheme=scheme):
                ctx, page, m = self._open_and_audit(self._demo_html, w, h, scheme)
                try:
                    self.assertEqual(m["horizontalOverflowPx"], 0, f"Overflow at {w}x{h} {scheme}")
                    self.assertEqual(m["lt14Count"], 0, f"Sub-14px text at {w}x{h} {scheme}: {m['lt14Sample']}")
                    self.assertGreaterEqual(m["minFontSizePx"], 14.0)
                    self.assertEqual(m["middotCount"], 0)
                    self.assertFalse(m["xssFired"])
                    self.assertEqual(m["externalRequests"], [])
                    self.assertEqual(m["consoleErrors"], [])
                    self.assertEqual(m["pageErrors"], [])
                    self.assertEqual(m["kpiCount"], 4)
                    self.assertFalse(m["hasKpiCost"])
                    self.assertEqual(m["surgeryToggleRadius"], "0px")

                    # Attention SVG label collision check
                    self.assertTrue(m["attnCollision"]["checked"])
                    self.assertFalse(m["attnCollision"]["labelOverlapsCurve"], f"Curve touches labels: {m['attnCollision']}")
                    self.assertFalse(m["attnCollision"]["labelsOverlapEachOther"], f"Labels collide: {m['attnCollision']}")

                    # Prose wrap check: "本地估算" must stay on 1 line
                    self.assertEqual(m["localEstRects"], 1)

                    # Localized severity badges
                    self.assertGreater(len(m["sevBadges"]), 0)
                    for sb in m["sevBadges"]:
                        self.assertIn(sb["text"], {"严重", "高危", "中危", "低危"})

                    # Disabled button styling (no opacity washout)
                    self.assertTrue(m["undoDisabled"]["disabled"])
                    self.assertEqual(m["undoDisabled"]["opacity"], "1")
                    self.assertEqual(m["undoDisabled"]["borderStyle"], "dashed")

                    # Invariants badge must remain completely hidden (display:none) when count is 0
                    self.assertFalse(page.locator("#invariantsBadge").is_visible())

                    # Rest WCAG AA contrast on ALL present badges (including visible .b-keep, .b-high, .b-critical)
                    self.assertIn("b-keep", m["badgeContrasts"])
                    self.assertIn("b-high", m["badgeContrasts"])
                    self.assertIn("b-critical", m["badgeContrasts"])
                    for bcls, info in m["badgeContrasts"].items():
                        min_ratio = 5.5 if (bcls == "b-excised" and scheme == "dark") else 4.5
                        self.assertGreaterEqual(
                            info["ratio"],
                            min_ratio,
                            f".badge.{bcls} failed contrast in {scheme}: {info}",
                        )
                    self.assertGreaterEqual(m["exportBtn"]["ratio"], 4.5)
                finally:
                    ctx.close()

    def test_real_hover_contrast_and_visual_feedback_light_and_dark(self) -> None:
        for scheme in ("light", "dark"):
            with self.subTest(scheme=scheme):
                ctx, page, _ = self._open_and_audit(self._demo_html, 1440, 900, scheme)
                try:
                    # Also ensure .b-excised & .b-trimmed & .b-keep & .b-collapsed are all visible by checking "changed"
                    # First measure Rest + Hover on filter-btn (active & inactive), surgery-toggle.active, exportBtn
                    targets = [
                        (".filter-btn.active", "active filter button"),
                        (".filter-btn:not(.active)", "inactive filter button"),
                        (".surgery-toggle.active", "active surgery toggle"),
                        ("#exportBtn", "primary export button"),
                    ]
                    for sel, label in targets:
                        rest = page.evaluate(f"""() => {{
                            const el = document.querySelector({json.dumps(sel)});
                            const cs = getComputedStyle(el);
                            return {{ bg: cs.backgroundColor, border: cs.borderColor, color: cs.color }};
                        }}""")
                        loc = page.locator(sel).first
                        loc.scroll_into_view_if_needed()
                        loc.hover()
                        page.wait_for_timeout(160)
                        hovered = page.evaluate(f"""() => {{
                            const el = document.querySelector({json.dumps(sel)});
                            const cs = getComputedStyle(el);
                            const c = document.createElement('canvas'); c.width = 1; c.height = 1;
                            const g = c.getContext('2d', {{ willReadFrequently: true }});
                            const parse = s => {{
                                if (!s || s === 'transparent' || s === 'rgba(0, 0, 0, 0)') return [0,0,0,0];
                                g.clearRect(0,0,1,1); g.fillStyle = '#000'; g.fillStyle = s; g.fillRect(0,0,1,1);
                                const d = g.getImageData(0,0,1,1).data; return [d[0],d[1],d[2],d[3]/255];
                            }};
                            const comp = (f, b) => [Math.round(f[0]*f[3]+b[0]*(1-f[3])), Math.round(f[1]*f[3]+b[1]*(1-f[3])), Math.round(f[2]*f[3]+b[2]*(1-f[3])), 1];
                            const chain = []; let cur = el;
                            while (cur && cur.nodeType === 1) {{ const bg = parse(getComputedStyle(cur).backgroundColor); if (bg[3]>0) chain.push(bg); cur = cur.parentElement; }}
                            let bg = [255,255,255,1]; for (let i=chain.length-1; i>=0; i--) bg = comp(chain[i], bg);
                            const fg = comp(parse(cs.color), bg);
                            const lum = rgb => {{ const a = rgb.slice(0,3).map(v => {{ const s = v/255; return s<=0.04045?s/12.92:Math.pow((s+0.055)/1.055,2.4); }}); return 0.2126*a[0]+0.7152*a[1]+0.0722*a[2]; }};
                            const l1 = lum(fg), l2 = lum(bg);
                            const ratio = Number(((Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05)).toFixed(2));
                            return {{ bg: cs.backgroundColor, border: cs.borderColor, color: cs.color, ratio }};
                        }}""")
                        self.assertGreaterEqual(hovered["ratio"], 4.5, f"{label} hover contrast failed in {scheme}: {hovered}")
                        changed = (
                            hovered["bg"] != rest["bg"]
                            or hovered["border"] != rest["border"]
                            or hovered["color"] != rest["color"]
                        )
                        self.assertTrue(changed, f"{label} had zero visual hover feedback in {scheme}: rest={rest} hover={hovered}")

                    # Click "只看改动" filter so .b-excised, .b-collapsed, .b-trimmed are definitely in DOM
                    page.locator('.filter-btn[data-filter="changed"]').click()
                    page.wait_for_timeout(60)
                    after_filter = page.evaluate(_BROWSER_AUDIT_JS)
                    self.assertIn("b-excised", after_filter["badgeContrasts"])
                    min_exc = 5.5 if scheme == "dark" else 4.5
                    self.assertGreaterEqual(
                        after_filter["badgeContrasts"]["b-excised"]["ratio"],
                        min_exc,
                        f".b-excised failed in {scheme}: {after_filter['badgeContrasts']['b-excised']}",
                    )
                finally:
                    ctx.close()

    def test_gen4_insights_xss_safety_noop_copy_and_slugified_export(self) -> None:
        # 1. Gen-4 + XSS stress report
        ctx, page, m = self._open_and_audit(self._gen4_xss_html, 1440, 900, "light")
        try:
            self.assertFalse(m["xssFired"])
            self.assertEqual(m["consoleErrors"], [])
            self.assertEqual(m["lt14Count"], 0)
            self.assertEqual(m["horizontalOverflowPx"], 0)

            gen4_text = page.locator("#gen4Strip").inner_text()
            self.assertIn("ToxiLLM 故障归因 3 次", gen4_text)
            self.assertIn("ASI01", gen4_text)
            self.assertIn("MCP02", gen4_text)
            self.assertIn("CAF x2.45", gen4_text)
            self.assertIn("1,840 tok", gen4_text)
            self.assertIn("推理税 42.0%", gen4_text)
            self.assertIn("缓存断崖 1 处", gen4_text)

            inv_text = page.locator("#invariantsBadge").inner_text()
            self.assertRegex(inv_text, r"不变量保留 \d+/\d+")

            # Verify client-side JSON download filename is slugified
            with page.expect_download() as dl_info:
                page.locator("#exportBtn").click()
            fname = dl_info.value.suggested_filename
            self.assertRegex(fname, r"^[a-zA-Z0-9._-]+\.json$")
            self.assertNotIn("<", fname)
            self.assertNotIn("script>", fname)
        finally:
            ctx.close()

        # 2. Verify allOff NO_OP copy when user turns off all 4 surgeries on demo trace
        ctx_demo, page_demo, _ = self._open_and_audit(self._demo_html, 1440, 900, "light")
        try:
            page_demo.locator("#presetReset").click()
            page_demo.wait_for_timeout(40)
            self.assertEqual(
                page_demo.locator("#forecastReason").inner_text().strip(),
                "已关闭全部裁剪方案，勾选下方方案预览效果。",
            )
        finally:
            ctx_demo.close()

        # 3. Clean trace NO_OP copy (all checkboxes ON, zero pathologies)
        ctx2, page2, m2 = self._open_and_audit(self._clean_html, 1440, 900, "light")
        try:
            self.assertEqual(m2["lt14Count"], 0)
            self.assertEqual(
                page2.locator("#forecastReason").inner_text().strip(),
                "当前会话未检出可裁剪冗余，无需改动。",
            )
        finally:
            ctx2.close()

    def test_sandbox_iframe_gzip_hydration_undo_and_postmessage_theme(self) -> None:
        host_html = self._tmp / "sandbox_host.html"
        # Embed mega gzip report inside a strict sandbox="allow-scripts allow-downloads" iframe (blocks localStorage!)
        host_html.write_text(
            """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Sandbox Host</title></head>
<body>
<iframe id="mriFrame" sandbox="allow-scripts allow-downloads" style="width:1280px;height:860px;border:0;"></iframe>
<script>
window.__loadSrcdoc = (doc) => { document.getElementById("mriFrame").srcdoc = doc; };
window.__setChildTheme = (theme) => {
  document.getElementById("mriFrame").contentWindow.postMessage({ type: "contextmri-theme", theme }, "*");
};
</script>
</body></html>""",
            encoding="utf-8",
        )
        self.assertIn("__MRI_GZIP_B64", self._mega_html_str)

        ctx = self._browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light")
        page = ctx.new_page()
        console_errs: list[str] = []
        page_errs: list[str] = []
        page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errs.append(str(err)))
        try:
            page.goto(host_html.as_uri(), wait_until="load")
            page.evaluate("(doc) => window.__loadSrcdoc(doc)", self._mega_html_str)
            frame = page.frame_locator("#mriFrame")
            # Wait for async DecompressionStream hydration to populate #kpiTokens
            frame.locator("#kpiTokens").wait_for(state="visible", timeout=10_000)
            page.wait_for_function(
                """() => {
                    const f = document.getElementById('mriFrame');
                    return f && f.contentWindow !== null;
                }"""
            )
            # Poll hydrated text via frame_locator (works across opaque sandbox origin!)
            for _ in range(40):
                tok_before = frame.locator("#kpiTokens").inner_text().strip()
                if tok_before and tok_before != "-":
                    break
                page.wait_for_timeout(100)
            self.assertNotEqual(tok_before, "-", "DecompressionStream hydration failed in sandboxed iframe")

            # Toggle surgery off -> token count rises -> Ctrl+Z undo restores exact token count!
            frame.locator("#presetReset").click()
            page.wait_for_timeout(80)
            tok_reset = frame.locator("#kpiTokens").inner_text().strip()
            self.assertNotEqual(tok_reset, tok_before)

            frame.locator("#presetReset").press("Control+z")
            page.wait_for_timeout(80)
            tok_undone = frame.locator("#kpiTokens").inner_text().strip()
            self.assertEqual(tok_undone, tok_before, "Ctrl+Z undo failed inside sandboxed iframe")

            # Theme sync via postMessage from parent Cockpit
            page.evaluate("() => window.__setChildTheme('dark')")
            page.wait_for_timeout(80)
            self.assertEqual(frame.locator("html").get_attribute("data-theme"), "dark")

            page.evaluate("() => window.__setChildTheme('light')")
            page.wait_for_timeout(80)
            self.assertEqual(frame.locator("html").get_attribute("data-theme"), "light")

            self.assertEqual(console_errs, [], f"Console errors in sandboxed iframe: {console_errs}")
            self.assertEqual(page_errs, [], f"Page errors in sandboxed iframe: {page_errs}")
        finally:
            ctx.close()

    def test_budget_js_decimal_parity_with_cache_economics(self) -> None:
        rep = analyze_trace(DEMO_TRACE)
        ctx, page, _ = self._open_and_audit(self._demo_html, 1440, 900, "light")
        try:
            for model in ("claude-sonnet-4-5", "gpt-5", "deepseek-chat", "gemini-2.5-pro"):
                rep_m = rep.model_copy(update={"model_name": model})
                res_m = apply_surgery(rep_m, list(ALL_SURGERY_ACTIONS), cache_mode="standard")
                for turns in (0, 1, 5, 20):
                    for hit in (0.0, 0.85, 1.0):
                        py_ce = compute_cache_economics(
                            rep_m,
                            applied_actions=list(ALL_SURGERY_ACTIONS),
                            block_dispositions=res_m.block_dispositions,
                            cleaned_blocks=res_m.cleaned_blocks,
                            primacy_mutated=True,
                            cache_mode="standard",
                            projected_turns=turns,
                            assumed_cache_hit_rate=hit,
                        )
                        js_ce = page.evaluate(
                            "([model, turns, hit]) => computeDynamicCacheEcon(MRI_DATA.matrix['1111'], model, turns, hit)",
                            [model, turns, hit],
                        )
                        self.assertAlmostEqual(js_ce["penalty"], py_ce.cache_rebuild_penalty_usd, places=11)
                        self.assertAlmostEqual(js_ce["perTurnCached"], py_ce.per_turn_cached_savings_usd, places=11)
                        self.assertAlmostEqual(js_ce["netCached"], py_ce.projected_net_cached_savings_usd, places=11)
                        self.assertEqual(js_ce["breakEven"], py_ce.break_even_turns)
                        self.assertEqual(js_ce["verdict"], py_ce.verdict)
        finally:
            ctx.close()


if __name__ == "__main__":
    unittest.main()
