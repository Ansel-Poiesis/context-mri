"""Interactive single-file zero-CDN HTML report for MCP Schema Tax, Collision & Deferred Loading Audit (v4.0)."""

from __future__ import annotations

import functools
import html
import json
from pathlib import Path
from typing import Any, Union

from .io_utils import atomic_write_text
from .mcp_auditor import META_SEARCH_TOOL_TOKENS, MCPAuditReport, MCPFleetAuditReport, build_fleet_report
from .redactor import redact_url, redact_value
from .tokenizer import MODEL_SPECS


@functools.lru_cache(maxsize=1)
def _load_shared_tokens_css() -> str:
    tokens_path = Path(__file__).with_name("report_ui") / "tokens.css"
    return tokens_path.read_text(encoding="utf-8")


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for inline <script> blocks with complete tag/entity/separator escaping."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _scrub_mcp_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively scrub secrets, credentials, PII, and embedded URL tokens from MCP HTML payload."""
    scrubbed, _ = redact_value(payload)
    for srv in scrubbed.get("servers") or []:
        if isinstance(srv, dict):
            for key in ("server_name", "source_detail"):
                val = srv.get(key)
                if isinstance(val, str) and "://" in val:
                    srv[key] = redact_url(val)
    return scrubbed


def _build_mcp_html_payload(
    report: Union[MCPAuditReport, MCPFleetAuditReport],
    *,
    redact: bool = True,
) -> dict[str, Any]:
    fleet = report if isinstance(report, MCPFleetAuditReport) else build_fleet_report([report], model_name=report.model_name)
    models_pricing = {
        name: {
            "input_per_m": spec.input_per_m,
            "cache_read_per_m": spec.cache_read_per_m,
            "cache_write_per_m": spec.effective_cache_write_per_m(),
            "context_limit": spec.context_limit,
        }
        for name, spec in MODEL_SPECS.items()
    }
    payload: dict[str, Any] = {
        "model_name": fleet.model_name,
        "meta_search_tokens": META_SEARCH_TOOL_TOKENS,
        "models": models_pricing,
        "servers": [s.model_dump(mode="json") for s in fleet.servers],
        "cross_collisions": [c.model_dump(mode="json") for c in fleet.cross_server_collisions],
        "recommendations": list(fleet.recommendations),
    }
    if redact:
        payload = _scrub_mcp_payload(payload)
    return payload


def render_mcp_html_report(
    report: Union[MCPAuditReport, MCPFleetAuditReport],
    *,
    embed: bool = False,
    redact: bool = True,
) -> str:
    """Render a hardened, zero-CDN interactive HTML report for single-server or multi-server MCP audits."""
    payload = _build_mcp_html_payload(report, redact=redact)
    json_blob = _safe_json_for_html(payload)
    tokens_css = _load_shared_tokens_css()

    title_suffix = (
        f"{len(payload['servers'])} MCP Servers"
        if len(payload["servers"]) > 1
        else (payload["servers"][0]["server_name"] if payload["servers"] else "MCP Audit")
    )
    safe_title = html.escape(f"ContextMRI MCP Audit | {title_suffix}", quote=True)
    body_cls = ' class="embed-mode"' if embed else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
{tokens_css}

::selection {{
  background: var(--accent-soft);
  color: var(--ink);
}}

body {{
  scrollbar-width: none;
}}
body::-webkit-scrollbar {{ display: none; }}
body.embed-mode header h1,
body.embed-mode #themeToggle {{ display: none; }}
body.embed-mode .wrap {{ padding-top: 14px; }}

.wrap {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 24px 20px 56px;
  min-width: 0;
}}

header {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--border);
}}

.head-copy {{
  min-width: 0;
  flex: 1 1 320px;
}}

h1 {{
  font-size: 1.375rem;
  font-weight: 700;
  letter-spacing: -0.02em;
}}

.meta-line {{
  margin-top: 6px;
  color: var(--ink-muted);
  font-family: var(--mono);
  font-size: 0.875rem;
  overflow-wrap: break-word;
}}

.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  max-width: 100%;
}}

.ctrl-select {{
  font-family: inherit;
  font-size: 0.9375rem;
  font-weight: 500;
  min-height: 40px;
  max-width: 100%;
  padding: 0 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}}

.defer-btn {{
  font-weight: 600;
}}

.toggle-dot {{
  width: 9px;
  height: 9px;
  border-radius: 999px;
  border: 1.5px solid var(--border-strong);
  background: transparent;
  flex-shrink: 0;
  transition: background-color 120ms ease, border-color 120ms ease;
}}

.defer-btn.toggle-active {{
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent);
}}

.defer-btn.toggle-active .toggle-dot {{
  background: var(--accent);
  border-color: var(--accent);
}}

.theme-btn {{
  min-width: 96px;
}}

/* Focal Dark Projection Strip (mirrors MRI Report 4.0 hero grammar) */
.hero-strip {{
  margin-top: 18px;
  padding: 18px 20px;
  border-radius: var(--radius-lg);
  border: 1px solid var(--hero-border);
  background: linear-gradient(135deg, var(--hero-bg-a), var(--hero-bg-b));
  color: var(--hero-ink);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  box-shadow: var(--shadow-sm);
}}

.hero-main {{
  min-width: 0;
  flex: 1 1 320px;
}}

.hero-eyebrow {{
  font-size: 0.875rem;
  color: var(--hero-muted);
  font-weight: 500;
}}

.hero-headline {{
  margin-top: 4px;
  font-size: 1.375rem;
  font-weight: 700;
  color: var(--hero-ink);
  line-height: 1.3;
}}

.hero-headline .gain {{ color: var(--hero-gain); }}
.hero-headline .loss {{ color: var(--hero-loss); }}

.hero-note {{
  margin-top: 4px;
  font-size: 0.875rem;
  color: var(--hero-muted);
}}

.hero-stats {{
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  align-items: baseline;
}}

.hero-stat-lbl {{
  font-size: 0.875rem;
  color: var(--hero-muted);
}}

.hero-stat-val {{
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--hero-ink);
}}

.hero-stat-val.gain {{ color: var(--hero-gain); }}
.hero-stat-val.loss {{ color: var(--hero-loss); }}

.kpi-row {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0;
  margin-top: 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
}}

.kpi {{
  padding: 14px 16px;
  border-right: 1px solid var(--border);
  min-width: 0;
}}

.kpi:last-child {{
  border-right: none;
}}

.kpi-label {{
  color: var(--ink-muted);
  font-size: 0.875rem;
  font-weight: 500;
}}

.kpi-val {{
  margin-top: 4px;
  font-size: 1.5rem;
  font-weight: 700;
  line-height: 1.2;
  color: var(--ink);
}}

.kpi-sub {{
  margin-top: 4px;
  font-size: 0.875rem;
  color: var(--ink-muted);
  overflow-wrap: break-word;
}}

.kpi-sub.good {{ color: var(--ok); font-weight: 600; }}
.kpi-sub.bad {{ color: var(--danger); font-weight: 600; }}

.panel {{
  margin-top: 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px;
  min-width: 0;
  box-shadow: var(--shadow-sm);
}}

.panel-head {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}}

.panel-title {{
  font-size: 1.0625rem;
  font-weight: 700;
  color: var(--ink);
}}

.chip-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
  min-width: 0;
}}

.srv-chip {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-height: 40px;
  max-width: 100%;
  padding: 6px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface-subtle);
  color: var(--ink);
  cursor: pointer;
  font-family: inherit;
  font-size: 0.9375rem;
  font-weight: 500;
  text-align: left;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease, transform 90ms ease;
}}

.srv-chip:active {{
  transform: scale(0.97);
}}

.srv-chip.active {{
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--ink);
  font-weight: 600;
}}

.srv-chip .srv-name {{
  min-width: 0;
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.srv-chip .tok {{
  font-family: var(--mono);
  font-size: 0.875rem;
  color: var(--ink-muted);
  white-space: nowrap;
  flex-shrink: 0;
}}

.bar-track {{
  width: 100%;
  height: 30px;
  background: var(--surface-subtle);
  border-radius: var(--radius-sm);
  overflow: hidden;
  display: flex;
  border: 1px solid var(--border);
}}

.bar-seg {{
  height: 100%;
  transition: width 160ms ease;
  position: relative;
}}

.bar-legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  margin-top: 12px;
  font-size: 0.875rem;
  color: var(--ink-muted);
}}

.legend-item {{
  display: inline-flex;
  align-items: flex-start;
  gap: 6px;
  max-width: 100%;
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.dot {{
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 3px;
  flex-shrink: 0;
}}

.legend-item .dot {{
  margin-top: 6px;
  flex-shrink: 0;
}}

.grid-2 {{
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 0.65fr);
  gap: 18px;
  margin-top: 18px;
}}

.grid-2 > .panel {{
  margin-top: 0;
}}

.table-wrap {{
  width: 100%;
  min-width: 0;
  overflow-x: auto;
  scrollbar-width: none;
}}
.table-wrap::-webkit-scrollbar {{ display: none; }}

table {{
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  font-size: 0.9375rem;
}}

col.col-tool {{ width: 41%; }}
col.col-tok  {{ width: 12%; }}
col.col-desc {{ width: 19%; }}
col.col-cap  {{ width: 14%; }}
col.col-tier {{ width: 14%; }}

th, td {{
  text-align: left;
  padding: 10px 10px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
  font-size: 0.875rem;
  min-width: 0;
}}

th {{
  color: var(--ink-muted);
  font-weight: 600;
  background: var(--surface-subtle);
  white-space: nowrap;
}}

.tool-name {{
  font-family: var(--mono);
  font-size: 0.875rem;
  font-weight: 700;
  color: var(--ink);
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.tool-server-sub {{
  margin-top: 2px;
  color: var(--ink-muted);
  font-size: 0.875rem;
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.badge.eager {{
  background: var(--ok-soft);
  border-color: var(--ok-border);
  color: var(--ok);
  font-weight: 600;
}}

.badge.deferred {{
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent);
  font-weight: 600;
}}

.badge.warn {{
  background: var(--danger-soft);
  border-color: var(--danger-border);
  color: var(--danger);
  font-weight: 600;
}}

.badge.ok {{
  background: var(--ok-soft);
  border-color: var(--ok-border);
  color: var(--ok);
  font-weight: 600;
}}

.col-item {{
  padding: 12px 0;
  border-bottom: 1px solid var(--border);
  min-width: 0;
}}

.col-item:last-child {{
  border-bottom: none;
}}

.col-pair {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-family: var(--mono);
  font-weight: 600;
  font-size: 0.875rem;
  color: var(--ink);
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.col-vs {{
  color: var(--ink-muted);
  font-weight: 500;
}}

.col-desc {{
  margin-top: 6px;
  font-size: 0.875rem;
  color: var(--ink-muted);
  overflow-wrap: break-word;
}}

.empty-note {{
  color: var(--ink-muted);
  padding: 10px 0;
  font-size: 0.9375rem;
}}

@media (hover: hover) {{
  .ctrl-select:hover {{
    background: var(--surface-hover);
    border-color: var(--accent);
  }}
  .defer-btn.toggle-active:hover {{
    background: var(--surface-hover);
    border-color: var(--accent);
    color: var(--ink);
  }}
  .srv-chip:hover {{
    background: var(--surface-hover);
    border-color: var(--border-strong);
  }}
  .srv-chip.active:hover {{
    background: var(--surface-hover);
    border-color: var(--accent);
    color: var(--ink);
  }}
}}

@media (max-width: 860px) {{
  .kpi-row {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .kpi {{
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }}
  .kpi:nth-child(2n) {{
    border-right: none;
  }}
  .kpi:last-child {{
    grid-column: 1 / -1;
    border-right: none;
    border-bottom: none;
  }}
  .grid-2 {{
    grid-template-columns: minmax(0, 1fr);
  }}
}}

@media (max-width: 720px) {{
  .wrap {{
    padding: 16px 14px 44px;
  }}
  .controls {{
    width: 100%;
  }}
  #modelSelect {{
    width: 100%;
  }}
  .controls .btn {{
    max-width: 100%;
    white-space: normal;
    text-align: center;
    padding: 6px 12px;
  }}
  table, thead, tbody, tr, td {{
    display: block;
    width: 100%;
  }}
  colgroup, thead {{
    display: none;
  }}
  tbody tr {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 12px;
    padding: 12px 0;
    border-bottom: 1px solid var(--border);
  }}
  tbody td {{
    padding: 0;
    border-bottom: none;
  }}
  tbody td:first-child {{
    grid-column: 1 / -1;
  }}
  tbody td[data-label]::before {{
    content: attr(data-label);
    display: block;
    font-family: var(--sans);
    font-size: 0.875rem;
    font-weight: 500;
    color: var(--ink-muted);
    margin-bottom: 2px;
  }}
}}
</style>
</head>
<body{body_cls}>
<div class="wrap">
  <header id="mcpHeader">
    <div class="head-copy">
      <h1>ContextMRI MCP Schema 税与碰撞体检台</h1>
      <div class="meta-line" id="metaLine"></div>
    </div>
    <div class="controls">
      <select id="modelSelect" class="ctrl-select" aria-label="模型计费档位"></select>
      <button id="deferToggle" class="btn defer-btn" type="button" aria-pressed="false">
        <span class="toggle-dot" aria-hidden="true"></span>
        <span>模拟 Deferred 懒加载</span>
      </button>
      <button id="exportBtn" class="btn primary" type="button">导出 deferred_manifest.json</button>
      <button id="themeToggle" class="btn theme-btn" type="button" aria-label="切换深浅主题">切换深色</button>
    </div>
  </header>

  <section class="hero-strip" aria-label="Schema 税与懒加载节省总览">
    <div class="hero-main">
      <div class="hero-eyebrow">Eager 全量注入 vs Deferred 按需检索（20 轮复利估算）</div>
      <div class="hero-headline" id="heroHeadline">正在计算 MCP Schema 税</div>
      <div class="hero-note" id="heroNote"></div>
    </div>
    <div class="hero-stats">
      <div>
        <div class="hero-stat-lbl">当前单轮税</div>
        <div class="hero-stat-val num" id="heroTurnTok">0 tok</div>
      </div>
      <div>
        <div class="hero-stat-lbl">20 轮缓存账单</div>
        <div class="hero-stat-val num" id="heroBill">$0.000</div>
      </div>
      <div>
        <div class="hero-stat-lbl">懒加载可省</div>
        <div class="hero-stat-val num gain" id="heroPotential">0%</div>
      </div>
    </div>
  </section>

  <section class="kpi-row">
    <div class="kpi">
      <div class="kpi-label">单轮 Schema 上下文税</div>
      <div class="kpi-val num" id="kpiTok">0</div>
      <div class="kpi-sub num" id="kpiTokSub"></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">占模型上下文窗口</div>
      <div class="kpi-val num" id="kpiWin">0%</div>
      <div class="kpi-sub num" id="kpiWinSub"></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">20 轮复利账单（缓存实付）</div>
      <div class="kpi-val num" id="kpiCost">$0.000</div>
      <div class="kpi-sub num" id="kpiCostSub"></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">无上限列表高危工具</div>
      <div class="kpi-val num" id="kpiUnbounded">0</div>
      <div class="kpi-sub" id="kpiUnboundedSub"></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">工具语义碰撞对</div>
      <div class="kpi-val num" id="kpiColl">0</div>
      <div class="kpi-sub" id="kpiCollSub"></div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">已接入 MCP 服务器开关与 Token 占用分布</h2>
      <span class="mono" id="barSummary"></span>
    </div>
    <div class="chip-row" id="serverChips"></div>
    <div class="bar-track" id="stackBar"></div>
    <div class="bar-legend" id="barLegend"></div>
  </section>

  <section class="grid-2">
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">工具 Schema 体积排行与截断参数体检</h2>
        <select id="filterSelect" class="ctrl-select" aria-label="工具筛选">
          <option value="all">全部工具</option>
          <option value="warn">仅看高危告警</option>
          <option value="deferred">建议转懒加载</option>
        </select>
      </div>
      <div class="table-wrap">
        <table>
          <colgroup>
            <col class="col-tool" />
            <col class="col-tok" />
            <col class="col-desc" />
            <col class="col-cap" />
            <col class="col-tier" />
          </colgroup>
          <thead>
            <tr>
              <th>服务器 / 工具</th>
              <th>Tokens</th>
              <th>描述 / 参数</th>
              <th>截断上限</th>
              <th>加载建议</th>
            </tr>
          </thead>
          <tbody id="toolBody"></tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">工具描述语义碰撞对</h2>
      </div>
      <div id="collisionList"></div>
    </div>
  </section>
</div>

<div id="mcpToast" class="toast" role="status" aria-live="polite" hidden></div>

<script>
const MCP_DATA = {json_blob};
const PALETTE = [
  "oklch(0.55 0.11 182)",
  "oklch(0.56 0.14 250)",
  "oklch(0.60 0.14 68)",
  "oklch(0.54 0.15 26)",
  "oklch(0.56 0.13 155)",
  "oklch(0.57 0.13 300)",
  "oklch(0.58 0.11 115)",
  "oklch(0.54 0.08 225)"
];

function escapeHtml(s) {{
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

function readStoredTheme() {{
  try {{
    return window.localStorage ? window.localStorage.getItem("contextmri_theme") : null;
  }} catch (_err) {{
    return null;
  }}
}}

function writeStoredTheme(theme) {{
  try {{
    if (!window.localStorage) return;
    if (theme === "light" || theme === "dark") {{
      window.localStorage.setItem("contextmri_theme", theme);
    }} else {{
      window.localStorage.removeItem("contextmri_theme");
    }}
  }} catch (_err) {{
    // Sandboxed iframe without allow-same-origin: ignore silently
  }}
}}

function systemPrefersDark() {{
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}}

function applyTheme(theme) {{
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {{
    root.dataset.theme = theme;
  }} else {{
    delete root.dataset.theme;
  }}
  const isDark = theme === "dark" || (theme !== "light" && systemPrefersDark());
  const btn = document.getElementById("themeToggle");
  if (btn) {{
    btn.textContent = isDark ? "切换浅色" : "切换深色";
  }}
}}

(function initTheme() {{
  const params = new URLSearchParams(window.location.search);
  const qTheme = params.get("theme");
  const initial = (qTheme === "light" || qTheme === "dark") ? qTheme : readStoredTheme();
  applyTheme(initial);
  const btn = document.getElementById("themeToggle");
  if (btn) {{
    btn.addEventListener("click", () => {{
      const cur = document.documentElement.dataset.theme;
      const next = (cur === "dark" || (!cur && systemPrefersDark())) ? "light" : "dark";
      writeStoredTheme(next);
      applyTheme(next);
    }});
  }}
  window.addEventListener("message", (ev) => {{
    const data = ev && ev.data;
    if (!data || typeof data !== "object") return;
    const t = data.theme;
    if ((data.type === "contextmri-theme" || data.type === "theme" || !data.type) && (t === "light" || t === "dark" || t === "auto")) {{
      applyTheme(t);
    }}
  }});
}})();

let toastTimer = null;
function showToast(msg) {{
  const el = document.getElementById("mcpToast");
  if (!el) return;
  el.textContent = String(msg || "");
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {{ el.hidden = true; }}, 2600);
}}

const state = {{
  model: MCP_DATA.model_name,
  deferred: false,
  filter: "all",
  enabled: new Set(MCP_DATA.servers.map(s => s.server_name))
}};

const modelSel = document.getElementById("modelSelect");
Object.keys(MCP_DATA.models).forEach(m => {{
  const opt = document.createElement("option");
  opt.value = m;
  const spec = MCP_DATA.models[m];
  opt.textContent = `${{m}} ($${{spec.input_per_m}}/M in, $${{spec.cache_read_per_m}}/M cache)`;
  if (m === state.model) opt.selected = true;
  modelSel.appendChild(opt);
}});
modelSel.addEventListener("change", () => {{ state.model = modelSel.value; render(); }});

const deferBtn = document.getElementById("deferToggle");
deferBtn.addEventListener("click", () => {{
  state.deferred = !state.deferred;
  deferBtn.classList.toggle("toggle-active", state.deferred);
  deferBtn.setAttribute("aria-pressed", state.deferred ? "true" : "false");
  render();
}});

document.getElementById("filterSelect").addEventListener("change", (e) => {{
  state.filter = e.target.value;
  render();
}});

function fmt(n) {{ return Number(n || 0).toLocaleString("en-US"); }}

function computeActive() {{
  const activeServers = MCP_DATA.servers.filter(s => state.enabled.has(s.server_name));
  const allTools = activeServers.flatMap(s => (s.tools || []).map(t => ({{ ...t, server_name: s.server_name }})));
  const rawTokens = allTools.reduce((acc, t) => acc + Number(t.tokens || 0), 0);

  let eagerTools = allTools;
  let deferredTools = [];
  let deferredTokens = rawTokens;
  if (allTools.length > 6) {{
    const sorted = [...allTools].sort((a, b) => Number(a.tokens || 0) - Number(b.tokens || 0));
    eagerTools = sorted.slice(0, 6);
    deferredTools = sorted.slice(6);
    deferredTokens = eagerTools.reduce((a, t) => a + Number(t.tokens || 0), 0) + Number(MCP_DATA.meta_search_tokens || 0);
  }}
  const effectiveTokens = state.deferred ? deferredTokens : rawTokens;

  const intraColl = activeServers.flatMap(s => s.collisions || []);
  const crossColl = (MCP_DATA.cross_collisions || []).filter(
    c => state.enabled.has(c.server_a) && state.enabled.has(c.server_b)
  );
  const collisions = [...crossColl, ...intraColl].sort((a, b) => Number(b.similarity || 0) - Number(a.similarity || 0));
  return {{ activeServers, allTools, rawTokens, deferredTokens, effectiveTokens, eagerTools, deferredTools, collisions }};
}}

function makeBadge(text, cls) {{
  const span = document.createElement("span");
  span.className = "badge " + cls;
  span.textContent = text;
  return span;
}}

function render() {{
  const {{ activeServers, allTools, rawTokens, deferredTokens, effectiveTokens, deferredTools, collisions }} = computeActive();
  const spec = MCP_DATA.models[state.model] || Object.values(MCP_DATA.models)[0];
  const saved = Math.max(0, rawTokens - effectiveTokens);
  const savedPct = rawTokens > 0 ? (saved / rawTokens * 100) : 0;
  const potentialSaved = Math.max(0, rawTokens - deferredTokens);
  const potentialPct = rawTokens > 0 ? (potentialSaved / rawTokens * 100) : 0;

  document.getElementById("metaLine").textContent =
    `servers=${{activeServers.length}}/${{MCP_DATA.servers.length}}  tools=${{allTools.length}}  mode=${{state.deferred ? "defer" : "eager"}}`;

  const uncached20 = (effectiveTokens * 20 * spec.input_per_m) / 1e6;
  const cached20 = (effectiveTokens * spec.cache_write_per_m + effectiveTokens * 19 * spec.cache_read_per_m) / 1e6;
  const rawCached20 = (rawTokens * spec.cache_write_per_m + rawTokens * 19 * spec.cache_read_per_m) / 1e6;
  const defCached20 = (deferredTokens * spec.cache_write_per_m + deferredTokens * 19 * spec.cache_read_per_m) / 1e6;

  // Hero summary strip (textContent / safe DOM only)
  const heroHead = document.getElementById("heroHeadline");
  heroHead.textContent = "";
  if (state.deferred && saved > 0) {{
    heroHead.appendChild(document.createTextNode("已启用懒加载模拟：每轮释放 "));
    const em = document.createElement("span");
    em.className = "gain num";
    em.textContent = `${{fmt(saved)}} tok (-${{savedPct.toFixed(1)}}%)`;
    heroHead.appendChild(em);
  }} else if (potentialSaved > 0) {{
    heroHead.appendChild(document.createTextNode("转为 Deferred 懒加载可每轮节省 "));
    const em = document.createElement("span");
    em.className = "gain num";
    em.textContent = `${{fmt(potentialSaved)}} tok (-${{potentialPct.toFixed(1)}}%)`;
    heroHead.appendChild(em);
  }} else {{
    heroHead.textContent = "当前工具规模轻量，直接 Eager 注入即可";
  }}
  document.getElementById("heroNote").textContent =
    potentialSaved > 0
      ? `20 轮缓存账单对比：Eager $${{rawCached20.toFixed(3)}} → Deferred $${{defCached20.toFixed(3)}}（保留 6 个核心工具 + 检索元工具）`
      : `当前已启用 ${{activeServers.length}} 台服务器、${{allTools.length}} 个工具，单轮税 ${{fmt(rawTokens)}} tok`;

  document.getElementById("heroTurnTok").textContent = `${{fmt(effectiveTokens)}} tok`;
  document.getElementById("heroBill").textContent = `$${{cached20.toFixed(3)}}`;
  document.getElementById("heroPotential").textContent = potentialSaved > 0 ? `-${{potentialPct.toFixed(1)}}%` : "0.0%";

  document.getElementById("kpiTok").textContent = fmt(effectiveTokens);
  const tokSub = document.getElementById("kpiTokSub");
  if (state.deferred && saved > 0) {{
    tokSub.textContent = `原 ${{fmt(rawTokens)}} tok (-${{savedPct.toFixed(1)}}%)`;
    tokSub.className = "kpi-sub num good";
  }} else {{
    tokSub.textContent = `20 轮复利 ${{fmt(effectiveTokens * 20)}} tok`;
    tokSub.className = "kpi-sub num";
  }}

  const winPct = spec.context_limit > 0 ? (effectiveTokens / spec.context_limit * 100) : 0;
  document.getElementById("kpiWin").textContent = `${{winPct.toFixed(1)}}%`;
  const winSub = document.getElementById("kpiWinSub");
  winSub.textContent = `窗口上限 ${{fmt(spec.context_limit)}} tok`;
  winSub.className = winPct > 15 ? "kpi-sub num bad" : "kpi-sub num";

  document.getElementById("kpiCost").textContent = `$${{cached20.toFixed(3)}}`;
  document.getElementById("kpiCostSub").textContent = `未缓存 $${{uncached20.toFixed(3)}} (20 轮)`;

  const unbounded = allTools.filter(t => t.is_listy && !t.has_pagination_cap);
  document.getElementById("kpiUnbounded").textContent = fmt(unbounded.length);
  const unbSub = document.getElementById("kpiUnboundedSub");
  unbSub.textContent = unbounded.length > 0 ? "缺少 limit/max_* 上限" : "全部列表工具已限流";
  unbSub.className = unbounded.length > 0 ? "kpi-sub bad" : "kpi-sub good";

  document.getElementById("kpiColl").textContent = fmt(collisions.length);
  const collSub = document.getElementById("kpiCollSub");
  collSub.textContent = collisions.length > 0 ? "建议明确工具描述边界" : "无显著描述撞车";
  collSub.className = collisions.length > 0 ? "kpi-sub bad" : "kpi-sub good";

  // Server toggle chips (DOM-constructed, zero XSS)
  const chipsEl = document.getElementById("serverChips");
  chipsEl.textContent = "";
  MCP_DATA.servers.forEach((s, idx) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive = state.enabled.has(s.server_name);
    btn.className = "srv-chip" + (isActive ? " active" : "");
    btn.setAttribute("aria-pressed", isActive ? "true" : "false");

    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = PALETTE[idx % PALETTE.length];

    const nameSpan = document.createElement("span");
    nameSpan.className = "srv-name";
    nameSpan.textContent = String(s.server_name || "");

    const tokSpan = document.createElement("span");
    tokSpan.className = "tok num";
    tokSpan.textContent = `${{fmt(s.total_schema_tokens)}}t / ${{s.tool_count}}`;

    btn.append(dot, nameSpan, tokSpan);
    btn.addEventListener("click", () => {{
      if (state.enabled.has(s.server_name)) state.enabled.delete(s.server_name);
      else state.enabled.add(s.server_name);
      render();
    }});
    chipsEl.appendChild(btn);
  }});

  // Stacked distribution bar & legend (DOM-constructed, zero hardcoded white glare)
  const bar = document.getElementById("stackBar");
  const legend = document.getElementById("barLegend");
  bar.textContent = "";
  legend.textContent = "";
  const denom = Math.max(1, rawTokens);
  document.getElementById("barSummary").textContent = state.deferred
    ? `实装 ${{fmt(effectiveTokens)}} / 原 ${{fmt(rawTokens)}} tokens`
    : `${{fmt(rawTokens)}} tokens/turn`;

  if (state.deferred) {{
    const seg1 = document.createElement("div");
    seg1.className = "bar-seg";
    seg1.style.width = `${{(effectiveTokens / denom * 100).toFixed(2)}}%`;
    seg1.style.background = "var(--accent-solid)";
    seg1.title = `Eager + Meta Search: ${{fmt(effectiveTokens)}} tokens`;
    bar.appendChild(seg1);

    const seg2 = document.createElement("div");
    seg2.className = "bar-seg";
    seg2.style.width = `${{(saved / denom * 100).toFixed(2)}}%`;
    seg2.style.background = "var(--bar-saved)";
    seg2.title = `Deferred (On-Demand): ${{fmt(saved)}} tokens saved per turn`;
    bar.appendChild(seg2);

    const l1 = document.createElement("span");
    l1.className = "legend-item";
    const d1 = document.createElement("span");
    d1.className = "dot";
    d1.style.background = "var(--accent-solid)";
    l1.append(d1, document.createTextNode(`常驻 Eager + 检索元工具 ${{fmt(effectiveTokens)}} tok`));

    const l2 = document.createElement("span");
    l2.className = "legend-item";
    const d2 = document.createElement("span");
    d2.className = "dot";
    d2.style.background = "var(--bar-saved)";
    l2.append(d2, document.createTextNode(`转按需延迟加载释放 ${{fmt(saved)}} tok/轮 (-${{savedPct.toFixed(1)}}%)`));

    legend.append(l1, l2);
  }} else {{
    activeServers.forEach((s) => {{
      const origIdx = MCP_DATA.servers.findIndex(x => x.server_name === s.server_name);
      const color = PALETTE[origIdx % PALETTE.length];
      const pct = (Number(s.total_schema_tokens || 0) / denom * 100);
      const seg = document.createElement("div");
      seg.className = "bar-seg";
      seg.style.width = `${{pct.toFixed(2)}}%`;
      seg.style.background = color;
      seg.title = `${{s.server_name}}: ${{fmt(s.total_schema_tokens)}} tokens (${{pct.toFixed(1)}}%)`;
      bar.appendChild(seg);

      const item = document.createElement("span");
      item.className = "legend-item";
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = color;
      item.append(dot, document.createTextNode(`${{s.server_name}} ${{pct.toFixed(1)}}%`));
      legend.appendChild(item);
    }});
  }}

  // Tool table (DOM-constructed, zero XSS, responsive data-labels)
  const tbody = document.getElementById("toolBody");
  tbody.textContent = "";
  const deferredKeys = new Set(deferredTools.map(t => `${{t.server_name}}:${{t.name}}`));
  const sortedTools = [...allTools].sort((a, b) => Number(b.tokens || 0) - Number(a.tokens || 0)).filter(t => {{
    if (state.filter === "warn") return (t.warnings && t.warnings.length > 0);
    if (state.filter === "deferred") return t.tier_recommendation === "deferred" || deferredKeys.has(`${{t.server_name}}:${{t.name}}`);
    return true;
  }});

  if (!sortedTools.length) {{
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "empty-note";
    td.textContent = "当前筛选条件下没有匹配工具。";
    tr.appendChild(td);
    tbody.appendChild(tr);
  }} else {{
    sortedTools.slice(0, 80).forEach(t => {{
      const tr = document.createElement("tr");

      const tdName = document.createElement("td");
      const nameDiv = document.createElement("div");
      nameDiv.className = "tool-name";
      nameDiv.textContent = String(t.name || "");
      const srvDiv = document.createElement("div");
      srvDiv.className = "tool-server-sub";
      srvDiv.textContent = String(t.server_name || "");
      tdName.append(nameDiv, srvDiv);

      const tdTok = document.createElement("td");
      tdTok.className = "num mono";
      tdTok.setAttribute("data-label", "Tokens");
      const tokStrong = document.createElement("strong");
      tokStrong.textContent = fmt(t.tokens);
      tdTok.appendChild(tokStrong);

      const tdDesc = document.createElement("td");
      tdDesc.className = "num mono";
      tdDesc.setAttribute("data-label", "描述 / 参数");
      tdDesc.textContent = `${{fmt(t.description_tokens)}} / ${{fmt(t.schema_tokens)}}`;

      const tdCap = document.createElement("td");
      tdCap.setAttribute("data-label", "截断上限");
      if (t.is_listy) {{
        tdCap.appendChild(t.has_pagination_cap ? makeBadge("有限流", "ok") : makeBadge("缺 limit", "warn"));
      }} else {{
        const dash = document.createElement("span");
        dash.className = "mono";
        dash.textContent = "-";
        tdCap.appendChild(dash);
      }}

      const tdTier = document.createElement("td");
      tdTier.setAttribute("data-label", "加载建议");
      const isDeferred = (state.deferred && deferredKeys.has(`${{t.server_name}}:${{t.name}}`)) || t.tier_recommendation === "deferred";
      tdTier.appendChild(isDeferred ? makeBadge("Deferred", "deferred") : makeBadge("Eager", "eager"));

      tr.append(tdName, tdTok, tdDesc, tdCap, tdTier);
      tbody.appendChild(tr);
    }});
  }}

  // Collisions (DOM-constructed, zero XSS)
  const colEl = document.getElementById("collisionList");
  colEl.textContent = "";
  if (!collisions.length) {{
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "当前已选服务器间未发现高危工具描述撞车。";
    colEl.appendChild(empty);
  }} else {{
    collisions.slice(0, 20).forEach(c => {{
      const item = document.createElement("div");
      item.className = "col-item";

      const pair = document.createElement("div");
      pair.className = "col-pair";
      const aSpan = document.createElement("span");
      aSpan.textContent = `${{c.server_a}}:${{c.tool_a}}`;
      const vsSpan = document.createElement("span");
      vsSpan.className = "col-vs";
      vsSpan.textContent = "vs";
      const bSpan = document.createElement("span");
      bSpan.textContent = `${{c.server_b}}:${{c.tool_b}}`;
      const simBadge = makeBadge(`${{(Number(c.similarity || 0) * 100).toFixed(0)}}%`, "warn num");
      pair.append(aSpan, vsSpan, bSpan, simBadge);

      const terms = document.createElement("div");
      terms.className = "col-desc";
      terms.textContent = `重合词：${{(c.shared_terms || []).join(", ")}}`;

      const rec = document.createElement("div");
      rec.className = "col-desc";
      rec.textContent = String(c.recommendation || "");

      item.append(pair, terms, rec);
      colEl.appendChild(item);
    }});
  }}
}}

document.getElementById("exportBtn").addEventListener("click", () => {{
  const {{ rawTokens, deferredTokens, eagerTools, deferredTools }} = computeActive();
  const manifest = {{
    schema: "context-mri/mcp-deferred-manifest/v2",
    model: state.model,
    before_tokens_per_turn: rawTokens,
    after_tokens_per_turn: deferredTokens,
    savings_pct: rawTokens > 0 ? Number(((rawTokens - deferredTokens) / rawTokens * 100).toFixed(2)) : 0,
    eager_tools: eagerTools.map(t => `${{t.server_name}}:${{t.name}}`),
    deferred_tools: deferredTools.map(t => `${{t.server_name}}:${{t.name}}`),
  }};
  const blob = new Blob([JSON.stringify(manifest, null, 2) + "\\n"], {{ type: "application/json;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "deferred_manifest.json";
  a.click();
  URL.revokeObjectURL(url);
  showToast("已导出 deferred_manifest.json");
}});

if (new URLSearchParams(window.location.search).get("embed") === "1") {{
  document.body.classList.add("embed-mode");
}}
render();
</script>
</body>
</html>
"""


def write_mcp_html_report(
    report: Union[MCPAuditReport, MCPFleetAuditReport],
    output_path: Union[str, Path],
    *,
    embed: bool = False,
    redact: bool = True,
) -> Path:
    """Atomically write single-file interactive MCP HTML report as UTF-8 without BOM."""
    return atomic_write_text(output_path, render_mcp_html_report(report, embed=embed, redact=redact))
