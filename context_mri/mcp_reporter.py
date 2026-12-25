"""Interactive single-file zero-CDN HTML report for MCP Schema Tax, Collision & Deferred Loading Audit."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Union

from .io_utils import atomic_write_text
from .mcp_auditor import META_SEARCH_TOOL_TOKENS, MCPAuditReport, MCPFleetAuditReport, build_fleet_report
from .tokenizer import MODEL_SPECS


def _build_mcp_html_payload(report: Union[MCPAuditReport, MCPFleetAuditReport]) -> dict[str, Any]:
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
    return {
        "model_name": fleet.model_name,
        "meta_search_tokens": META_SEARCH_TOOL_TOKENS,
        "models": models_pricing,
        "servers": [s.model_dump(mode="json") for s in fleet.servers],
        "cross_collisions": [c.model_dump(mode="json") for c in fleet.cross_server_collisions],
        "recommendations": fleet.recommendations,
    }


def render_mcp_html_report(report: Union[MCPAuditReport, MCPFleetAuditReport], *, embed: bool = False) -> str:
    """Render a zero-CDN interactive HTML report for single-server or multi-server MCP schema audits."""
    payload = _build_mcp_html_payload(report)
    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    title_suffix = f"{len(payload['servers'])} MCP Servers" if len(payload["servers"]) > 1 else (
        payload["servers"][0]["server_name"] if payload["servers"] else "MCP Audit"
    )
    safe_title = html.escape(f"ContextMRI MCP Audit | {title_suffix}")
    body_cls = ' class="embed-mode"' if embed else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: oklch(0.985 0.004 240);
    --surface: oklch(1 0 0);
    --surface-muted: oklch(0.962 0.006 240);
    --border: oklch(0.89 0.01 240);
    --ink: oklch(0.20 0.016 240);
    --ink-muted: oklch(0.47 0.015 240);
    --accent: oklch(0.50 0.16 250);
    --accent-soft: oklch(0.94 0.03 250);
    --ok: oklch(0.50 0.14 155);
    --ok-soft: oklch(0.94 0.035 155);
    --warn: oklch(0.60 0.15 70);
    --warn-soft: oklch(0.95 0.04 75);
    --danger: oklch(0.54 0.19 25);
    --danger-soft: oklch(0.95 0.035 25);
    --radius: 10px;
    --mono: ui-monospace, "Cascadia Code", "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: "Inter", "PingFang SC", "Microsoft YaHei UI", system-ui, -apple-system, sans-serif;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: oklch(0.16 0.014 245);
      --surface: oklch(0.205 0.015 245);
      --surface-muted: oklch(0.24 0.015 245);
      --border: oklch(0.32 0.014 245);
      --ink: oklch(0.93 0.008 240);
      --ink-muted: oklch(0.70 0.012 240);
      --accent: oklch(0.72 0.15 250);
      --accent-soft: oklch(0.27 0.06 250);
      --ok: oklch(0.72 0.14 155);
      --ok-soft: oklch(0.27 0.05 155);
      --warn: oklch(0.78 0.14 70);
      --warn-soft: oklch(0.28 0.05 70);
      --danger: oklch(0.72 0.18 25);
      --danger-soft: oklch(0.28 0.06 25);
    }}
  }}
  * {{ box-sizing: border-box; }}
  ::selection {{ background: var(--accent-soft); color: var(--ink); }}
  :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
    scrollbar-width: none;
  }}
  body::-webkit-scrollbar {{ display: none; }}
  body.embed-mode header h1 {{ display: none; }}
  body.embed-mode .wrap {{ padding-top: 14px; }}
  @media (hover: hover) {{
    button:hover {{ background: var(--surface-muted); }}
    button.primary:hover {{ filter: brightness(0.92); background: var(--ink); }}
    .srv-chip:hover {{ border-color: var(--accent); }}
  }}
  button:active {{ transform: scale(0.97); }}
  .num {{ font-variant-numeric: tabular-nums; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 24px 20px 56px; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; }}
  .meta-line {{ margin-top: 4px; color: var(--ink-muted); font-family: var(--mono); font-size: 12px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  select, button {{
    font: inherit;
    font-size: 13px;
    height: 36px;
    padding: 0 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    white-space: nowrap;
    cursor: pointer;
  }}
  button.primary {{ background: var(--ink); color: #fff; border-color: var(--ink); font-weight: 600; }}
  button.toggle-active {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0;
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }}
  .kpi {{ padding: 14px 16px; border-right: 1px solid var(--border); }}
  .kpi:last-child {{ border-right: none; }}
  .kpi-label {{ color: var(--ink-muted); font-size: 12px; }}
  .kpi-val {{ margin-top: 4px; font-size: 23px; font-weight: 700; line-height: 1.2; }}
  .kpi-sub {{ margin-top: 4px; font-size: 12px; color: var(--ink-muted); }}
  .kpi-sub.good {{ color: var(--ok); font-weight: 600; }}
  .kpi-sub.bad {{ color: var(--danger); font-weight: 600; }}

  .panel {{
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .panel-title {{ font-size: 15px; font-weight: 700; margin: 0; }}
  .chip-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .srv-chip {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-muted);
    cursor: pointer;
    font-size: 13px;
    white-space: nowrap;
  }}
  .srv-chip.active {{ background: var(--accent-soft); border-color: var(--accent); color: var(--ink); font-weight: 600; }}
  .srv-chip .tok {{ font-family: var(--mono); font-size: 12px; color: var(--ink-muted); }}

  .bar-track {{
    width: 100%;
    height: 28px;
    background: var(--surface-muted);
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    border: 1px solid var(--border);
  }}
  .bar-seg {{ height: 100%; transition: width 160ms ease; position: relative; }}
  .bar-legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 12px; color: var(--ink-muted); }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}

  .grid-2 {{ display: grid; grid-template-columns: 1.35fr 0.65fr; gap: 18px; margin-top: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--ink-muted); font-weight: 600; font-size: 12px; background: var(--surface-muted); }}
  .mono {{ font-family: var(--mono); font-size: 12px; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
  }}
  .badge.eager {{ background: var(--ok-soft); color: var(--ok); }}
  .badge.deferred {{ background: var(--accent-soft); color: var(--accent); }}
  .badge.warn {{ background: var(--danger-soft); color: var(--danger); }}
  .badge.ok {{ background: var(--ok-soft); color: var(--ok); }}
  .col-item {{
    padding: 12px 0;
    border-bottom: 1px solid var(--border);
  }}
  .col-item:last-child {{ border-bottom: none; }}
  .col-pair {{ font-family: var(--mono); font-weight: 600; font-size: 12.5px; }}
  .col-desc {{ margin-top: 6px; font-size: 12px; color: var(--ink-muted); }}
  @media (max-width: 960px) {{
    .kpi-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body{body_cls}>
<div class="wrap">
  <header>
    <div>
      <h1>ContextMRI MCP Schema 税与碰撞体检台</h1>
      <div class="meta-line" id="metaLine"></div>
    </div>
    <div class="controls">
      <select id="modelSelect" aria-label="Model Pricing"></select>
      <button id="deferToggle" type="button">模拟 Deferred 懒加载</button>
      <button id="exportBtn" class="primary" type="button">导出 deferred_manifest.json</button>
    </div>
  </header>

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
      <div class="kpi-val num" id="kpiCost">$0.00</div>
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
        <select id="filterSelect" aria-label="Tool Filter">
          <option value="all">全部工具</option>
          <option value="warn">仅看高危告警</option>
          <option value="deferred">建议转懒加载</option>
        </select>
      </div>
      <div style="overflow-x:auto;">
        <table>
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

<script>
const MCP_DATA = {json_blob};
const PALETTE = [
  "oklch(0.54 0.17 25)",
  "oklch(0.55 0.16 250)",
  "oklch(0.60 0.15 70)",
  "oklch(0.52 0.14 155)",
  "oklch(0.55 0.14 300)",
  "oklch(0.56 0.12 200)",
  "oklch(0.58 0.11 115)",
  "oklch(0.52 0.08 240)"
];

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
  deferBtn.textContent = state.deferred ? "已开启 Deferred 懒加载模拟" : "模拟 Deferred 懒加载";
  render();
}});

document.getElementById("filterSelect").addEventListener("change", (e) => {{
  state.filter = e.target.value;
  render();
}});

function fmt(n) {{ return Number(n || 0).toLocaleString("en-US"); }}

function computeActive() {{
  const activeServers = MCP_DATA.servers.filter(s => state.enabled.has(s.server_name));
  const allTools = activeServers.flatMap(s => s.tools.map(t => ({{ ...t, server_name: s.server_name }})));
  const rawTokens = allTools.reduce((acc, t) => acc + t.tokens, 0);

  // Greedy deferred simulation: keep up to 6 lightweight core tools eager, defer the rest
  let eagerTools = allTools;
  let deferredTools = [];
  let effectiveTokens = rawTokens;
  if (state.deferred && allTools.length > 6) {{
    const sorted = [...allTools].sort((a, b) => a.tokens - b.tokens);
    eagerTools = sorted.slice(0, 6);
    deferredTools = sorted.slice(6);
    effectiveTokens = eagerTools.reduce((a, t) => a + t.tokens, 0) + MCP_DATA.meta_search_tokens;
  }}

  const intraColl = activeServers.flatMap(s => s.collisions || []);
  const crossColl = (MCP_DATA.cross_collisions || []).filter(
    c => state.enabled.has(c.server_a) && state.enabled.has(c.server_b)
  );
  const collisions = [...crossColl, ...intraColl].sort((a, b) => b.similarity - a.similarity);
  return {{ activeServers, allTools, rawTokens, effectiveTokens, eagerTools, deferredTools, collisions }};
}}

function render() {{
  const {{ activeServers, allTools, rawTokens, effectiveTokens, eagerTools, deferredTools, collisions }} = computeActive();
  const spec = MCP_DATA.models[state.model] || Object.values(MCP_DATA.models)[0];
  const saved = Math.max(0, rawTokens - effectiveTokens);
  const savedPct = rawTokens > 0 ? (saved / rawTokens * 100) : 0;

  document.getElementById("metaLine").textContent =
    `servers=${{activeServers.length}}/${{MCP_DATA.servers.length}}  tools=${{allTools.length}}  mode=${{state.deferred ? "deferred_tool_search" : "eager_all"}}`;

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

  const uncached20 = (effectiveTokens * 20 * spec.input_per_m) / 1e6;
  const cached20 = (effectiveTokens * spec.cache_write_per_m + effectiveTokens * 19 * spec.cache_read_per_m) / 1e6;
  document.getElementById("kpiCost").textContent = `$${{cached20.toFixed(3)}}`;
  document.getElementById("kpiCostSub").textContent = `未缓存 $${{uncached20.toFixed(3)}} (20 轮)`;

  const unbounded = allTools.filter(t => t.is_listy && !t.has_pagination_cap);
  document.getElementById("kpiUnbounded").textContent = fmt(unbounded.length);
  document.getElementById("kpiUnboundedSub").textContent = unbounded.length > 0 ? "缺少 limit/max_* 上限" : "全部列表工具已限流";

  document.getElementById("kpiColl").textContent = fmt(collisions.length);
  document.getElementById("kpiCollSub").textContent = collisions.length > 0 ? "建议明确工具描述边界" : "无显著描述撞车";

  // Server toggle chips
  const chipsEl = document.getElementById("serverChips");
  chipsEl.innerHTML = "";
  MCP_DATA.servers.forEach((s, idx) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "srv-chip" + (state.enabled.has(s.server_name) ? " active" : "");
    btn.innerHTML = `<span class="dot" style="background:${{PALETTE[idx % PALETTE.length]}}"></span><span>${{s.server_name}}</span><span class="tok">${{fmt(s.total_schema_tokens)}}t / ${{s.tool_count}}</span>`;
    btn.addEventListener("click", () => {{
      if (state.enabled.has(s.server_name)) state.enabled.delete(s.server_name);
      else state.enabled.add(s.server_name);
      render();
    }});
    chipsEl.appendChild(btn);
  }});

  // Stacked distribution bar
  const bar = document.getElementById("stackBar");
  const legend = document.getElementById("barLegend");
  bar.innerHTML = "";
  legend.innerHTML = "";
  const denom = Math.max(1, rawTokens);
  document.getElementById("barSummary").textContent = state.deferred
    ? `实装 ${{fmt(effectiveTokens)}} / 原 ${{fmt(rawTokens)}} tokens`
    : `${{fmt(rawTokens)}} tokens/turn`;

  if (state.deferred) {{
    const seg1 = document.createElement("div");
    seg1.className = "bar-seg";
    seg1.style.width = `${{(effectiveTokens / denom * 100).toFixed(2)}}%`;
    seg1.style.background = "oklch(0.52 0.14 155)";
    seg1.title = `Eager + Meta Search: ${{fmt(effectiveTokens)}} tokens`;
    bar.appendChild(seg1);

    const seg2 = document.createElement("div");
    seg2.className = "bar-seg";
    seg2.style.width = `${{(saved / denom * 100).toFixed(2)}}%`;
    seg2.style.background = "oklch(0.92 0.01 240)";
    seg2.title = `Deferred (On-Demand): ${{fmt(saved)}} tokens saved per turn`;
    bar.appendChild(seg2);

    legend.innerHTML = `<span><span class="dot" style="background:oklch(0.52 0.14 155)"></span>常驻 Eager + 检索元工具 ${{fmt(effectiveTokens)}} tok</span>`
      + `<span><span class="dot" style="background:oklch(0.86 0.01 240)"></span>转按需延迟加载释放 ${{fmt(saved)}} tok/轮 (-${{savedPct.toFixed(1)}}%)</span>`;
  }} else {{
    activeServers.forEach((s) => {{
      const origIdx = MCP_DATA.servers.findIndex(x => x.server_name === s.server_name);
      const pct = (s.total_schema_tokens / denom * 100);
      const seg = document.createElement("div");
      seg.className = "bar-seg";
      seg.style.width = `${{pct.toFixed(2)}}%`;
      seg.style.background = PALETTE[origIdx % PALETTE.length];
      seg.title = `${{s.server_name}}: ${{fmt(s.total_schema_tokens)}} tokens (${{pct.toFixed(1)}}%)`;
      bar.appendChild(seg);

      const item = document.createElement("span");
      item.innerHTML = `<span class="dot" style="background:${{PALETTE[origIdx % PALETTE.length]}}"></span>${{s.server_name}} ${{pct.toFixed(1)}}%`;
      legend.appendChild(item);
    }});
  }}

  // Tool table
  const tbody = document.getElementById("toolBody");
  tbody.innerHTML = "";
  const deferredKeys = new Set(deferredTools.map(t => `${{t.server_name}}:${{t.name}}`));
  const sortedTools = [...allTools].sort((a, b) => b.tokens - a.tokens).filter(t => {{
    if (state.filter === "warn") return (t.warnings && t.warnings.length > 0);
    if (state.filter === "deferred") return t.tier_recommendation === "deferred" || deferredKeys.has(`${{t.server_name}}:${{t.name}}`);
    return true;
  }});

  sortedTools.slice(0, 80).forEach(t => {{
    const tr = document.createElement("tr");
    const capHtml = t.is_listy
      ? (t.has_pagination_cap ? `<span class="badge ok">有限流</span>` : `<span class="badge warn">缺 limit</span>`)
      : `<span class="mono">-</span>`;
    const tier = (state.deferred && deferredKeys.has(`${{t.server_name}}:${{t.name}}`)) || t.tier_recommendation === "deferred"
      ? `<span class="badge deferred">Deferred</span>`
      : `<span class="badge eager">Eager</span>`;
    tr.innerHTML = `
      <td><div class="mono"><strong>${{t.name}}</strong></div><div style="color:var(--ink-muted);font-size:12px;">${{t.server_name}}</div></td>
      <td class="num mono"><strong>${{fmt(t.tokens)}}</strong></td>
      <td class="num mono">${{fmt(t.description_tokens)}} / ${{fmt(t.schema_tokens)}}</td>
      <td>${{capHtml}}</td>
      <td>${{tier}}</td>
    `;
    tbody.appendChild(tr);
  }});

  // Collisions
  const colEl = document.getElementById("collisionList");
  if (!collisions.length) {{
    colEl.innerHTML = `<div style="color:var(--ink-muted);padding:10px 0;">当前已选服务器间未发现高危工具描述撞车。</div>`;
  }} else {{
    colEl.innerHTML = collisions.slice(0, 20).map(c => `
      <div class="col-item">
        <div class="col-pair">${{c.server_a}}:${{c.tool_a}} <span style="white-space:nowrap;color:var(--ink-muted);">vs</span> ${{c.server_b}}:${{c.tool_b}} <span class="badge warn num">${{(c.similarity * 100).toFixed(0)}}%</span></div>
        <div class="col-desc">重合词：${{(c.shared_terms || []).join(", ")}}</div>
        <div class="col-desc">${{c.recommendation}}</div>
      </div>
    `).join("");
  }}
}}

document.getElementById("exportBtn").addEventListener("click", () => {{
  const prev = state.deferred;
  state.deferred = true;
  const {{ rawTokens, effectiveTokens, eagerTools, deferredTools }} = computeActive();
  state.deferred = prev;
  const manifest = {{
    schema: "context-mri/mcp-deferred-manifest/v2",
    model: state.model,
    before_tokens_per_turn: rawTokens,
    after_tokens_per_turn: effectiveTokens,
    savings_pct: rawTokens > 0 ? Number(((rawTokens - effectiveTokens) / rawTokens * 100).toFixed(2)) : 0,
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
}});

if (new URLSearchParams(window.location.search).get("embed") === "1") {{
  document.body.classList.add("embed-mode");
}}
render();
</script>
</body>
</html>
"""


def write_mcp_html_report(report: Union[MCPAuditReport, MCPFleetAuditReport], output_path: Union[str, Path]) -> Path:
    """Atomically write single-file interactive MCP HTML report as UTF-8 without BOM."""
    return atomic_write_text(output_path, render_mcp_html_report(report))
