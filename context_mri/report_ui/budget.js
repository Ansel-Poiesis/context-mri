// The same input rates and one-time prefix rewrite as cache_economics.py.
function computeDynamicCacheEcon(sim, model, turns = state.turns, hit = state.hit ?? sim.cache.hit_rate) {
  const spec = modelSpec(model);
  const c = sim.cache;
  const busted = c.busted_prefix_tokens;
  const penalty = busted * hit * Math.max(0, spec.cache_write_per_m - spec.cache_read_per_m) / 1e6;
  const blended = hit * spec.cache_read_per_m + (1 - hit) * spec.input_per_m;
  const perTurnCached = sim.tokens_saved * blended / 1e6;
  const uncachedTotal = sim.tokens_saved * spec.input_per_m * turns / 1e6;
  const netCached = netAt(turns, perTurnCached, penalty);
  let breakEven = 0;
  let verdict = c.verdict;
  if (verdict !== "NO_OP") {
    if (!penalty) verdict = "CACHE_SAFE_IMMEDIATE";
    else if (perTurnCached <= 0) {
      verdict = "CACHE_TRAP";
      breakEven = null;
    } else {
      const ratio = penalty / perTurnCached;
      // A mathematically integral ratio can round just above its whole turn.
      breakEven = Math.max(1, Math.ceil(ratio - Number.EPSILON * ratio * 4));
      verdict = breakEven > turns ? "CACHE_TRAP"
        : breakEven <= 3 ? "NET_WIN_FAST" : "AMORTIZES_IN_HORIZON";
    }
  }
  return { hit, turns, busted, penalty, perTurnCached, netCached, uncachedTotal, breakEven, verdict,
    prefixPct: c.prefix_preserved_pct, firstMut: c.first_mutated };
}

function netAt(turn, perTurn, penalty) {
  if (!turn) return 0;
  const delta = perTurn * turn - penalty;
  return Math.abs(delta) <= 4 * Number.EPSILON * penalty ? 0 : delta;
}

function fmtUsd(usd, signed = false) {
  const abs = Math.abs(usd);
  const str = abs && abs < 0.0001 ? abs.toPrecision(2) : abs.toFixed(abs >= 0.1 ? 3 : 4);
  return (usd < 0 ? "−$" : signed && usd ? "+$" : "$") + str;
}

const byId = id => document.getElementById(id);
function initBudget() {
  const turns = byId("futureTurns"), rate = byId("hitRate");
  function setValue(key, value) {
    if (state[key] === value) return;
    pushUndo();
    state[key] = value;
    renderDynamic();
  }
  function bindNumber(field, key, scale) {
    field.addEventListener("change", () => {
      if (!field.validity.valid || !Number.isFinite(field.valueAsNumber)) {
        field.reportValidity();
        return;
      }
      setValue(key, field.valueAsNumber / scale);
    });
    field.addEventListener("blur", () => {
      if (!field.validity.valid) renderDynamic();
    });
    field.addEventListener("keydown", e => {
      if (e.key === "Enter") field.blur();
    });
  }
  bindNumber(turns, "turns", 1);
  bindNumber(rate, "hit", 100);
  byId("autoRate").onclick = () => setValue("hit", null);
  for (const btn of document.querySelectorAll("[data-turns]")) {
    btn.onclick = () => setValue("turns", Number(btn.dataset.turns));
  }
  byId("redoBtn").onclick = redoSurgery;
  const plot = byId("costChart");
  const tooltip = byId("pointInfo");
  function atPointer(event) {
    const x = event.clientX - plot.getBoundingClientRect().left;
    const fraction = Math.max(0, Math.min(1, (x - 8) / (plot.clientWidth - 16)));
    return Math.round(fraction * Number(plot.dataset.lastTurn));
  }
  plot.onpointermove = event => {
    const turn = atPointer(event);
    const ce = computeDynamicCacheEcon(currentSim(), state.model, turn);
    tooltip.textContent = `${turn} 轮　${fmtUsd(ce.netCached, true)}`;
    tooltip.hidden = false;
    const x = event.clientX - plot.getBoundingClientRect().left;
    tooltip.style.left = Math.max(0, Math.min(plot.clientWidth - tooltip.offsetWidth, x - tooltip.offsetWidth / 2)) + "px";
  };
  plot.onpointerleave = () => { tooltip.hidden = true; };
  plot.onclick = e => { tooltip.hidden = true; setValue("turns", atPointer(e)); };
  plot.onkeydown = e => {
    if (!["ArrowRight","ArrowLeft","ArrowUp","ArrowDown","Home","End"].includes(e.key)) return;
    e.preventDefault();
    const max = Number(plot.dataset.lastTurn);
    const step = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : -1;
    setValue("turns", e.key === "Home" ? 0 : e.key === "End" ? max : Math.min(max, Math.max(0, state.turns + step)));
  };
  new ResizeObserver(() => drawCostChart(computeDynamicCacheEcon(currentSim(), state.model)))
    .observe(byId("costChart"));
  new ResizeObserver(() => renderAttentionCurve(currentSim())).observe(byId("attentionSvg"));
}

// The first paid turn includes the rewrite. At zero turns there is no request.
function drawCostChart(ce) {
  const chart = byId("costChart");
  const w = Math.max(200, chart.clientWidth), h = 158;
  const left = 8, right = w - 8;
  const end = Math.max(6, ce.turns, Math.min(ce.breakEven || 0, Math.max(20, 2 * ce.turns)));
  chart.dataset.lastTurn = end;
  chart.setAttribute("aria-valuemax", end);
  chart.setAttribute("aria-valuenow", ce.turns);
  chart.setAttribute("aria-valuetext", `${ce.turns} 轮，累计净节省 ${fmtUsd(ce.netCached, true)}`);
  const net = t => netAt(t, ce.perTurnCached, ce.penalty);
  const lo = Math.min(0, net(1), net(end)), hi = Math.max(0, net(1), net(end));
  const x = t => left + (right - left) * t / end;
  const padT = 26, plotH = 92;
  const y = v => hi === lo ? 68 : padT + (hi - v) / (hi - lo) * plotH;
  const zero = y(0), curr = x(ce.turns), val = y(ce.netCached);
  const line = `M${left} ${zero} L${x(1)} ${y(net(1))} L${right} ${y(net(end))}`;
  const ticks = Array.from({length: end + 1 > 21 ? 11 : end + 1}, (_, i) =>
    end > 20 ? Math.round(i * end / 10) : i);
  const even = ce.breakEven > 0 && ce.breakEven <= end ? ce.breakEven : null;
  const tickLabels = [0, end];
  for (const t of [ce.turns, even, ...ticks]) {
    if (t != null && tickLabels.every(v => Math.abs(x(v) - x(t)) > (end > 999 ? 90 : 50))) tickLabels.push(t);
  }
  const pureLoss = hi <= 0 && lo < 0;
  const pureGain = lo >= 0 && hi > 0;
  const zeroX = pureGain ? w - 16 : (pureLoss && ce.turns === 0 ? 20 : 12);
  const zeroAnchor = pureGain ? "end" : "start";
  const zeroY = zero - 7;
  const tint = ce.netCached < 0 ? "#ffbd82" : "#70ebcc";
  chart.setAttribute("viewBox", `0 0 ${w} ${h}`);
  chart.setAttribute("aria-label", `横轴为继续会话轮数，纵轴为预计累计净节省。第 1 轮 ${fmtUsd(net(1),true)}，第 ${end} 轮 ${fmtUsd(net(end),true)}`);
  chart.innerHTML = `
    <defs>
      <clipPath id="gain"><rect width="100%" y="0" height="${zero}"/></clipPath>
      <clipPath id="loss"><rect width="100%" y="${zero}" height="${Math.max(0, h - zero)}"/></clipPath>
      <linearGradient id="income" x1="0" y1="0" x2="0" y2="1">
        <stop stop-color="#61e8c5" stop-opacity=".32"/><stop offset="1" stop-color="#61e8c5" stop-opacity=".03"/>
      </linearGradient>
    </defs>
    ${ticks.map(t => `<path stroke="#ffffff16" d="M${x(t)} ${padT - 4} V123"/>`).join("")}
    <path stroke="#c1d4ed99" stroke-dasharray="4 4" d="M0 ${zero} H${w}"/>
    <text fill="#ccdae7" font-size="14" x="${zeroX}" y="${zeroY}" text-anchor="${zeroAnchor}" data-role="zero-label">$0</text>
    <path d="${line} V${zero} Z" fill="url(#income)" clip-path="url(#gain)"/>
    <path d="${line} V${zero} Z" fill="#fa9c532f" clip-path="url(#loss)"/>
    <g stroke-linejoin="round" stroke-width="3" fill="none">
      <path d="${line}" stroke="#70ebcc"/>
      <path d="${line}" stroke="#ffbc80" clip-path="url(#loss)"/>
    </g>
    ${even ? `<circle cx="${x(even)}" cy="${y(net(even))}" r="4" fill="#122941" stroke="#fff" stroke-width="2"/>` : ""}
    <path d="M${curr} ${padT - 4} V122" stroke="${tint}" stroke-dasharray="3 3" />
    <circle cx="${curr}" cy="${val}" r="8" fill="${tint}" fill-opacity=".28"/>
    <circle cx="${curr}" cy="${val}" r="4" stroke="#fff" stroke-width="2" fill="${tint}"/>
    ${tickLabels.map(t => `<text x="${x(t)}" y="146" font-size="14" fill="${t === ce.turns ? tint : '#c2d2e6'}" text-anchor="${t===0?'start':t===end?'end':'middle'}">${t}${t===end?' 轮':''}</text>`).join("")}`;
}

function renderBudget(sim, ce) {
  byId("pointInfo").hidden = true;
  byId("futureTurns").value = ce.turns;
  byId("hitRate").value = +(ce.hit * 100).toFixed(4);
  byId("autoRate").disabled = state.hit === null;
  byId("autoRate").textContent = state.hit !== null ? "恢复默认" : sim.cache.telemetry_grounded ? "来自记录" : "默认估算";
  document.querySelectorAll("[data-turns]").forEach(btn =>
    btn.setAttribute("aria-pressed", Number(btn.dataset.turns) === ce.turns));
  const noop = ce.verdict === "NO_OP", cost = ce.netCached < 0;
  const allOff = state.bits.every(b => b === "0");
  const delta = ce.netCached ? (cost ? "预计多花 " : "预计净省 ") + fmtUsd(Math.abs(ce.netCached)) : "预计费用不变";
  byId("netCost").textContent = delta;
  byId("netCost").dataset.direction = cost ? "loss" : ce.netCached ? "gain" : "";
  byId("costLabel").textContent = `未来 ${ce.turns} 轮，相对原始会话`;
  byId("payback").textContent = noop ? "未改动" : ce.breakEven === null ? "无法回本"
    : ce.breakEven ? `第 ${ce.breakEven} 轮回本` : "无需重建费用";
  byId("forecastReason").textContent = !ce.turns ? "没有后续请求，本轮估算不计重建费用。"
    : noop ? (allOff ? "已关闭全部裁剪方案，勾选下方方案预览效果。" : "当前会话未检出可裁剪冗余，无需改动。")
    : ce.perTurnCached < 0 ? (sim.applied_actions.includes("pin_constraints_to_edges")
      ? "新增约束提醒会增加每轮输入费用，请确认这些提醒是否必要。"
      : "闭合未配对调用会增加少量每轮输入费用，但可避免重放报错。")
    : ce.perTurnCached === 0 ? "每轮输入没有节省，保留原文更稳妥。"
    : cost ? "继续使用的轮数太少，省下的输入费还抵不过缓存重建费。"
    : ce.netCached === 0 ? "输入费用的节省刚好抵消缓存重建费。"
    : "按当前用量可以节省输入费用。导出前请复核改动的内容。";
  byId("rewrite").textContent = fmtUsd(ce.turns ? ce.penalty : 0);
  byId("unitDelta").textContent = fmtUsd(ce.perTurnCached, true);
  byId("prefix").textContent = `${ce.prefixPct.toFixed(1)}%`;
  byId("redoBtn").disabled = !state.redoStack.length;
  byId("cacheSafeBtn").setAttribute("aria-pressed",state.cacheMode === "cache_safe");
  const spec = modelSpec(state.model);
  byId("prices").textContent = `每百万 Token 输入 $${spec.input_per_m}，缓存读 $${spec.cache_read_per_m}，写 $${spec.cache_write_per_m}。使用内置参考价，切换模型只调整单价。`;
  drawCostChart(ce);
}
