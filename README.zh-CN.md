<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="ContextMRI v4.0 — 长会话 Agent 上下文核磁共振、2026 多厂 KV 缓存物理、零信任驾驶舱与加固型 MCP 网关" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br />

[![CI](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml/badge.svg)](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ansel-Poiesis/context-mri?style=flat-square&color=0f766e)](https://github.com/Ansel-Poiesis/context-mri/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0d9488?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981?style=flat-square)](LICENSE)
[![MCP 自检](https://img.shields.io/badge/MCP%20%E8%87%AA%E6%A3%80-100%2F100%20(501%20tok)-059669?style=flat-square)](docs/BENCHMARKS.md)
[![纯离线零外链](https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E6%97%B6-100%25%20%E7%A6%BB%E7%BA%BF%20%7C%20%E9%9B%B6CDN-334155?style=flat-square)](SECURITY.md)

<p>
  <a href="README.md"><strong>English README</strong></a> &nbsp;|&nbsp;
  <a href="docs/ARCHITECTURE.md">架构设计</a> &nbsp;|&nbsp;
  <a href="docs/BENCHMARKS.md">可复现基准</a> &nbsp;|&nbsp;
  <a href="CHANGELOG.md">版本日志</a> &nbsp;|&nbsp;
  <a href="SECURITY.md">安全策略</a> &nbsp;|&nbsp;
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

</div>

---

## 为什么做 ContextMRI？

生产级长任务 Agent（**Claude Code**、**Codex CLI**、**Gemini CLI**、**LangGraph**、**OpenTelemetry/Langfuse**、多 MCP 编排）最隐蔽、最烧钱的两个现场痛点，普通的 Token 计数器根本看不见：

1. **第 1 轮还没开口就先烧半个窗口——MCP 上下文税与 Rug-Pull 风险**：接上 6–8 个 MCP 服务，全量挂载每轮预烧 **4 万–8 万 Tokens**，跨服工具描述撞车导致频频选错工具，且会话中途存在工具 Schema 静默篡改风险。
2. **中段盲目剪枝反被 KV Prompt Cache 反噬——缓存击穿陷阱**：传统压缩脚本随意改写 `messages[0]` 或删旧工具回执，账面号称“省了 45% Token”，实则击穿 **95%+ 命中率的热 KV 缓存**并触发 `1.25x`–`2.0x` 重写罚金——如果后续剩余轮数跨不过**回本轮数**，反而越剪越贵。

| 三大支柱 | 解决的核心痛点 | 入口命令 / API |
| :--- | :--- | :--- |
| **1. 离线诊断与手术台** | 检出过期重复读取、重试死循环、中段深埋禁令、悬挂调用、KV `CACHE_TRAP`、前缀漂移（`CTX009`）、思考膨胀（`CTX010`）、混沌放大（`CTX011`）与多 Agent 上下文放大（`CTX012`），打通**五大生态**。 | `context-mri scan` / `surgery` / `replay` / `diff --html` / `serve` |
| **2. 生产运行时护盾** | 极速四协议 `ContextGuard 4.0`（OpenAI Chat、OpenAI Responses、Anthropic Messages、Gemini、LangGraph），100 消息稳态仅 **1.17 ms**；原生保全 Extended Thinking、多模态图块与 DriftRadar `--invariants`。 | `wrap_async_openai_client`、`wrap_async_openai_responses_client`、`wrap_async_anthropic_client`、`wrap_async_gemini_client`、`make_langgraph_context_guard_node`、`watch --latest` |
| **3. MCP 体检与瘦身代理** | 审计多服 Schema 税、TF-IDF 碰撞与 Rug-Pull 篡改（`MCP006`），输出离线可视化 Diff HTML 与 **SARIF 2.1.0**；或用 `mcp-proxy 4.0` 把 N 个臃肿 MCP 压成 **2 个元工具（~237 tok/轮）**并零超时双扣费。 | `context-mri audit-mcp` / `diff` / `mcp-proxy` / `action.yml` |

---

## v4.0.0 核心升级亮点

- **2026 多厂 KV 缓存物理模型（`--strict-cache-physics`、`--ttl-tier`）**：精确 `Decimal` 建模 **OpenAI**（1,024 最小缓存前缀 + 128 步长量化）、**Anthropic**（5m `1.25x` vs 1h `2.0x` TTL 回本点与最多 4 个 `cache_control` 断点）、**Google Gemini**（Explicit 按小时存储费 vs Implicit 缓存）及 **DeepSeek**（90% 磁盘 KV 读折扣）。
- **第四代病理与安全诊断（`CTX001`–`CTX012`、`MCP001`–`MCP006`）**：新增 `CTX006`（低信噪比弥散膨胀 `low_snr_bloat`）、`CTX009`（动态系统前缀缓存击穿 `cache_divergence`）、`CTX010`（过度思考膨胀 `reasoning_bloat`）、`CTX011`（ToxiLLM `_toxi` 混沌放大 `chaos_amplification` + OWASP ASI/MCP 标签）、`CTX012`（真实多 Agent 扇出放大 `subagent_amplification` / CAF）与 `MCP006`（Rug-Pull 工具篡改）。
- **思考块、多模态与零丢失不变量压缩**：跨 HTML 手术台与四协议导出（OpenAI / Responses / Anthropic / Gemini）完整保全 Anthropic `thinking` + `signature` + `redacted_thinking`、OpenAI `developer` 角色与 `image_url` / `input_image` 多模态块，并支持 CiteFlow 坐标提取与 DriftRadar `--invariants invariants.v1.json` 零丢失约束保护。
- **极速四协议 `ContextGuard 4.0`**：覆盖 OpenAI Chat、OpenAI Responses、Anthropic Messages、Gemini 与 LangGraph，实测 100 消息稳态耗时仅 **1.17 ms**，500 轮冷扫描提速 **14×**。
- **加固型延迟加载 MCP 代理 4.0（MCP 2025-06-18）**：严格非幂等保护（`TimeoutError` 绝不重放/重启，杜绝工具双扣费）、默认开启工具 Schema SHA-256 Rug-Pull 钉扎与隔离、完整 JSON-RPC 2.0 批处理与 `resources/*`/`prompts/*`/`notifications/cancelled` 透传、**0.61 s** 并行优雅退出。
- **零信任本地驾驶舱 4.0 与统一 `oklch` 四端视觉**：`sandbox="allow-scripts allow-downloads"` 沙箱 iframe（`postMessage` 浅/暗联动）、零 CDN 严格 CSP、DNS 重绑定 `Host` 与 CSRF `Origin` 403 拦截、非回环地址无 `--control-token` 失败关闭、SSE `/api/watch/stream` 实时推送、8 通道 22+ 规则密钥脱敏，以及覆盖驾驶舱、MRI 手术台、MCP 体检台与全新离线 Visual Diff HTML 的统一深邃手术青 `tokens.css`。

---

## 先判断剩余轮数，再看裁剪内容

在当前工作树中生成一份可离线打开的报告。

```powershell
python -m context_mri surgery examples/bloated_agent_session.jsonl --turns 1 --html session.html
```

打开报告，先切换 1 轮和 20 轮。在同一段会话上改变缓存命中率或参考模型，观察每轮节省能否抵消第一次改写前缀的费用。零轮不计重建费。图中虚线对应净节省为零，点击曲线或用方向键可以选择轮数。模型切换仅更新内置参考单价，Token 仍取自原始分析。费用、健康分和位置风险均为估算。

用「只看改动」展开精简过的回执，复核需要保留的证据。四个开关显示在其他开关保持当前状态时，各操作对 Token 的影响。仅将约束放到末尾有助于保留前缀，若同时启用其他裁剪，前缀仍可能被改写。关闭裁剪后，导出仍会处理未闭合的调用。跨过用户消息才到达的回执会保留在原位置，并注明未配对。

**报告包含完整消息。** 为保证长会话导出完整，预览和导出使用不同的内容引用。分享前请先用 `--redact` 生成副本，再人工检查原文和工具参数。旧 HTML 需从原始轨迹重新生成。内置价格、离线格式校验和消息保留测试无法证明供应商实际结算、线上请求成功率或回答质量。

## 实机界面预览（纯离线、零 CDN、统一 `oklch` 浅/暗模式）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/local-cockpit-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/local-cockpit.png">
  <img alt="ContextMRI v4.0 零信任本地交互驾驶舱" src="docs/assets/local-cockpit.png" width="100%">
</picture>

*`context-mri serve` — 零信任 `127.0.0.1` 本地驾驶舱 4.0，内置 `sandbox="allow-scripts allow-downloads"` 报告沙箱、SSE `/api/watch/stream` 实时监听、`<5ms` LRU 缓存、Compare Diff 回归对比、一键导出 SARIF 2.1.0 与 `postMessage` 浅/暗双主题同步。*

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/mri-surgery-workbench.png" alt="ContextMRI v4.0 交互式上下文手术台" width="100%">
      <br />
      <strong>交互式上下文手术台与 KV 缓存经济学</strong><br />
      预算优先决策卡、16 态手术开关、<code>Ctrl+Z</code> 撤销/重做、回本轮数曲线与 OpenAI / Responses / Anthropic / Gemini 四协议合规导出。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-fleet-audit.png" alt="ContextMRI v4.0 MCP 舰队体检台" width="100%">
      <br />
      <strong>MCP 舰队上下文税与碰撞体检台</strong><br />
      统一深邃手术青视觉、分服务器 Token 占比、无上限列表高危预警、跨服 TF-IDF 语义碰撞检测、Deferred 懒加载模拟与 <code>deferred_manifest.json</code> 导出。
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/visual-diff-report.png" alt="ContextMRI v4.0 离线可视化回归对比报告" width="100%">
</p>

*`context-mri diff baseline.jsonl candidate.json --html diff.html` — 全新 v4.0 离线 Visual Diff HTML 报告，直观呈现 `改善` 裁决横幅、Δ 核心指标卡（Token `10,575 → 4,298`、有效信号密度 `39.6% → 88.3% (+48.7 pp)`、健康评分 `40 → 98`）、分层修复清单与一键复制 PR Markdown 摘要。*

---

## 实测性能与真机数据

### 1. 大轨迹引擎与 `ContextGuard 4.0` / `mcp-proxy 4.0` 实测

| 指标 | 实测结果 | 说明 |
| --- | ---: | --- |
| `load_trace`（198.6 MB 真机 Codex 轨迹，1,259 块 / 307k tok） | **794.3 ms** | **3.1× 提速**（二进制流式 + 边界安全 base64 剥离） |
| `render_html`（198.6 MB 真机轨迹） | **443.2 ms** | **8.1× 提速**；单文件 HTML 体积 `-76.9%`（`1,099.8 KB` 原生 gzip） |
| `ContextGuard 4.0` 100 消息稳态拦截 | **1.17 ms** | 覆盖 OpenAI Chat / Responses / Anthropic / Gemini 四协议 |
| `ContextGuard 4.0` 500 轮冷扫描 | **14× 提速** | 消除 O(N²) 配对扫描与重复分词开销 |
| `mcp-proxy 4.0` 多服并行退出 | **0.61 s** | 有限超时并行回收，零孤儿进程残留 |

### 2. 实盘 Dogfooding 亮点

- **真实 184 轮 Codex 会话（4.86 MB，实测 98.38% KV 缓存命中率）**：盲目切除虽压低 `-42.6%` Token，但 ContextMRI 精准报出 **`CACHE_TRAP`**（重建罚金 `$0.251`，需 11 轮才回本），并给出零击穿 `--cache-safe` 方案。
- **本机 8 套真实 MCP（223 个工具）**：全量挂载每轮预烧 **81,087 tokens**（占 200k 窗口 **40.5%**），启用 Deferred Tool Search 可压至 **578 tokens/轮（-99.3%）**。
- **自带沙箱 MCP Server 自检**：4 工具合计仅 **501 tokens/轮**、0 碰撞、**100/100 健康分**。

---

## 快速开始

```powershell
# 克隆仓库本地安装
git clone https://github.com/Ansel-Poiesis/context-mri.git; cd context-mri
pip install -e .

# 1. 启动零信任本地交互驾驶舱 4.0（本地会话 + SSE 实时监听 + Compare Diff + MCP 舰队 + 拖拽体检）
context-mri serve

# 2. 运行内置 20 轮膨胀会话 Demo（交互 HTML 手术台 / JSON / OpenAI & Anthropic 导出 / A-B 验真）
context-mri demo

# 3. 生成离线 Visual Diff HTML 报告与 PR Markdown 摘要
context-mri diff examples/bloated_agent_session.jsonl .runtime/demo/cleaned_messages.json --html .runtime/diff.html --markdown .runtime/diff.md

# 4. 一键体检本机全部 MCP 上下文税，输出交互 HTML、Deferred 清单与 SARIF 2.1.0（MCP001-MCP006）
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json --sarif .runtime/mcp.sarif

# 5. 一行包装臃肿 MCP Server 为 2 工具延迟加载网关 + 超大回执限流 + SHA-256 Rug-Pull 钉扎
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp

# 6. 零代理实时监听当前活跃的 Codex CLI / Claude Code 会话（自动脱敏）
context-mri watch --latest --interval 2.0 --redact
```

<details>
<summary><strong>展开更多 CLI 场景、CI 回归对比与自动化单测命令</strong></summary>

```powershell
# 自动发现本机最臃肿的 Codex CLI / Claude Code 会话并深度体检 Top 3
context-mri discover --sort size --deep 3

# 开启 2026 严格 KV 缓存物理、DriftRadar 不变量保护、脱敏与 SARIF 2.1.0（CTX001-CTX012）
context-mri scan examples/bloated_agent_session.jsonl --strict-cache-physics --ttl-tier 1h --invariants invariants.v1.json --redact --sarif .runtime/scan.sarif --fail-below 70

# 对比前后轨迹或 MCP 工具清单，捕获 Token 膨胀、工具碰撞与 Rug-Pull 回归（退出码 2）
context-mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --html .runtime/mcp_diff.html --markdown .runtime/diff.md

# 运行全量 213 项自动化单测（零 ResourceWarning）与可复现基准
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v
python -B -X utf8 benchmarks/run_benchmarks.py
```

</details>

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
