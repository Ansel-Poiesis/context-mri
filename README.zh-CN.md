<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="ContextMRI v3.1 — 长会话 Agent 上下文核磁共振、KV 缓存经济学、运行时护盾与延迟加载 MCP 网关" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br />

[![CI](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml/badge.svg)](https://github.com/Ansel-Poiesis/context-mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ansel-Poiesis/context-mri?style=flat-square&color=2563eb)](https://github.com/Ansel-Poiesis/context-mri/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3b82f6?style=flat-square)](pyproject.toml)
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

1. **第 1 轮还没开口就先烧半个窗口——MCP 上下文税**：接上 6–8 个 MCP 服务，全量挂载每轮预烧 **4 万–8 万 Tokens**，且跨服工具描述撞车导致模型频频选错工具。
2. **中段盲目剪枝反被 KV Prompt Cache 反噬——缓存击穿陷阱**：传统压缩脚本随意改写 `messages[0]` 或删旧工具回执，账面号称“省了 45% Token”，实则击穿 **95%+ 命中率的热 KV 缓存**并触发 `1.25x` 重写罚金——如果后续剩余轮数跨不过**回本轮数**，反而越剪越贵。

| 三大支柱 | 解决的核心痛点 | 入口命令 / API |
| :--- | :--- | :--- |
| **1. 离线诊断与手术台** | 检出过期重复读取、重试死循环、中段深埋禁令、悬挂 `tool_call` 与 KV `CACHE_TRAP`，打通**五大生态**。 | `context-mri scan` / `surgery` / `replay` / `serve` |
| **2. 生产运行时护盾** | 发请求前自动闭合悬挂调用、热缓存下自动降级零击穿 `cache_safe` 锚定；零 MITM 实时监听活跃会话。 | `wrap_async_openai_client`、`wrap_async_anthropic_client`、`make_langgraph_context_guard_node`、`watch --latest` |
| **3. MCP 体检与瘦身代理** | 审计多服 Schema 税与 TF-IDF 碰撞（CI `diff` + **SARIF 2.1.0**），或用代理一键把 N 个臃肿 MCP 压成 **2 个元工具（~237 tok/轮）**。 | `context-mri audit-mcp` / `diff` / `mcp-proxy` / `action.yml` |

---

## 先判断剩余轮数，再看裁剪内容

在当前工作树中生成一份可离线打开的报告。

```powershell
python -m context_mri surgery examples/bloated_agent_session.jsonl --turns 1 --html session.html
```

打开报告，先切换 1 轮和 20 轮。在同一段会话上改变缓存命中率或参考模型，观察每轮节省能否抵消第一次改写前缀的费用。零轮不计重建费。图中虚线对应净节省为零，点击曲线或用方向键可以选择轮数。模型切换仅更新内置参考单价，Token 仍取自原始分析。费用、健康分和位置风险均为估算。

用「只看改动」展开精简过的回执，复核需要保留的证据。四个开关显示在其他开关保持当前状态时，各操作对 Token 的影响。仅将约束放到末尾有助于保留前缀，若同时启用其他裁剪，前缀仍可能被改写。关闭裁剪后，导出仍会处理未闭合的调用。跨过用户消息才到达的回执会保留在原位置，并注明未配对。

**报告包含完整消息。** 为保证长会话导出完整，预览和导出使用不同的内容引用。分享前请先用 `--redact` 生成副本，再人工检查原文和工具参数。旧 HTML 需从原始轨迹重新生成。内置价格、离线格式校验和消息保留测试无法证明供应商实际结算、线上请求成功率或回答质量。

## 实机界面预览（纯离线、零 CDN、自动适配浅/暗模式）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/local-cockpit-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/local-cockpit.png">
  <img alt="ContextMRI v3.1 本地零依赖交互驾驶舱" src="docs/assets/local-cockpit.png" width="100%">
</picture>

*`context-mri serve` — 严格监听 `127.0.0.1` 的零依赖本地驾驶舱，内置 `<5ms` LRU 缓存、Compare Diff 回归对比、一键导出 SARIF 2.1.0、拖拽体检、`j`/`k` 键盘导航与浅/暗双主题自动适配。*

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/mri-surgery-workbench.png" alt="ContextMRI 交互式上下文手术台" width="100%">
      <br />
      <strong>交互式上下文手术台与 KV 缓存经济学</strong><br />
      16 态手术开关、<code>Ctrl+Z</code> 撤销/重做、Lost-in-the-Middle 注意力曲线、回本轮数计算与 OpenAI / Anthropic / Responses 三协议合规导出。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-fleet-audit.png" alt="ContextMRI MCP 舰队体检台" width="100%">
      <br />
      <strong>MCP 舰队上下文税与碰撞体检台</strong><br />
      分服务器 Token 占比、无上限列表高危预警、跨服 TF-IDF 语义碰撞检测、Deferred 懒加载模拟与 <code>deferred_manifest.json</code> 导出。
    </td>
  </tr>
</table>

---

## 实测性能与真机数据

### 1. 198.6 MB 超大真机 Codex 轨迹实测（`v3.1.0`）

| 指标（198.60 MB 真机轨迹，1,259 块 / 307k tokens） | v3.0.0 | v3.1.0 | 提升 |
| --- | ---: | ---: | --- |
| `load_trace`（二进制流式 + 边界安全 base64 剥离） | 2,450.5 ms | **794.3 ms** | **3.1× 提速** |
| `render_html`（共享裁剪缓存 + 未改动块复用 + 掩码别名） | 3,571.8 ms | **443.2 ms** | **8.1× 提速** |
| 端到端总耗时（读取 + 诊断 + 手术 + 生成交互 HTML） | 6,204.8 ms | **1,331.8 ms** | **4.7× 提速**（驾驶舱二次切回 `< 5 ms`） |
| 单文件 HTML 体积（浏览器原生 `DecompressionStream("gzip")`） | 4,767.4 KB | **1,099.8 KB** | **-76.9%** |

### 2. 实盘 Dogfooding 亮点

- **真实 184 轮 Codex 会话（4.86 MB，实测 98.38% KV 缓存命中率）**：盲目切除虽压低 `-42.6%` Token，但 ContextMRI 精准报出 **`CACHE_TRAP`**（重建罚金 `\$0.251`，需 11 轮才回本），并给出零击穿 `--cache-safe` 方案。
- **本机 8 套真实 MCP（223 个工具）**：全量挂载每轮预烧 **81,087 tokens**（占 200k 窗口 **40.5%**），启用 Deferred Tool Search 可压至 **578 tokens/轮（-99.3%）**。
- **自带 MCP Server 自检**：4 工具合计仅 **501 tokens/轮**、0 碰撞、**100/100 健康分**。

---

## 快速开始

```powershell
# 从最新 v3.1.0 发行标签直接安装
pip install git+https://github.com/Ansel-Poiesis/context-mri.git@v3.1.0

# 1. 启动零依赖本地交互驾驶舱（本地会话 + Compare Diff + MCP 舰队 + 拖拽实时体检）
context-mri serve

# 2. 运行内置 20 轮膨胀会话 Demo（交互 HTML 手术台 / JSON / OpenAI & Anthropic 导出 / A-B 验真）
context-mri demo

# 3. 一键体检本机全部 MCP 上下文税，输出交互 HTML、Deferred 清单与 SARIF 2.1.0
context-mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json --sarif .runtime/mcp.sarif

# 4. 一行包装臃肿 MCP Server 为 2 工具延迟加载网关 + 超大回执限流 + 崩溃熔断自重启
context-mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp

# 5. 零代理实时监听当前活跃的 Codex CLI / Claude Code 会话
context-mri watch --latest --interval 2.0
```

<details>
<summary><strong>展开更多 CLI 场景、CI 回归对比与自动化单测命令</strong></summary>

```powershell
# 自动发现本机最臃肿的 Codex CLI / Claude Code 会话并深度体检 Top 3
context-mri discover --sort size --deep 3

# 扫描任意五生态轨迹、脱敏 PII/密钥并输出 SARIF 2.1.0 + 健康分 CI 门禁
context-mri scan examples/bloated_agent_session.jsonl --redact --sarif .runtime/scan.sarif --fail-below 70

# 对比前后轨迹或 MCP 工具清单，捕获 Token 膨胀与工具碰撞回归（退出码 2）
context-mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --markdown .runtime/diff.md

# 运行全量 117 项自动化单测（零告警）与可复现基准
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v
python -B -X utf8 benchmarks/run_benchmarks.py
```

</details>

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
