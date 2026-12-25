# ContextMRI v3.1 — 长会话 Agent 上下文核磁共振、KV 缓存经济学、异步运行时免疫网关、延迟加载 MCP 代理与本地驾驶舱

[English README](README.md) | [架构设计](docs/ARCHITECTURE.md) | [可复现基准报告](docs/BENCHMARKS.md) | [行业调研与开源对标](docs/RESEARCH_AND_BENCHMARKS.md)

---

## 实机界面预览（零 CDN 单文件 HTML 与本地驾驶舱）

![ContextMRI v3.1 交互式上下文手术台](docs/assets/mri-surgery-workbench.png)

| 本地零依赖交互驾驶舱（`context-mri serve`） | MCP 舰队上下文税与碰撞体检台（`audit-mcp --html`） |
| :---: | :---: |
| ![ContextMRI 本地交互驾驶舱](docs/assets/local-cockpit.png) | ![ContextMRI MCP 舰队体检台](docs/assets/mcp-fleet-audit.png) |

---

## 为什么做 ContextMRI v3.1？

生产级长任务 Agent（Claude Code、Codex CLI、Gemini CLI、LangGraph、OpenTelemetry/Langfuse、多 MCP 编排）最隐蔽、最烧钱的两个现场痛点：

1. **第 1 轮还没开口就先烧半个窗口——MCP 上下文税**：接上 6–8 个 MCP 服务，全量 Eager 挂载动辄每轮预烧 **4 万–8 万 Tokens**，且跨服务工具描述撞车导致模型频频选错工具。
2. **中段盲目剪枝反被 KV Prompt Cache 反噬——缓存击穿陷阱**：传统压缩工具只算“未缓存理论省钱”，随意改写 `messages[0]` 系统提示或切除早轮工具结果，直接击穿高达 95%+ 命中率的热 KV 前缀并触发 `1.25x` 缓存重写罚金——在真实短/中程剩余轮次内往往越剪越贵。

**ContextMRI v3.1** 是零侵入代理、零外部 CDN、零额外模型依赖的 Python 全生命周期上下文工程套件：

1. **五大生态轨迹流式解析**：原生兼容 **OpenAI / Codex CLI**、**Anthropic / Claude Code**、**Google Gemini API / Vertex AI / CLI**、**LangGraph / LangChain** 与 **OpenTelemetry GenAI (`gen_ai.*` OTLP Spans/Events) / Langfuse / Phoenix**；二进制流式 JSONL 读取 + C 级 base64 切片可在 **794 ms** 内解析 198.6 MB 真机轨迹。
2. **高可靠延迟加载与输出限流 MCP 代理网关（`context-mri mcp-proxy`）**：包装 1..N 个臃肿 `stdio` MCP Server 为 **2 个超紧凑元工具（237 tokens/轮，自检 100/100）**，内置多服并发冷启动、并发写锁、后台 `stderr` 排空防死锁、单请求超时、下游崩溃**滑动窗口熔断自重启**与实时运行统计（`runtime_stats()`）。
3. **同步 / 异步 / LangGraph 生产级运行时中间件（`ContextGuard`）**：支持 `wrap_openai_client` / `wrap_async_openai_client` / `wrap_anthropic_client` / `wrap_async_anthropic_client` 与 `make_langgraph_context_guard_node()`，发请求前闭合悬挂 `tool_call` 并自动规避 `CACHE_TRAP`。
4. **CI 回归对比（`diff`）与 SARIF 2.1.0 代码扫描标准（`--sarif`）**：支持轨迹与 MCP 目录回归门禁（退出码 `2`）及 GitHub Code Scanning 标准导出，已接入 `action.yml`。
5. **零依赖本地交互驾驶舱（`context-mri serve`）**：标准库 `ThreadingHTTPServer` 严格监听 `127.0.0.1`、不透明会话白名单、LRU + 单飞缓存（二次打开 `< 5 ms`）；支持浅/暗双主题、窄屏响应、`Compare Diff` 可视化对比、一键导出 SARIF、`Ctrl+Z` 手术撤销网与 `j`/`k` 键盘导航。
6. **大轨迹极速渲染与原子落盘**：共享裁剪缓存 + 浏览器原生 `DecompressionStream("gzip")` 将 198.6 MB 轨迹 HTML 渲染提速 **8.1×**（3.57s -> 0.44s）、单文件体积压缩 **-76.9%**（4.77 MB -> 1.10 MB），所有产出统一采用 `tmp + fsync + os.replace` 原子写盘。

---

## 快速开始

```powershell
# 1. 启动零依赖本地交互驾驶舱（本地会话 + MCP 舰队 + 拖拽实时体检）
python -B -X utf8 -m context_mri serve

# 2. 运行内置 20 轮膨胀会话 Demo（交互 HTML 手术台 / JSON / OpenAI & Anthropic 导出 / A-B 验真）
python -B -X utf8 -m context_mri demo

# 3. 扫描任意五生态轨迹并输出 SARIF 2.1.0 与健康分 CI 门禁
python -B -X utf8 -m context_mri scan examples/bloated_agent_session.jsonl --redact --sarif .runtime/scan.sarif --fail-below 70

# 4. 对比前后轨迹或 MCP 工具清单，捕获 Token 膨胀与工具碰撞回归（退出码 2）
python -B -X utf8 -m context_mri diff baseline_mcp.json candidate_mcp.json --mcp --fail-on-regression --markdown .runtime/diff.md

# 5. 一键体检本机全部 MCP 上下文税，输出交互 HTML、Deferred 清单与 SARIF
python -B -X utf8 -m context_mri audit-mcp --discover --html .runtime/mcp_fleet.html --export-manifest .runtime/deferred_manifest.json --sarif .runtime/mcp.sarif

# 6. 一行包装臃肿 MCP Server 为 2 工具延迟加载网关 + 超大回执限流 + 崩溃自动重启
python -B -X utf8 -m context_mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp

# 7. 零代理实时监听当前活跃的 Codex CLI / Claude Code 会话
python -B -X utf8 -m context_mri watch --latest --interval 2.0

# 8. 运行全量 59 项自动化单测（0 警告）与可复现基准
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v
python -B -X utf8 benchmarks/run_benchmarks.py
```

## 实盘 dogfooding 数据亮点

- **198.6 MB 超大真机 Codex 轨迹（1,259 块 / 307k tokens）**：v3.1 流式解析 + 共享裁剪缓存 + 浏览器原生 `gzip` 压包，全流程仅 **1.33 秒**（HTML 渲染提速 **8.1×**），单文件 HTML 从 **4.77 MB 压至 1.10 MB（-76.9%）**。
- **真实 184 轮 Codex 会话（4.86 MB，实测 98.38% KV 缓存命中率）**：盲目切除虽压低 `-42.6%` Token，但 ContextMRI 精准报出 **`CACHE_TRAP`**（重建罚金 `\$0.251`，需 11 轮才回本），并给出零击穿 `--cache-safe` 方案。
- **本机 8 套真实 MCP（223 个工具）**：全量 Eager 每轮预烧 **81,087 tokens**（占 200k 窗口 **40.5%**），启用 Deferred Tool Search 可压至 **578 tokens/轮（-99.3%）**。
- **自带 MCP Server 自检**：4 工具合计仅 **501 tokens/轮**、0 碰撞、**100/100 健康分**。
