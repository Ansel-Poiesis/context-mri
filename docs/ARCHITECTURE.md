# ContextMRI v4.0 架构设计文档

## 一、总体分层架构

ContextMRI v4.0 由**第四代离线诊断与多厂 KV 缓存物理引擎**、**极速四协议运行时护盾与零信任 MCP 代理网关**、**零信任本地交互驾驶舱**三层构成，全部纯 Python 零外部 CDN 与零代理侵入，全部落盘统一经 `io_utils.atomic_write_text`（`tmp + fsync + os.replace`）保证崩溃安全：

```mermaid
flowchart LR
    A["五大生态轨迹<br/>OpenAI / Codex / Claude Code<br/>Gemini / LangGraph / OTel GenAI"] --> B["Adapters + Shell 意图分类<br/>流式去重 + 真值 Telemetry<br/>+ OTLP/Langfuse 归一化"]
    B --> C["Analyzer 病理引擎<br/>长度校准 U 型风险曲线<br/>过期读取 / 死循环 / 悬挂调用"]
    C --> D["Surgeon + KV Cache Economics<br/>Standard vs Cache-Safe<br/>回本轮数与 CACHE_TRAP 预警"]
    D --> E["Multi-Protocol Export & Replay<br/>OpenAI / Anthropic / Responses<br/>三协议硬不变量 + 结构化断言"]
    D --> F["Diff / SARIF 2.1.0 / Local Cockpit<br/>回归门禁 + GitHub Code Scanning<br/>+ 127.0.0.1 实时 Web 驾驶舱"]

    M1["MCP 源<br/>--discover / stdio / HTTP"] --> M2["MCP Fleet Auditor<br/>Token 税 + TF-IDF 跨服碰撞<br/>+ Deferred Loading 规划"]
    M2 --> M3["MCP HTML / SARIF / Diff<br/>deferred_manifest.json<br/>GitHub Action CI Gate"]
    M1 --> P1["DeferredMCPProxy (mcp-proxy)<br/>2 元工具 / 并发写锁 / 崩溃自重启<br/>+ 超大回执限流护盾"]
```

---

## 二、核心子系统设计

### 1. 五大生态轨迹适配与命令意图分类（`context_mri/adapters/` & `discover.py`）
- **OpenAI / Codex CLI (`openai_trace.py`)**：解析 Chat Completions、Responses API 与真实 Codex CLI（`token_usage_record`、`additional_tools`、`agent_message`、`exec` 命令读写分类）。
- **Anthropic / Claude Code (`anthropic_jsonl.py`)**：流式 `message.id` 去重、`message.usage`（含 `cache_read_input_tokens` / `cache_creation_input_tokens`）提取与 `Bash` 命令意图识别。
- **Google Gemini / Vertex AI (`gemini_trace.py`)**：支持 `contents[]`、`systemInstruction`、`thought` 思考块、`functionCall` / `functionResponse` 顺序队列配对与 `usageMetadata`（含 `cachedContentTokenCount`）。
- **LangGraph / LangChain (`langgraph_trace.py`)**：支持 checkpoint 快照与事件流。
- **OpenTelemetry GenAI / Langfuse / Phoenix (`otel_genai.py`)**：支持 OTLP `resourceSpans`、扁平 `spans`、Langfuse `observations`、`gen_ai.prompt.<n>.*` 索引属性、Span `events` 以及 `gen_ai.usage.cache_read.input_tokens` 遥测。

### 2. KV Prompt Cache 经济学与三协议安全手术（`cache_economics.py`、`analyzer.py`、`surgeon.py`）
- 维护 4 档定价（`input`、`cache_read`、`cache_write`、`output`），定位最早改动块索引 `first_mutated_block_index`，计算前缀保活率、重建罚金、缓存口径每轮净省与回本轮数，输出 `NO_OP` / `CACHE_SAFE_IMMEDIATE` / `NET_WIN_FAST` / `AMORTIZES_IN_HORIZON` / `CACHE_TRAP` 五档裁决。
- **`--cache-safe` 模式**：锁定 `blocks[0]` 系统前缀不改写，约束锚点仅以协议安全的尾部近因槽追加（100% 前缀保活、0 回本轮数）。
- **三协议严格导出**：OpenAI Chat（双向 ID 闭合）、Anthropic Messages（顶层 `system` + `cache_control: ephemeral`、保证 `messages[0].role == "user"` 与严格交替）、OpenAI Responses API（`instructions` + `input[]`）。

### 3. CI 回归对比与 SARIF 2.1.0 标准导出（`diff.py` & `sarif.py`）
- **`diff.py`**：支持轨迹对轨迹（`diff_traces`）与 MCP 单服/舰队对舰队（`diff_mcp_audits`），检测健康分滑坡、Token 税蠕增、新增高危病理、新增跨服碰撞与新增无上限列表工具；回归时返回 `verdict="REGRESSION"` 与 `exit_code=2`，并生成 GitHub PR Markdown 摘要。
- **`sarif.py`**：输出符合 `sarif-2.1.0.json` 规范的静态分析报告，覆盖 `CTX001`–`CTX012`（含低信噪比、缓存前缀漂移、思考膨胀、ToxiLLM 混沌放大 + OWASP ASI/MCP、多 Agent 扇出放大）与 `MCP001`–`MCP006`（含 Rug-Pull Schema 篡改），默认启用 8 通道密钥/路径脱敏并自动归一化相对 POSIX 路径以适配 GitHub Code Scanning。

### 4. 生产级同步/异步/LangGraph 运行时护盾与高可靠 MCP 代理（`guard.py`、`mcp_proxy.py`、`watcher.py`）
- **`ContextGuard` (`guard.py`)**：提供同步包装器（`wrap_openai_client` / `wrap_anthropic_client`）、非阻塞异步包装器（`wrap_async_openai_client` / `wrap_async_anthropic_client`，经 `asyncio.to_thread` 避免阻塞事件循环）与 `make_langgraph_context_guard_node()`（同时兼容字典消息与 LangChain 消息对象）。
- **`DeferredMCPProxy` (`mcp_proxy.py`)**：零依赖 `stdio` JSON-RPC 2.0 代理网关，将 1..N 个下游 MCP 压缩为 2 个元工具（~237 tok/turn）。具备线程安全 `_write_lock`、后台 `stderr` 环形排空防管道死锁、每请求独立 `queue.Queue` + RPC 超时、多服同名防歧义校验、下游进程崩溃合并自重启（`auto_restart`）与线程安全运行统计（`runtime_stats()`）。
- **`watcher.py`**：基于 `(mtime_ns, size)` 轮询的零代理实时监听面板。

### 5. 本地零依赖交互驾驶舱与大轨迹极速引擎（`server.py`、`reporter.py`、`io_utils.py`）
- 纯标准库 `ThreadingHTTPServer`，默认严格绑定 `127.0.0.1`，附加 `X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`、`X-Frame-Options: SAMEORIGIN`。
- 会话路由使用不透明 ID 白名单（`demo` / `s_<sha1_10>`），杜绝任意路径穿越；上传体检接口强制 20 MB 体积上限；内建 `(session_id, mtime_ns, size, redact, embed)` LRU 缓存 + 单飞锁（二次打开 `< 5 ms`），并集成 `Compare Diff` 与一键 SARIF 下载。
- 面向 200 MB 级大轨迹采用二进制流式 JSONL 读取、C 级 `bytes.find()` base64 剥离、C 级 UTF-8 字节差值估算、手术矩阵无操作掩码别名与共享裁剪缓存，以及浏览器原生 `DecompressionStream("gzip")` 零依赖压缩嵌入。
- 界面全面遵循浅/暗双主题（`oklch` + `prefers-color-scheme: dark`）、`:focus-visible`、`@media (hover: hover)`、窄屏整组换行、`?embed=1` 去双顶栏、手术台 `Ctrl+Z`/`Ctrl+Y` 撤销网与 `j`/`k` 键盘导航。
