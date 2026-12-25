# ContextMRI v2.0 架构设计文档

## 一、总体分层架构

ContextMRI v2.0 由两条互为闭环的纯离线确定性引擎组成：

1. **会话上下文 MRI 与 KV 缓存手术引擎**：`Discover/Ingest -> Tokenize & Telemetry -> Diagnose -> Operate (Standard / Cache-Safe) -> Protocol Verify & Slim HTML`
2. **MCP Schema 上下文税与碰撞审计引擎**：`Discover / Stdio / HTTP Probe -> Schema Anatomy -> TF-IDF Cross-Server Collision -> Deferred Planner -> CI Gate & MCP HTML`

```mermaid
flowchart LR
    A["本地/真实轨迹<br/>Codex CLI / Claude Code<br/>OpenAI / LangGraph"] --> B["Adapters + Shell 意图分类<br/>流式去重 + 真值 Telemetry<br/>+ exec/Bash 只读识别"]
    B --> C["Analyzer 病理引擎<br/>长度校准 U 型风险曲线<br/>过期读取 / 死循环 / 悬挂调用"]
    C --> D["Surgeon + KV Cache Economics<br/>Standard vs Cache-Safe<br/>回本轮数与 CACHE_TRAP 预警"]
    D --> E["Multi-Protocol Export & Replay<br/>OpenAI / Anthropic / Responses<br/>协议不变量 + 结构化断言"]
    D --> F["Slim 单文件交互 HTML<br/>KV 缓存面板 + 16态双模式矩阵"]

    M1["MCP 源<br/>--discover / stdio / HTTP"] --> M2["MCP Fleet Auditor<br/>Token 税 + TF-IDF 跨服碰撞<br/>+ Deferred Loading 规划"]
    M2 --> M3["MCP HTML 体检台<br/>deferred_manifest.json<br/>GitHub Action CI Gate"]
```

---

## 二、v2.0 核心子系统设计

### 1. 真机轨迹适配与命令意图分类（`context_mri/adapters/` & `discover.py`）
- **真值遥测提取**：直接解析 Codex CLI 的 `token_usage_record` / `event_msg/token_count` 与 Claude Code 的 `message.usage`，捕获真实 `input_tokens`、`cached_input_tokens`、`cache_write_input_tokens`、`observed_cache_hit_rate`、`actual_input_cost_usd` 与内嵌 `additional_tools` 体积。
- **Shell 只读意图分类器（`classify_shell_command`）**：解析 Codex `exec` 与 Claude Code `Bash` 命令，区分只读查看（`cat`/`head`/`tail`/`sed -n`/`Get-Content`）、只读检索（`rg`/`grep`/`git diff`）与写入修改（`>`/`rm`/`apply_patch`/`Set-Content`），使真实编码会话的重复文件读取与修改后过期快照也能被准确捕获。
- **悬挂调用检测（`dangling_tool_call`）**：检测中断/崩溃会话中缺少 `tool_result` 的 `tool_call`，防止下游重放触发 HTTP 400。
- **本地发现（`discover.py`）**：秒级扫描 `~/.codex/sessions` 与 `~/.claude/projects`，支持按体积/时间排序及 `--deep N` 深度健康排序。

### 2. KV Prompt Cache 经济学引擎（`context_mri/cache_economics.py`）
- 维护 4 档定价（`input`、`cache_read`、`cache_write`、`output`），准确区分 Anthropic（`1.25x` 写缓存、`0.10x` 读缓存）与 OpenAI/Codex（`1.0x` 写缓存、`0.10x–0.25x` 读缓存）。
- 定位最早改动块索引 `first_mutated_block_index`，计算：
  - `preserved_prefix_tokens` 与 `busted_prefix_tokens`
  - 单次重建罚金：$\text{penalty} = \text{busted\_tokens} \times h \times (r_{\text{write}} - r_{\text{read}}) / 10^6$
  - 缓存口径每轮净省：$\text{save}_{\text{turn}} = \Delta\text{tokens} \times (h \cdot r_{\text{read}} + (1 - h) \cdot r_{\text{input}}) / 10^6$
  - 回本轮数：$\text{break\_even} = \lceil \text{penalty} / \text{save}_{\text{turn}} \rceil$
- 输出五档明确裁决：`NO_OP` / `CACHE_SAFE_IMMEDIATE` / `NET_WIN_FAST` / `AMORTIZES_IN_HORIZON` / `CACHE_TRAP`，并自动生成可直接套用的 Anthropic `context_management.edits` 原生配置。

### 3. 长度校准位置风险模型与多协议安全手术（`analyzer.py` & `surgeon.py`）
- **长度校准启发式**：引入 `context_length_risk_factor`（< 2,000 tokens 极低衰减，>= 16,000 tokens 达到完整 U 型谷底），明确标注为 *Positional Risk Heuristic*。
- **`--cache-safe` 模式**：禁改 `blocks[0]` 系统前缀，约束锚点仅以协议安全的尾部近因槽追加，保证 **100% 前缀保活、0 回本轮数**。
- **三协议严格导出**：
  - `openai`：自动闭合悬挂 `tool_call`，保证双向 ID 100% 匹配。
  - `anthropic`：系统块全部置顶至顶层 `system` 并附带 `cache_control: {"type": "ephemeral"}`，`messages[]` 中零 `role="system"`、严格 `user/assistant` 交替合并。
  - `responses`：输出 `instructions` + `input[]`（`function_call` / `function_call_output`）。

### 4. MCP Fleet 体检、HTML 报告与 CI 门禁（`mcp_auditor.py` & `mcp_reporter.py`）
- 支持 `--discover`（安全只读静态缓存 Schema + 配置盘点，绝不读取/打印密钥与环境变量）、实时 `stdio` 与 Streamable HTTP/SSE 探测。
- 采用 **名称 Jaccard (0.35) + 描述 TF-IDF 余弦/Jaccard (0.50) + 参数名 Jaccard (0.15)** 混合碰撞引擎，支持单服与跨服碰撞检测。
- 输出 `MCPDeferredPlan`、`deferred_manifest.json`、单文件交互式 HTML 体检台（支持开关单个 MCP、切换模型计价、模拟 Deferred Tool Search）以及 `exit_code=2` CI 门禁与 `action.yml`。

### 5. 非循环验证与瘦身交互 HTML（`replay.py` & `reporter.py`）
- `replay.py` 同时校验 OpenAI / Anthropic / Responses 三协议硬不变量，并为在线模型重放提供结构化正负断言（`must_include_all` / `must_include_any` / `must_not_include`），杜绝关键词命中式假阳性。
- `reporter.py` 复用不变块缓存 Token、对超 35k 大轨迹启用轻量化客户端重建导出，将 156k 真实 Codex 会话的单文件 HTML 体积压缩超过 50%。

### 6. v2.5 运行时扩展层（`mcp_proxy.py`、`guard.py`、`watcher.py`）
- **`DeferredMCPProxy`（`mcp_proxy.py`）**：零依赖 `stdio` JSON-RPC 2.0 代理网关，启动时索引 1..N 个下游 MCP 的全量 Schema，对外仅暴露 `mcp_search_tools`（BM25/TF-IDF + 前缀加权）与 `mcp_call_tool`（透明转发 + `trim_verbose_text` 超大回执限流护盾），将 35–70 工具的 Schema 税压缩 92%–99%。
- **`ContextGuard`（`guard.py`）**：生产级嵌入式 Python 中间件（`wrap_openai_client` / `wrap_anthropic_client`），发请求前毫秒级执行诊断与 KV 缓存回本裁决，高缓存命中下自动避开 `CACHE_TRAP` 降级为 `CACHE_SAFE_ANCHOR`，并始终闭合悬挂 `tool_call`。
- **`watcher.py`（`context-mri watch`）**：基于 `(mtime_ns, size)` 轻量轮询的零代理实时监听面板，支持 `--latest` 自动跟随活跃 Codex/Claude 会话与 `--json` 流式输出。
