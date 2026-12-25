# ContextMRI v2.5 — 长会话 Agent 上下文核磁共振、KV 缓存经济学、运行时免疫网关与延迟加载 MCP 代理

[English README](README.md) | [架构设计](docs/ARCHITECTURE.md) | [可复现基准报告](docs/BENCHMARKS.md) | [行业调研与开源对标](docs/RESEARCH_AND_BENCHMARKS.md)

---

## 为什么做 ContextMRI v2.0？

生产级长任务 Agent（Claude Code、Codex CLI、LangGraph、多 MCP 编排）最隐蔽、最烧钱的两个现场痛点：

1. **第 1 轮还没开口就先烧半个窗口——MCP 上下文税**：接上 6–8 个 MCP 服务，全量 Eager 挂载动辄每轮预烧 **4 万–8 万 Tokens**，且跨服务工具描述撞车导致模型频频选错工具。
2. **中段盲目剪枝反被 KV Prompt Cache 反噬——缓存击穿陷阱**：传统压缩工具只算“未缓存理论省钱”，随意改写 `messages[0]` 系统提示或切除早轮工具结果，直接击穿高达 95%+ 命中率的热 KV 前缀并触发 `1.25x` 缓存重写罚金——在真实短/中程剩余轮次内往往越剪越贵。

**ContextMRI v2.5** 是零侵入代理、零外部 CDN、零额外模型依赖的 Python 全生命周期上下文工程套件（离线诊断 + 运行时中间件 + 延迟加载 MCP 网关 + 实时监听）：

1. **延迟加载与输出限流 MCP 代理网关（`context-mri mcp-proxy`）**：直接包装 1..N 个臃肿 `stdio` MCP Server，仅暴露 **2 个超紧凑元工具（约 220–280 tokens/轮，自检 100/100）**——`mcp_search_tools`（BM25/TF-IDF 按需发现工具定义）+ `mcp_call_tool`（透明转发真实调用并对超大工具回执做首尾+关键异常行保真限流），无需等待 IDE 支持即可立刻砍掉 **92%–99%** Schema 上下文税。
2. **生产级嵌入式运行时中间件（`ContextGuard`）**：一行包装 `openai.OpenAI` / `anthropic.Anthropic` 客户端（`wrap_openai_client` / `wrap_anthropic_client`）。发请求前自动闭合悬挂 `tool_call` 防 HTTP 400；在热缓存高命中场景下检测到 `CACHE_TRAP` 自动降级为**零前缀击穿 `cache_safe` 锚定**；仅在缓存回本为正或窗口触及紧急阈值时触发全量剪枝。
3. **零代理实时会话监听（`context-mri watch --latest`）**：轻量轮询本机活跃 Codex CLI / Claude Code JSONL，实时展示健康分、Token 增速、KV 缓存命中率、悬挂调用告警与“保持热缓存 / 立即清理”决策建议，零 MITM 证书侵入。
4. **KV Prompt Cache 经济学与 `--cache-safe` 前缀保活手术**：读取 Codex CLI / Claude Code 轨迹中的真实 `cached_input_tokens` / `cache_read_input_tokens` 遥测，精确计算**前缀保活率、缓存重写罚金与回本轮数（Break-Even Turns）**，自动预警 `CACHE_TRAP`，并提供**零前缀击穿的 `--cache-safe` 尾部近因锚定**与原生 Anthropic `context_management` 配置建议。
2. **一等公民 `audit-mcp`（本机全量发现 + 远程 HTTP + 交互 HTML + CI 门禁）**：支持 `--discover` 一键盘点本机全部缓存 MCP Schema 与多端配置（零读取密钥）、探测实时 `stdio` 与 Streamable HTTP/SSE MCP Server、TF-IDF 跨服工具碰撞体检、一键导出 `deferred_manifest.json`（`defer_loading` 懒加载清单），内置专属单文件交互 HTML 体检页与可复用 GitHub Action（`action.yml`）。
3. **真机 Coding Agent 轨迹高保真兼容**：深度解析真实 Codex CLI（`token_usage_record`、`additional_tools`、`exec`/`Bash` 只读命令意图识别、`agent_message`）、Claude Code（流式 `message.id` 去重 + `message.usage`）、OpenAI Chat/Responses、LangGraph；自动检出并闭合中断会话遗留的**悬挂未配对 `tool_call`**（消除重放 HTTP 400）。
4. **三协议合法导出与去自证循环验证（`replay`）**：原生导出 **OpenAI Chat / Anthropic Messages / OpenAI Responses** 三协议合法载荷（Anthropic 自动置顶 `system` + `cache_control: ephemeral`、严守 `user/assistant` 交替、零中段 `system` 块），配合结构化正负断言校验防止“关键词误判”。
5. **分享前 PII/密钥脱敏（`--redact`）+ 本地会话发现（`discover`）+ 极简只读 `stdio` MCP Server**（自检 501 tokens/轮、0 碰撞、**100/100 健康分**）。

---

## 快速开始

```powershell
# 1. 运行内置 20 轮膨胀会话 Demo（输出交互 HTML 手术台 / JSON / OpenAI & Anthropic 导出 / A-B 验真）
python -B -X utf8 -m context_mri demo

# 2. 自动发现本机最臃肿的 Codex CLI / Claude Code 会话并深度体检 Top 3
python -B -X utf8 -m context_mri discover --sort size --deep 3

# 3. 一键体检本机全部 MCP 上下文税，输出专属交互 HTML 与 Deferred 懒加载清单
python -B -X utf8 -m context_mri audit-mcp --discover --html .runtime/demo/mcp_fleet_audit.html --export-manifest .runtime/demo/deferred_manifest.json

# 4. 执行零前缀击穿 Cache-Safe 手术并导出严格合规的 Anthropic Messages 载荷
python -B -X utf8 -m context_mri surgery examples/bloated_agent_session.jsonl --actions pin_constraints_to_edges --cache-safe --export-format anthropic --out .runtime/demo/anth_safe.json

# 5. 对真实中断 Codex 轨迹执行脱敏扫描与协议修复 A/B 重放
python -B -X utf8 -m context_mri replay examples/dangling_codex_session.jsonl

# 6. 对任意 stdio 或 Streamable HTTP MCP Server 执行 CI 门禁审计（违规退出码 2）
python -B -X utf8 -m context_mri audit-mcp --max-schema-tokens 1000 --max-collisions 0 --min-health 95 -- python -B -X utf8 -m context_mri mcp

# 7. 一行包装臃肿 MCP Server 为 2 工具延迟加载网关 + 超大回执截断护盾
python -B -X utf8 -m context_mri mcp-proxy --max-output-tokens 2500 -- python -m my_bloated_mcp

# 8. 零代理实时监听当前活跃的 Codex CLI / Claude Code 会话
python -B -X utf8 -m context_mri watch --latest --interval 2.0

# 9. 运行全量自动化单测（36 项）与可复现基准
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 benchmarks/run_benchmarks.py
```

## 实盘 dogfooding 数据亮点

- **真实 184 轮 Codex 会话（4.86 MB，实测 98.38% KV 缓存命中率）**：盲目切除虽压低 `-42.6%` Token，但 ContextMRI 精准报出 **`CACHE_TRAP`**（重建罚金 `\$0.251`，需 11 轮才回本），并给出零击穿 `--cache-safe` 方案。
- **本机 8 套真实 MCP（223 个工具）**：全量 Eager 每轮预烧 **81,087 tokens**（占 200k 窗口 **40.5%**），启用 Deferred Tool Search 可压至 **578 tokens/轮（-99.3%）**。
- **自带 MCP Server 自检**：4 工具合计仅 **501 tokens/轮**、0 碰撞、**100/100 健康分**。
