# ContextMRI 行业调研、开源对标与源码拆解报告

> 调研日期：2026-12-25（所有 GitHub 仓库 Stars、License、体量均通过 `gh repo view` / `gh api` 实时核验）

---

## 一、问题背景：2026 年 Context Engineering 的核心痛点

当大模型的标称上下文窗口从 32k 扩张至 200k–1M+ Token 后，生产级自主 Agent（Coding Agent、数据库排障 Agent、多步工具编排 Agent）反而更频繁出现一种隐蔽退化——**长会话到了第 15–30 轮突然“变傻”**，具体表现为遗忘早期关键禁令、反复重读同一文件、陷入同类报错的盲目重试，同时单轮输入 Token 呈二次方级累积膨胀。

该现象背后有三条经工业界与学术界反复验证的机理：

1. **Lost in the Middle（Liu et al., 2023）**：Transformer 在长上下文中表现出显著的 **U 型位置注意力曲线**——对开头（Primacy）与末尾（Recency）信息召回率高，而埋藏在中段（约 25%–75% 位置区间）的关键规则、业务红线与前置事实会遭受剧烈注意力衰减。
2. **Context Rot（上下文腐烂，2025–2026）**：Agent 在多轮循环中不断把未经裁剪的原始日志、大段文件全文、过期的工具回执和失败的试错栈写入历史，导致上下文**有效信号密度（Effective Signal Density）**暴跌；即便远未触发硬上限，推理质量也会先一步崩塌。
3. **复利计费陷阱（Compounding Waste）**：正如 `context-lens` 所指出的，第 3 轮写入的一份 4,000 Token 过期工具回执，若不做清理，会在第 4 至第 25 轮的每一次推理中被重复送入模型；一次“死空间”泄露的真实账单不是 4k，而是 $4\text{k} \times 22 = 88\text{k}$ 输入 Token。

Anthropic 在《*Effective Context Engineering for AI Agents*》中将上下文窗口类比为“稀缺的注意力预算（Attention Budget）”而非廉价存储硬盘。然而开发者面对一份数万行的 OpenAI / Anthropic / Claude Code / Codex / LangGraph 原始 JSONL 日志时，**既看不清“病灶长在哪里”，也无法在重放前定量预演“切掉哪些病灶能省多少 Token、把关键规则钉回首尾能否救活注意力”**。这正是 **ContextMRI** 切入的空白地带。

---

## 二、主流开源项目全景对标（6 个代表性项目）

下表涵盖 Prompt 压缩、账单统计、会话发布、实时上下文分析、全栈可观测性五个相邻赛道：

| 项目 | 仓库 URL | Stars | License | 语言 | 核心机制 | 关键局限（相对 ContextMRI） |
| --- | --- | ---: | --- | --- | --- | --- |
| **microsoft/LLMLingua** | https://github.com/microsoft/LLMLingua | 7,141 | MIT | Python | 基于小模型（GPT-2 / LLaMA / XLM-RoBERTa）困惑度裁剪 Token；LongLLMLingua 对文档重排缓解 Lost-in-the-Middle | 需额外加载本地 SLM 推理；破坏代码/JSON 精确结构；无病理归因可视化与人工可交互手术预演 |
| **ccusage/ccusage** | https://github.com/ccusage/ccusage | 20,041 | MIT | Rust / TS | 极速扫描 Claude Code / Codex 本地 JSONL，聚合每日/单会话 Token 与账单费用 | 纯财务记账视角，只回答“花了多少钱”，不剖析上下文结构、死空间病因或注意力衰减 |
| **simonw/claude-code-transcripts** | https://github.com/simonw/claude-code-transcripts | 1,755 | Apache-2.0 | Python | 解析 Claude Code JSON/JSONL 会话，渲染成可分页/可分享的静态 HTML 归档 | 纯阅读与发布工具；不做 Token 占比解剖、病理诊断或上下文裁剪导出 |
| **nateherkai/token-dashboard** | https://github.com/nateherkai/token-dashboard | 806 | MIT | Python | 增量扫描 Claude Code JSONL 入库 SQLite，提供热点视图、缓存命中率与规则化省钱建议 | 仅支持 Claude Code 格式；工具结果用粗粒度 `chars // 4` 估算（中英混排误差大）；无 Lost-in-the-Middle 建模与反事实手术模拟器 |
| **larsderidder/context-lens** | https://github.com/larsderidder/context-lens | 410 | MIT | TypeScript | 本地 MITM 代理拦截 Anthropic/OpenAI/Codex/Gemini 请求，做上下文组成剖析、健康评分、浪费分析与工具反模式检测 | 以运行时代理为主，接入有侵入成本；偏被动观测，缺少“离线轨迹一键扫描 + 勾选手术实时预演 + 导出净化 `messages.json` 重放”闭环；无中段关键禁令衰减建模 |
| **langfuse/langfuse** / **Arize-ai/phoenix** | https://github.com/langfuse/langfuse <br> https://github.com/Arize-ai/phoenix | 39,025 <br> 12,797 | MIT core + EE <br> ELv2 | TS <br> Python | 基于 OpenTelemetry 的全栈 LLM 可观测性、Span 追踪、在线 Eval 与 Prompt 管理平台 | 部署重（需数据库/服务集群）；以调用树（Trace/Span）为中心而非“单窗口上下文病理切片 + 手术台”为中心 |

---

## 三、本地 `.references/` 源码级深度拆解与技术借鉴

本项目使用 `git clone --depth 1 --single-branch` 将 3 个架构最清晰、与 ContextMRI 互补性最强的开源仓拉取至本地 `.references/`（已通过 `.gitignore` 忽略），逐一研读其核心源码后，提炼出可直接转化为工程设计的要点：

### 1. `simonw/claude-code-transcripts`（128 KB，Python）

- **研读文件**：`src/claude_code_transcripts/__init__.py`
- **关键源码机制**：
  - `extract_text_from_content()` 同时兼容旧版纯字符串 `content` 与新版内容块数组 `[{"type": "text"|"tool_use"|"tool_result"|"thinking"|"image"}]`。
  - `_get_jsonl_summary()` 显式过滤 `type == "summary"` 与 `isMeta: true` 记录，以及以 `<` 开头的内部注入标签，避免系统元信息污染会话正文。
  - 采用纯静态 HTML 输出路径，不强依赖常驻 Web 服务即可本地打开与跨设备分享。
- **ContextMRI 借鉴与演进**：
  - 在 `adapters/anthropic_jsonl.py` 中原生兼容上述双形态 `content` 与 `isMeta`/`summary` 过滤；
  - 将静态归档升级为**单文件零依赖交互式 MRI 诊断与手术台 HTML**（内嵌 SVG 注意力曲线、病理热力带与 16 组精确手术仿真矩阵）。

### 2. `nateherkai/token-dashboard`（660 KB，Python）

- **研读文件**：`token_dashboard/scanner.py`、`token_dashboard/pricing.py`、`token_dashboard/tips.py`
- **关键源码机制**：
  - **流式快照去重（`scanner.py::_evict_prior_snapshots`）**：揭示了真实 Claude Code JSONL 的经典深坑——同一条 assistant 回复会在流式阶段写入 2–3 条顶层 `uuid` 不同但 `message.id` 相同的记录，必须按 `(session_id, message_id)` 保留最终快照，否则会严重重复计费与双倍放大上下文长度。
  - **工具目标归一化（`_TARGET_FIELDS`）**：按工具名抽取稳定资源键（`Read/Edit/Write -> file_path`、`Bash -> command`、`Grep/Glob -> pattern`、`WebFetch -> url`），为跨轮重复读取检测打底。
  - **分层回退计价（`pricing.py::cost_for`）**：精确模型名查表失败时按家族关键词（如 `opus`/`sonnet`/`haiku`）回退到对应档位单价，兼容不断发布的新快照版本号。
- **ContextMRI 借鉴与演进**：
  - 在 `adapters/anthropic_jsonl.py` 中完整实现按 `message.id` 保留终态快照的流式去重逻辑；
  - 扩展 `_TARGET_FIELDS` 覆盖 OpenAI/LangGraph/自定义数据库工具（`sql`、`query`、`table`、`path`、`file_path`、`url`、`command`）；
  - 用多语种（中文 CJK / 英文词元 / 代码与 JSON 标点密度）混合估算器替代粗粒度 `chars // 4`，并扩展覆盖 GPT-4.1 / GPT-5 / Claude Sonnet / Claude Opus / DeepSeek / Gemini 等 2026 主流模型单价表。

### 3. `larsderidder/context-lens`（6.3 MB，TypeScript）

- **研读文件**：`src/core/parse.ts`、`src/core/tokens.ts`、`src/core/health.ts`、`src/core/waste.ts`、`src/core/tool-patterns.ts`
- **关键源码机制**：
  - **多协议形态归一化（`parse.ts::parseContextInfo` & `parseResponsesItem`）**：把 Anthropic Messages、OpenAI Chat Completions、OpenAI Responses API（`function_call` / `function_call_output` / `reasoning` / `output_text` / `input_text`）统一映射为规范消息流。
  - **Token 卫生防护（`tokens.ts::stripImageData` & `rescaleContextTokens`）**：统计 Token 前剥离 `encrypted_content`、`signature`、`thoughtSignature` 与 base64 图片数据（图片折算为固定 ~1,600 Token），避免把一张截图的 base64 字符串错算成 10 万 Token。
  - **分段线性插值健康度（`health.ts::lerp`）**：采用连续断点插值而非生硬阶梯阈值，使评分变化平滑且可解释。
  - **结构化工具反模式（`tool-patterns.ts`）**：区分纯只读工具集（`read`/`read_file`/`cat`/`view`/`open`）与有副作用的命令，构造规范键 `name::sorted_json(args)` 识别重复读取（`refetch`）与卡死报错（`stuck_on_error`）。
  - **复利浪费核算（`waste.ts`）**：按轮次累计死空间在后续每一轮被重复计费的真实账单。
- **ContextMRI 借鉴与演进**：
  - 吸收其多协议归一化、base64/加密签名剔除、纯只读工具判定、分段线性健康度与复利成本思想；
  - **核心突破**：将“只看不能改”升级为 **“病理扫描 + 位置注意力 U 型衰减建模 + 四类可组合外科手术模拟器 + 可重放 `messages.json` 导出”**，填补了整个生态中“发现上下文病灶后如何安全验证清理收益”的最后一公里。

---

## 四、ContextMRI 的差异化定位总结

| 维度 | 传统监控 / 账单工具 | Prompt 压缩库（LLMLingua） | ContextMRI（本项目） |
| --- | --- | --- | --- |
| 运行方式 | 常驻代理 / 数据库集群 | 需挂载本地小语言模型 | **零代理、零外网、离线单命令行 + 单文件 HTML** |
| 输入格式 | 多局限于单一厂商 | 纯文本字符串 | **自动嗅探 OpenAI / Responses / Codex / Anthropic / Claude Code / LangGraph** |
| 诊断深度 | 总 Token 与账单总额 | 仅输出压缩率 | **角色解剖 + 过期工具死空间 + U 型中段禁令衰减 + 报错死循环 + 低信噪比块** |
| 干预能力 | 被动观察 | 黑盒改写文本（易破格式） | **4 种确定性低损外科手术 + 实时勾选对比 + 导出标准 `messages.json` 重放** |
| 中英文兼容 | 多按英文 `chars/4` 粗算 | 依赖多语种模型权重 | **零依赖中英混合/代码标点分词估算器 + 可选 `tiktoken` 加速** |
