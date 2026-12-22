# RFC-001: 半导体晶圆良率分析与缺陷归因 Agent 工作台（`semiconductor-yms-agent`）

- **状态**: Draft（待评审确认后进入 MVP 实现）
- **目标用户**: 晶圆厂 YE（良率工程师）/ PIE（工艺整合工程师）
- **定位与组合拳**: 与既有项目 `semiconductor-fdc-agent`（单机台制程 FDC 排障）形成互补，覆盖晶圆厂下游 **YMS（Yield Management System）晶圆图视觉缺陷识别 + 跨机台/腔室共性统计归因 + 受控 Text-to-SQL 数据下钻 + HITL 8D 报告闭环**。
- **目标运行环境**: 本地 Windows 开发 + 阿里云 CPU-only ECS 单容器 Docker 部署（端口 `8002`，独立于 FDC 的 `8001`）。

---

## 0. 架构总览

```mermaid
flowchart LR
  IN["输入: Wafer Map (WM-811K / CSV坐标)<br/>或批次 Lot ID"] --> DET["确定性前置层<br/>几何/径向/Radon特征提取<br/>+ ONNX 轻量小模型 (<10ms CPU)"]
  DET -->|"高置信度 & 良率正常 (0-Token快路径)"| FAST["快速放行报告"]
  DET -->|"低置信度 / 复合缺陷"| VLM["可选 VLM 视觉复核<br/>(阿里云百炼 Qwen-VL)<br/>无Key自动降级文本特征"]
  DET -->|"置信度达标但良率异常"| STAT["确定性共性归因引擎<br/>MES Routing 卡方 / Fisher 检验<br/>Top-K 嫌疑机台/腔室"]
  VLM --> STAT
  STAT --> LG["LangGraph 有状态编排<br/>DeepSeek API + SSE 流式推送"]
  LG <--> SQL["受控只读 Text-to-SQL<br/>DuckDB (AST白名单 + 行数/超时限制)"]
  LG <--> KB["混合 RAG 工艺知识库<br/>BM25 + 向量 + 历史已确认8D案例"]
  LG --> VER["确定性证据校验 + 有界自修复 (<=1次)<br/>失败则安全降级"]
  VER --> HITL["HITL 人工复核工作台 (React + Vite)<br/>Wafer Map热力图 · 共性矩阵 · 8D导出"]
  HITL -->|"工程师确认沉淀"| MEM["Case Memory (SQLite WAL)"]
```

---

## 1. 能力边界与确定性前置（Boundary & Deterministic Pre-Processing）

### 1.1 硬性能力边界（代码级强制拦截，非仅靠 Prompt）
- **禁止执行写操作 / 机台控制**：Agent 不具备任何修改 MES、Hold Lot、调整工艺 Recipe 的写工具；8D 报告必须经工程师在前端显式点击「确认归档」才写入长期案例库。
- **SQL 绝对只读**：所有 Text-to-SQL 工具执行前经 SQL AST 校验器（`sqlglot`）强拦截，仅允许单条 `SELECT` / `WITH ... SELECT` 语句，且仅允许访问白名单视图（`v_wafer_summary`, `v_lot_routing`, `v_tool_history`, `v_wat_metrics`）。任何 `DROP/DELETE/UPDATE/INSERT/COPY/ATTACH/PRAGMA/read_csv` 等危险语句或 DuckDB 文件访问函数直接拒绝。
- **域外与越界拒答**：非晶圆良率、非缺陷分析或无有效晶圆/批次 ID 的请求直接拦截；上传 CSV 限制最大 2MB、晶圆矩阵最大 `128×128`，清洗控制字符与 Prompt 注入标记。

### 1.2 确定性前置与 0-Token 快路径
1. **晶圆空间特征引擎（纯 CPU NumPy/SciPy）**：
   - 计算有效 Die 数、良率（Yield %）、坏点空间分布（中心/中环/边缘占比、四象限方差、径向密度曲线、连通域最大块占比、霍夫/Radon 线性划痕得分）。
2. **ONNX 轻量小模型初筛（`<10ms`）**：
   - 基于 WM-811K 真实数据训练的轻量分类器（特征+LightGBM 或轻量 CNN 导出 `.onnx`），输出 9 类概率分布（`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-full`, `Random`, `Scratch`, `none`）。
   - **0-Token 快路径**：若判定为 `none` 且良率高于批次基线阈值（如 `> 96%`），且用户未强制发起深度排查，直接返回确定性“良率正常”结果，不消耗任何 LLM/VLM Token。
3. **大小模型协同路由规则（确定性门控）**：
   - 仅当 `top1_prob < 0.78` 或 `(top1_prob - top2_prob) < 0.18` 或 `multi_defect_score > threshold` 时，将渲染后的 Wafer Map PNG 发给 **VLM API** 复核；其余 85%+ 清晰样本直接采信 ONNX 结果，大幅降低成本与延迟。
4. **确定性共性归因引擎（Commonality Analysis）**：
   - 针对目标异常晶圆/批次，在 DuckDB 上直接用 SciPy 计算每个 `(step_id, tool_id, chamber_id)` 的 **2×2 列联表 Fisher 精确检验 / 卡方检验（p-value、Odds Ratio、异常覆盖率）**，将 Top-5 统计学显著嫌疑机台作为结构化硬证据交给 Agent，杜绝 LLM 凭空瞎猜机台。

### 1.3 失败模式与验收门禁
- **Failure Mode**: 上传畸形 CSV / 空晶圆矩阵 / 注入恶意 SQL 注释。
- **Handling**: Pydantic + `sqlglot` AST 确定性拒绝并返回明确结构化错误码 `400/422`，不进入 Agent 图。

---

## 2. 架构选型与状态编排（Orchestration & State Machine）

采用 **LangGraph 有状态图编排**（非无约束自由循环），通过 FastAPI `POST /api/yms/analyses/stream` 以 **SSE** 实时推送每个节点状态与工具调用轨迹：

```mermaid
stateDiagram-v2
  [*] --> ingest_and_classify: 晶圆特征 + ONNX 分类
  ingest_and_classify --> fast_pass: 正常且高置信度 (0-Token)
  fast_pass --> [*]
  ingest_and_classify --> vlm_review: 低置信度 / 复合缺陷
  ingest_and_classify --> commonality_engine: 置信度达标且异常
  vlm_review --> commonality_engine: VLM 复核完成 (或降级)
  commonality_engine --> investigator_agent: 有界工具调用 (max_steps=4)
  investigator_agent --> verify_grounding: Schema + 证据ID/SQL结果校验
  verify_grounding --> reflect_retry: 校验失败且 retry < 1
  reflect_retry --> verify_grounding
  verify_grounding --> safe_fallback: 重试仍失败 -> 确定性模板报告
  verify_grounding --> await_hitl_review: 校验通过 -> 挂起等待工程师复核
  safe_fallback --> await_hitl_review
  await_hitl_review --> [*]: 确认归档 / 驳回记录
```

### 2.1 Verify → Reflect → Safe Fallback
- **强校验规则（`app/verifier.py`）**：
  1. 输出必须符合 `YieldReportSchema`（根因结论、缺陷模式、嫌疑机台列表、引用证据 ID、行动建议、8D 草案）。
  2. 所有引用的 `evidence_ids`（如 `STAT-01`, `SQL-02`, `KB-03`, `VLM-01`）必须真实存在于本次运行上下文中；报告中提及的机台/腔室名与良率数字必须与确定性统计或 SQL 查询返回一致。
- **有界自修复**：校验失败时最多触发 **1 次** Reflection 重试，将精确的 `validation_errors` 注入重试上下文，并显式限制 `max_tokens` 防止 JSON 截断。
- **安全降级**：若重试仍失败或上游 LLM API 超时/429，自动降级为确定性规则报告（直接汇总 ONNX/VLM 结果 + Fisher 检验 Top-3 机台 + 命中的工艺 SOP 片段），确保系统与在线 Demo 永不崩溃。

### 2.2 并发与幂等
- 每次分析分配唯一 `analysis_id` 与 `request_hash`（短时间相同输入幂等复用缓存）；SSE 事件按序号落库 SQLite，支持前端断线重连回放。

---

## 3. 工具层与权限契约（Tool & Protocol Layer）

所有工具均为**纯只读（Read-Only）**，逻辑与 LLM Transport 解耦，独立单元测试覆盖：

| 工具名 | 权限 | 输入契约 | 作用与防错设计 |
|---|---|---|---|
| `run_readonly_sql` | Read-Only | `sql: str`, `purpose: str` | 在 DuckDB 白名单视图上执行只读查询。强制 `sqlglot` AST 校验 + 自动追加 `LIMIT 50` + 3s 查询超时；报错时返回结构化语法提示供 LLM 自修复。 |
| `inspect_commonality_detail` | Read-Only | `step_id: str`, `tool_id: str` | 查看特定机台各腔室近 30 天良率趋势、PM（预防性维护）时间点与同批次对照。 |
| `find_similar_wafers` | Read-Only | `wafer_id: str`, `top_k: int=5` | 基于晶圆空间特征向量余弦相似度，检索历史最相似晶圆及其已确认根因。 |
| `search_yms_knowledge` | Read-Only | `query: str`, `defect_type?: str` | 混合 RAG 检索工艺缺陷机理手册（如 Edge-Ring 常见刻蚀环磨损/边缘气流异常）与历史已确认 8D 案例。 |

> **写操作隔离**：`approve_and_save_case` 不暴露给 LLM，只能由前端工程师点击「确认并沉淀案例」经后端 API 触发。

---

## 4. 知识检索与上下文工程（RAG & Context Engineering）

- **结构化知识库（工艺机理 + 历史 8D 案例）**：
  - 检索采用 **BM25 + Dense Embedding (`fastembed`) + RRF 融合**，沿用并优化 CJK 感知门控与低分截断阈值，域外查询返回空证据而非硬凑噪声。
  - 每个 Chunk 保留 `doc_id`, `section`, `defect_type`, `content_hash`，确保引用可点击溯源。
- **上下文预算控制**：
  - SQL 查询结果严格截断为最多 20 行摘要 + 列统计（防止大表撑爆 Context Window）。
  - 检索证据上限 Top-4 Chunks（≤ 1,800 tokens），Tool 轨迹上限 4 步；历史追问采用滑动窗口（最近 4 轮）防止 Context Rot。

---

## 5. 记忆分层与人机闭环（Memory & HITL Flywheel）

- **短期状态**：单次分析的 LangGraph State、SSE 事件流、工具中间结果存于 `analyses` / `analysis_events`（SQLite WAL）。
- **长期记忆（仅人工确认回流）**：
  - 前端提供并排复核栏：工程师可一键 **「✅ 确认归因并沉淀案例」** 或 **「❌ 驳回并标注错误类型」**（如：*视觉误判* / *共性归因偏差* / *SQL 逻辑错误* / *工艺建议不准确*）。
  - 只有 **Confirmed** 的分析才写入 `verified_cases` 并增量刷新检索索引，杜绝模型幻觉污染记忆库；**Rejected** 记录则沉淀为回归测试负样本。

---

## 6. 分层评测体系（Layered Evaluation Suite — 简历核心量化背书）

所有评测脚本均在隔离测试库运行，结果输出至 `reports/` 供复现与展示：

| 评测层 | 评测脚本 | 数据集 | 核心量化指标 |
|---|---|---|---|
| **L1: 大小模型视觉消融** | `scripts/eval_vision_ablation.py` | WM-811K 测试集（覆盖全 9 类，分层抽样 500+ 片） | 对比 `纯 ONNX 小模型` vs `纯 VLM (Qwen-VL)` vs `大小模型协同路由` 的 **Macro-F1、P50/P95 延迟、单百片估算成本、路由触发率** |
| **L2: 共性归因准确率** | `scripts/eval_commonality.py` | 30 个合成真值异常批次（单腔室漂移、多腔室叠加、PM 后异常、随机噪声对照） | **根因机台/腔室 Top-1 / Top-3 命中率、正常批次误报率（FPR）** |
| **L3: Text-to-SQL & 轨迹评测** | `scripts/eval_sql_trajectory.py` | 20 个自然语言下钻场景 + 10 个恶意 SQL 注入对抗样本 | **SQL 合法执行率、结果准确率、危险 SQL 拦截率（目标 100%）、平均工具调用步数、自修复成功率** |
| **L4: 端到端归因回归** | `scripts/eval_e2e.py` | 25 个端到端场景（含正常快路径、低置信度复核、域外拒答） | **Schema 一次通过率、引用忠实度、零幻觉率、P95 端到端耗时** |

---

## 7. 可观测、成本与性能工程（Observability, Cost & Performance）

- **全链路追踪**：每次分析落库 `request_id`, `vision_route` (`onnx_only` / `vlm_reviewed` / `text_fallback`), 每节点耗时、`sql_calls`, `input_tokens`, `output_tokens`, `estimated_cost_cny`。
- **成本熔断与降级**：
  - 环境变量配置每日调用上限（`MAX_DAILY_LLM_CALLS`, `MAX_DAILY_VLM_CALLS`），超限后自动切离线降级模式，保护个人 API 余额。
  - HTTP 连接池复用（`httpx.AsyncClient`），ONNX Runtime 会话进程级单例初始化（避免每次请求重载模型与内存抖动）。
- **ECS 资源目标（2C4G CPU 实例）**：
  - 常驻内存 `< 600MB`（DuckDB 内存限制 `memory_limit='512MB'` + ONNX 模型 `< 10MB`）。
  - 提供压测脚本 `scripts/load_test.py` 实测并发 QPS 与 P95 延迟。

---

## 8. 安全、权限与阿里云部署运维（Security & Operations）

- **安全护栏**：
  - `.env` 严格不入库；前端上传文件类型/大小强校验；SQL 白名单视图 + `sqlglot` AST 只读校验；对外发给外部 LLM/VLM 的数据仅含脱敏后的模拟 Lot/Tool ID。
- **单容器 Docker 部署（阿里云 ECS）**：
  - 多阶段 `Dockerfile`：Stage 1 (`node:20-alpine`) 构建 `frontend/dist`；Stage 2 (`python:3.11-slim`) 安装 FastAPI + DuckDB + ONNX Runtime 并同端口（`8002`）托管前端静态文件与 `/api/*`。
  - 提供 `/health` 就绪探针（检查 DuckDB、SQLite、ONNX 模型加载状态与 API Key 配置状态），支持与 `semiconductor-fdc-agent`（`8001`）共存于同一台 ECS。

---

## 9. 目录规划与分阶段交付计划

### 项目目录结构
```text
semiconductor-yms-agent/
├── app/
│   ├── main.py              # FastAPI 入口、静态文件托管、/health、SSE 路由
│   ├── config.py            # 环境变量与路由/熔断配置
│   ├── vision/
│   │   ├── features.py      # 晶圆空间几何/径向/Radon 特征提取
│   │   ├── onnx_infer.py    # ONNX Runtime CPU 推理封装
│   │   └── vlm_reviewer.py  # 可选 VLM (Qwen-VL) 复核与文本降级
│   ├── analytics/
│   │   ├── duckdb_store.py  # DuckDB 初始化、白名单视图与只读 SQL 沙箱
│   │   ├── sql_guard.py     # sqlglot AST 安全校验器
│   │   └── commonality.py   # 卡方 / Fisher 精确检验共性归因引擎
│   ├── agent/
│   │   ├── graph.py         # LangGraph 多阶段状态机与 SSE 流式发射
│   │   ├── tools.py         # 4 个只读工具实现
│   │   ├── verifier.py      # 证据链校验 + 有界自修复 + 离线降级报告
│   │   └── prompts.py       # 版本化 Prompt 模板
│   ├── rag/                 # BM25 + 向量混合检索（工艺手册 + 8D 案例）
│   └── db/                  # SQLite WAL（分析记录、SSE 回放、HITL 复核）
├── frontend/                # React + Vite + Tailwind 交互式工作台
├── models/                  # 导出的 wafer_classifier.onnx 与特征配置
├── data/                    # 精选演示晶圆样本 + 工艺知识库 Markdown
├── scripts/                 # 数据准备、ONNX 训练导出、4 层评测与压测脚本
├── tests/                   # Pytest 单元与接口测试
├── docs/RFC_ARCHITECTURE.md # 本设计文档
└── Dockerfile / docker-compose.yml
```

### 分阶段里程碑
1. **Phase 1 — MVP 垂直切片（先跑通完整闭环）**：
   - 数据生成器（WM-811K 采样/兼容导入 + 固定种子 MES/CP DuckDB 数据库）+ 特征提取 + ONNX 小模型训练导出脚本；
   - Commonality 共性归因引擎 + `sqlglot` 只读 SQL 沙箱 + LangGraph SSE 后端（含 DeepSeek + 可选 VLM 复核 + 无 Key 降级）；
   - React + Vite 工作台 MVP（交互式 Wafer Map 热力图 + 共性机台排行 + SSE 推理轨迹 + HITL 复核与 8D 导出）。
2. **Phase 2 — V1 评测与安全加固**：
   - 完成 L1（视觉大小模型消融）、L2（共性归因）、L3（Text-to-SQL & 注入对抗）、L4（端到端回归）4 套评测脚本并生成真实评测报告；
   - 补齐混合 RAG 工艺知识库与案例沉淀闭环。
3. **Phase 3 — V2 阿里云 ECS 部署与压测**：
   - 多阶段 Dockerfile 构建与阿里云 ECS（`8002` 端口）部署验证 + 并发压测报告 + README 简历亮点整理。
