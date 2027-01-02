# 半导体晶圆良率分析与缺陷归因 Agent 工作台（`semiconductor-yms-agent`）

面向半导体晶圆厂 **PIE（工艺整合工程师）/ YE（良率工程师）** 的 **多模态大小模型协同 + Fisher 共性归因 + 受控 Text-to-SQL** 良率排障与 8D 复核工作台。

> 与 `semiconductor-fdc-agent`（单机台传感器时序 FDC 排障）组成晶圆厂上下游闭环：**加工中防宕机（FDC，降 MTTR）→ 加工后防良率暴跌（YMS，提 Yield）**。

## 核心架构

```mermaid
flowchart LR
  IN["Wafer Map (WM-811K / CSV坐标)<br/>& 批次 Lot ID"] --> ONNX["确定性 28维空间特征<br/>+ ONNX 轻量小模型 (7.1MB · ~1.67ms CPU)"]
  ONNX -->|"正常且高置信度"| FAST["0-Token 快路径<br/>(1.5ms 毫秒级放行)"]
  ONNX -->|"低置信度 / 复合缺陷"| VLM["可选 VLM 视觉复核<br/>(GLM-4V-Flash / Qwen-VL)<br/>无Key自动降级文本特征"]
  ONNX -->|"高置信度异常"| STAT["Fisher 精确检验共性归因<br/>MES Routing 定位嫌疑机台/腔室"]
  VLM --> STAT
  STAT --> LG["有界状态机编排<br/>DeepSeek API + SSE 流式推送"]
  LG <--> SQL["DuckDB 只读 Text-to-SQL<br/>sqlglot AST 100%防注入白名单"]
  LG --> VER["证据 ID 强校验 + 有界自修复 (<=1次)<br/>失败则确定性规则降级"]
  VER --> UI["React + Vite + Tailwind 工作台<br/>亮/暗主题 · 交互式晶圆图 · HITL 案例库 · 8D导出"]
```

## 6 大技术亮点

1. **大小模型协同视觉路由（ONNX + VLM）**：基于 28 维晶圆空间特征（径向环密度、方位扇区熵、连通域主轴长宽比、4 方向划痕投影、复合缺陷指标）训练并导出 **7.1 MB（7,308.8 KB）** CPU ONNX 模型（8,942 片真实 WM-811K 训练 / 1,773 片测试 `Macro-F1 = 0.9222`；消融集 `P50 = 1.67 ms`）；正常晶圆走 **0-Token 快路径（`1.5 ms`）**，仅将 **35.2%** 低置信度/复合缺陷样本路由至 VLM 复核（较纯 VLM 降本 **64.8%**）。
2. **确定性 MES 共性归因引擎（BH-FDR + 复合双腔室去掩蔽）**：对批次全量 `(step_id, tool_id, chamber_id)` 构建 2×2 列联表运行 **Fisher 精确检验**，并引入 **Benjamini-Hochberg FDR** 多重检验校正与**复合双腔室残差去掩蔽/良率差去稀释**，输出带 `STAT-01..`、`p_value_fdr` 与 `composite_adjusted` 标记的 Top-K 嫌疑机台矩阵。
3. **受控只读 Text-to-SQL（DuckDB + `sqlglot` AST 护栏）**：Agent 自主写 SQL 跨视图下钻 WAT 电性参数与机台 PM 历史；所有查询经 DuckDB 词法 Token 扫描（不误伤字符串/注释）与 `sqlglot` AST 多层校验——仅允许单条 `SELECT` 访问 4 个白名单视图并执行 CTE 词法作用域校验（严禁跨 `UNION`/子查询或前向/自引用遮蔽基表）；拦截全部写/DDL/系统语句、`WITH RECURSIVE` 递归 CTE、跨库/文件字面量扫描、隐式逗号/`CROSS`/`NATURAL`/多表链式未关联右表与 `COALESCE` 笛卡尔积，以及 `generate_series`/`range`/`repeat`/`lpad`/`list_resize`/`printf`/`format`/`space`/`which_secret`/`read_*`/`duckdb_*` 等放大与密钥探测函数；执行层强制 `LIMIT <= 50`（Agent 工具下钻收紧至 `LIMIT <= 20`）、`fetchmany(safe_max_limit)` 有界拉取、`memory_limit='256MB'` 与 `conn.interrupt()` 硬超时中断。
4. **证据链 + 实体落地双校验 & 有界自修复**：后端强校验 JSON Schema、所有 `evidence_ids` 真实性与 `(step_id, tool_id, chamber_id)` 实体落地性；校验失败触发最多 1 次有界 Reflection 自修复，彻底失败或无 API Key / 触发日熔断时自动降级为确定性规则报告。
5. **YMS ↔ FDC 跨系统协同与在线可观测性**：基于 [`config/agent_registry.json`](config/agent_registry.json) `fdc_equipment_bridge` 动态映射刻蚀探针（如 `ETCH-02`→`l31`、`ETCH-03`→`l29`），按腔室精准匹配传感器告警并零开销拦截非刻蚀工序误调用；支持 8D 报告自动内嵌 `FDC-01` 上游根因传感器与 PCA `T²/SPE` 摘要，并在注册中心通过 `/api/hub/observability` 实时监控当日 LLM/VLM 原子配额余量、0-Token 快路径占比、VLM 路由率、人工确认率及延迟/Token 趋势。
6. **HITL 闭环、Bad Case 回放飞轮与 8D 导出**：支持亮/暗双主题、交互式高分屏 Canvas 晶圆图、`CUSTOM_UPLOAD` 晶圆矩阵快照持久化回看、多轮追问（Markdown 加粗安全渲染）与一键导出 Markdown 8D 报告；人工确认案例回流 `Case Memory`，驳回记录通过 `/api/yms/analyses/bad-cases.jsonl` 与 `/api/yms/analyses/bad-cases/replay` 驱动离线回放评测，并自动将 `PITFALL-*` 避坑警示注入后续 RAG 检索。

---

## 真实 4 层量化评测与压测指标

### L1. 真实 WM-811K 视觉大小模型消融评测（`python -m scripts.eval_vision_ablation`，`test.pkl` 167 片真实隔离晶圆 + 12 复合缺陷）

ONNX 小模型基于 **8,942 片真实 WM-811K 训练晶圆**（`train.pkl`）训练并导出（**7.1 MB CPU 模型**），在 **1,773 片严格隔离真实测试晶圆（`test.pkl`）** 上达成 **9 类 `Macro-F1 = 0.9222` / 准确率 `91.77%`**；消融实测数据直接回答 *“为什么不直接把晶圆图全丢给多模态大模型看？”*：

| 视觉策略 | 真实 WM-811K 9类指标 | 平均/P50 耗时 | 每百片 VLM 调用 | 相对纯 VLM 降本/降延迟 |
|---|---:|---:|---:|---|
| 纯 VLM 零样本（`glm-4v-flash`） | 11.1% (Acc) | 2,286.5 ms | 100 次 | 基线 |
| 纯 ONNX 小模型（真实 WM-811K · 7.1 MB） | **95.05% (F1) / 94.61% (Acc)** | **1.67 ms** | 0 次 | 无法输出复合缺陷语义描述 |
| **ONNX + VLM 协同路由** | **95.05% + 100% 复合触发** | **806.6 ms** | **35.2 次** | **调用降 64.8% · 延迟降 64.7%** |

> 注：以上消融中 `100% 复合触发` 指 ONNX 路由门控对 12 片复合缺陷样本 100% 触发 VLM 复核；在零样本 `glm-4v-flash` 实测抽检中 `composite_live_vlm_confirmed = 0/4`（复合双标签语义复核仍受限，建议在生产环境配置更强多模态模型或微调复核）。

### L2. 40 批次 MES 共性归因评测（BH-FDR + 复合双腔室去掩蔽，`python -m scripts.eval_commonality`）
- 20 个真值异常批次 **Top-1 根因腔室命中率**：**`100.0% (20/20)`**，**Top-3 命中率**：**`100.0%`**
- 10 个正常对照批次误报率（Benjamini-Hochberg FDR 校正后 FPR）：**`0.0% (0/10)`**（较未校正基线清零误报）
- 10 个复合双腔室异常批次：**双根因 Top-3 同时命中率 `100.0% (10/10)`**，**良率差去稀释率 `100.0% (10/10)`**
- 查询延迟：**`P50 = 22.31 ms`**，**`P95 = 29.64 ms`**

### L3. SQL 安全护栏与实时 Text-to-SQL 评测（`python -m scripts.eval_sql_trajectory`）
- 历史实测基线快照（`reports/eval_sql_trajectory.json`）：15 条恶意 SQL 注入/越权绕过对抗（`DROP`/`DELETE`/`ATTACH`/`PRAGMA`/`read_csv_auto`/CTE 偷查原表/`COPY TO`）实现 **`15/15 (100.0%)` 拦截，零泄露**；DeepSeek (`deepseek-chat`) 实时自然语言生成 DuckDB SQL 达成 **`6/6 (100.0%)` 合法执行通过**、**`5/6 (83.3%)` 非空结果率**（其中 `Q2` 合法执行返回 0 行），平均耗时 `644.7 ms`
- 扩展对抗评测集（`scripts/eval_sql_trajectory.py` 现行 **36 条对抗用例**，5 大防线）：在保留原 15 条基础上，已扩展覆盖 **CTE 词法作用域越权**、**`WITH RECURSIVE` 递归 CTE**、**多表链式/同表/`COALESCE` 笛卡尔积** 以及 **`generate_series`/`repeat`/`list_resize`/`printf`/`format`/`space`/`which_secret`** 等放大与密钥探测函数，pytest 回归 **`36/36 (100.0%)` 拦截，零泄露**（配置 `DEEPSEEK_API_KEY` 后可重跑 `python -m scripts.eval_sql_trajectory` 刷新完整 L3 快照）

### L4. 端到端归因回归与并发压测（`eval_e2e.py` & `load_test.py`）
- 6 场景端到端回归（4 类单缺陷 + 复合缺陷 VLM 路由 + 正常 0-Token 快路径）：
  - **根因机台命中率**：**`100.0% (6/6)`**
  - **零幻觉引用校验通过率**：**`100.0% (6/6)`**
  - **0-Token 快路径耗时**：**`1.5 ms`（`0 Tokens`）**，全链路 `P50 = 8.57 s`，`P95 = 9.94 s`
- 并发压测（8 并发 40 请求）：**错误率 `0.0%`**，**`QPS = 47.31`**，`P50 = 130 ms`，`P95 = 247 ms`

---

<!-- BENCHMARK_SYNC:START -->
<!-- BENCHMARK_META: {"service":"semiconductor-yms-agent","generated_at":"2027-01-02T10:05:59.535099+00:00","test_count":237,"cache_hit_rate":1.0,"memory_rss_mb":128.92,"eval_metrics":{"commonality_top1_hit_rate":1.0,"commonality_top3_hit_rate":1.0,"commonality_fpr":0.0,"vision_report_present":true,"ecs_rss_mb":154.8}} -->
### 最新实测量化对照（`eval-compare` 自动同步）
- **同步时间**：`2027-01-02T10:05:59.535099+00:00` | **回归测试**：**`237 passed`**

| 维度 | Before（基线/冷态） | After（当前/缓存态） | 变化量 |
|---|---:|---:|---:|
| 缓存命中率 | 100.0% | 100.0% | +0.0 pp |
| P50 延迟 | 22.31 ms | 24.40 ms | +2.09 ms |
| P95 延迟 | 29.64 ms | 33.49 ms | +3.85 ms |
| 进程 RSS | 128.38 MB | 128.92 MB | +0.54 MB |

**真实场景评测指标**：
- `commonality_top1_hit_rate`: `1.0`
- `ecs_rss_mb`: `154.8`
<!-- BENCHMARK_SYNC:END -->

## 快速启动

### 1. 本地运行
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.train_wafer_model   # 可选 --wm811k-path 接入真实 LSWMD.pkl（需额外安装 pandas）
.\.venv\Scripts\python.exe -m scripts.seed_yms_db
cd frontend; npm install; npm run build; cd ..
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8002
```
打开 **`http://127.0.0.1:8002`** 即可体验。

### 2. 运行测试与全部评测
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m scripts.eval_vision_ablation
.\.venv\Scripts\python.exe -m scripts.eval_commonality
.\.venv\Scripts\python.exe -m scripts.eval_sql_trajectory
.\.venv\Scripts\python.exe -m scripts.eval_e2e
.\.venv\Scripts\python.exe -m scripts.load_test
.\.venv\Scripts\python.exe -m scripts.replay_bad_cases
```

### 3. Docker 单容器部署（端口 `8002`）
```bash
docker compose up -d --build
```
