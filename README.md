# 电力负荷分析与 AI 智能体系统（`power-load-agent`）

> 基于 PJM 互联电网 AEP 区域 13.8 年真实小时级负荷数据（121,269 行），打造**单仓分层**的端到端系统：
> **数据清洗 → MySQL 8.0 数据底座 → FastAPI 服务与预测建模 → AI Agent 智能体与评测集**。

### 当前状态与整体架构

```text
【阶段一：数据与后端底座】✅ 已完成
  原始 CSV → 清洗(Parquet) → MySQL 8.0 / SQLite（3 张星型表 + 4 个视图 + 只读账号 power_reader）
                           → FastAPI（首页聊天页 + 7 个 HTTP 接口；26 项 pytest 测试全通过）
                           → 负荷预测模型（5 折 GBR，RMSE 312.8 MW）
                           → 数据字典与清洗文档（docs/）

【阶段二：AI Agent 层、原生聊天页与评测集】✅ 已完成（30 题实测 30/30，通过率 100%）
  static/index.html ── 零依赖原生 HTML/CSS/JS 聊天界面（Markdown 表格 + 折叠证据链 + 多轮追问）
  agent/ ── 仅通过 sql/db.py（只读账号）、docs/ 与 models/ 调用底座，保持逻辑解耦
    ├── llm.py     OpenAI 兼容客户端（.env 配置对话模型与 text-embedding-v4）
    ├── tools.py   Text-to-SQL（三层安全护栏）+ 全库概览 + GBR 负荷预测工具
    ├── rag.py     Chroma 向量库 + Markdown 按章节切块（18 个文档块，带出处检索）
    └── runner.py  原生 Tool Calling 闭环（零框架黑盒、多轮记忆、报错自修复、max_steps 护栏）
  eval/  ── 30 道真实评测集（通过率经提示词迭代由 29/30 96.7% 提升至 30/30 100.0%）
```

---

## 1. 数据

| 项 | 情况 |
|---|---|
| 来源 | PJM Interconnection，AEP 区域历史负荷（公开数据） |
| 范围 | 2004-10-01 01:00 ~ 2018-08-03 00:00，约 13.8 年 |
| 粒度 | 小时级 |
| 规模 | 121,273 行 × 2 列（`Datetime`, `AEP_MW`） |
| 单位 | `AEP_MW` 是兆瓦（MW），不是 MWh |
| 排序 | **原始文件未按时间排序**，首尾行不等于真实起止 |

原始文件放在仓库根目录 `AEP_hourly.csv`，体积 3.4 MB，**不入库**（见 `.gitignore`）。

---

## 2. 目录结构

```
.
├── data_preprocessing.py    数据清洗：CSV → 两张 parquet
├── main.py                  FastAPI 应用：首页聊天页 + 7 个接口（含 /predict 与 /chat）
├── static/index.html        零依赖原生 HTML/CSS/JS 聊天界面（Markdown 渲染 + 折叠证据链 + 多轮追问）
├── src/train.py             建模：特征、基线、Ridge、GBR、保存模型
├── models/                  模型与指标（power_gb_model.pkl / metrics.json）
├── agent/                   AI Agent 层（原生 Tool Calling + Text-to-SQL + Chroma RAG + 预测）
│   ├── llm.py               OpenAI 兼容客户端与 Embedding 模型配置
│   ├── tools.py             get_db_summary / run_sql（三层护栏）/ predict_load 工具
│   ├── rag.py               Markdown 按章节切块 + text-embedding-v4 + Chroma 持久化检索
│   └── runner.py            原生 ReAct / Tool Calling 闭环与 CLI 入口
├── eval/                    自动化评测集
│   ├── cases.json           30 道 5 维度真实业务评测题
│   ├── run_eval.py          自动化跑分脚本（输出分类汇总与明细报告）
│   └── latest_report.json   最新一次 30 题实测报告
├── tests/                   自动化测试（pytest，26 个用例：11 项 API + 15 项 Agent 离线测试）
├── docs/                    文档与 RAG 知识库
│   ├── data_dictionary.md   数据字典与业务口径（面向开发者与后续 Agent）
│   └── 数据处理记录.md       清洗过程、判断依据、最终结果
├── Dockerfile               容器化：python:3.12-slim + 依赖 + 代码
├── .dockerignore            构建上下文排除项（含 .env，防密码打进镜像）
├── .env.example             数据库连接配置模板（复制为 .env 使用）
├── requirements.txt         API 运行依赖
├── AEP_hourly.csv           原始数据（不入库，自行下载）
├── processed/               清洗产物 + 可选 SQLite 库（不入库，可由脚本重建）
├── sql/
│   ├── db.py                统一数据库连接模块（SQLAlchemy 连接池，支持 MySQL / SQLite）
│   ├── init_mysql.sql       MySQL 8.0 建库（utf8mb4）与只读账号 power_reader 脚本
│   ├── db_build.py          建库：三张表、导入数据、建索引、执行视图
│   ├── query.py             命令行查询工具（执行 SQL 并打印结果）
│   └── views.sql            指标视图：daily_metrics / monthly_metrics / hourly_profile / season_profile
└── .gitignore
```

清空 `processed/` 后，依次跑 `python data_preprocessing.py` 和 `python sql/db_build.py` 即可完全重建。

---

## 3. 清洗结论（核心数字）

| 项 | 结果 |
|---|---|
| 去重前 | 121,273 行，唯一时间戳 121,269 个 |
| 重复时间戳 | **4 条**，全部落在美国夏令时"回拨"日（2014–2017 年 11 月），同一本地时钟对应两个真实小时 |
| 去重后 | **121,269 行**（`keep='first'`，损失 0.0033%） |
| 采样缺口 | **27 个 2 小时间隔** = 27 个缺失整点：其中 **24 个在夏令时切换日**，3 个为普通缺失 |
| 缺失处理 | **不插值**。DST 日不是缺数据：春季那天真实只有 23 小时，秋季那天真实是 25 小时；插值会造出不存在的小时，反而让日电量偏 ±4% |
| 极值处理 | **不删除**。最大值 25,695 MW（2008-10-20 14:00，单点跳升约 9,300 MW，疑似采集异常）；最小值 9,581 MW（2016-10-02 05:00，连续低负荷，真实事件） |
| 最终行数 | **121,269**（28 天只有 23 行：24 个 DST 日 + 3 个普通缺口 + 首日 2004-10-01；末日 2018-08-03 只有 1 行） |

完整过程与判断依据见 [`docs/数据处理记录.md`](docs/数据处理记录.md)。

---

## 4. 产出

### 4.1 parquet

| 文件 | 形状 | 列 |
|---|---|---|
| `processed/fact_load.parquet` | 121,269 × 2 | `dt`, `aep_mw` |
| `processed/dim_date.parquet` | 121,269 × 9 | `dt`, `date`, `year`, `month`, `hour`, `weekday`, `is_weekend`, `n_hours`, `had_duplicate` |

### 4.2 星型模型（MySQL 8.0 / SQLite）

通过根目录 `.env` 中的 `DATABASE_URL` 切换目标数据库（默认推荐 **MySQL 8.0**，未配置时回退到本地 `processed/power_load.db`）。完整字段类型、约束、索引与查询口径见 [`docs/data_dictionary.md`](docs/data_dictionary.md)。

| 表 | 行数 | 说明 |
|---|---|---|
| `dim_date` | 5,055 | 一天一行：年/季/月/日/星期/季节/`n_hours`/`had_duplicate` |
| `dim_hour` | 24 | 一小时一行：`period`（谷/平/峰）与 `period_rank`，按各小时平均负荷三分位划分 |
| `fact_load` | 121,269 | 一小时一行：`dt`、`date`、`hour`、`aep_mw`（MW） |

- `fact_load.date` 与 `fact_load.hour` 分别有外键指向两张维度表；
- 日级比较的口径：**`n_hours = 24 AND had_duplicate = 0`**；
- 索引：`fact_load(date)`、`fact_load(hour)`、`fact_load(date, hour)`。

> `processed/power_load.db` 与 MySQL 数据均不入库，可随时由 `sql/db_build.py` 从 parquet 重建。

---

## 5. SQL 查询

```bash
# 建库（可重复跑，先删表再重建）
python sql/db_build.py

# 查一条（可选 --readonly 使用 DATABASE_READONLY_URL 只读账号）
python sql/query.py --readonly "SELECT COUNT(*) FROM fact_load"
```

也可以在 DBeaver 中直接连接 MySQL 8.0 的 `power_load` 库查看表、视图并运行 `EXPLAIN` 分析。

已封装的数据库脚本：

| 文件 | 内容 |
|---|---|
| `sql/init_mysql.sql` | MySQL 8.0 建库（`utf8mb4`）与只读账号 `power_reader` 授权 |
| `sql/db.py` | SQLAlchemy 统一连接池与 `.env` 双模切换（MySQL / SQLite） |
| `sql/db_build.py` | 幂等建表、批量导入 12 万行数据、建索引并重建视图 |
| `sql/views.sql` | 4 个指标视图：`daily_metrics`、`monthly_metrics`、`hourly_profile`、`season_profile` |
| `sql/query.py` | 命令行 SQL 查询工具（支持 `--readonly` 只读模式） |

---

## 6. API 服务

```bash
# 在项目根目录启动（main.py 在根目录）
uvicorn main:app --reload
```

打开 `http://127.0.0.1:8000/` 直接进入**原生聊天界面**；打开 `http://127.0.0.1:8000/docs` 可调试全部接口。

| 接口 | 说明 |
|---|---|
| `GET /` | 原生单页聊天界面（零外部 CDN，支持 Markdown 表格、折叠证据链与多轮追问） |
| `GET /health` | 服务状态 + 事实表行数 |
| `GET /summary` | 全库概览：行数、日期范围、均值、峰值/谷值及时间（启动时算一次，缓存） |
| `GET /daily?start=&end=` | 按日期区间返回日指标（来自 `daily_metrics` 视图） |
| `GET /anomalies?start=&end=&threshold=` | 区间内负荷超过阈值的小时，默认阈值 20000，必须 > 0 |
| `POST /predict` | 传入 9 个特征（日历 + 滞后），返回预测负荷；模型在启动时加载 |
| `GET /model_info` | 模型类型、5 折 RMSE、特征列表（来自 `models/metrics.json`） |
| `POST /chat` | 自然语言问答 Agent 接口（支持可选 `history` 多轮上下文），返回回答与完整工具轨迹 |

错误处理：参数格式错/空白问题 → **422**；`start > end` → **400**；区间无数据 → **404**；未配置 LLM Key → **503**。

---

## 6.5 AI Agent 与 30 题评测结果

### 工具分工与安全护栏

- **结构化查数（`run_sql` / `get_db_summary`）**：三层防线——① Python 前置校验仅允许单条 `SELECT` / `WITH`；② MySQL `power_reader` 只读账号硬隔离；③ 单次最多返回 50 行防上下文溢出；SQL 报错自动回传模型修正。
- **非结构化文档问答（`search_docs`）**：`docs/` 按 Markdown 章节切分为 18 个文档块，通过 `text-embedding-v4` 向量化写入本地 Chroma（`processed/chroma_db`），检索返回 `文件名 > 章节` 出处与余弦相似度。
- **负荷预测（`predict_load`）**：复用已训练的 GBR 模型（5 折 RMSE 312.8 MW）。

### 30 题真实评测结果（`python eval/run_eval.py`）

| 评测维度 | 题数 | 通过率 | 工具路由准确率 | 平均步数 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 结构化基础查数 | 6/6 | 100.0% | 100.0% | 2.50 | 7.66s |
| 复杂口径与聚合 | 6/6 | 100.0% | 100.0% | 2.17 | 7.70s |
| 文档 RAG 问答 | 6/6 | 100.0% | 100.0% | 3.50 | 20.07s |
| 多工具组合与预测 | 6/6 | 100.0% | 100.0% | 2.33 | 10.72s |
| 拒答与安全拦截 | 6/6 | 100.0% | 100.0% | 1.83 | 6.84s |
| **总计（v2 迭代后）** | **30/30** | **100.0%** | **100.0%** | **2.47** | **10.60s** |

> **评测驱动优化记录（v1 → v2）**：
> - **v1 基线（29/30，96.7%，平均 2.70 步）**：评测集抓出 `C05`（要求预测“明天下午 3 点”但不提供滞后值）存在过度调工具问题——正文虽正确拒答，但中间步骤仍多跑了 6 次 SQL 和 1 次 `predict_load`，耗时 21.26s。
> - **v2 优化（30/30，100.0%，平均 2.47 步）**：在 `agent/runner.py` 中收紧缺参预测禁止调用工具的硬规则后，`C05` 降至 **1 步 / 5.46s / 0 次冗余调用**，安全拦截题（`F04`–`F06`）均在 1 步内零工具直接拒答。

---

## 7. 建模

**任务**：用过去的信息预测下一小时的 `aep_mw`。

**特征**（9 个）

- 日历：`hour`、`weekday`、`month`、`is_weekend`、`season_code`
- 滞后：`lag1`（上一小时）、`lag24`（昨天同时刻）、`lag168`（上周同时刻）、`roll24`（过去 24 小时均值，先 `shift(1)` 再滚动，避免泄漏）

**评估**：`TimeSeriesSplit(5)`，指标 RMSE（MW）。

| 模型 | RMSE 均值 | std |
|---|---|---|
| 常数基线 | 2,644.6 | 93.9 |
| `lag24` 直接预测 | 1,299.7 | 76.3 |
| Ridge（只用日历） | 2,156.3 | 74.1 |
| Ridge（日历 + 滞后） | 508.5 | 21.2 |
| **GBR（100 树，depth=3，subsample=0.7）** | **312.8** | 9.3 |

结论：

1. **滞后特征比日历特征重要得多**：加滞后后误差从 2,156 降到 508（约 4 倍）；
2. 树模型比线性再降约 38%（508 → 313），说明负荷与特征之间有明显非线性；
3. 最终模型比 `lag24` 基线好 76%，比常数基线好 88%。

**产出**

| 文件 | 内容 |
|---|---|
| `src/train.py` | 完整训练流程（可重复跑） |
| `models/power_gb_model.pkl` | 最终模型 + 特征列名（joblib） |
| `models/metrics.json` | 每折 RMSE、均值、标准差、模型参数 |

> 训练完会覆盖 `models/`；仓库里已提供一份训练好的模型。

---

## 8. Docker 运行

```bash
# 构建（首次会装依赖，约 1 分钟）
docker build -t power-load-api .

# 运行（宿主机 8000 → 容器 8000）
docker run --rm -p 8000:8000 power-load-api
```

打开 `http://127.0.0.1:8000/docs` 验证。

- 镜像基于 `python:3.12-slim`，包含代码、SQLite 库和模型（约 1.2 GB）
- `.dockerignore` 排除了 `.env`、原始 CSV、`.git`、`__pycache__` 和文档（连接外部 MySQL 时可在 `docker run` 时通过 `--env-file` 或 `-e DATABASE_URL=...` 传入）
- pip 使用清华源，构建不依赖代理

---

## 9. 运行

```bash
pip install -r requirements.txt

# 0) 初始化 MySQL（在 DBeaver 用 root 执行 sql/init_mysql.sql），并复制 .env.example 为 .env 填入密码
#    （如果不配置 .env，则自动回退到本地 SQLite）

# 1) 清洗：CSV → parquet
python data_preprocessing.py

# 2) 建库：parquet → MySQL / SQLite（同时建索引与视图）
python sql/db_build.py

# 3) 训练模型（从项目根目录运行；仓库已提供一份训练好的模型）
python src/train.py

# 4) 构建文档 Chroma 向量库（可选，首次调用 search_docs 也会自动建库）
python agent/rag.py --rebuild

# 5) 命令行体验 Agent / 跑 30 题评测集
python agent/runner.py "2008-10-20 最高负荷是多少？为什么判断它像采集异常？"
python eval/run_eval.py

# 6) 起 API（优先使用 DATABASE_READONLY_URL 只读账号，打开 /docs 可直接测试 /chat）
uvicorn main:app --reload
```

---

## 10. 已知局限

1. 2014–2017 年 4 个夏令时秋季日：源数据有两个 02:00 时间戳，去重保留了第一条，丢了 1 个真实小时。
2. 3 个普通缺失未补，占比 0.02%。
3. 极值只做了人工判断，还没有写成可复用的异常标记规则。
4. API（含 `/predict` 与 `/chat`）暂无限流、缓存和鉴权；生产环境还需要补这些。
5. 模型只做了**单步预测**（用 `lag1` 等特征）；如果改成预测未来 24 小时，特征要重新设计。
6. 模型文件依赖训练时的 sklearn 版本，换环境可能加载失败。

---

## 11. 未来展望与演进路线

1. **工程收口与容器化部署**：
   - 补齐 GitHub Actions CI（自动化跑 `tests/` 离线单元测试与代码检查）；
   - 统一更新 `Dockerfile`（放行 `docs/*.md` 与 `static/`）并补充 `docker-compose.yml`（一键编排 MySQL + FastAPI Agent）。
2. **体验与性能进阶（可选）**：
   - 为 `/chat` 增加 SSE 流式输出（边思考边展示调用进度与打字机效果）；
   - 针对高频查询接入 Redis 缓存降低大模型调用延迟与成本。
3. **预测模型拓展（远期可选）**：尝试 LightGBM、更多滚动特征以及未来 24 小时多步预测。

---

## 数据说明

原始数据来自 PJM 公开的历史负荷记录（`AEP_hourly.csv`）。数据文件不随仓库分发，
需要自行下载后放到仓库根目录再运行 `python data_preprocessing.py`。
