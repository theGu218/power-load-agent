# 数据字典与业务口径（`power_load`）

> 本文档同时面向**开发者**与后续 **AI Agent（Text-to-SQL / RAG）**，用于明确表结构、视图用途、统计口径与查询性能约定。

## 1. 数据概览

- **来源**：PJM Interconnection 公开数据，AEP 区域历史小时级电力负荷
- **时间范围**：`2004-10-01 01:00:00` ~ `2018-08-03 00:00:00`（共 **121,269** 行）
- **单位**：`aep_mw` 为 **兆瓦（MW）**，不是电量 MWh
- **数据库**：MySQL 8.0（默认库名 `power_load`，字符集 `utf8mb4`）；也支持通过 `.env` 回退到本地 SQLite
- **只读账号**：`power_reader`（仅授予 `power_load.*` 的 `SELECT, SHOW VIEW` 权限）

---

## 2. 核心表（星型模型）

### 2.1 `fact_load`（事实表，121,269 行，每小时一行）

| 字段 | MySQL 类型 | 约束 | 含义 |
| :--- | :--- | :--- | :--- |
| `dt` | `DATETIME` | `PRIMARY KEY` | 整点时间戳，如 `2015-07-01 14:00:00` |
| `date` | `DATE` | `NOT NULL`, `FK -> dim_date.date` | 所属日期，如 `2015-07-01` |
| `hour` | `TINYINT` | `NOT NULL`, `FK -> dim_hour.hour` | 小时（`0`–`23`） |
| `aep_mw` | `DOUBLE` | `NOT NULL`, `CHECK (aep_mw > 0)` | 该小时电力负荷（MW） |

- **索引**：`idx_fact_date(date)`、`idx_fact_hour(hour)`、`idx_fact_date_hour(date, hour)`

### 2.2 `dim_date`（日期维度表，5,055 行，每天一行）

| 字段 | MySQL 类型 | 约束 | 含义 |
| :--- | :--- | :--- | :--- |
| `date` | `DATE` | `PRIMARY KEY` | 日期 |
| `year` | `INT` | `NOT NULL` | 年份（2004–2018） |
| `quarter` | `TINYINT` | `NOT NULL` | 季度（1–4） |
| `month` | `TINYINT` | `NOT NULL` | 月份（1–12） |
| `day` | `TINYINT` | `NOT NULL` | 日（1–31） |
| `weekday` | `TINYINT` | `NOT NULL` | 星期几（`0`=周一 … `6`=周日） |
| `is_weekend` | `TINYINT` | `CHECK (IN (0,1))` | 是否周末（`1`=是，`0`=否） |
| `season` | `VARCHAR(4)` | `NOT NULL` | 季节（`春`/`夏`/`秋`/`冬`） |
| `n_hours` | `TINYINT` | `NOT NULL` | 该天实际拥有的小时记录数 |
| `had_duplicate` | `TINYINT` | `NOT NULL` | 原始数据该天是否存在重复时间戳（`1`=是，`0`=否） |

### 2.3 `dim_hour`（小时维度表，24 行，每小时一行）

| 字段 | MySQL 类型 | 约束 | 含义 |
| :--- | :--- | :--- | :--- |
| `hour` | `TINYINT` | `PRIMARY KEY` | 小时（`0`–`23`） |
| `period` | `VARCHAR(4)` | `CHECK (IN ('谷','平','峰'))` | 按各小时平均负荷三分位划分的时段 |
| `period_rank` | `TINYINT` | `NOT NULL` | 时段排序（`1`=谷，`2`=平，`3`=峰） |

---

## 3. 指标视图（优先使用）

| 视图 | 行数 | 字段 | 适用问题 |
| :--- | :--- | :--- | :--- |
| `daily_metrics` | 5,055 | `date`, `avg_mw`, `valley_mw`, `peak_mw`, `span_mw`, `load_factor`, `is_complete` | 按天查询均值/峰值/谷值/峰谷差/负载率 |
| `monthly_metrics` | 167 | `year`, `month`, `avg_mw`, `mom_diff`（环比）, `yoy_diff`（同比） | 按月趋势、环比/同比变化（已过滤非完整日） |
| `hourly_profile` | 24 | `hour`, `avg_mw`, `peak_mw`, `valley_mw` | 24 小时典型负荷曲线 |
| `season_profile` | 4 | `season`, `avg_mw`, `peak_mw`, `load_factor` | 四季负荷对比（已过滤非完整日） |

---

## 4. 关键口径与查询约定

1. **完整日口径**：做日级横向比较、月/季聚合时，应筛选 **`n_hours = 24 AND had_duplicate = 0`**（或 `daily_metrics.is_complete = 1`）。
2. **缺失与夏令时（不插值）**：27 个缺失整点中 24 个在夏令时切换日（真实只有 23 小时），3 个为普通缺失；另有 4 条重复时间戳在夏令时秋季回拨日（保留首条）。
3. **已知极值**：
   - 最高：`25,695 MW`（`2008-10-20 14:00:00`，单点跳升约 9,300 MW，疑似采集异常，未删除）
   - 最低：`9,581 MW`（`2016-10-02 05:00:00`，连续低负荷，真实事件）
4. **索引友好写法**：
   - 按年份/月份筛选 `fact_load.date` 或 `dt` 时，**禁止**写 `YEAR(date) = 2015`（会导致索引失效、全表扫描）；应写 **`date BETWEEN '2015-01-01' AND '2015-12-31'`** 或关联 `dim_date.year` / 直接查 `monthly_metrics`。
   - MySQL 8.0 中 `rows` 为保留字，作为列别名时需加反引号（``AS `rows` ``）。
