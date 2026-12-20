"""Agent 工具定义与执行层（块 3：Text-to-SQL + Chroma 文档 RAG + GBR 负荷预测）。"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

import joblib
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.rag import search_docs
from sql.db import get_engine

MAX_SQL_ROWS = 50
MODEL_PATH = ROOT / "models" / "power_gb_model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

# 懒加载预测模型缓存，避免每次调用都重复读盘
_MODEL_CACHE: dict[str, Any] = {}

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|"
    r"GRANT|REVOKE|CALL|EXEC|EXECUTE|LOAD_FILE|OUTFILE|DUMPFILE|SET|LOCK|UNLOCK)\b",
    re.IGNORECASE,
)


def _to_json_value(val: Any) -> Any:
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (date, datetime)):
        return val.isoformat(sep=" ") if isinstance(val, datetime) else val.isoformat()
    return val


def validate_readonly_sql(sql: str) -> str:
    """第 1 层护栏：前置只读 SQL 校验，返回清洗后的单条 SQL，违规时抛出 ValueError。"""
    if not sql or not sql.strip():
        raise ValueError("SQL 不能为空")

    lines = [line for line in sql.strip().splitlines() if not line.lstrip().startswith("--")]
    cleaned = "\n".join(lines).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise ValueError("SQL 不能为空")
    if ";" in cleaned:
        raise ValueError("安全限制：仅允许执行单条只读 SQL，禁止使用分号拼接多条语句")

    upper_head = cleaned.lstrip().upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        raise ValueError("安全限制：仅允许 SELECT 或 WITH 开头的只读查询语句")

    match = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if match:
        raise ValueError(f"安全限制：检测到禁止的写操作关键词 '{match.group(0).upper()}'")

    return cleaned


def get_db_summary() -> dict[str, Any]:
    """查询电力负荷数据库的基础概览（只读账号）。"""
    engine = get_engine(readonly=True)
    try:
        with engine.connect() as conn:
            row = conn.execute(text("""
                SELECT COUNT(*) AS `rows`,
                       MIN(date) AS date_min,
                       MAX(date) AS date_max,
                       ROUND(AVG(aep_mw), 2) AS avg_mw,
                       MAX(aep_mw) AS peak_mw,
                       (SELECT dt FROM fact_load ORDER BY aep_mw DESC LIMIT 1) AS peak_dt,
                       MIN(aep_mw) AS valley_mw,
                       (SELECT dt FROM fact_load ORDER BY aep_mw ASC LIMIT 1) AS valley_dt
                FROM fact_load
            """)).mappings().one()
        return {k: _to_json_value(v) for k, v in dict(row).items()}
    finally:
        engine.dispose()


def run_sql(sql: str) -> dict[str, Any]:
    """执行只读 SQL 查库：前置校验 + MySQL 只读账号 + 最多返回 50 行防上下文溢出。"""
    cleaned_sql = validate_readonly_sql(sql)

    engine = get_engine(readonly=True)
    try:
        with engine.connect() as conn:
            result = conn.execute(text(cleaned_sql))
            columns = list(result.keys())
            fetched = result.fetchmany(MAX_SQL_ROWS + 1)
            truncated = len(fetched) > MAX_SQL_ROWS
            rows_slice = fetched[:MAX_SQL_ROWS]
            records = [
                {col: _to_json_value(val) for col, val in zip(columns, row)}
                for row in rows_slice
            ]
        return {
            "sql": cleaned_sql,
            "columns": columns,
            "row_count": len(records),
            "truncated": truncated,
            "rows": records,
        }
    finally:
        engine.dispose()


def _load_model_bundle() -> dict[str, Any]:
    if not _MODEL_CACHE:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")
        pkg = joblib.load(MODEL_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
        _MODEL_CACHE["model"] = pkg["model"]
        _MODEL_CACHE["features"] = pkg["features"]
        _MODEL_CACHE["metrics"] = metrics
    return _MODEL_CACHE


def predict_load(
    hour: int,
    weekday: int,
    month: int,
    is_weekend: int,
    season_code: int,
    lag1: float,
    lag24: float,
    lag168: float,
    roll24: float,
) -> dict[str, Any]:
    """调用本地训练好的 GBR 单步预测模型，预测下一小时电力负荷（MW）。"""
    if not (0 <= int(hour) <= 23):
        raise ValueError("hour 必须在 0 到 23 之间")
    if not (0 <= int(weekday) <= 6):
        raise ValueError("weekday 必须在 0（周一）到 6（周日）之间")
    if not (1 <= int(month) <= 12):
        raise ValueError("month 必须在 1 到 12 之间")
    if int(is_weekend) not in (0, 1):
        raise ValueError("is_weekend 必须为 0 或 1")
    if not (1 <= int(season_code) <= 4):
        raise ValueError("season_code 必须在 1（春）到 4（冬）之间")
    for name, val in [("lag1", lag1), ("lag24", lag24), ("lag168", lag168), ("roll24", roll24)]:
        if float(val) < 0:
            raise ValueError(f"{name} 不能为负数")

    bundle = _load_model_bundle()
    payload = {
        "hour": int(hour),
        "weekday": int(weekday),
        "month": int(month),
        "is_weekend": int(is_weekend),
        "season_code": int(season_code),
        "lag1": float(lag1),
        "lag24": float(lag24),
        "lag168": float(lag168),
        "roll24": float(roll24),
    }
    input_df = pd.DataFrame([payload])[bundle["features"]]
    pred = float(bundle["model"].predict(input_df)[0])
    metrics = bundle["metrics"]
    return {
        "prediction_mw": round(pred, 1),
        "model_type": metrics.get("model_type", "GradientBoostingRegressor"),
        "rmse_mean_mw": metrics.get("rmse_mean", 312.8),
        "inputs": payload,
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_db_summary",
            "description": "快速查询 PJM AEP 区域电力负荷数据库的全库概览（总行数、起止日期、全库均值、历史最高/最低负荷及时间）。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "在 MySQL 8.0 只读数据库（power_load）上执行单条 SELECT/WITH 查询。"
                "适合统计、聚合、筛选、排序、同比/环比、查看某天前后各小时数值等精确数据计算。"
                "每次最多返回 50 行，请尽量在 SQL 中做好聚合或 LIMIT。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "合法的单条 MySQL 8.0 只读 SELECT 或 WITH 语句。",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "通过 Chroma 向量检索查询项目文档知识库（docs/数据处理记录.md 与 docs/data_dictionary.md）。"
                "适合回答：数据清洗判断理由、夏令时为何不插值、极值/异常点（如 2008-10-20 / 2016-10-02）的原因分析、"
                "数据口径与局限等非结构化问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要检索的语义查询问题或关键词。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回最相关文档块数量，默认 3（范围 1-6）。",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_load",
            "description": (
                "调用已训练好的 GBR 负荷预测模型（5 折 RMSE 312.8 MW），根据日历特征与滞后负荷特征预测下一小时电力负荷（MW）。"
                "注意：仅做单步预测，需要全部 9 个数值特征；若用户未给出滞后负荷且无法从库内查出，请向用户说明缺少的参数。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "description": "小时（0-23）"},
                    "weekday": {"type": "integer", "description": "星期几（0=周一 ... 6=周日）"},
                    "month": {"type": "integer", "description": "月份（1-12）"},
                    "is_weekend": {"type": "integer", "description": "是否周末（1=是，0=否）"},
                    "season_code": {"type": "integer", "description": "季节编码（1=春 3-5月，2=夏 6-8月，3=秋 9-11月，4=冬 12-2月）"},
                    "lag1": {"type": "number", "description": "上一小时负荷（MW）"},
                    "lag24": {"type": "number", "description": "昨天同时刻负荷（MW）"},
                    "lag168": {"type": "number", "description": "上周同时刻负荷（MW）"},
                    "roll24": {"type": "number", "description": "过去 24 小时平均负荷（MW）"},
                },
                "required": [
                    "hour", "weekday", "month", "is_weekend", "season_code",
                    "lag1", "lag24", "lag168", "roll24",
                ],
            },
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_db_summary": get_db_summary,
    "run_sql": run_sql,
    "search_docs": search_docs,
    "predict_load": predict_load,
}


def execute_tool(name: str, raw_arguments: str) -> str:
    """安全执行指定工具，将结果或错误信息序列化为 JSON 字符串回传给模型（支持报错自修）。"""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return json.dumps({"ok": False, "error": f"未知工具：{name}"}, ensure_ascii=False)

    try:
        kwargs = json.loads(raw_arguments) if raw_arguments and raw_arguments.strip() else {}
        if not isinstance(kwargs, dict):
            return json.dumps({"ok": False, "error": "工具参数必须是 JSON 对象"}, ensure_ascii=False)
        data = func(**kwargs)
        return json.dumps({"ok": True, "data": data}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
