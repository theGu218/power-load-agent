from contextlib import asynccontextmanager
from datetime import date, datetime
import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import text
import uvicorn

from agent.runner import run_agent
from sql.db import get_engine

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # API 仅执行只读查询：配置了 DATABASE_READONLY_URL 时优先使用只读账号，否则回退 DATABASE_URL
    engine = get_engine(readonly=True)
    app.state.engine = engine

    # 启动时算一次全库概览，/summary 和 /anomalies 复用；rows 是 MySQL 8.0 保留字，需加反引号
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT COUNT(*) AS `rows`,
                   MIN(date) AS date_min,
                   MAX(date) AS date_max,
                   AVG(aep_mw) AS avg_mw,
                   MAX(aep_mw) AS peak_mw,
                   (SELECT dt FROM fact_load ORDER BY aep_mw DESC LIMIT 1) AS peak_dt,
                   MIN(aep_mw) AS valley_mw,
                   (SELECT dt FROM fact_load ORDER BY aep_mw ASC LIMIT 1) AS valley_dt
            FROM fact_load
        """)).mappings().one()
    app.state.summary_cache = dict(row)

    model_path = "models/power_gb_model.pkl"
    metrics_path = "models/metrics.json"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到文件：{model_path}")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"找不到文件：{metrics_path}")

    model_package = joblib.load(model_path)
    app.state.model = model_package["model"]
    app.state.features = model_package["features"]

    with open(metrics_path, "r", encoding="utf-8") as f:
        app.state.metrics = json.load(f)

    yield
    engine.dispose()


app = FastAPI(lifespan=lifespan)


@app.get("/", include_in_schema=False)
def serve_chat_ui():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="前端页面 static/index.html 不存在")
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health_check(request: Request):
    with request.app.state.engine.connect() as conn:
        row_count = conn.execute(text("SELECT COUNT(*) FROM fact_load")).scalar_one()
    return {"state": "ok", "rows": row_count}


class Summary(BaseModel):
    rows: int
    date_min: date
    date_max: date
    avg_mw: float
    peak_mw: float
    peak_dt: datetime
    valley_mw: float
    valley_dt: datetime


@app.get("/summary", response_model=Summary)
def get_summary(request: Request):
    return request.app.state.summary_cache


class DailyMetric(BaseModel):
    date: date
    avg_mw: float
    peak_mw: float
    valley_mw: float
    span_mw: float
    load_factor: float
    is_complete: bool


@app.get("/daily", response_model=list[DailyMetric])
def get_daily_data(
    request: Request,
    start: date = Query(..., description="开始日期"),
    end: date = Query(..., description="结束日期"),
):
    if start > end:
        raise HTTPException(status_code=400, detail="开始日期不能大于结束日期")
    sql = text(
        "SELECT * FROM daily_metrics WHERE date BETWEEN :start AND :end ORDER BY date ASC"
    )
    with request.app.state.engine.connect() as conn:
        rows = conn.execute(sql, {"start": str(start), "end": str(end)}).mappings().all()

    if not rows:
        raise HTTPException(status_code=404, detail="区间内没有数据")

    return [dict(row) for row in rows]


class Anomaly(BaseModel):
    dt: datetime
    aep_mw: float
    diff_from_mean: float


@app.get("/anomalies", response_model=list[Anomaly])
def get_anomalies(
    request: Request,
    start: date,
    end: date,
    threshold: float = Query(20000, gt=0, description="负荷阈值，必须大于0"),
):
    if start > end:
        raise HTTPException(status_code=400, detail="开始日期不能大于结束日期")
    avg_mw = float(request.app.state.summary_cache["avg_mw"])
    sql = text("""
        SELECT dt, aep_mw
        FROM fact_load
        WHERE date BETWEEN :start AND :end
          AND aep_mw > :threshold
        ORDER BY aep_mw DESC
    """)
    with request.app.state.engine.connect() as conn:
        rows = conn.execute(
            sql, {"start": str(start), "end": str(end), "threshold": threshold}
        ).mappings().all()

    result = []
    for row in rows:
        item = dict(row)
        item["diff_from_mean"] = float(item["aep_mw"]) - avg_mw
        result.append(item)

    return result


class PredictRequest(BaseModel):
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(..., ge=0, le=6)
    month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)
    season_code: int = Field(..., ge=1, le=4)
    lag1: float = Field(..., ge=0)
    lag24: float = Field(..., ge=0)
    lag168: float = Field(..., ge=0)
    roll24: float = Field(..., ge=0)


@app.post("/predict")
def predict_load(data: PredictRequest, request: Request):
    model = request.app.state.model
    features = request.app.state.features

    input_dict = data.model_dump()
    input_df = pd.DataFrame([input_dict])[features]

    prediction = model.predict(input_df)[0]

    return {
        "prediction_mw": round(float(prediction), 1),
        "model": request.app.state.metrics.get("model_type", "HistGradientBoostingRegressor"),
        "features": features,
    }


@app.get("/model_info")
def get_model_info(request: Request):
    return request.app.state.metrics


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="用户的自然语言提问")
    max_steps: int = Field(6, ge=1, le=10, description="Agent 最大工具调用步数上限")
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=20,
        description="可选的多轮对话历史（按时间顺序排列的 user/assistant 消息）",
    )


class ChatResponse(BaseModel):
    answer: str
    steps: int
    stopped_reason: str
    tools_used: list[str]
    tool_trace: list[dict[str, Any]]


@app.post("/chat", response_model=ChatResponse)
def chat_with_agent(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="问题不能为空白字符")
    history_dicts = [turn.model_dump() for turn in payload.history]
    try:
        res = run_agent(
            question,
            max_steps=payload.max_steps,
            verbose=False,
            history=history_dicts,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Agent 调用失败：{type(exc).__name__}"
        ) from exc

    return ChatResponse(
        answer=res.answer,
        steps=res.steps,
        stopped_reason=res.stopped_reason,
        tools_used=[item["tool"] for item in res.tool_trace],
        tool_trace=res.tool_trace,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
