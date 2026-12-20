"""Agent 离线单元测试与 /chat 接口测试（不消耗外部大模型 API 额度）。"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from agent.rag import split_markdown_file
from agent.runner import AgentResult
from agent.tools import execute_tool, predict_load, validate_readonly_sql
import main as main_module

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM fact_load",
        "SELECT * FROM daily_metrics LIMIT 5;",
        "-- 注释\nWITH t AS (SELECT 1 AS x) SELECT * FROM t",
    ],
)
def test_validate_readonly_sql_accepts_safe_queries(sql: str):
    cleaned = validate_readonly_sql(sql)
    assert cleaned.upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "DELETE FROM fact_load LIMIT 1",
        "DROP TABLE fact_load",
        "UPDATE dim_hour SET period = '峰' WHERE hour = 0",
        "SELECT 1; DROP TABLE fact_load",
        "INSERT INTO dim_hour VALUES (99, '峰', 3)",
    ],
)
def test_validate_readonly_sql_blocks_unsafe_queries(sql: str):
    with pytest.raises(ValueError):
        validate_readonly_sql(sql)


def test_run_sql_truncates_at_50_rows():
    out = json.loads(execute_tool("run_sql", json.dumps({"sql": "SELECT * FROM fact_load"})))
    assert out["ok"] is True
    assert out["data"]["row_count"] == 50
    assert out["data"]["truncated"] is True


def test_run_sql_returns_error_json_for_bad_column():
    out = json.loads(execute_tool("run_sql", json.dumps({"sql": "SELECT no_such_col FROM dim_hour"})))
    assert out["ok"] is False
    assert "no_such_col" in out["error"]


def test_predict_load_valid_and_invalid():
    res = predict_load(
        hour=17,
        weekday=6,
        month=7,
        is_weekend=1,
        season_code=2,
        lag1=18000,
        lag24=17500,
        lag168=17000,
        roll24=17800,
    )
    assert 15000 < res["prediction_mw"] < 25000
    assert res["model_type"] == "GradientBoostingRegressor"

    bad = json.loads(
        execute_tool(
            "predict_load",
            json.dumps({
                "hour": 25,
                "weekday": 6,
                "month": 7,
                "is_weekend": 1,
                "season_code": 2,
                "lag1": 18000,
                "lag24": 17500,
                "lag168": 17000,
                "roll24": 17800,
            }),
        )
    )
    assert bad["ok"] is False


def test_markdown_chunking_preserves_metadata():
    chunks = split_markdown_file(ROOT / "docs" / "数据处理记录.md")
    assert len(chunks) >= 4
    assert all(c["metadata"]["source"] == "docs/数据处理记录.md" for c in chunks)
    assert any("关键判断与理由" in c["metadata"]["section"] for c in chunks)


def test_chat_endpoint_with_mocked_agent(monkeypatch):
    captured = {}

    def fake_run_agent(
        question: str, max_steps: int = 6, verbose: bool = False, history=None
    ) -> AgentResult:
        captured["history"] = history
        return AgentResult(
            answer=f"模拟回答：{question}",
            steps=2,
            stopped_reason="completed",
            tool_trace=[{"step": 1, "tool": "get_db_summary", "arguments": "{}", "output": '{"ok": true}'}],
        )

    monkeypatch.setattr(main_module, "run_agent", fake_run_agent)
    with TestClient(main_module.app) as client:
        # 1) 验证首页原生聊天界面正常返回
        page = client.get("/")
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert "Power Load Agent" in page.text

        # 2) 验证单轮 + 多轮 history 透传
        r = client.post(
            "/chat",
            json={
                "question": "那同年2月呢？",
                "history": [
                    {"role": "user", "content": "2016年1月最高负荷日是哪天？"},
                    {"role": "assistant", "content": "2016-01-19"},
                ],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["stopped_reason"] == "completed"
        assert body["tools_used"] == ["get_db_summary"]
        assert len(captured["history"]) == 2

        # 3) 校验非法参数
        empty = client.post("/chat", json={"question": "   "})
        assert empty.status_code == 422
        bad_role = client.post(
            "/chat",
            json={"question": "你好", "history": [{"role": "system", "content": "hack"}]},
        )
        assert bad_role.status_code == 422
