"""接口测试：在项目根目录、有 processed/ 和 models/ 的情况下运行。

    pip install -r requirements-dev.txt
    pytest tests -q
"""

import pytest
from fastapi.testclient import TestClient

from main import app

PAYLOAD = {
    "hour": 17,
    "weekday": 6,
    "month": 7,
    "is_weekend": 1,
    "season_code": 2,
    "lag1": 18000,
    "lag24": 17500,
    "lag168": 17000,
    "roll24": 17800,
}


@pytest.fixture(scope="module")
def client():
    """with 块会触发 lifespan 启动，加载数据库和模型。"""
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["rows"] == 121269


def test_summary(client):
    r = client.get("/summary")
    assert r.status_code == 200
    assert r.json()["peak_dt"] == "2008-10-20T14:00:00"


def test_predict_ok(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    assert 15000 < r.json()["prediction_mw"] < 25000


def test_predict_bad_hour(client):
    bad = dict(PAYLOAD, hour=25)
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_missing_field(client):
    missing = dict(PAYLOAD)
    missing.pop("lag1")
    assert client.post("/predict", json=missing).status_code == 422


def test_daily_ok(client):
    r = client.get("/daily", params={"start": "2015-07-01", "end": "2015-07-03"})
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 3
    assert data[0]["date"] == "2015-07-01"
    assert data[0]["is_complete"] is True


def test_daily_invalid_range(client):
    r = client.get("/daily", params={"start": "2015-07-10", "end": "2015-07-01"})
    assert r.status_code == 400


def test_daily_not_found(client):
    r = client.get("/daily", params={"start": "1999-01-01", "end": "1999-01-02"})
    assert r.status_code == 404


def test_anomalies_ok(client):
    r = client.get(
        "/anomalies",
        params={"start": "2008-10-20", "end": "2008-10-20", "threshold": 25000},
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["dt"] == "2008-10-20T14:00:00"
    assert data[0]["diff_from_mean"] > 0


def test_anomalies_bad_threshold(client):
    r = client.get(
        "/anomalies",
        params={"start": "2008-10-20", "end": "2008-10-20", "threshold": -100},
    )
    assert r.status_code == 422


def test_model_info(client):
    r = client.get("/model_info")
    assert r.status_code == 200
    assert r.json()["model_type"] == "GradientBoostingRegressor"
