"""建库脚本：从 processed/*.parquet 重建星型模型（3 张表 + 索引 + 4 个视图）。

支持 MySQL 与 SQLite，由根目录 .env 中的 DATABASE_URL 决定目标数据库。
脚本幂等，可重复运行。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sql.db import get_engine, is_mysql, split_sql_statements

BATCH_SIZE = 5000


def prepare_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取清洗后的 parquet 文件并整理为 3 张星型表对应的 DataFrame。"""
    df_dim = pd.read_parquet(ROOT / "processed" / "dim_date.parquet")
    df_fact = pd.read_parquet(ROOT / "processed" / "fact_load.parquet")

    # dim_date.parquet 是每小时一行，维度表需要一天一行，按 date 去重
    df_dim = df_dim.drop_duplicates(subset="date").reset_index(drop=True)
    dt_series = pd.to_datetime(df_dim["date"])
    df_dim["day"] = dt_series.dt.day
    df_dim["quarter"] = dt_series.dt.quarter
    season_map = {
        12: "冬", 1: "冬", 2: "冬",
        3: "春", 4: "春", 5: "春",
        6: "夏", 7: "夏", 8: "夏",
        9: "秋", 10: "秋", 11: "秋",
    }
    df_dim["season"] = df_dim["month"].map(season_map)
    df_dim["date"] = dt_series.dt.strftime("%Y-%m-%d")

    # fact_load 提取 date / hour，并按各小时均值三分位计算谷/平/峰
    df_fact["dt"] = pd.to_datetime(df_fact["dt"])
    df_fact["hour"] = df_fact["dt"].dt.hour
    hourly_mean = df_fact.groupby("hour")["aep_mw"].mean().reset_index()
    hourly_mean["period"] = pd.qcut(
        hourly_mean["aep_mw"], q=3, labels=["谷", "平", "峰"]
    ).astype(str)
    rank_map = {"谷": 1, "平": 2, "峰": 3}
    hourly_mean["period_rank"] = hourly_mean["period"].map(rank_map)
    df_hour = hourly_mean[["hour", "period", "period_rank"]].copy()

    df_fact["date"] = df_fact["dt"].dt.strftime("%Y-%m-%d")
    df_fact["dt"] = df_fact["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df_hour, df_dim, df_fact


def create_schema(conn, mysql_mode: bool) -> None:
    """删除旧视图/旧表并按当前数据库方言建表。"""
    for view in ("daily_metrics", "monthly_metrics", "hourly_profile", "season_profile"):
        conn.execute(text(f"DROP VIEW IF EXISTS {view}"))

    # 先删事实表再删维度表，避免外键约束报错
    for table in ("fact_load", "dim_date", "dim_hour"):
        conn.execute(text(f"DROP TABLE IF EXISTS {table}"))

    if mysql_mode:
        # MySQL 主键/索引列不能使用 TEXT，统一改用 DATE / DATETIME / VARCHAR
        conn.execute(text("""
            CREATE TABLE dim_date (
                `date` DATE PRIMARY KEY,
                `year` INT NOT NULL,
                `quarter` TINYINT NOT NULL,
                `month` TINYINT NOT NULL,
                `day` TINYINT NOT NULL,
                `weekday` TINYINT NOT NULL,
                is_weekend TINYINT NOT NULL CHECK (is_weekend IN (0, 1)),
                season VARCHAR(4) NOT NULL,
                n_hours TINYINT NOT NULL,
                had_duplicate TINYINT NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        conn.execute(text("""
            CREATE TABLE dim_hour (
                `hour` TINYINT PRIMARY KEY,
                period VARCHAR(4) NOT NULL CHECK (period IN ('谷', '平', '峰')),
                period_rank TINYINT NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        # 显式定义索引并让 InnoDB 外键直接复用，避免生成重复隐式索引
        conn.execute(text("""
            CREATE TABLE fact_load (
                dt DATETIME PRIMARY KEY,
                `date` DATE NOT NULL,
                `hour` TINYINT NOT NULL,
                aep_mw DOUBLE NOT NULL CHECK (aep_mw > 0),
                INDEX idx_fact_date (`date`),
                INDEX idx_fact_hour (`hour`),
                INDEX idx_fact_date_hour (`date`, `hour`),
                CONSTRAINT fk_fact_date FOREIGN KEY (`date`) REFERENCES dim_date(`date`),
                CONSTRAINT fk_fact_hour FOREIGN KEY (`hour`) REFERENCES dim_hour(`hour`)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
    else:
        conn.execute(text("""
            CREATE TABLE dim_date (
                date TEXT PRIMARY KEY,
                year INTEGER,
                quarter INTEGER,
                month INTEGER,
                day INTEGER,
                weekday INTEGER,
                is_weekend INTEGER CHECK (is_weekend IN (0, 1)),
                season TEXT,
                n_hours INTEGER,
                had_duplicate INTEGER
            )
        """))
        conn.execute(text("""
            CREATE TABLE dim_hour (
                hour INTEGER PRIMARY KEY,
                period TEXT CHECK (period IN ('谷', '平', '峰')),
                period_rank INTEGER
            )
        """))
        conn.execute(text("""
            CREATE TABLE fact_load (
                dt TEXT PRIMARY KEY,
                date TEXT,
                hour INTEGER,
                aep_mw REAL CHECK (aep_mw > 0),
                FOREIGN KEY (date) REFERENCES dim_date(date),
                FOREIGN KEY (hour) REFERENCES dim_hour(hour)
            )
        """))


def build() -> None:
    t0 = time.perf_counter()
    engine = get_engine(readonly=False)
    mysql_mode = is_mysql(engine)
    print(f"目标数据库方言: {engine.dialect.name}")

    df_hour, df_dim, df_fact = prepare_dataframes()

    hour_rows = [
        {
            "hour": int(r.hour),
            "period": str(r.period),
            "period_rank": int(r.period_rank),
        }
        for r in df_hour.itertuples(index=False)
    ]
    dim_rows = [
        {
            "date": str(r.date),
            "year": int(r.year),
            "quarter": int(r.quarter),
            "month": int(r.month),
            "day": int(r.day),
            "weekday": int(r.weekday),
            "is_weekend": int(r.is_weekend),
            "season": str(r.season),
            "n_hours": int(r.n_hours),
            "had_duplicate": int(r.had_duplicate),
        }
        for r in df_dim.itertuples(index=False)
    ]
    fact_rows = [
        {
            "dt": str(r.dt),
            "date": str(r.date),
            "hour": int(r.hour),
            "aep_mw": float(r.aep_mw),
        }
        for r in df_fact.itertuples(index=False)
    ]

    with engine.begin() as conn:
        create_schema(conn, mysql_mode)

        conn.execute(
            text(
                "INSERT INTO dim_hour (hour, period, period_rank) "
                "VALUES (:hour, :period, :period_rank)"
            ),
            hour_rows,
        )
        print(f"dim_hour 插入 {len(hour_rows)} 行")

        conn.execute(
            text(
                "INSERT INTO dim_date "
                "(date, year, quarter, month, day, weekday, is_weekend, season, n_hours, had_duplicate) "
                "VALUES (:date, :year, :quarter, :month, :day, :weekday, :is_weekend, :season, :n_hours, :had_duplicate)"
            ),
            dim_rows,
        )
        print(f"dim_date 插入 {len(dim_rows)} 行")

        sql_fact = text(
            "INSERT INTO fact_load (dt, date, hour, aep_mw) "
            "VALUES (:dt, :date, :hour, :aep_mw)"
        )
        for i in range(0, len(fact_rows), BATCH_SIZE):
            conn.execute(sql_fact, fact_rows[i : i + BATCH_SIZE])
        print(f"fact_load 插入 {len(fact_rows)} 行")

        if not mysql_mode:
            conn.execute(text("CREATE INDEX idx_fact_date ON fact_load(date)"))
            conn.execute(text("CREATE INDEX idx_fact_hour ON fact_load(hour)"))
            conn.execute(
                text("CREATE INDEX idx_fact_date_hour ON fact_load(date, hour)")
            )
            print("索引建立成功！")

        views_sql = (ROOT / "sql" / "views.sql").read_text(encoding="utf-8")
        for stmt in split_sql_statements(views_sql):
            conn.execute(text(stmt))
        print("4 个指标视图创建成功！")

    # 独立连接做最终验收，确保事务已真正落盘
    with engine.connect() as conn:
        for tbl in ("dim_hour", "dim_date", "fact_load"):
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one()
            print(f"验收 {tbl} 总行数: {cnt}")
        for view in (
            "daily_metrics",
            "monthly_metrics",
            "hourly_profile",
            "season_profile",
        ):
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM {view}")).scalar_one()
            print(f"验收视图 {view} 行数: {cnt}")
        if not mysql_mode:
            fk_issues = conn.execute(text("PRAGMA foreign_key_check")).fetchall()
            print("外键检查结果(应为空[]):", fk_issues)

    engine.dispose()
    print(f"建库完成，耗时 {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    build()
