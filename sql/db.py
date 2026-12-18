"""统一数据库连接模块：根据 .env 中的 DATABASE_URL 自动适配 MySQL 或 SQLite。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, event

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQLITE_URL = f"sqlite:///{(ROOT / 'processed' / 'power_load.db').as_posix()}"


def get_database_url(readonly: bool = False) -> str:
    """读取环境变量中的数据库连接串；未配置时回退到本地 SQLite。"""
    load_dotenv(ROOT / ".env")
    if readonly:
        url = os.getenv("DATABASE_READONLY_URL") or os.getenv("DATABASE_URL")
    else:
        url = os.getenv("DATABASE_URL")
    return url or DEFAULT_SQLITE_URL


def get_engine(readonly: bool = False) -> Engine:
    """创建带连接池配置的 SQLAlchemy Engine。"""
    url = get_database_url(readonly=readonly)
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.close()

        return engine

    # MySQL 等服务端数据库：开启连接池探活与定时回收，避免长连接断开
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=5,
        max_overflow=10,
    )


def is_mysql(engine: Engine) -> bool:
    """判断当前 Engine 是否连接到 MySQL。"""
    return engine.dialect.name == "mysql"


def split_sql_statements(sql_text: str) -> list[str]:
    """按分号拆分 SQL 脚本，跳过纯注释与空白语句，便于跨库逐条执行。"""
    cleaned_lines = [
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    ]
    cleaned = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]
