"""跑一段 SQL，把结果按表格打印出来（支持 MySQL 与 SQLite，由 .env 决定）。

用法：
    python sql/query.py "SELECT * FROM dim_hour LIMIT 5"
    python sql/query.py --readonly "SELECT COUNT(*) FROM fact_load"
    python sql/query.py -f sql/queries/q01.sql
    python sql/query.py            # 交互：粘贴多行 SQL，Ctrl+Z 回车结束

查得到结果时返回表格视图；DDL/DML 会在事务中逐条执行。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sql.db import get_engine, split_sql_statements

READ_PREFIXES = ("SELECT", "WITH", "EXPLAIN", "SHOW", "DESCRIBE", "DESC")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sql", nargs="?", help="一行 SQL")
    ap.add_argument("-f", "--file", help="从 .sql 文件读")
    ap.add_argument("--readonly", action="store_true", help="使用 DATABASE_READONLY_URL 只读连接")
    args = ap.parse_args()

    if args.file:
        sql = Path(args.file).read_text(encoding="utf-8")
    elif args.sql:
        sql = args.sql
    else:
        print("粘贴 SQL，结束按 Ctrl+Z 再回车：", file=sys.stderr)
        sql = sys.stdin.read()
    sql = sql.strip()
    if not sql:
        sys.exit("没有输入 SQL")

    engine = get_engine(readonly=args.readonly)
    try:
        if sql.lstrip().upper().startswith(READ_PREFIXES):
            with engine.connect() as conn:
                df = pd.read_sql_query(text(sql), conn)
            if df.empty:
                print("（0 行）")
            else:
                print(df.to_string(index=False))
                print(f"\n共 {len(df)} 行")
        else:
            with engine.begin() as conn:
                for stmt in split_sql_statements(sql):
                    conn.execute(text(stmt))
            print("已执行（非查询语句）")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
