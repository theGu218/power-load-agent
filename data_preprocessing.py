"""数据清洗脚本：将原始 AEP_hourly.csv 清洗并拆分为事实表与维度表 parquet。

关键口径（完整判断依据见 docs/数据处理记录.md）：
- 原始文件未按时间排序，先按时间戳做稳定排序；
- 4 条夏令时回拨重复时间戳按 keep='first' 去重，并在 dim_date 中用 had_duplicate=1 标记；
- 27 个 2 小时间隔（24 个夏令时日 + 3 个普通缺口）不插值，保留原始观测，由 n_hours 标识完整日；
- 极值（如 25,695 MW 单点跳变、9,581 MW 连续低负荷）不删除，留给下游异常检测分析。
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main() -> None:
    raw_csv = ROOT / "AEP_hourly.csv"
    processed_dir = ROOT / "processed"

    df = pd.read_csv(raw_csv)
    print("原始形状:", df.shape)

    # 1. 解析时间并做稳定排序，保证重复时间戳相对顺序确定
    df["dt"] = pd.to_datetime(df["Datetime"])
    print("排序前单调递增:", df["dt"].is_monotonic_increasing)
    df = df.sort_values("dt", kind="stable")
    print("排序后单调递增:", df["dt"].is_monotonic_increasing)

    # 2. 识别并去除重复时间戳（4 条均落在美国夏令时秋季回拨日 02:00）
    dup = df[df["dt"].duplicated(keep=False)].sort_values("dt")
    dup_dates = set(dup["dt"].dt.strftime("%Y-%m-%d"))
    print("重复时间戳行数:", int(df["dt"].duplicated().sum()))

    d = df.drop_duplicates(subset="dt", keep="first").reset_index(drop=True)
    print("采样间隔分布（小时）:")
    print(d["dt"].diff().dt.total_seconds().div(3600).value_counts().to_dict())

    # 3. 构造时间维度与完整性标记（不插值，靠 n_hours / had_duplicate 控制日级比较口径）
    d["date"] = d["dt"].dt.strftime("%Y-%m-%d")
    d["year"] = d["dt"].dt.year
    d["month"] = d["dt"].dt.month
    d["hour"] = d["dt"].dt.hour
    d["weekday"] = d["dt"].dt.dayofweek  # 0=周一
    d["is_weekend"] = d["weekday"].isin([5, 6]).astype(int)
    d["n_hours"] = d.groupby("date")["dt"].transform("count")
    d["had_duplicate"] = d["date"].isin(dup_dates).astype(int)

    # 4. 拆分为事实表与维度表并落盘
    df_fact_load = d[["dt", "AEP_MW"]].rename(columns={"AEP_MW": "aep_mw"})
    df_dim_date = d[
        ["dt", "date", "year", "month", "hour", "weekday", "is_weekend", "n_hours", "had_duplicate"]
    ]

    processed_dir.mkdir(exist_ok=True)
    fact_path = processed_dir / "fact_load.parquet"
    dim_path = processed_dir / "dim_date.parquet"
    df_fact_load.to_parquet(fact_path, index=False)
    df_dim_date.to_parquet(dim_path, index=False)

    # 5. 落盘后读回自查
    fact_check = pd.read_parquet(fact_path)
    dim_check = pd.read_parquet(dim_path)
    print("\n=== 落盘自查 ===")
    print("fact_load:", fact_check.shape, "| dim_date:", dim_check.shape)
    print("去重丢过小时的天数:", int(d.loc[d["had_duplicate"] == 1, "date"].nunique()))
    print("空值总数:", int(fact_check.isna().sum().sum()), int(dim_check.isna().sum().sum()))


if __name__ == "__main__":
    main()
