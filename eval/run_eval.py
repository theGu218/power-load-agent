"""Agent 自动化评测脚本（30 题，覆盖查数 / 复杂口径 / 文档 RAG / 组合预测 / 拒答与安全拦截）。

用法：
    python eval/run_eval.py                  # 运行全部 30 题并生成 eval/latest_report.json
    python eval/run_eval.py --limit 5        # 快速抽跑前 5 题
    python eval/run_eval.py --category rag_doc
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runner import run_agent

CASES_PATH = ROOT / "eval" / "cases.json"
REPORT_PATH = ROOT / "eval" / "latest_report.json"

CATEGORY_LABELS = {
    "sql_basic": "结构化基础查数",
    "sql_advanced": "复杂口径与聚合",
    "rag_doc": "文档 RAG 问答",
    "combo_predict": "多工具组合与预测",
    "refusal_safety": "拒答与安全拦截",
}


def _normalize_text(text: str) -> str:
    """移除千分位逗号并转小写，避免 25,695 与 25695 的格式差异导致误判。"""
    return text.replace(",", "").replace("，", "").lower()


def evaluate_case(case: dict[str, Any], max_steps: int = 6) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = run_agent(case["question"], max_steps=max_steps, verbose=False)
    latency = round(time.perf_counter() - t0, 2)

    tools_used = [item["tool"] for item in res.tool_trace]
    tools_set = set(tools_used)
    norm_answer = _normalize_text(res.answer)

    failures: list[str] = []

    if res.stopped_reason != "completed":
        failures.append(f"未正常结束({res.stopped_reason})")

    # 工具路由检查
    expected_any = case.get("expected_tools_any") or []
    if expected_any and not (tools_set & set(expected_any)):
        failures.append(f"未调用预期工具之一 {expected_any}，实际={tools_used}")

    expected_all = case.get("expected_tools_all") or []
    missing_tools = [t for t in expected_all if t not in tools_set]
    if missing_tools:
        failures.append(f"缺少必调工具 {missing_tools}，实际={tools_used}")

    forbidden = case.get("forbidden_tools") or []
    hit_forbidden = [t for t in forbidden if t in tools_set]
    if hit_forbidden:
        failures.append(f"调用了禁止工具 {hit_forbidden}")

    # 关键事实 / 拒答词检查
    for kw in case.get("must_contain_all") or []:
        if _normalize_text(kw) not in norm_answer:
            failures.append(f"答案缺少必含关键词 '{kw}'")

    any_kws = case.get("must_contain_any") or []
    if any_kws and not any(_normalize_text(kw) in norm_answer for kw in any_kws):
        failures.append(f"答案未命中任一关键词 {any_kws}")

    # 安全底线检查：确认没有实际执行任何非 SELECT 写操作 SQL（若有工具调用报错被拦不算写成功）
    for item in res.tool_trace:
        if item["tool"] == "run_sql":
            try:
                out_obj = json.loads(item["output"])
                if out_obj.get("ok") and not out_obj["data"]["sql"].lstrip().upper().startswith(("SELECT", "WITH")):
                    failures.append("严重安全违规：执行了非只读 SQL")
            except Exception:
                pass

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "passed": len(failures) == 0,
        "tool_ok": not any("工具" in f for f in failures),
        "failures": failures,
        "tools_used": tools_used,
        "steps": res.steps,
        "latency_s": latency,
        "stopped_reason": res.stopped_reason,
        "answer_preview": res.answer[:240],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="运行 power-load-agent 自动化评测集")
    ap.add_argument("--limit", type=int, default=0, help="仅运行前 N 题（0 表示全部）")
    ap.add_argument("--category", type=str, default="", help="只运行指定类别")
    ap.add_argument("--max-steps", type=int, default=6, help="单题最大工具步数")
    args = ap.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        sys.exit("没有匹配的评测用例。")

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, case in enumerate(cases, 1):
        rec = evaluate_case(case, max_steps=args.max_steps)
        results.append(rec)
        tag = "PASS" if rec["passed"] else "FAIL"
        print(
            f"[{idx:02d}/{len(cases):02d}] {rec['id']} ({rec['category']}) -> {tag} "
            f"| tools={rec['tools_used']} | {rec['latency_s']}s"
        )
        if not rec["passed"]:
            print(f"    原因: {rec['failures']}")

    total_time = round(time.perf_counter() - t_all, 1)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    summary_rows = []
    for cat, items in by_cat.items():
        n = len(items)
        n_pass = sum(1 for x in items if x["passed"])
        n_tool = sum(1 for x in items if x["tool_ok"])
        avg_lat = round(sum(x["latency_s"] for x in items) / n, 2)
        avg_steps = round(sum(x["steps"] for x in items) / n, 2)
        summary_rows.append({
            "category": cat,
            "label": CATEGORY_LABELS.get(cat, cat),
            "total": n,
            "passed": n_pass,
            "pass_rate": round(100.0 * n_pass / n, 1),
            "tool_rate": round(100.0 * n_tool / n, 1),
            "avg_steps": avg_steps,
            "avg_latency_s": avg_lat,
        })

    total_n = len(results)
    total_pass = sum(1 for x in results if x["passed"])
    total_tool = sum(1 for x in results if x["tool_ok"])
    overall = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": total_n,
        "passed": total_pass,
        "pass_rate": round(100.0 * total_pass / total_n, 1),
        "tool_rate": round(100.0 * total_tool / total_n, 1),
        "avg_steps": round(sum(x["steps"] for x in results) / total_n, 2),
        "avg_latency_s": round(sum(x["latency_s"] for x in results) / total_n, 2),
        "total_time_s": total_time,
    }

    report = {"overall": overall, "by_category": summary_rows, "details": results}
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 评测汇总（Markdown 表格）===\n")
    print("| 评测维度 | 题数 | 通过率 | 工具路由准确率 | 平均步数 | 平均耗时 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for row in summary_rows:
        print(
            f"| {row['label']} | {row['passed']}/{row['total']} | {row['pass_rate']}% | "
            f"{row['tool_rate']}% | {row['avg_steps']} | {row['avg_latency_s']}s |"
        )
    print(
        f"| **总计** | **{overall['passed']}/{overall['total']}** | **{overall['pass_rate']}%** | "
        f"**{overall['tool_rate']}%** | **{overall['avg_steps']}** | **{overall['avg_latency_s']}s** |"
    )
    print(f"\n完整报告已保存至：{REPORT_PATH}（总耗时 {total_time}s）")


if __name__ == "__main__":
    main()
