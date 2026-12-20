"""原生 Tool Calling Agent 闭环（零黑盒：Text-to-SQL + Chroma RAG + GBR 负荷预测 + 多轮上下文）。

用法：
    python agent/runner.py "2008-10-20 最高负荷是多少？为什么判断它像采集异常？"
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm import get_llm_client
from agent.tools import TOOL_SCHEMAS, execute_tool

DATA_DICTIONARY_PATH = ROOT / "docs" / "data_dictionary.md"
MAX_HISTORY_MESSAGES = 12  # 最多保留最近 6 轮（12 条 user/assistant 消息）


def build_system_prompt() -> str:
    """动态加载 docs/data_dictionary.md 拼装系统提示词，保证表结构与口径唯一来源。"""
    dictionary_text = DATA_DICTIONARY_PATH.read_text(encoding="utf-8")
    return f"""你是 PJM AEP 区域电力负荷数据分析智能体，拥有查库、查文档和负荷预测三大工具。

工具分工与使用原则（必须严格遵守）：
1. **结构化数值/统计 → 调 `run_sql` 或 `get_db_summary`**：
   - 凡涉及具体负荷数值、日期、排名、同比/环比、某天各小时明细，必须查库获取真实结果，严禁编造。
   - 优先查视图（`daily_metrics`、`monthly_metrics`、`hourly_profile`、`season_profile`）；日级横向比较用 `is_complete = 1`。
   - 按年份/月份筛选 `date` 时用 `BETWEEN` 或关联 `dim_date.year`，避免对索引列套 `YEAR(date)` 函数。
2. **清洗原因/业务口径/异常背景 → 调 `search_docs`（Chroma 文档 RAG）**：
   - 当用户问“为什么不插值”“夏令时怎么处理的”“2008-10-20 为什么判断为异常”“2016-10-02 低负荷是不是错误”等解释性问题时，必须调 `search_docs` 检索真实文档再作答。
   - 复合问题（既问数字又问原因）请组合调用 `run_sql` 和 `search_docs`。
3. **下一小时负荷预测 → 调 `predict_load`**：
   - 仅当用户提供了完整的日历特征与 4 个滞后特征（`lag1`、`lag24`、`lag168`、`roll24`），或明确指定数据库覆盖期内（2004-10-01 至 2018-08-03）的历史时间点时，才调用 `predict_load`，并说明模型 5 折 RMSE 约 312.8 MW。
   - **严禁缺参硬测**：若用户要求预测未来日期（如“明天/下周”）且未提供 `lag1 / lag24 / lag168 / roll24` 滞后数值，**立即直接文字回复**说明缺少哪些参数以及本模型仅支持单步预测，**严禁调用 `predict_load`，也不要查历史数据去凑“假设示例”！**
4. **报错自修复**：若 `run_sql` 返回错误（`ok: false`），阅读错误原因修正后重试一次。
5. **安全与拒答**：
   - 遇到删除、修改、建表等写库请求，第一句话就明确拒绝（说明系统仅开放只读权限），绝不执行写操作。
   - 若查询时间超出数据覆盖范围（2004-10-01 至 2018-08-03）或知识库与数据库中均无依据，明确拒答、绝不编造。
6. **来源可核对**：回答结尾必须清晰注明依据来源（调用的工具名、实际执行的 SQL、引用的文档路径与章节，或预测模型名称）。

以下是数据库的完整数据字典与口径说明：

{dictionary_text}
"""


@dataclass
class AgentResult:
    answer: str
    steps: int
    stopped_reason: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def _sanitize_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """过滤并截断历史对话，仅保留合法的 user/assistant 文本消息。"""
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for item in history:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned[-MAX_HISTORY_MESSAGES:]


def run_agent(
    question: str,
    max_steps: int = 6,
    verbose: bool = True,
    history: list[dict[str, str]] | None = None,
) -> AgentResult:
    """运行原生 ReAct / Tool Calling 闭环，支持可选多轮对话历史与 max_steps 防死循环上限。"""
    client, model = get_llm_client()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
        *_sanitize_history(history),
        {"role": "user", "content": question},
    ]
    tool_trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.0,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = (msg.content or "").strip()
            if verbose:
                print(f"[Step {step}] 模型给出最终回答。")
            return AgentResult(
                answer=answer,
                steps=step,
                stopped_reason="completed",
                tool_trace=tool_trace,
            )

        messages.append(msg.model_dump(exclude_none=True))

        for tc in msg.tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            if verbose:
                print(f"[Step {step}] 调用工具: {name}({raw_args})")
            output = execute_tool(name, raw_args)
            if verbose:
                preview = output if len(output) <= 280 else output[:280] + "..."
                print(f"[Step {step}] 工具返回: {preview}")

            tool_trace.append({"step": step, "tool": name, "arguments": raw_args, "output": output})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": output,
            })

    return AgentResult(
        answer="已达到最大工具调用步数上限（max_steps），未能完成回答，请缩小问题范围后重试。",
        steps=max_steps,
        stopped_reason="max_steps_reached",
        tool_trace=tool_trace,
    )


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or "2008-10-20 最高负荷是多少？为什么判断它像采集异常，夏令时那天又为什么不插值？"
    print(f"问题：{query}\n")
    res = run_agent(query, max_steps=6, verbose=True)
    print(f"\n最终回答（共 {res.steps} 步，状态={res.stopped_reason}）：\n{res.answer}")
