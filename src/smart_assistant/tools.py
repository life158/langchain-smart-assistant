"""Safe, deterministic tools exposed to the agent."""

from __future__ import annotations

import ast
import math
from datetime import datetime
from statistics import median, pstdev
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

from .rag.tool import rag_search

WEATHER_DEMO_DATA = {
    "北京": "晴，15–25°C，空气质量优",
    "上海": "多云，18–28°C，空气质量良",
    "广州": "晴，20–32°C，空气质量良",
    "深圳": "小雨，22–30°C，空气质量优",
    "杭州": "阴，17–26°C，空气质量良",
}

KNOWLEDGE_BASE = {
    "人工智能": "人工智能研究使机器完成学习、推理和问题求解等任务的方法。",
    "机器学习": "机器学习让系统从数据中学习模式，常见范式包括监督、无监督和强化学习。",
    "深度学习": "深度学习使用多层神经网络处理复杂的表征学习任务。",
    "LangChain": "LangChain 提供模型、工具与 Agent 编排等构建模块。",
    "LangGraph": "LangGraph 面向有状态、可循环的 Agent 工作流。",
}

_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: left // right,
    ast.Mod: lambda left, right: left % right,
    ast.Pow: lambda left, right: left**right,
}
_UNARY_OPERATORS = {ast.UAdd: lambda value: value, ast.USub: lambda value: -value}


def safe_calculate(expression: str) -> int | float:
    """Evaluate a small arithmetic language without executing Python code."""
    if not expression or len(expression) > 200:
        raise ValueError("表达式不能为空，且长度不能超过 200 个字符。")

    def visit(node: ast.AST, depth: int = 0) -> int | float:
        if depth > 20:
            raise ValueError("表达式嵌套过深。")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool) or not math.isfinite(node.value):
                raise ValueError("仅支持有限数值。")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](visit(node.operand, depth + 1))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 20:
                raise ValueError("幂指数绝对值不能超过 20。")
            result = _BINARY_OPERATORS[type(node.op)](left, right)
            if not math.isfinite(result):
                raise ValueError("计算结果超出范围。")
            return result
        raise ValueError("仅支持数字、括号和 + - * / // % ** 运算符。")

    try:
        tree = ast.parse(expression, mode="eval")
        return visit(tree.body)
    except SyntaxError as exc:
        raise ValueError("表达式语法错误。") from exc


@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气演示数据，不代表实时天气。"""
    weather = WEATHER_DEMO_DATA.get(city)
    if weather is None:
        return f"暂无 {city} 的演示天气数据。支持：{'、'.join(WEATHER_DEMO_DATA)}。"
    return f"[演示数据] {city}：{weather}"


@tool
def search_knowledge(query: str) -> str:
    """在内置的演示知识库中检索 LangChain 和 AI 基础概念。"""
    matches = [
        f"{key}：{value}" for key, value in KNOWLEDGE_BASE.items() if key.lower() in query.lower()
    ]
    return "\n".join(matches) if matches else f"演示知识库中未找到“{query}”。"


@tool
def calculator(expression: str) -> str:
    """安全计算数学表达式，例如 (25 + 75) * 3 - 100。"""
    try:
        result = safe_calculate(expression)
        return f"{expression} = {result}"
    except (ValueError, ZeroDivisionError) as exc:
        return f"计算失败：{exc}"


@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取 IANA 时区中的当前时间，例如 Asia/Shanghai 或 Europe/London。"""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return f"无效时区：{timezone}。请使用 IANA 时区名，例如 Asia/Shanghai。"
    return now.strftime(f"{timezone}: %Y-%m-%d %H:%M:%S %z")


@tool
def analyze_numbers(data: str) -> dict[str, Any]:
    """统计逗号分隔的数字，返回数量、均值、中位数、最小值、最大值和总体标准差。"""
    try:
        values = [float(value.strip()) for value in data.split(",") if value.strip()]
    except ValueError:
        return {"error": "数据必须是以逗号分隔的数字。"}
    if not values:
        return {"error": "未提供有效数字。"}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "population_stddev": pstdev(values),
    }


@tool
def generate_report_outline(topic: str) -> str:
    """生成包含摘要、背景、分析、结论和建议的报告大纲。"""
    sections = ["摘要", "背景", "分析", "结论", "建议"]
    body = "\n".join(
        f"{index}. {section}\n   [请补充{section}]" for index, section in enumerate(sections, 1)
    )
    return f"# {topic}\n\n{body}"


TOOLS = [
    get_weather,
    search_knowledge,
    calculator,
    get_current_time,
    analyze_numbers,
    generate_report_outline,
    rag_search,
]
