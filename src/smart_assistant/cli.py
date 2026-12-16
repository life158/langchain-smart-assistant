"""Command-line interface for the smart assistant."""

from __future__ import annotations

import argparse
import logging
import os
import uuid
import warnings

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_VERBOSE"] = "false"
os.environ["LANGCHAIN_DEBUG"] = "false"

warnings.filterwarnings(
    "ignore",
    message="API key must be provided when using hosted LangSmith API",
)

from .agent import create_smart_assistant
from .config import Settings, configure_logging

LOGGER = logging.getLogger(__name__)
DEMO_QUERIES = ["北京今天天气怎么样？", "计算 (25 + 75) * 3 - 100", "分析数据：10,20,30,40,50"]


def ask(agent, message: str, thread_id: str) -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        {"configurable": {"thread_id": thread_id}},
    )
    messages = result.get("messages", [])
    if not messages:
        raise RuntimeError("Agent 未返回消息。")
    return str(messages[-1].content)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain Smart Assistant")
    parser.add_argument("--demo", action="store_true", help="运行预设问题")
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
    except ValueError as exc:
        parser.error(str(exc))
    configure_logging(settings.log_level)
    agent = create_smart_assistant(settings)
    thread_id = str(uuid.uuid4())

    if args.demo:
        for question in DEMO_QUERIES:
            print(f"\n用户：{question}\n助手：{ask(agent, question, thread_id)}")
        return

    print("智能助手已启动。输入 clear 清空上下文，输入 quit 退出。")
    while True:
        try:
            message = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            return
        if not message:
            continue
        if message.lower() in {"quit", "exit", "q", "退出"}:
            print("再见！")
            return
        if message.lower() in {"clear", "清空"}:
            thread_id = str(uuid.uuid4())
            print("已清空当前会话上下文。")
            continue
        try:
            print(f"助手：{ask(agent, message, thread_id)}")
        except Exception:
            LOGGER.exception("Agent invocation failed")
            print("本次请求失败，请检查网络、模型配置和日志后重试。")


if __name__ == "__main__":
    main()
