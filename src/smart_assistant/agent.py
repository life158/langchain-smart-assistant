"""Agent factory and system instructions."""

from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi
from langgraph.checkpoint.memory import MemorySaver

from .config import Settings
from .tools import TOOLS

SYSTEM_PROMPT = """你是专业、诚实的中文 AI 助手。
根据用户请求选择合适工具；工具结果优先于自行臆测。天气和知识检索仅为本地演示数据，必须明确说明其不具备实时性或权威来源。没有合适工具时，直接说明限制。回答保持简洁。
当用户问题涉及项目文档、技术资料或知识库内容时，优先调用rag_search工具；
使用知识库资料回答时，只能依据工具返回的原文，不能编造资料中不存在的内容。
每个基于知识库得到的关键结论后，必须保留工具返回的”引用标识“；
若引用来自pdf,引用标识中应保留页码。
"""


def create_smart_assistant(settings: Settings):
    """Create an Agent with an in-process checkpoint for one CLI session."""
    model = ChatTongyi(
        model=settings.model_name,
        temperature=settings.temperature,
        dashscope_api_key=settings.dashscope_api_key,
    )
    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver(),
    )
