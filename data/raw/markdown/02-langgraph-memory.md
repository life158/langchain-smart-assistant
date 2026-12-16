---
title: LangGraph Memory 记忆机制
source: 自行整理
license: original
updated_at: 2026-12-03
---

# LangGraph Memory 记忆机制

## 记忆的分类

LangGraph 中的记忆主要分为短期记忆（会话内的上下文）和长期记忆（跨会话的用户偏好或知识）。

## 状态与检查点

通过 StateGraph 管理状态，并利用 Checkpointer 机制在不同的节点执行间持久化记忆，实现多轮对话的连贯性。