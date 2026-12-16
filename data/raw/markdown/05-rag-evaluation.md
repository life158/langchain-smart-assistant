---
title: RAG 评估方法
source: 自行整理
license: original
updated_at: 2026-12-03
---

# RAG 评估方法

## 评估的两个维度

RAG 系统的评估通常分为检索质量评估（如命中率、召回率）和生成质量评估（如忠实度、答案相关性）。

## 常用评估框架

可以使用 Ragas、TruLens 等开源框架，通过 LLM 作为评判者（LLM-as-a-Judge）来量化评估检索与生成环节的表现。