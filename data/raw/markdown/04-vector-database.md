---
title: 向量数据库基础
source: 自行整理
license: original
updated_at: 2026-12-03
---

# 向量数据库基础

## 向量与相似度检索

文本经 Embedding 模型转化为高维向量后存入向量数据库。查询时通过计算向量间的余弦相似度或欧氏距离，找出最相关的文档片段。

## 常见向量数据库

主流选择包括 Chroma、Milvus、Pinecone、Qdrant 以及 FAISS 等，选型需考虑数据规模、部署方式和检索性能。