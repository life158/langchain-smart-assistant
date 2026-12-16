# LangChain Smart Assistant

面向中文场景的命令行 Agent 学习项目：基于 LangChain、通义千问与 LangGraph 构建多工具 Agent，并集成多格式 RAG、混合检索和离线评测。

> 项目定位为工程化学习实践。天气工具和部分知识资料是本地演示数据，不应被表述为实时或权威服务。

## 已实现能力

- Agent 可自主调用天气、知识检索、计算、时间、数据统计、报告模板与 `rag_search` 工具。
- 使用 AST 白名单解析计算表达式，拒绝函数调用、属性访问等危险输入，不直接执行 `eval`。
- 使用 `MemorySaver` 通过 `thread_id` 保存单次 CLI 进程内的多轮会话状态；输入 `clear` 会创建新会话。
- 递归加载 Markdown、TXT、PDF、DOCX 文档，统一为带来源元数据的文档结构。
- 本地 JSON 知识库存储文档分块与向量；小规模场景使用全量余弦相似度查询。
- 通过 `jieba + BM25 + RRF` 融合关键词与语义召回，并输出文件与 PDF 页码引用。
- 提供 Agent 和 RAG 两类 JSONL 评测，以及不依赖模型 API 的单元测试。

## 项目结构

```text
data/raw/                   # 可公开的示例知识库：markdown、text、pdf、word
evals/                      # Agent 与 RAG 的 JSONL 测试集
src/smart_assistant/
  agent.py                  # Agent、模型与 MemorySaver
  tools.py                  # 工具与 AST 白名单计算器
  cli.py                    # 多轮命令行会话
  evaluation.py             # Agent 评测指标
  rag/
    loader.py               # 多格式文档加载
    splitter.py             # 文本切分与分块元数据
    indexer.py              # 离线建库：加载、切分、Embedding、持久化
    vector_store.py         # JSON 知识库与全量余弦检索
    hybrid.py               # BM25 与向量结果的 RRF 融合
    retriever.py            # 查询向量化与召回入口
    tool.py                 # 供 Agent 调用的 rag_search 工具
    eval_runner.py          # RAG 检索专项评测
tests/                      # 不调用模型 API 的单元测试
```

## 快速开始

要求：Python 3.11+，以及有效的 DashScope API Key。

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# 在 .env 中填写 DASHSCOPE_API_KEY
smart-assistant
```

运行预设演示：

```powershell
smart-assistant --demo
```

## 构建与检索 RAG 知识库

将原始资料放入 `data/raw/markdown`、`data/raw/text`、`data/raw/pdf` 或 `data/raw/word` 后，先构建本地知识库：

```powershell
smart-assistant-rag-index
```

默认使用已在自建测试集上表现最佳的混合检索配置：向量权重 0.4、BM25 权重 0.6。可检索验证或切换到纯向量基线：

```powershell
smart-assistant-rag-search --query "Agent 工具调用的参数格式要求是什么？"
smart-assistant-rag-search --mode vector --query "Agent 工具调用的参数格式要求是什么？"
```

本地生成的 `data/vector_store/store.json` 被忽略，不会上传；克隆项目后需自行建库。

## 评测

```powershell
# Agent 工具调用评测
smart-assistant-eval --cases evals/cases.jsonl --output-dir reports

# RAG 检索评测：默认 hybrid + vector_weight=0.4
smart-assistant-rag-eval --cases-path evals/rag_cases.jsonl --report-dir reports

# 对照纯向量检索基线
smart-assistant-rag-eval --retrieval-mode vector --report-dir reports
```

RAG 评测统计 Recall@K、平均资料召回率、关键词覆盖率，以及 P50/P95 延迟；每一份报告会写入实际检索模式和权重，保证结果可复现。

在当前自建的 25 条多格式 RAG 测试集上，`hybrid + vector_weight=0.4` 的 Recall@4 为 **100%**。该结果仅代表这套自建测试集，不能推断为通用 RAG 能力；后续应引入真实业务数据、答案正确性与引用忠实度评测。

## 质量检查

```powershell
pytest
ruff check .
```

## 已知限制与下一步

1. JSON 知识库采用全量扫描，只适合学习和小规模资料；规模扩大后可替换为 FAISS、Chroma 或 Milvus。
2. `MemorySaver` 只在当前 CLI 进程存活，重启后不会保留历史；可替换为 SQLite 或 PostgreSQL checkpoint。
3. PDF 当前仅提取可复制文本，扫描件需要额外接入 OCR。
4. RAG 评测尚未覆盖生成答案的正确性、引用忠实度和拒答质量。

## License

本项目采用 [MIT License](LICENSE)。
