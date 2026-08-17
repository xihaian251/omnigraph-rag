<div align="center">

# OmniGraph-RAG

**面向多模态研报的高性能 Graph-RAG 与自反思智能体引擎**

Hybrid Graph-RAG & Self-Reflective Agent Engine for Multimodal Research Reports

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/omnigraph-rag/omnigraph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/omnigraph-rag/omnigraph-rag/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-144%20passed%20%E2%9C%85-brightgreen.svg)](tests/)

[特性](#-核心特性) · [架构](#-架构设计) · [快速开始](#-30-秒上手) · [基准测试](#-基准测试omnigraph-rag-vs-naive-rag) · [MCP 接入](#-fastmcp-接入-claude--cursor) · [评测](#-ragas-自动化评测)

</div>

---

## ✨ 核心特性

| 能力 | 说明 |
|------|------|
| 📄 **章节感知解析** | 基于 pdfplumber 的研报切片器：章节标题识别、页码/章节元数据全程保留、块大小硬上限 |
| 🕸️ **知识图谱抽取** | LiteLLM JSON-Mode 实体/关系抽取：名称规范化（去标点/大小写对齐）、别名合并、置信度过滤、跨块实体消歧 |
| 🔀 **混合检索 + RRF** | Qdrant 稠密召回 × Neo4j 多跳子图召回，标准倒数排序融合 `RRF(d) = Σ 1/(60 + rₘ(d))` |
| 🪞 **Self-RAG 自反思** | 检索质量评估状态机：`relevance_score < 0.75` 时提取缺失要素 → 重写 Query → 图谱扩散二次检索 |
| 🧾 **结构化溯源** | 每个回答携带 ProvenanceEvidence（文档 · 章节 · 页码 · 融合分数 · 检索通道） |
| 🔌 **双协议服务** | FastMCP 标准工具（Claude / Cursor 直连）+ FastAPI RESTful 端点 |
| 📊 **自动化评测** | RAGAS Faithfulness / Answer Relevance 流水线，附离线确定性回退后端 |
| 🧪 **工业级质量** | 全链路 Pydantic 强类型契约；144 个单元测试 100% 离线 Mock，5 秒内跑完 |

## 🏗️ 架构设计

```mermaid
flowchart LR
    subgraph INGEST["① 索引流水线"]
        PDF["PDF / 多模态研报"] --> P["ReportParser<br/>章节感知切片"]
        P --> EX["GraphExtractor<br/>LiteLLM · JSON Mode"]
        EX --> B["GraphBuilder<br/>实体消歧 · ID 重映射"]
        B --> N4[("Neo4j<br/>Entity / RELATED")]
        B --> QD[("Qdrant<br/>Chunk Vectors")]
    end

    subgraph RETRIEVE["② 混合检索 + 自反思"]
        U["用户提问"] --> HR["HybridRouter"]
        QD -- "稠密 ANN 召回" --> HR
        N4 -- "多跳子图召回" --> HR
        HR -- "RRF 融合排序" --> SR["SelfReflector 状态机<br/>RETRIEVE→EVALUATE→REWRITE→SYNTHESIZE"]
        SR -- "score < 0.75<br/>缺失要素 · Query 重写" --> HR
        SR --> RESP["RAGResponse<br/>答案 + 溯源证据 + 实体关系"]
    end

    subgraph SERVE["③ 服务层"]
        RESP --> MCP["FastMCP Tools<br/>query_graph_rag 等"]
        RESP --> API["FastAPI REST<br/>/api/v1/query · /api/v1/index"]
        MCP --> CL["Claude / Cursor / MCP Client"]
        API --> APP["Web / 应用"]
    end
```

## 🚀 30 秒上手

```bash
# 1. 克隆并安装（含开发依赖）
git clone https://github.com/omnigraph-rag/omnigraph-rag.git
cd omnigraph-rag
pip install -e ".[dev]"

# 2. 离线验证：144 个测试全绿（无需任何外部服务）
pytest tests/ -q

# 3. 零依赖交互式问答 Demo（内存后端 + 确定性检索）
python examples/query_engine.py
```

<details>
<summary><b>🐳 生产模式：Docker 启动 Neo4j (APOC) + Qdrant</b></summary>

```bash
# 启动基础设施
docker compose -f docker/docker-compose.yml up -d

#   Neo4j Browser  → http://localhost:7474  (neo4j / omnigraph-dev)
#   Qdrant Dashboard → http://localhost:6333/dashboard

# 配置模型密钥并索引你的第一篇研报
export OPENAI_API_KEY=sk-****
python examples/index_report.py --pdf path/to/your_report.pdf

# 启动 REST API
uvicorn omnigraph_rag.server.api:app --reload
#   Swagger 文档 → http://localhost:8000/docs
```

</details>

## 📊 基准测试：OmniGraph-RAG vs Naive RAG

在内置研报语料 + 5 题 QA 基准（`configs/eval_benchmark.yaml`）上，**两种引擎使用完全相同的确定性词法嵌入与抽取式生成器**，从而单独度量「图谱通道 + RRF 融合 + Self-RAG 反思」的贡献。以下数字由 `python examples/offline_benchmark.py` 实测产出，可完全复现：

| 引擎 | Faithfulness ↑ | Answer Relevance ↑ | Recall@3 ↑ |
|:-----------------|---------:|---------:|---------:|
| **OmniGraph-RAG**（图检索 + 反思） | **0.8559** | **0.6505** | **0.8000** |
| Naive RAG（纯向量 · 单轮） | 0.8512 | 0.5554 | 0.6000 |
| **提升** | +0.5pp | **+9.5pp** | **+20.0pp** |

逐题召回（▲ = 图引擎胜出）：毛利率类问题由反思重写 + 图谱扩散恢复（`graph=1, naive=0`）；「风险提示」题在离线词法配置下两引擎均未命中——该场景正是 **LLM 反思判别器** 的设计恢复路径（在线配置下 Self-RAG 会将「风险提示」写入重写 Query 触发二次检索）。

> 接入真实 LLM 与向量模型后，请使用 RAGAS 评测流水线获得权威指标（见下文）。

## 🔌 FastMCP 接入 Claude / Cursor

OmniGraph-RAG 原生暴露三个 MCP 标准工具：

| Tool | 功能 |
|------|------|
| `query_graph_rag(query, top_k)` | Self-RAG 问答：答案 + 溯源 + 实体关系 + 反思轨迹 |
| `extract_document_topology(text)` | 纯抽取：实体的规范化/去重拓扑，不落库 |
| `index_document(text, document_id)` | 解析 → 抽取 → 消歧 → Neo4j + Qdrant 入库 |

<details open>
<summary><b>Claude Desktop</b> — <code>claude_desktop_config.json</code></summary>

```json
{
  "mcpServers": {
    "omnigraph-rag": {
      "command": "python",
      "args": ["-m", "omnigraph_rag.server.mcp_server"],
      "env": {
        "OPENAI_API_KEY": "sk-****",
        "OMNIGRAPH_CONFIG": "/absolute/path/to/omnigraph-rag/configs/config.yaml"
      }
    }
  }
}
```

</details>

<details>
<summary><b>Cursor</b> — <code>.cursor/mcp.json</code></summary>

```json
{
  "mcpServers": {
    "omnigraph-rag": {
      "command": "python",
      "args": ["-m", "omnigraph_rag.server.mcp_server"],
      "env": { "OPENAI_API_KEY": "sk-****" }
    }
  }
}
```

</details>

重启客户端后，即可在对话中直接调用：*"用 query_graph_rag 查一下这篇研报里华辰智驾的毛利率趋势"*。

## 📈 RAGAS 自动化评测

```bash
# 安装评测扩展并运行（默认离线启发式后端；配置 LLM 后自动切换 RAGAS 官方指标）
pip install -e ".[eval]"
python -c "
from examples.offline_utils import build_offline_service
from omnigraph_rag.eval.ragas_evaluator import RagasEvaluator
import yaml
samples = yaml.safe_load(open('configs/eval_benchmark.yaml', encoding='utf-8'))['benchmark']['samples']
service = build_offline_service()
report = RagasEvaluator(backend='auto').evaluate_dataset(samples, service.query)
print(report.summary())
"
```

后端策略：`auto` 优先复用进程内已加载的 RAGAS（避免秒级导入开销）；`ragas` 强制官方 LLM-as-a-Judge；失败自动降级到确定性启发式后端（CJK 二元组词法代理），保证评测永不中断。

## 🗂️ 项目结构

```text
omnigraph-rag/
├── src/omnigraph_rag/
│   ├── core/          # schemas.py 数据契约 · parser.py 研报切片 · tokenize / sample_data
│   ├── graph/         # extractor.py LLM 抽取 · neo4j_driver.py 图驱动 · builder.py 消歧入库
│   ├── retrieval/     # vector_store.py Qdrant · hybrid_router.py RRF · self_reflector.py 状态机
│   ├── server/        # mcp_server.py FastMCP · api.py FastAPI
│   └── eval/          # ragas_evaluator.py 评测流水线
├── tests/             # 144 个离线单元测试（Neo4j / Qdrant / LLM 全 Mock）
├── examples/          # index_report.py · query_engine.py · offline_benchmark.py
├── configs/           # config.yaml 系统配置 · eval_benchmark.yaml 评测基准
├── docker/            # docker-compose.yml（Neo4j+APOC / Qdrant）
└── .github/workflows/ # ci.yml（Ruff · Pytest · mypy × Python 3.10–3.13）
```

## ⚙️ 配置参考（`configs/config.yaml`）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `llm.model` | `gpt-4o-mini` | LiteLLM 模型串，可换 `qwen/qwen-max`、`deepseek/deepseek-chat` 等 |
| `graph.neo4j.*` | `bolt://localhost:7687` | 连接池、数据库、最大查询跳数 |
| `graph.extraction.min_*_confidence` | `0.35` | 实体/关系置信度地板 |
| `retrieval.rrf_k / top_k / graph_hops` | `60 / 8 / 2` | RRF 常数、检索预算、子图扩展深度 |
| `reflection.relevance_threshold / max_iterations` | `0.75 / 2` | 反思阈值与重试预算 |
| `parser.max/min_chunk_chars` | `1200 / 120` | 切片尺寸约束 |

环境变量 `OMNIGRAPH_CONFIG` 可覆盖配置路径；`OPENAI_API_KEY` 未设置时自动降级为确定性嵌入（Demo 质量）。

## 🤝 参与贡献

```bash
pip install -e ".[dev]"
ruff check src tests examples && ruff format --check src tests examples
mypy src/omnigraph_rag
pytest tests/ -v
```

## 📄 许可证

[MIT](LICENSE) © OmniGraph-RAG Team
