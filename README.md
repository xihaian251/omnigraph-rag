# OmniGraph-RAG

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/Protocol-FastMCP-green.svg)](https://github.com/jlowin/fastmcp)
[![Architecture](https://img.shields.io/badge/Architecture-Graph--RAG%20%2B%20Self--Reflective-orange.svg)](#features)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**OmniGraph-RAG** is a production-grade engine combining **Multimodal Graph-RAG** and a **Self-Reflective Agent** loop, natively exposed via **FastMCP** (Model Context Protocol). It bridges complex structured knowledge graphs, vector retrieval across modalities (text, vision), and autonomous evaluation loops to eliminate hallucinations in enterprise RAG workflows.

---

## 🌟 Key Features

* **Multimodal Knowledge Graphs:** Seamlessly construct and query hybrid indices merging structured entity-relation triples, dense vector embeddings, and multimodal assets.
* **Self-Reflective Agent Engine:** Dynamic retrieval routing, query decomposition, and automated grading loops (evaluating document relevance, grounding, and response accuracy).
* **FastMCP Native:** Built-in Model Context Protocol server exposing graph traversal, multimodal lookup, and reasoning tools directly to Claude Desktop, Cursor, or any MCP-compatible agent.
* **High-Performance Serialization:** Optimized graph and vector caching pipelines for sub-second agent retrieval cycles.

---

## 📁 Repository Structure

```text
omnigraph-rag/
├── data/                  # Graph storage, raw inputs, and indices
├── omnigraph-rag/         # Core library package
│   ├── agents/            # Self-reflection, planning & grading logic
│   ├── graph/             # Graph construction, Cypher/Graph builders
│   ├── multimodal/        # Vision & text embedding processors
│   └── server/            # FastMCP server implementation & tool wrappers
├── data.pkl               # Serialized graph cache / runtime state
├── version                # Package version metadata
└── README.md
