# Ask My Docs — AI-Powered Document Q&A System

A Hybrid Retrieval-Augmented Generation (RAG) system that enables natural-language question answering over custom document collections. Every generated answer is grounded in and traceable to a specific source chunk, ensuring verifiability and reducing hallucination.

## Overview

Ask My Docs addresses two common shortcomings of naive RAG implementations: incomplete retrieval and ungrounded generation. It combines sparse and dense retrieval methods with cross-encoder reranking to surface the most relevant context, then enforces structured, cited output at generation time. An automated evaluation pipeline continuously measures answer quality against a golden dataset.

## Key Features

- **Hybrid Retrieval** — Combines BM25 sparse retrieval with ChromaDB dense vector search (Gemini embeddings), merged via Reciprocal Rank Fusion for improved recall over either method alone.
- **Cross-Encoder Reranking** — Uses Cohere's reranking model to reduce 20 hybrid-retrieved candidates to the 5 most relevant chunks, improving precision and reducing noise passed to the generator.
- **Cited Answer Generation** — Generates responses with Gemini 2.5 Flash under Pydantic schema enforcement, ensuring every answer includes a verifiable citation back to its source chunk.
- **Automated Evaluation** — Uses the Ragas framework to measure faithfulness, answer relevancy, and context precision against a golden dataset, with configurable thresholds suitable for CI enforcement.

## Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangChain |
| Vector Store | ChromaDB |
| Sparse Retrieval | BM25 (rank-bm25) |
| Embeddings & Generation | Google Gemini |
| Reranking | Cohere |
| Output Validation | Pydantic |
| Web Framework | Flask |
| Evaluation | Ragas |
| Language | Python |

## Architecture

1. **Ingestion** — Documents are chunked and indexed into both a BM25 sparse index and a ChromaDB dense vector store.
2. **Retrieval** — A user query is run against both indexes; results are merged using Reciprocal Rank Fusion.
3. **Reranking** — The top 20 fused candidates are reranked by a Cohere cross-encoder, retaining the top 5.
4. **Generation** — Gemini 2.5 Flash generates a structured, cited answer from the reranked context, validated against a Pydantic schema.
5. **Evaluation** — Ragas scores generated answers against a golden dataset for faithfulness, relevancy, and context precision.

## Project Structure

```
ask-my-docs/
├── app.py                    # Flask API — Q&A endpoint
├── web.py                    # Web frontend entry point
├── ingest.py                 # Builds the hybrid BM25 + ChromaDB index
├── bm25_chunks.pkl           # Serialized BM25 sparse index
├── chroma_db/                # Persisted ChromaDB vector store
├── data/                     # Source documents (e.g. hr_policy.txt, tech_guide.txt)
├── templates/
│   └── index.html            # Web UI
├── eval/
│   ├── generate_testset.py   # Builds the golden evaluation dataset
│   ├── run_evaluation.py     # Runs the Ragas evaluation pipeline
│   └── golden_dataset.csv    # Golden Q&A dataset used for evaluation
└── requirements.txt          # Project dependencies
```

## Installation

**Prerequisites:** Python 3.12, API keys for Google Gemini and Cohere.

```bash
git clone https://github.com/abdulmalik812/ask-my-docs.git
cd ask-my-docs
pip install -r requirements.txt
```

Create a `.env` file in the project root with the required API credentials:

```
GOOGLE_API_KEY=your_gemini_api_key
COHERE_API_KEY=your_cohere_api_key
```

## Usage

**1. Build the index**

Place source documents in the `data/` directory, then run:

```bash
python ingest.py
```

This builds the hybrid BM25 and ChromaDB index used at query time.

**2. Start the application**

```bash
python app.py
```

Or launch the web interface:

```bash
python web.py
```

**3. Run the evaluation suite**

```bash
python eval/generate_testset.py
python eval/run_evaluation.py
```

This generates the golden dataset and evaluates system outputs on faithfulness, answer relevancy, and context precision.

## Design Rationale

Standard RAG pipelines often rely on a single retrieval method, which can miss relevant context, and generate free-form answers with no mechanism for verifying claims against source material. Ask My Docs was built to address both gaps directly: hybrid retrieval with reranking improves what gets surfaced, and schema-enforced citation generation makes every answer auditable rather than merely plausible. A built-in evaluation pipeline treats answer quality as a measurable, continuously monitored property of the system rather than an assumption.

## Author

**Abdul Malik**
B.Tech Computer Science and Engineering, Integral University, Lucknow
[GitHub](https://github.com/abdulmalik812)
