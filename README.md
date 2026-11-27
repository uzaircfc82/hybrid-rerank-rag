# Advanced Hybrid RAG with RRF & Cross-Encoder Reranking

## Overview
This repository implements an **Advanced Hybrid Retrieval-Augmented Generation (Hybrid RAG)** pipeline in Python. Unlike Naive RAG (which relies solely on dense vector similarity), this system combines **Sparse Keyword Retrieval (BM25)** and **Dense Semantic Retrieval (FAISS)** using **Reciprocal Rank Fusion (RRF)**, followed by **Cross-Encoder Reranking** to maximize retrieval precision.

## Architecture
```
[Raw .txt Documents]
        │
        ▼
[Paragraph-Aware Chunking (preserves section boundaries)]
        │
   ┌────┴─────────────────────────┐
   ▼                              ▼
[BM25 Sparse Index]      [FAISS Dense Vector Index]
(Exact terms/codes)      (all-MiniLM-L6-v2 semantics)
   │                              │
   └────┬─────────────────────────┘
        ▼
[Reciprocal Rank Fusion (RRF)]
        │
        ▼
[Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)]
        │
        ▼
[Top-K Reranked Context + LLM Generation (Gemini API / Offline Fallback)]
```

## Why Hybrid RAG + Reranking?
1. **Fixes Exact-Match Blindspots:** BM25 excels at exact identifiers like `Room 402`, `RTX 4090`, `ITU-Secure`, or `ROC-AUC`, which dense embeddings sometimes miss.
2. **Fixes Vocabulary Mismatch:** FAISS dense vectors capture conceptual intent even when exact keywords differ.
3. **Reciprocal Rank Fusion (RRF):** Merges rankings from both retrievers without needing manual score normalization (`score = sum(1 / (60 + rank))`).
4. **Cross-Encoder Reranking:** Jointly reads the query and each candidate chunk to filter out false positives before sending context to the LLM.

## Project Structure
```
repo2_hybrid_rerank_rag/
├── data/
│   ├── 01_rag_fundamentals.txt
│   ├── 02_rag_architectures.txt
│   ├── 03_university_academic_policy.txt
│   ├── 04_machine_learning_evaluation.txt
│   └── 05_campus_it_and_lab_guide.txt
├── rag_pipeline.py       # Core HybridRerankRAG class
├── main.py               # Demo & interactive CLI runner
├── requirements.txt      # Python dependencies
├── .env.example          # Optional API key template
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-2-url>
cd repo2_hybrid_rerank_rag
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS / Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Configure Gemini API Key
Copy `.env.example` to `.env` and add your free Google Gemini API key:
```bash
cp .env.example .env
```
Inside `.env`:
```env
GEMINI_API_KEY=your_api_key_here
```
*(Note: If left blank, the pipeline automatically falls back to Offline Extractive Mode so you can test indexing, hybrid fusion, and reranking scores without any API key.)*

## Execution Steps
Run the predefined demonstration queries and interactive Q&A:
```bash
python main.py
```

Or run only the demonstration queries:
```bash
python main.py --demo --candidates 8 --top-k 3
```

## Dependencies
- `sentence-transformers`: Bi-encoder embeddings (`all-MiniLM-L6-v2`) & Cross-Encoder reranker (`ms-marco-MiniLM-L-6-v2`)
- `faiss-cpu`: Dense vector similarity index
- `rank-bm25`: Sparse lexical BM25 retrieval
- `numpy`: Numerical ranking & array utilities
- `python-dotenv`: Environment variable management
- `google-genai`: Optional Gemini LLM generation
