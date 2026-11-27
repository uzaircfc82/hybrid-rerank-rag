"""
Entry point for Advanced Hybrid RAG (BM25 + FAISS + RRF + Cross-Encoder Reranking).
Run:
    python main.py          # Runs demo queries + interactive Q&A
    python main.py --demo   # Runs predefined demonstration queries only
"""

import argparse
import os
from rag_pipeline import HybridRerankRAG


DEMO_QUERIES = [
    "Which room is the AI & Data Science Lab in, and what GPU cards does it have?",
    "How does Advanced RAG improve over Naive RAG using BM25 and Cross-Encoder?",
    "What is the plagiarism threshold and late submission penalty for MS coursework?",
]


def print_result(result: dict) -> None:
    print("\n" + "=" * 80)
    print(f"QUERY: {result['query']}")
    print(f"GENERATION MODE: {result['mode']}")
    print("-" * 80)
    print("TOP RERANKED CHUNKS (Hybrid BM25 + FAISS -> RRF -> Cross-Encoder):")
    for rank, item in enumerate(result["reranked"], start=1):
        chunk = item["chunk"]
        preview = chunk.text.replace("\n", " ")[:150]
        print(
            f"  [{rank}] {chunk.source} (Chunk #{chunk.chunk_id}) | "
            f"BM25 Rank: {item['bm25_rank']} | Dense Rank: {item['dense_rank']} | "
            f"RRF: {item['rrf_score']:.4f} | Rerank Score: {item['rerank_score']:.4f}"
        )
        print(f"      Preview: {preview}...")
    print("-" * 80)
    print("GENERATED ANSWER:")
    print(result["answer"])
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Advanced Hybrid RAG with Cross-Encoder Reranking")
    parser.add_argument("--data-dir", default="data", help="Path to text documents folder")
    parser.add_argument("--candidates", type=int, default=8, help="Candidates pulled from BM25 & FAISS")
    parser.add_argument("--top-k", type=int, default=3, help="Final top chunks after reranking")
    parser.add_argument("--demo", action="store_true", help="Run demo queries and exit")
    args = parser.parse_args()

    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.data_dir)
    rag = HybridRerankRAG(max_chunk_chars=550)
    rag.load_and_chunk_documents(data_path)
    rag.build_indexes()

    print("\n>>> Running Demonstration Queries...")
    for q in DEMO_QUERIES:
        res = rag.generate(q, candidate_k=args.candidates, final_top_k=args.top_k)
        print_result(res)

    if args.demo:
        return

    print("\n>>> Interactive Mode (type 'exit' to quit)")
    while True:
        user_query = input("\nAsk a question: ").strip()
        if user_query.lower() in {"exit", "quit", "q"}:
            print("Exiting Hybrid Rerank RAG. Goodbye!")
            break
        if not user_query:
            continue
        res = rag.generate(user_query, candidate_k=args.candidates, final_top_k=args.top_k)
        print_result(res)


if __name__ == "__main__":
    main()
