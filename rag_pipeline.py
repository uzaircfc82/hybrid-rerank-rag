"""
Advanced Hybrid RAG Pipeline with Reciprocal Rank Fusion (RRF) & Cross-Encoder Reranking
----------------------------------------------------------------------------------------
Architecture:
1. Load documents and apply Structure-Aware / Paragraph-Based Chunking.
2. Dual Indexing:
   - Sparse Lexical Index: BM25Okapi (catches exact terms, acronyms, room numbers, codes).
   - Dense Semantic Index: FAISS IndexFlatIP with all-MiniLM-L6-v2 (catches conceptual meaning).
3. Hybrid Retrieval:
   - Query both BM25 and FAISS independently to retrieve candidate pools.
   - Fuse rankings using Reciprocal Rank Fusion (RRF): score = sum(1 / (k + rank)).
4. Post-Retrieval Reranking:
   - Score top fused candidates jointly with a Cross-Encoder (ms-marco-MiniLM-L-6-v2).
   - Keep only the highest-relevance Top-K chunks for the LLM.
5. Grounded Generation via Gemini API (with automatic offline fallback).
"""

import os
import re
import glob
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Chunk:
    chunk_id: int
    source: str
    text: str


class HybridRerankRAG:
    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_chunk_chars: int = 550,
    ):
        self.max_chunk_chars = max_chunk_chars
        print(f"[Init] Loading bi-encoder embedding model: {embedding_model_name}...")
        self.embedder = SentenceTransformer(embedding_model_name)
        print(f"[Init] Loading cross-encoder reranker: {reranker_model_name}...")
        self.reranker = CrossEncoder(reranker_model_name)

        self.chunks: List[Chunk] = []
        self.faiss_index = None
        self.bm25_index = None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    # ------------------------------------------------------------------
    # STEP 1 & 2: Structure-Aware Paragraph Chunking
    # ------------------------------------------------------------------
    def load_and_chunk_documents(self, data_dir: str) -> List[Chunk]:
        file_paths = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
        if not file_paths:
            raise FileNotFoundError(f"No .txt files found in directory: {data_dir}")

        chunks: List[Chunk] = []
        chunk_id = 0

        for path in file_paths:
            filename = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                raw_text = f.read().strip()

            # Split on blank lines (paragraphs / sections) and pack cleanly up to max_chunk_chars
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
            buffer = ""
            for para in paragraphs:
                if buffer and len(buffer) + len(para) + 2 > self.max_chunk_chars:
                    chunks.append(Chunk(chunk_id=chunk_id, source=filename, text=buffer))
                    chunk_id += 1
                    buffer = para
                else:
                    buffer = f"{buffer}\n\n{para}".strip() if buffer else para

            if buffer:
                chunks.append(Chunk(chunk_id=chunk_id, source=filename, text=buffer))
                chunk_id += 1

        self.chunks = chunks
        print(f"[Processing] Loaded {len(file_paths)} documents -> created {len(chunks)} paragraph-aware chunks.")
        return chunks

    # ------------------------------------------------------------------
    # STEP 3: Dual Indexing (Sparse BM25 + Dense FAISS)
    # ------------------------------------------------------------------
    def build_indexes(self) -> None:
        if not self.chunks:
            raise ValueError("No chunks available. Run load_and_chunk_documents() first.")

        texts = [c.text for c in self.chunks]

        # 3a. Sparse BM25 Index
        tokenized_corpus = [self._tokenize(t) for t in texts]
        self.bm25_index = BM25Okapi(tokenized_corpus)

        # 3b. Dense FAISS Index
        embeddings = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype("float32")
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)

        print(f"[Indexing] Built Dual Index: BM25 ({len(tokenized_corpus)} docs) + FAISS ({self.faiss_index.ntotal} vectors, dim={dim}).")

    # ------------------------------------------------------------------
    # STEP 4: Hybrid Retrieval (BM25 + FAISS) + RRF + Cross-Encoder Rerank
    # ------------------------------------------------------------------
    def retrieve_and_rerank(
        self,
        query: str,
        candidate_k: int = 8,
        final_top_k: int = 3,
        rrf_k: int = 60,
    ) -> List[Dict]:
        if self.faiss_index is None or self.bm25_index is None:
            raise ValueError("Indexes not built. Run build_indexes() first.")

        num_chunks = len(self.chunks)
        k_search = min(candidate_k, num_chunks)

        # 4a. Dense Retrieval (FAISS)
        q_vec = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_vec)
        dense_scores, dense_indices = self.faiss_index.search(q_vec, k_search)
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_indices[0], start=1) if idx != -1}

        # 4b. Sparse Retrieval (BM25)
        q_tokens = self._tokenize(query)
        bm25_scores = self.bm25_index.get_scores(q_tokens)
        bm25_sorted_idx = np.argsort(bm25_scores)[::-1][:k_search]
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_sorted_idx, start=1) if bm25_scores[idx] > 0}

        # 4c. Reciprocal Rank Fusion (RRF)
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        rrf_scores: Dict[int, float] = {}
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[cid])
            rrf_scores[cid] = score

        fused_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:k_search]

        # 4d. Cross-Encoder Reranking
        pairs = [(query, self.chunks[cid].text) for cid in fused_ids]
        rerank_scores = self.reranker.predict(pairs)

        ranked_results = []
        for cid, rerank_score in zip(fused_ids, rerank_scores):
            ranked_results.append({
                "chunk": self.chunks[cid],
                "dense_rank": dense_ranks.get(cid, None),
                "bm25_rank": bm25_ranks.get(cid, None),
                "rrf_score": rrf_scores[cid],
                "rerank_score": float(rerank_score),
            })

        ranked_results.sort(key=lambda item: item["rerank_score"], reverse=True)
        return ranked_results[:final_top_k]

    # ------------------------------------------------------------------
    # STEP 5: Prompt Augmentation & Response Generation
    # ------------------------------------------------------------------
    def build_prompt(self, query: str, reranked: List[Dict]) -> str:
        context_blocks = []
        for rank, item in enumerate(reranked, start=1):
            chunk = item["chunk"]
            context_blocks.append(
                f"[Source {rank}: {chunk.source} | Rerank Score: {item['rerank_score']:.4f}]\n{chunk.text}"
            )
        context_str = "\n\n".join(context_blocks)

        return (
            "You are a precise technical assistant. Answer the question strictly based on the "
            "reranked context below. Mention the source file(s) used. If the context does not "
            "contain the answer, say so honestly.\n\n"
            f"### Reranked Context:\n{context_str}\n\n"
            f"### Question:\n{query}\n\n"
            "### Answer:"
        )

    def generate(self, query: str, candidate_k: int = 8, final_top_k: int = 3) -> Dict:
        reranked = self.retrieve_and_rerank(query, candidate_k=candidate_k, final_top_k=final_top_k)
        prompt = self.build_prompt(query, reranked)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                answer = response.text.strip()
                mode = "Gemini LLM (gemini-2.5-flash)"
            except Exception as e:
                answer = self._offline_fallback(reranked, error=str(e))
                mode = "Offline Extractive Fallback (API Error)"
        else:
            answer = self._offline_fallback(reranked)
            mode = "Offline Extractive Fallback (No API Key)"

        return {
            "query": query,
            "mode": mode,
            "reranked": reranked,
            "prompt": prompt,
            "answer": answer,
        }

    @staticmethod
    def _offline_fallback(reranked: List[Dict], error: str = "") -> str:
        note = f" (LLM fallback reason: {error})" if error else ""
        lines = [f"[Extractive Grounded Response{note}] Synthesized from top reranked passages:"]
        for rank, item in enumerate(reranked, start=1):
            chunk = item["chunk"]
            snippet = chunk.text.replace("\n", " ")
            lines.append(
                f"  {rank}. ({chunk.source}, rerank={item['rerank_score']:.3f}, "
                f"RRF={item['rrf_score']:.4f}): {snippet}"
            )
        return "\n".join(lines)
