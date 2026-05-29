import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CORPUS_PATH = Path(__file__).parent.parent / "data" / "corpus.json"


def _load_corpus(path: Path = CORPUS_PATH) -> list[dict]:
    return json.loads(path.read_text())


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25Retriever:
    def __init__(self, corpus: list[dict] | None = None):
        docs = corpus or _load_corpus()
        self._ids = [d["id"] for d in docs]
        tokens = [_tokenize(d["title"] + " " + d["abstract"]) for d in docs]
        self._bm25 = BM25Okapi(tokens)

    def search(self, query: str, k: int = 5) -> list[str]:
        scores = self._bm25.get_scores(_tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [self._ids[i] for i in top]


class DenseRetriever:
    def __init__(self, corpus: list[dict] | None = None, model_name: str = "all-MiniLM-L6-v2"):
        docs = corpus or _load_corpus()
        self._ids = [d["id"] for d in docs]
        self._model = SentenceTransformer(model_name)
        texts = [d["title"] + " " + d["abstract"] for d in docs]
        self._embeddings = self._model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    def search(self, query: str, k: int = 5) -> list[str]:
        q_emb = self._model.encode([query], normalize_embeddings=True)
        scores = (self._embeddings @ q_emb.T).squeeze()
        top = np.argsort(scores)[::-1][:k]
        return [self._ids[i] for i in top]


class HybridRetriever:
    def __init__(self, corpus: list[dict] | None = None):
        docs = corpus or _load_corpus()
        self._ids = [d["id"] for d in docs]
        self._bm25 = BM25Retriever(docs)
        self._dense = DenseRetriever(docs)

    def _rrf(self, rankings: list[list[str]], k: int = 60) -> list[str]:
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores, key=lambda x: scores[x], reverse=True)

    def search(self, query: str, k: int = 5) -> list[str]:
        n = len(self._ids)
        bm25_ranking = self._bm25.search(query, k=n)
        dense_ranking = self._dense.search(query, k=n)
        fused = self._rrf([bm25_ranking, dense_ranking])
        return fused[:k]


class HybridRerankerRetriever:
    def __init__(self, corpus: list[dict] | None = None, candidate_k: int = 20):
        docs = corpus or _load_corpus()
        self._docs_by_id = {d["id"]: d for d in docs}
        self._hybrid = HybridRetriever(docs)
        self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._candidate_k = candidate_k

    def search(self, query: str, k: int = 5) -> list[str]:
        candidates = self._hybrid.search(query, k=self._candidate_k)
        pairs = [
            [query, self._docs_by_id[doc_id]["title"] + " " + self._docs_by_id[doc_id]["abstract"]]
            for doc_id in candidates
        ]
        ce_scores = self._cross_encoder.predict(pairs)
        ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:k]]


class HybridRerankerTop10Retriever(HybridRerankerRetriever):
    def __init__(self, corpus: list[dict] | None = None):
        super().__init__(corpus, candidate_k=10)


def measure_latency(retriever, queries: list[str], k: int = 5) -> dict:
    """Returns mean and p95 latency in milliseconds over the given queries."""
    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        retriever.search(q, k=k)
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    return {
        "mean_ms": float(np.mean(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "n": len(latencies),
    }
