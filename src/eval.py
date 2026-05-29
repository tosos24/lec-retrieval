import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    HybridRerankerRetriever,
    HybridRerankerTop10Retriever,
)

CORPUS_PATH = Path(__file__).parent.parent / "data" / "corpus.json"
QUERIES_PATH = Path(__file__).parent.parent / "data" / "queries.json"
RESULTS_PATH = Path(__file__).parent.parent / "data" / "eval_results.json"


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def resolve_titles_to_ids(queries: list[dict], corpus: list[dict]) -> list[dict]:
    title_to_id = {_normalise(doc["title"]): doc["id"] for doc in corpus}
    resolved = []
    for item in queries:
        ids = []
        for title in item["relevant_doc_titles"]:
            doc_id = title_to_id.get(_normalise(title))
            if doc_id:
                ids.append(doc_id)
            else:
                print(f"  [WARN] '{item['id']}': title not found in corpus: {title!r}")
        resolved.append({**item, "relevant_ids": ids})
    return resolved


def recall_at_k(results: list[str], relevant_ids: list[str], k: int = 5) -> float:
    return float(any(rid in results[:k] for rid in relevant_ids))


def reciprocal_rank(results: list[str], relevant_ids: list[str]) -> float:
    for rank, doc_id in enumerate(results, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(retriever, queries: list[dict], k: int = 5) -> dict:
    recalls, rrs, latencies = [], [], []

    for item in queries:
        query = item["query"]
        relevant_ids = item["relevant_ids"]

        if not relevant_ids:
            continue

        t0 = time.perf_counter()
        results = retriever.search(query, k=k)
        latencies.append((time.perf_counter() - t0) * 1000)

        recalls.append(recall_at_k(results, relevant_ids, k))
        rrs.append(reciprocal_rank(results, relevant_ids))

    latencies_sorted = sorted(latencies)
    return {
        "recall@5": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(rrs)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies_sorted, 95)), 2),
        "n_queries": len(queries),
    }


def print_table(results: dict[str, dict]) -> None:
    col_w = 24
    num_w = 14
    headers = ["Retriever", "Recall@5", "MRR", "p95 Latency (ms)"]
    divider = "-" * (col_w + num_w * 3 + 3)

    print("\n" + divider)
    print(f"{'Retriever':<{col_w}}{'Recall@5':>{num_w}}{'MRR':>{num_w}}{'p95 Lat (ms)':>{num_w}}")
    print(divider)

    for name, metrics in results.items():
        print(
            f"{name:<{col_w}}"
            f"{metrics['recall@5']:>{num_w}.4f}"
            f"{metrics['mrr']:>{num_w}.4f}"
            f"{metrics['p95_latency_ms']:>{num_w}.1f}"
        )

    print(divider + "\n")


def main():
    corpus = json.loads(CORPUS_PATH.read_text())
    queries = json.loads(QUERIES_PATH.read_text())

    print(f"Corpus: {len(corpus)} documents")
    print(f"Queries: {len(queries)} queries")
    print("Resolving titles to IDs...")
    queries = resolve_titles_to_ids(queries, corpus)
    resolvable = sum(1 for q in queries if q["relevant_ids"])
    print(f"  {resolvable}/{len(queries)} queries have at least one resolvable document\n")

    retrievers = {
        "BM25": BM25Retriever(corpus),
        "Dense": DenseRetriever(corpus),
        "Hybrid": HybridRetriever(corpus),
        "HybridReranker": HybridRerankerRetriever(corpus),
        "HybridReranker(top-10)": HybridRerankerTop10Retriever(corpus),
    }

    all_results = {}
    for name, retriever in retrievers.items():
        print(f"Evaluating {name}...")
        all_results[name] = evaluate_retriever(retriever, queries)
        m = all_results[name]
        print(f"  Recall@5={m['recall@5']:.4f}  MRR={m['mrr']:.4f}  p95={m['p95_latency_ms']:.1f}ms")

    print_table(all_results)

    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))
    print(f"Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
