# lec-retrieval: Football Analytics Literature Search

A retrieval system benchmarked across five configurations: BM25, dense embeddings, hybrid fusion, and hybrid with cross-encoder reranking at two candidate budgets, on a corpus of 300 arXiv abstracts in football analytics and sports science.

---

## 1. Why I Chose This Assignment

Retrieval is one of those problems where the gap between "it works" and "it works well" is invisible until you measure it. You can ship BM25 in an afternoon and it will look fine in a demo, it will return papers about football when you ask about football. What you won't see without evaluation is that it silently fails on paraphrased queries, misses semantically related documents, and has no mechanism to distinguish a paper that happens to mention "injury" from one that is fundamentally about injury prediction.

I chose this assignment because it forces that measurement. Building the eval harness, writing the queries, choosing the metrics, tracking down the title-to-ID resolution edge cases, is where most of the learning happens. The five retrieval configurations are not just an exercise in API calls; they represent a genuine progression from sparse term matching to neural reranking, and the numbers tell a real story about the tradeoffs.

---

## 2. Corpus

**300 arXiv abstracts, spanning 1997–2026, in football analytics and sports science.**

The arXiv public API (`export.arxiv.org/api/query`) was used with a boolean query targeting papers where the title contains "football" or "soccer" combined with terms from analytics, machine learning, performance, and tracking. No API key is required.

Each document has five fields: `id` (arXiv ID), `title`, `abstract`, `authors`, and `year`.

arXiv was the right choice for several reasons:

- **Structured metadata.** Title, abstract, and authors are clean and consistently available, which matters when you are building a retrieval system that needs a ground-truth title-to-ID mapping for evaluation.
- **Domain specificity.** Football analytics sits at the intersection of computer vision, statistics, and sports science. arXiv has genuine coverage of all three.
- **Reproducibility.** The corpus can be reconstructed exactly by re-running `src/fetch_corpus.py`. There are no licencing restrictions, no login walls, and no rate limits that require an API key.

The 20 evaluation queries (`data/queries.json`) include 15 standard queries and 5 hard queries. Hard queries are deliberately paraphrased, using "penetrate defensive lines" instead of "line break detection", or "gaze tracking" instead of "visual exploratory behaviour", to stress-test semantic understanding beyond exact keyword overlap.

---

## 3. Retrieval Configurations and Design Decisions

### BM25 (`BM25Retriever`)

Uses `rank_bm25` (BM25Okapi variant). Each document is indexed as the concatenation of its title and abstract, tokenised by whitespace after lowercasing. No stemming or stopword removal, the corpus is clean enough that this does not hurt significantly, and it keeps the implementation transparent.

BM25 is the baseline. It is fast, requires no GPU, and has no startup cost. Its failure mode is well-understood: it cannot handle vocabulary mismatch. A query about "penetrating defensive lines" will not retrieve a paper titled "line break detection" without lexical overlap. Stemming and stopword removal were considered but omitted, the corpus is clean academic text where full terms carry meaning.

### Dense (`DenseRetriever`)

Uses `sentence-transformers` with `all-MiniLM-L6-v2`. All 300 documents are encoded at startup into a matrix of L2-normalised embeddings. At query time, the query is encoded and similarity is computed as a dot product, equivalent to cosine similarity on normalised vectors.

The model choice (`all-MiniLM-L6-v2`) is deliberate: it is small enough to run comfortably on CPU, encodes 300 documents in under 30 seconds, and has strong performance on semantic similarity tasks. A larger model like `all-mpnet-base-v2` would improve recall on hard queries at the cost of higher latency and startup time. `all-mpnet-base-v2` was considered but ruled out as it is 4x slower on CPU with marginal accuracy gain on a 300-document corpus.

### Hybrid (`HybridRetriever`)

Combines BM25 and Dense rankings using **Reciprocal Rank Fusion (RRF)**. Both retrievers score all 300 documents; their ranked lists are fused with the formula `1 / (k + rank)` where `k=60`, summed across the two sources. No learned weights are required. RRF is robust to score-scale differences between sparse and dense systems, which is why it is preferred over a weighted sum of raw scores.

The hybrid trades the ceiling of each individual system for consistent floor performance. Queries where BM25 fails (paraphrased) still get a strong dense signal, and queries where the dense model is uncertain still get lexical reinforcement. A weighted sum of raw BM25 and dense scores was considered but ruled out in favour of RRF, raw scores are not on the same scale and require tuning, whereas RRF works well out of the box.

### Hybrid + Reranker (`HybridRerankerRetriever`)

Takes the top N candidates from Hybrid, then reranks them using the cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2. Cross-encoders jointly encode the query and each candidate document, producing a relevance score that is fundamentally more expressive than the dot product similarity used in the dense bi-encoder stage.

The two-stage design is intentional: running a cross-encoder over all 300 documents at query time would be prohibitively slow. Running it over a small candidate set is tractable. Two candidate budgets were evaluated, top-10 and top-20, to measure the accuracy-latency tradeoff of the candidate budget directly. The reranker's job is not to rescue documents the Hybrid missed but to order the shortlist correctly.

---

## 4. Results

Evaluated on 20 queries. Recall@5 measures whether the correct document appears in the top 5 results. MRR (Mean Reciprocal Rank) measures how highly the correct document is ranked on average. p95 latency is the 95th-percentile query response time in milliseconds, measured on CPU.

| Retriever               | Recall@5 | MRR      | p95 Latency |
|-------------------------|----------|----------|-------------|
| BM25                    | 0.75     | 0.75     | 0.7 ms      |
| Dense                   | 0.95     | 0.90     | 13.9 ms     |
| Hybrid                  | 0.90     | 0.80     | 13.9 ms     |
| HybridReranker(top-10)  | 0.95     | 0.93     | 985.8 ms    |
| HybridReranker(top-20)  | 1.00     | 0.93     | 2120 ms     |

HybridReranker(top-10) is the recommended production configuration. It matches Dense on Recall@5 at 0.95, achieves the highest MRR among latency-compliant configs at 0.93, and stays just under the 1 second p95 constraint at 985.8ms. The top-20 variant achieves perfect recall but at 2120ms breaches the latency requirement, it is included to show the accuracy ceiling and demonstrate that the candidate budget is the binding constraint, not the reranker model itself.

**Latency constraint note.** HybridReranker(top-10) at 985.8ms satisfies a sub-1-second p95 budget while closing the MRR gap entirely relative to the top-20 variant. The Recall@5 cost of halving the candidate budget from 20 to 10 is 0.05, one query in twenty where the correct document was ranked 11th–20th by Hybrid and the reranker could not surface it. Dense alone recovers most of BM25's losses on paraphrased queries. The Hybrid's Recall@5 (0.90) sitting below Dense (0.95) is not a contradiction, RRF can demote a document that the dense model ranked first if BM25 gives it a poor rank, a known failure mode when the two signals actively disagree.

---

## 5. Where the Best Configuration Still Loses

The HybridReranker achieves perfect Recall@5 on this evaluation set, but the evaluation set was designed with a corpus of 300 documents, a controlled, closed-world setting where the correct answer is guaranteed to exist. In an open-domain setting with millions of documents, the first-stage retrieval budget of 20 candidates becomes a hard ceiling: if the Hybrid stage misses the relevant document outside the top 20, the reranker has no opportunity to surface it. The harder problem is multi-hop and compositional queries, a question like "which models best predict injury risk during high-load training periods and how do they compare to physiological baselines?" requires synthesising evidence across several documents rather than retrieving a single one, and no configuration here addresses that. The system also has no handling for temporal relevance: a 2005 paper and a 2024 paper on the same topic are treated identically, which is appropriate for some queries and wrong for others.

---

## 6. What I Would Do with Another Week

**Larger corpus.** 300 documents is enough to demonstrate retrieval mechanics but too small for the numbers to be statistically meaningful. A corpus of 5,000–10,000 documents would stress the first-stage retriever more realistically and make the reranker's candidate budget a genuine engineering constraint rather than a formality.

**FAISS for dense retrieval.** The current dense retriever computes exact dot products over a 300-document matrix, essentially a brute-force scan. With 10,000+ documents, replacing this with a FAISS IVF or HNSW index would cut dense retrieval latency from ~20 ms to ~2 ms with negligible accuracy loss.

**Larger reranker.** `ms-marco-MiniLM-L-6-v2` is the smallest model in the ms-marco cross-encoder family. `ms-marco-MiniLM-L-12-v2` or `ms-marco-electra-base` would improve MRR on hard queries, and with GPU inference the latency penalty shrinks to under 100 ms, making it viable for interactive use.

**Better query generation.** The 20 evaluation queries were written by hand with known ground-truth documents in mind. A more rigorous evaluation would generate queries from held-out document abstracts, ensuring that the query designer does not have unconscious knowledge of which documents are in the corpus and which are not.

**Learned hybrid weights.** RRF with `k=60` is a strong default but is not tuned to this corpus. Training a lightweight linear combination of BM25 and dense scores on a small labelled set could recover the cases where RRF's fixed formula actively hurts.

---

## 7. How to Run

### Setup

```bash
# Create virtual environment (must be on the Linux filesystem in WSL)
python3 -m venv ~/lec-venv
source ~/lec-venv/bin/activate
pip install -r requirements.txt
```

### Fetch the corpus

```bash
python src/fetch_corpus.py
# Fetches 300 arXiv abstracts → data/corpus.json
```

### Run evaluation

```bash
python src/eval.py
# Loads corpus + queries, initialises all 5 retrievers, prints results table
# Saves metrics → data/eval_results.json
```

### Reproduce everything

```bash
make run
```

This fetches the corpus and runs the full evaluation in one command.

### Query a specific retriever interactively

```python
import json, sys
sys.path.insert(0, "src")
from retrievers import HybridRerankerRetriever

corpus = json.load(open("data/corpus.json"))
retriever = HybridRerankerRetriever(corpus)
ids = retriever.search("expected goals explainability", k=5)
id_to_doc = {d["id"]: d for d in corpus}
for doc_id in ids:
    print(id_to_doc[doc_id]["title"])
```

### File layout

```
lec-retrieval/
├── data/
│   ├── corpus.json          # 300 arXiv abstracts
│   ├── queries.json         # 20 evaluation queries with ground truth
│   └── eval_results.json    # written by eval.py
├── src/
│   ├── fetch_corpus.py      # arXiv API fetcher
│   ├── retrievers.py        # BM25, Dense, Hybrid, HybridReranker
│   └── eval.py              # evaluation harness
├── Makefile
└── requirements.txt
```
