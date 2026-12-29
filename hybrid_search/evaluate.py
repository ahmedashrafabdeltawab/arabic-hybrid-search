"""Score every system on the same queries and write results/."""

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import metrics
from .data import load
from .retrievers import BM25Retriever, DenseRetriever, Reranker, hybrid
from .text import tokenize_arabic, tokenize_raw

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
POOL = 100  # candidates taken from each first-stage retriever
RERANK_DEPTH = 30  # fused candidates passed to the cross-encoder
WEIGHT_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]  # dense share in weighted RRF
METRICS = {
    "ndcg@10": metrics.ndcg_at_k,
    "mrr@10": metrics.mrr_at_k,
    "recall@10": metrics.recall_at_k,
}
COMPARISONS = [
    ("bm25_arabic", "bm25_raw"),
    ("dense", "bm25_arabic"),
    ("hybrid", "bm25_arabic"),
    ("hybrid", "dense"),
    ("hybrid_weighted", "dense"),
    ("dense_rerank", "dense"),
    ("hybrid_rerank", "hybrid"),
    ("hybrid_rerank", "dense_rerank"),
]


def cross_fitted_fusion(bm25, dense, ndcg) -> tuple[list[list[int]], list[float]]:
    """Weighted RRF whose weight is never chosen on the queries it is scored on.

    Even-numbered queries pick the weight for odd ones, and the other way round.
    `ndcg(query_index, ranking)` scores one ranking.
    """
    n = len(bm25)
    fused = {w: [hybrid(bm25[i], dense[i], w) for i in range(n)] for w in WEIGHT_GRID}
    chosen = [
        max(WEIGHT_GRID, key=lambda w: np.mean([ndcg(i, fused[w][i]) for i in range(fold, n, 2)]))
        for fold in (0, 1)
    ]
    return [fused[chosen[1 - i % 2]][i] for i in range(n)], chosen


def run() -> dict:
    import torch  # only needed here, for the reranker and the hardware report

    data = load()
    raw = BM25Retriever(data.texts, tokenize_raw)
    arabic = BM25Retriever(data.texts, tokenize_arabic)
    dense = DenseRetriever(data.texts)
    reranker = Reranker(data.texts)
    for warmup in data.queries[:3]:
        reranker.rerank(warmup, dense.search(warmup, 10))

    rankings: dict[str, list[list[int]]] = {}
    latency: dict[str, list[float]] = {}

    def record(name, started, ranking, earlier=0.0):
        elapsed = earlier + (time.perf_counter() - started) * 1000
        rankings.setdefault(name, []).append(ranking)
        latency.setdefault(name, []).append(elapsed)
        return ranking, elapsed

    for n, query in enumerate(data.queries, start=1):
        record("bm25_raw", time.perf_counter(), raw.search(query, POOL))
        start = time.perf_counter()
        lexical, t_lexical = record("bm25_arabic", start, arabic.search(query, POOL))
        start = time.perf_counter()
        semantic, t_dense = record("dense", start, dense.search(query, POOL))
        start = time.perf_counter()
        fused, t_hybrid = record("hybrid", start, hybrid(lexical, semantic), t_lexical + t_dense)
        start = time.perf_counter()
        record("dense_rerank", start, reranker.rerank(query, semantic[:RERANK_DEPTH]), t_dense)
        start = time.perf_counter()
        record("hybrid_rerank", start, reranker.rerank(query, fused[:RERANK_DEPTH]), t_hybrid)
        if n % 100 == 0:
            print(f"{n}/{len(data.queries)} queries", flush=True)

    def ndcg(i, ranking):
        ids = [data.doc_ids[j] for j in ranking[:10]]
        return metrics.ndcg_at_k(ids, data.qrels[data.query_ids[i]])

    rankings["hybrid_weighted"], weights = cross_fitted_fusion(
        rankings["bm25_arabic"], rankings["dense"], ndcg
    )
    latency["hybrid_weighted"] = latency["hybrid"]

    per_query = {
        system: {
            name: [
                metric([data.doc_ids[i] for i in ranking], data.qrels[query_id])
                for ranking, query_id in zip(ranked, data.query_ids, strict=True)
            ]
            for name, metric in METRICS.items()
        }
        for system, ranked in rankings.items()
    }
    report = {
        "setup": {
            "passages": len(data.texts),
            "queries": len(data.queries),
            "pool": POOL,
            "rerank_depth": RERANK_DEPTH,
            "weighted_rrf_dense_share_per_fold": weights,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "systems": {
            system: {
                **{
                    name: {"mean": float(np.mean(v)), "ci95": metrics.bootstrap_ci(v)}
                    for name, v in scores.items()
                },
                "latency_ms_p50": float(np.percentile(latency[system], 50)),
                "latency_ms_p95": float(np.percentile(latency[system], 95)),
            }
            for system, scores in per_query.items()
        },
        "paired_ndcg@10_difference": [
            {
                "system": a,
                "versus": b,
                "mean": float(np.mean(diff)),
                "ci95": metrics.bootstrap_ci(diff),
            }
            for a, b in COMPARISONS
            for diff in [np.subtract(per_query[a]["ndcg@10"], per_query[b]["ndcg@10"])]
        ],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(RESULTS_DIR / "per_query.jsonl", "w", encoding="utf-8") as file:
        for i, query_id in enumerate(data.query_ids):
            scores = {s: round(per_query[s]["ndcg@10"][i], 4) for s in per_query}
            row = {"id": query_id, "query": data.queries[i], "ndcg@10": scores}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report


def print_report(report: dict) -> None:
    print(f"\n{'system':<17}{'nDCG@10':>9}{'95% CI':>17}{'MRR@10':>9}{'R@10':>8}{'p50 ms':>9}")
    for name, s in report["systems"].items():
        low, high = s["ndcg@10"]["ci95"]
        print(
            f"{name:<17}{s['ndcg@10']['mean']:>9.3f}{f'[{low:.3f}, {high:.3f}]':>17}"
            f"{s['mrr@10']['mean']:>9.3f}{s['recall@10']['mean']:>8.3f}"
            f"{s['latency_ms_p50']:>9.1f}"
        )
    print("\nPaired nDCG@10 differences (95% CI)")
    for d in report["paired_ndcg@10_difference"]:
        low, high = d["ci95"]
        print(f"  {d['system']} - {d['versus']}: {d['mean']:+.3f} [{low:+.3f}, {high:+.3f}]")
