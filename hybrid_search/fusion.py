"""Reciprocal Rank Fusion (Cormack et al., 2009), with optional weights."""


def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> list[int]:
    """Merge rankings using ranks only, so BM25 and cosine scores need no rescaling."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))
