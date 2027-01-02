"""Two input rankings, one ten-result budget. IDs are numeric. No model imports."""

from collections import Counter
from fractions import Fraction
from math import log2


def scored_rrf(bm, embedding, k=60):
    """Rank by exact votes. Return (document, score) pairs in display order."""
    k = Fraction(k)
    scores = {}
    for ranking in (bm, embedding):
        if len(set(ranking)) != len(ranking):
            raise ValueError("a document cannot vote twice from one list")
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    order = sorted(scores, key=lambda doc: (-scores[doc], doc))
    return [(doc, scores[doc]) for doc in order]


def rrf(bm, embedding, k=60):
    return [doc for doc, _ in scored_rrf(bm, embedding, k)]


def pin_five(embedding, fused):
    """Reserve ranks 1 to 5, then scan the original fused order once."""
    result = list(embedding[:5])
    for doc in fused:
        if len(result) == 10:
            break
        if doc not in result:
            result.append(doc)
    return result


def rankings(bm, embedding):
    fused = rrf(bm, embedding)
    return {
        "bm25": bm,
        "embedding": embedding,
        "rrf60": fused,
        "rrf1": rrf(bm, embedding, 1),
        "pin5": pin_five(embedding, fused),
    }


def measure(ranking, labels):
    """Binary relevance. Unjudged documents receive no credit."""
    gold = set(labels)
    if not gold or len(gold) != len(labels) or len(set(ranking)) != len(ranking):
        raise ValueError("need unique IDs and at least one labeled result")
    ranks = [r for r, doc in enumerate(ranking[:10], 1) if doc in gold]
    dcg = sum(1 / log2(1 + r) for r in ranks)
    best = sum(1 / log2(1 + r) for r in range(1, min(len(gold), 10) + 1))
    return {
        "hit": int(bool(ranks)),
        "recall": len(ranks) / len(gold),
        "rr": 1 / ranks[0] if ranks else 0,
        "ndcg": dcg / best,
    }


def compare(before, after):
    """Count paired changes with the question as the unit."""
    counts = Counter(zip(before, after, strict=True))
    return {
        "kept": counts[1, 1],
        "losses": counts[1, 0],
        "gains": counts[0, 1],
        "neither": counts[0, 0],
    }


def trace_first(bm, embedding, labels):
    """Only track a labeled number one that fell out. Other positives may survive."""
    doc = embedding[0]
    fused = rrf(bm, embedding)
    if doc not in labels or doc in fused[:10]:
        return None
    return {
        "doc": doc,
        "rrf_rank": fused.index(doc) + 1,
        "bm_rank": bm.index(doc) + 1 if doc in bm else None,
        "both_in_ten": len(set(fused[:10]) & set(bm) & set(embedding)),
        "lost_hit": not bool(set(fused[:10]) & set(labels)),
    }
