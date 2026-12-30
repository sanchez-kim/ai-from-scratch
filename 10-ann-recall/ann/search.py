"""Exact nearest-neighbour search, recall@k, and random-hyperplane LSH."""
from collections import defaultdict

import numpy as np


def top_k_naive(corpus, query, k):
    """Plain Python: score every vector against the query, keep the k best."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    scores = []
    for i, vec in enumerate(corpus):
        scores.append((sum(a * b for a, b in zip(vec, query, strict=True)), i))
    # Highest score first; on a tie, the lower index wins, so results are stable.
    scores.sort(key=lambda s: (-s[0], s[1]))
    return [i for _, i in scores[:k]]


def top_k_exact(corpus, queries, k, block=200):
    """The same search with numpy: one matrix product per block of queries."""
    if k < 0 or block <= 0:
        raise ValueError("k must be nonnegative and block must be positive")
    k = min(k, len(corpus))
    out = np.empty((len(queries), k), dtype=np.int64)
    if k == 0:
        return out
    for start in range(0, len(queries), block):
        scores = queries[start:start + block] @ corpus.T
        if k == len(corpus):
            out[start:start + block] = np.argsort(-scores, axis=1, kind="stable")
            continue
        # Partition at the first excluded score so a tie across k is detectable.
        partition = np.argpartition(-scores, k, axis=1)
        part = partition[:, :k]
        best = np.take_along_axis(scores, part, axis=1)
        order = np.lexsort((part, -best), axis=1)
        ranked = np.take_along_axis(part, order, axis=1)
        excluded = scores[np.arange(len(scores)), partition[:, k]]
        for i in np.flatnonzero(best.min(axis=1) == excluded):
            ranked[i] = np.argsort(-scores[i], kind="stable")[:k]
        out[start:start + block] = ranked
    return out


def recall_at_k(found, truth, k):
    """Share of the true top-k that the search returned, averaged over queries."""
    if k <= 0:
        raise ValueError("recall needs a positive k")
    per_query = []
    for f, t in zip(found, truth, strict=True):
        expected = set(t[:k])
        if len(expected) != k:
            raise ValueError("each reference top-k must contain k distinct ids")
        per_query.append(len(set(f[:k]) & expected) / k)
    if not per_query:
        raise ValueError("recall needs at least one query")
    return sum(per_query) / len(per_query)


class HyperplaneLSH:
    """Random-hyperplane LSH: vectors on the same side of every plane share a bucket.

    One table with b planes gives each vector a b-bit key. Close vectors tend to
    get the same key. Several tables with different planes give a near vector
    several chances to land in the query's bucket. The final ranking is exact,
    over the union of the buckets the query falls into.
    """

    def __init__(self, dim, n_tables, n_bits, seed=0):
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((n_tables * n_bits, dim)).astype(np.float32)
        self.n_tables, self.n_bits = n_tables, n_bits
        # Bit 63 is the sign bit of int64. Use Python integers for wide
        # keys so distinct buckets never collapse when a high bit is set.
        dtype = np.int64 if n_bits < 64 else object
        self.powers = 1 << np.arange(n_bits, dtype=dtype)

    def keys(self, x):
        """(n, dim) vectors -> (n_tables, n) integer bucket keys."""
        bits = (x @ self.planes.T > 0).reshape(len(x), self.n_tables, self.n_bits)
        return (bits @ self.powers).T

    def add(self, corpus):
        """Index this corpus, replacing any previous corpus and buckets."""
        tables = [defaultdict(list) for _ in range(self.n_tables)]
        for table, row in zip(tables, self.keys(corpus)):
            for i, key in enumerate(row.tolist()):
                table[key].append(i)
        self.corpus, self.tables = corpus, tables

    def search(self, query, k):
        """Returns (top-k ids, number of vectors scored)."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        cand = set()
        for table, key in zip(self.tables, self.keys(query[None, :])[:, 0].tolist()):
            cand.update(table.get(key, ()))
        cand = np.fromiter(sorted(cand), dtype=np.int64)
        if len(cand) == 0:
            return [], 0
        best = top_k_exact(self.corpus[cand], query[None, :], min(k, len(cand)))[0]
        return cand[best].tolist(), len(cand)
