"""Post-hoc checks. Recount documents with a second implementation of the rule."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from math import lcm, log2
from statistics import mean

from corpus import OUT, digest
from measure import GROUPS, METHODS, dump, validate
from rules import rankings


def audit_one(row):
    bm, emb = row["bm"], row["emb"]
    gold = set(row["gold"])
    if len(emb) < 10 or not gold:
        raise ValueError("need a complete top ten and at least one positive")
    a = {d: r for r, d in enumerate(bm, 1)}
    b = {d: r for r, d in enumerate(emb, 1)}
    runs = rankings(bm, emb)
    # Independent of the fractional accumulator in rules.py. One common
    # denominator turns each rank into an integer weight. Check every ID
    # before looking at labels, even when the top ten have the same hits.
    depth = max(len(a), len(b))
    verified = []
    for k in (1, 60):
        scale = lcm(*range(k + 1, k + depth + 1))
        scores = {
            d: sum(scale // (k + t[d]) for t in (a, b) if d in t)
            for d in a.keys() | b.keys()
        }
        exact = sorted(scores, key=lambda d: (-scores[d], d))
        actual = runs[f"rrf{k}"]
        if actual != exact:
            rank = next(
                i for i, (x, y) in enumerate(zip_longest(actual, exact), 1) if x != y
            )
            raise AssertionError(f"RRF mismatch at {row['qid']}, k={k}, rank={rank}")
        verified.append(k)
    fused = runs["rrf60"]
    merged = list(dict.fromkeys(emb[:5] + fused))
    keep = merged[:10]
    if keep != runs["pin5"]:
        raise AssertionError("deduplication mismatch")
    protected = set(emb[:5]) | set(fused[:5])
    before, after = set(fused[:10]), set(keep)
    if not protected <= after or after - before != set(emb[:5]) - before:
        raise AssertionError("reserved slots are inconsistent")
    if len(before - after) != len(after - before):
        raise AssertionError("ten-slot budget changed")
    gain = bool(gold & after) and not bool(gold & before)
    loss = bool(gold & before) and not bool(gold & after)
    rank_e = next((b[d] for d in emb[:5] if d in gold), None)
    rank_f = next((i for i, d in enumerate(fused[:10], 1) if d in gold), None)
    if (gain and rank_e is None) or (loss and (rank_f < 6 or rank_e is not None)):
        raise AssertionError("a gained or lost query breaks the rank bound")
    cutoff_tie = None
    if (
        len(fused) > 10
        and bm
        and fused[9] == bm[0]
        and fused[10] == emb[0]
        and emb[0] in gold
        and a.get(fused[10]) is None
        and b.get(fused[9]) is None
    ):
        cutoff_tie = {
            "qid": row["qid"],
            "rank10": fused[9],
            "rank11": fused[10],
            "score": 1 / 61,
        }
    return {
        "qid": row["qid"],
        "tie": cutoff_tie,
        "protected": len(protected),
        "inserted": len(after - before),
        "gain": gain,
        "loss": loss,
        "prefix_rank": rank_e,
        "rrf_rank": rank_f,
        "orders_checked": len(verified),
    }


def audit_rows(rows):
    results = [audit_one(r) for r in rows]
    gained = Counter(r["prefix_rank"] for r in results if r["gain"])
    lost = Counter(r["rrf_rank"] for r in results if r["loss"])
    return {
        "questions": len(results),
        "gains": gained.total(),
        "losses": lost.total(),
        "first_place_ties_at_cutoff": [r["tie"] for r in results if r["tie"]],
        "gained_by_embedding_rank": dict(sorted(gained.items())),
        "lost_by_rrf_rank": dict(sorted(lost.items())),
        "slots_replaced": sum(r["inserted"] for r in results),
        "cases_with_new_docs": sum(r["inserted"] > 0 for r in results),
        "full_rrf_orders_checked": sum(r["orders_checked"] for r in results),
    }


def verify_metrics(rows, expected):
    """Calculate the same four metrics by iterating over the labels."""
    values = {m: [] for m in METHODS}
    for row in rows:
        gold = row["gold"]
        for m, ids in rankings(row["bm"], row["emb"]).items():
            labels = sorted(ids.index(doc) + 1 for doc in gold if doc in ids[:10])
            ideal = sum(1 / log2(i + 2) for i in range(min(10, len(gold))))
            values[m].append(
                [
                    int(bool(labels)),
                    len(labels) / len(gold),
                    1 / labels[0] if labels else 0,
                    sum(1 / log2(i + 1) for i in labels) / ideal,
                ]
            )
    for method, vals in values.items():
        for metric, col in zip(
            ("hit", "recall", "rr", "ndcg"), zip(*vals, strict=True), strict=True
        ):
            if abs(mean(col) - expected[method][metric]) > 5.01e-9:
                raise AssertionError((method, metric))


def check(dataset, folder=OUT):
    metrics = json.loads((folder / f"{dataset}-metrics.json").read_text())
    source = folder / f"{dataset}-rankings.jsonl"
    if metrics["source_sha256"] != digest(source):
        raise ValueError("wrong rankings")
    rows = list(map(json.loads, source.read_text().splitlines()))
    audit = {}
    for group, n in GROUPS[dataset].items():
        sample = [r for r in rows if r["group"] == group]
        validate(sample, group, n)
        stats = metrics["groups"][group]
        verify_metrics(sample, stats["metrics"])
        counts = audit_rows(sample)
        for key in ("gains", "losses"):
            if counts[key] != stats["comparisons"]["pin5-rrf60"][key]:
                raise AssertionError(key)
        audit[group] = counts
        print(group, counts)
    dump(folder / f"{dataset}-audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=GROUPS)
    selected = parser.parse_args().dataset
    for key in [selected] if selected else GROUPS:
        check(key)
