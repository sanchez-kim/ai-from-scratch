"""Replay the published ID lists with no encoder, raw documents or network."""

import argparse
import json
from collections import Counter
from itertools import chain

import numpy as np
from corpus import OUT, digest
from rules import compare, measure, rankings, trace_first

SEED = 20261226
REPEATS = 20_000
METHODS = ("bm25", "embedding", "rrf60", "pin5", "rrf1")
METRICS = ("hit", "recall", "rr", "ndcg")
PAIRS = (
    ("pin5", "rrf60"),
    ("pin5", "embedding"),
    ("rrf60", "embedding"),
    ("pin5", "rrf1"),
)
GROUPS = {"wiki": {"lexical": 500, "paraphrase": 500}, "fiqa": {"fiqa": 648}}


def validate(rows, group, n):
    if len(rows) != n or len({r["qid"] for r in rows}) != n:
        raise ValueError("wrong number of queries or duplicate IDs")
    for r in rows:
        if (
            r["group"] != group
            or not r["gold"]
            or len(r["emb"]) != 100
            or len(r["bm"]) > 100
        ):
            raise ValueError("unexpected group, empty labels or wrong candidate depth")
        if any(len(r[key]) != len(set(r[key])) for key in ("bm", "emb", "gold")):
            raise ValueError("duplicate document ID")


def paired_interval(differences, samples=REPEATS):
    """Sample question indices together, preserving all method and metric pairs."""
    arr = np.asarray(differences, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(SEED)
    batches = []
    for start in range(0, samples, 256):
        batch = min(256, samples - start)
        indices = rng.integers(0, n, (batch, n))
        freq = np.bincount(
            (indices + n * np.arange(batch)[:, None]).ravel(), minlength=batch * n
        ).reshape(batch, n)
        batches.append((freq @ arr) / n)
    ci = np.quantile(np.concatenate(batches), [0.025, 0.975], axis=0)
    return ci.round(8).T.tolist()


def example(row, runs):
    def detail(d):
        def pos(out):
            return out.index(d) + 1 if d in out else None

        return dict(
            doc=d,
            labeled=d in row["gold"],
            **{n: pos(runs[n]) for n in ("bm25", "embedding", "rrf60", "pin5")},
        )

    docs = dict.fromkeys(
        chain(row["gold"], runs["rrf60"][:10], runs["pin5"], runs["embedding"][:10])
    )
    return {
        "qid": row["qid"],
        "gold": row["gold"],
        "documents": [detail(d) for d in docs],
    }


def summarize(records, samples=REPEATS):
    rows, examples, first_lost = [], {}, []
    stats = {method: [] for method in METHODS}
    for row in sorted(records, key=lambda r: r["qid"]):
        bm, emb, labels = row["bm"], row["emb"], row["gold"]
        runs = rankings(bm, emb)
        trace = trace_first(bm, emb, labels)
        if trace:
            first_lost.append(trace)
        by_method = {}
        for m in METHODS:
            scores = measure(runs[m], labels)
            stats[m].append([scores[k] for k in METRICS])
            by_method[m] = [r for r, i in enumerate(runs[m][:10], 1) if i in labels]
        old, new = bool(by_method["rrf60"]), bool(by_method["pin5"])
        if old != new:
            kind = "gain" if new else "loss"
            if kind not in examples:
                examples[kind] = example(row, runs)
        if (
            trace
            and trace["both_in_ten"] == 10
            and trace["bm_rank"] is None
            and "first_drop" not in examples
        ):
            examples["first_drop"] = example(row, runs)
        rows.append(
            {
                "qid": row["qid"],
                "labeled": len(labels),
                "ranks": by_method,
                "first_drop": trace,
                "inserted": len(set(emb[:5]) - set(runs["rrf60"][:10])),
            }
        )

    x = {m: np.asarray(y) for m, y in stats.items()}
    metrics = {
        m: {
            "hits": int(a[:, 0].sum()),
            **dict(zip(METRICS, a.mean(axis=0).round(8).tolist())),
        }
        for m, a in x.items()
    }
    differences = np.column_stack([x[a] - x[b] for a, b in PAIRS])
    intervals = paired_interval(differences, samples)
    comparisons = {}
    for i, (new, old) in enumerate(PAIRS):
        transitions = compare(x[old][:, 0], x[new][:, 0])
        start = i * len(METRICS)
        delta = differences[:, start : start + len(METRICS)].mean(axis=0)
        for j, m in enumerate(METRICS):
            transitions[m] = {
                "delta": round(float(delta[j]), 8),
                "ci": intervals[start + j],
            }
        comparisons[f"{new}-{old}"] = transitions
    first = {
        "labeled": sum(r["emb"][0] in r["gold"] for r in records),
        "dropped": len(first_lost),
        "lost_hit": sum(t["lost_hit"] for t in first_lost),
        "absent_bm": sum(t["bm_rank"] is None for t in first_lost),
        "all_ten_shared": sum(t["both_in_ten"] == 10 for t in first_lost),
    }
    return (
        {
            "questions": len(rows),
            "metrics": metrics,
            "comparisons": comparisons,
            "first": first,
            "insertions": dict(sorted(Counter(r["inserted"] for r in rows).items())),
        },
        examples,
        rows,
    )


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(dataset, folder=OUT):
    path = folder / f"{dataset}-rankings.jsonl"
    meta = json.loads((folder / f"{dataset}-retrieval.json").read_text())
    if digest(path) != meta["rankings_sha256"]:
        raise ValueError("rank lists do not match their manifest")
    data = [json.loads(line) for line in path.read_text().splitlines()]
    if len(data) != sum(GROUPS[dataset].values()):
        raise ValueError("wrong split size")
    report = {
        "source_sha256": meta["rankings_sha256"],
        "seed": SEED,
        "resamples": REPEATS,
        "groups": {},
    }
    examples = {}
    for group, count in GROUPS[dataset].items():
        group_rows = [row for row in data if row["group"] == group]
        validate(group_rows, group, count)
        stats, cases, rows = summarize(group_rows)
        if meta["blank_labels"]:
            kept = [r for r in rows if r["qid"] not in meta["blank_labels"]]
            stats["without_blank_label"] = {
                "questions": len(kept),
                "hits": {m: sum(bool(r["ranks"][m]) for r in kept) for m in METHODS},
            }
        report["groups"][group] = stats
        examples[group] = cases
        (folder / f"{group}-ranks.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        )
        print(group, {m: stats["metrics"][m]["hits"] for m in METHODS})
        print("pin5 vs rrf60", stats["comparisons"]["pin5-rrf60"]["hit"])
        print("first", stats["first"])
    dump(folder / f"{dataset}-metrics.json", report)
    dump(folder / f"{dataset}-examples.json", examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=GROUPS)
    selected = parser.parse_args().dataset
    for name in [selected] if selected else GROUPS:
        run(name)
