"""Build ranked ID lists. Part 9's source stays read-only."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime

import numpy as np
from corpus import DATA, DIGEST, OUT, PART9, REVISION, digest, fiqa, unit_vectors
from rules import rankings


class Tokenized:
    """Part 9 iterates twice. Retokenize on demand to avoid storing a second corpus."""

    def __init__(self, docs, tokenize):
        self.docs = docs
        self.tokenize = tokenize

    def __len__(self):
        return len(self.docs)

    def __iter__(self):
        for _, text in self.docs:
            yield self.tokenize(text)


def checked_array(path, length, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    a = np.load(path, allow_pickle=False)
    unit_vectors(a, length)
    return a.astype(np.float64)


def rank_lists(question, doc_ids, bm25, tokenize, vectors, vector):
    """Archive position resolves tied scores, as in Part 9."""
    bm = [doc_ids[i] for i, _ in bm25.search(tokenize(question), 100)]
    cosine = vectors @ vector
    emb = [doc_ids[j] for j in np.argsort(-cosine, kind="stable")[:100]]
    return bm, emb


def replay_match(row, old):
    target = old["gold"]
    if (row["qid"], row["group"], row["gold"]) != (
        old["query_id"],
        old["kind"],
        [target],
    ):
        raise ValueError("Part 9 label or order changed")
    runs = rankings(row["bm"], row["emb"])
    for cutoff, names in [
        (100, ["bm25", "embedding"]),
        (10, ["bm25", "embedding", "rrf60", "rrf1"]),
    ]:
        for name in names:
            top = runs[name][:cutoff]
            rank = top.index(target) + 1 if target in top else None
            if rank != old[f"rank_top{cutoff}"][name]:
                raise ValueError(f"Part 9 mismatch at {row['qid']} in {name}")


def wiki_inputs(meta):
    from common import DOC_VECS, KINDS, QUERY_VECS
    from hybrid.data import load_corpus, load_queries, searchable_text

    reference = json.loads((PART9 / "results/fusion.json").read_text())
    for file, sha in reference["inputs_sha256"].items():
        if digest(PART9.parent / file) != sha:
            raise ValueError(f"Part 9 input changed at {file}")
    docs = load_corpus()
    qs = [q for kind in KINDS for q in load_queries(kind)]
    keys = json.loads((PART9 / "data/ids.json").read_text())
    if keys["docs"] != [d["id"] for d in docs] or keys["queries"] != [
        q["query_id"] for q in qs
    ]:
        raise ValueError("Part 9 vector order changed")
    index = {d["id"]: i for i, d in enumerate(docs)}
    emb = json.loads((PART9 / "results/embeddings.json").read_text())
    if emb["revision"] != REVISION:
        raise ValueError("Unexpected vector revision")
    arrays = []
    for path, n in [(DOC_VECS, len(docs)), (QUERY_VECS, len(qs))]:
        sha = emb["files"][str(path.relative_to(PART9))]["sha256"]
        arrays.append(checked_array(path, n, sha))
        meta[path.name] = sha
    texts = [(i, searchable_text(d)) for i, d in enumerate(docs)]
    questions = [
        (q["query_id"], q["query"], [index[q["gold_id"]]], q["kind"]) for q in qs
    ]
    ref = [
        json.loads(s)
        for s in (PART9 / "results/per-query.jsonl").read_text().splitlines()
    ]
    meta["sources"] = reference["inputs_sha256"]
    meta["old_rank_checks"] = len(ref) * 6
    return texts, questions, *arrays, ref


def fiqa_inputs(meta):
    docs, queries = fiqa()
    source = json.loads((OUT / "fiqa-embeddings.json").read_text())
    if source["archive_sha256"] != DIGEST or source["backend"]["revision"] != REVISION:
        raise ValueError("Unexpected vector source")
    arrays = []
    for kind, rows in [("docs", docs), ("queries", queries)]:
        item = source["arrays"][kind]
        ids = json.dumps([row[0] for row in rows]).encode()
        if hashlib.sha256(ids).hexdigest() != item["ids_sha256"]:
            raise ValueError("Unexpected vector order")
        path = DATA / f"fiqa-{kind}.npy"
        arrays.append(checked_array(path, len(rows), item["sha256"]))
        meta[path.name] = item["sha256"]
    questions = [(i, q, g, "fiqa") for i, q, g in queries]
    meta["sources"] = {"fiqa.zip": DIGEST}
    return docs, questions, *arrays, [None] * len(questions)


def retrieve(dataset):
    sys.path.insert(0, str(PART9))
    from hybrid.bm25 import BM25, tokenize
    from hybrid.fusion import rrf as original_rrf

    meta = {
        "started": datetime.now().astimezone().isoformat(),
        "uptime_before": subprocess.check_output(["uptime"], text=True).strip(),
        "k1": 1.5,
        "b": 0.75,
        "depth": 100,
        "dtype": "float64",
        "bm25_sha256": digest(PART9 / "hybrid/bm25.py"),
    }
    inputs = fiqa_inputs if dataset == "fiqa" else wiki_inputs
    docs, questions, vectors, queries, old = inputs(meta)
    doc_ids = [i for i, _ in docs]
    blanks = {i for i, text in docs if not text.strip()}
    meta.update(
        documents=len(docs),
        queries=len(questions),
        labels=sum(len(g) for _, _, g, _ in questions),
        multiple=sum(len(g) > 1 for _, _, g, _ in questions),
        blanks=len(blanks),
        blank_labels=[qid for qid, _, g, _ in questions if set(g) & blanks],
    )
    print("Building BM25", len(docs), flush=True)
    index = BM25(Tokenized(docs, tokenize), k1=1.5, b=0.75)
    path = OUT / f"{dataset}-rankings.jsonl"
    tmp = path.with_suffix(".part")
    with tmp.open("w") as f:
        for i, ((qid, q, gold, group), vector, reference) in enumerate(
            zip(questions, queries, old, strict=True), 1
        ):
            bm, emb = rank_lists(q, doc_ids, index, tokenize, vectors, vector)
            row = {"group": group, "qid": qid, "bm": bm, "emb": emb, "gold": gold}
            if reference is not None:
                replay_match(row, reference)
            runs = rankings(bm, emb)
            for k in (1, 60):
                if [doc for doc, _ in original_rrf([bm, emb], k)] != runs[f"rrf{k}"]:
                    raise ValueError(f"RRF mismatch for {qid}, k={k}")
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print("scored", i, flush=True)
    tmp.replace(path)
    meta.update(rankings_sha256=digest(path), rrf_list_checks=len(questions) * 2)
    (OUT / f"{dataset}-retrieval.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(path.name, meta["rankings_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["wiki", "fiqa"])
    retrieve(parser.parse_args().dataset)
