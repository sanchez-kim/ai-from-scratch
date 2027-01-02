"""Read the published test split in place. No archive extraction or execution."""

import csv
import hashlib
import itertools
import json
import os
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PART9 = Path(os.getenv("PART9", HERE.parent / "09-hybrid-search")).resolve()
DATA = HERE / "data"
OUT = HERE / "results"
ARCHIVE = DATA / "fiqa.zip"
DIGEST = "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_fiqa(archive):
    def read_rows(name):
        with archive.open("fiqa/" + name + ".jsonl") as lines:
            rows = {}
            for line in lines:
                row = json.loads(line)
                key = int(row["_id"])
                if key in rows:
                    raise ValueError("duplicate ID")
                rows[key] = row
            return rows

    documents = read_rows("corpus")
    queries = read_rows("queries")
    relevant = defaultdict(list)
    seen = set()
    with archive.open("fiqa/qrels/test.tsv") as tsv:
        for row in csv.DictReader(TextIOWrapper(tsv, encoding="utf-8"), delimiter="\t"):
            qid, doc = int(row["query-id"]), int(row["corpus-id"])
            if qid not in queries or doc not in documents or (qid, doc) in seen:
                raise ValueError("unmatched or repeated relevance label")
            seen.add((qid, doc))
            if int(row["score"]) > 0:
                relevant[qid].append(doc)
    if {q for q, _ in seen} != relevant.keys():
        raise ValueError("query with no positive label")
    return (
        [(i, r["title"] + "\n" + r["text"]) for i, r in documents.items()],
        [(q, queries[q]["text"], sorted(d)) for q, d in sorted(relevant.items())],
    )


def fiqa():
    if digest(ARCHIVE) != DIGEST:
        raise ValueError("Unexpected FiQA archive. See the README.")
    with ZipFile(ARCHIVE) as archive:
        docs, queries = parse_fiqa(archive)
    if (len(docs), len(queries), sum(len(r) for _, _, r in queries)) != (
        57638,
        648,
        1706,
    ):
        raise ValueError("unexpected split")
    if not all(a[0] < b[0] for a, b in itertools.pairwise(docs)):
        raise ValueError("expected numeric document order")
    return docs, queries


def unit_vectors(array, n):
    if (
        array.shape != (n, 384)
        or array.dtype != np.float32
        or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("bad embedding shape, type or norm")
