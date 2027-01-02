"""Encode FiQA with Part 9's backend. A shard can be reused after interruption."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version

import numpy as np
from corpus import DATA, DIGEST, OUT, PART9, REVISION, digest, fiqa, unit_vectors
from lengths import load_tokenizer


def encode_chunks(folder, name, texts, encode, size=2048, backend=""):
    arrays = []
    for start in range(0, len(texts), size):
        batch = texts[start : start + size]
        shard = folder / f"{name}-{start:05d}.npy"
        info = shard.with_suffix(".json")
        key = hashlib.sha256(json.dumps([backend, name, batch]).encode()).hexdigest()
        if info.exists():
            meta = json.loads(info.read_text())
            if meta["key"] != key or meta["sha256"] != digest(shard):
                raise ValueError(f"changed inputs or stale cache at {shard.name}")
            part = np.load(shard, allow_pickle=False)
        else:
            part = encode(batch, is_query=name == "queries")
            unit_vectors(part, len(batch))
            np.save(shard, part, allow_pickle=False)
            tmp = info.with_suffix(".part")
            tmp.write_text(json.dumps({"key": key, "sha256": digest(shard)}))
            tmp.replace(info)
        unit_vectors(part, len(batch))
        arrays.append(part)
        print(name, start + len(batch), "/", len(texts), flush=True)
    return np.concatenate(arrays)


def main():
    sys.path.insert(0, str(PART9))
    from hybrid import embed

    docs, queries = fiqa()
    if embed.REVISION != REVISION or embed.MODEL != "BAAI/bge-small-en-v1.5":
        raise ValueError("expected the model used in Part 9")
    backend = {
        "model": embed.MODEL,
        "revision": embed.REVISION,
        "prefix": embed.QUERY_PREFIX,
        "encoder_sha256": digest(PART9 / "hybrid/embed.py"),
        "versions": {
            n: version(n)
            for n in ("torch", "sentence-transformers", "transformers", "numpy")
        },
    }
    meta = {
        "archive_sha256": DIGEST,
        "backend": backend,
        "started": datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "uptime_before": subprocess.check_output(["uptime"], text=True).strip(),
        "batch_size": 32,
        "shard_size": 2048,
        "device": "cpu",
        "threads": 2,
        "arrays": {},
    }
    cache = DATA / "fiqa-shards"
    cache.mkdir(exist_ok=True)
    for name, rows in [("queries", queries), ("docs", docs)]:
        data = encode_chunks(
            cache,
            name,
            [x[1] for x in rows],
            embed.embed,
            backend=json.dumps(backend, sort_keys=True),
        )
        path = DATA / f"fiqa-{name}.npy"
        np.save(path, data, allow_pickle=False)
        meta["arrays"][name] = {
            "shape": list(data.shape),
            "sha256": digest(path),
            "ids_sha256": hashlib.sha256(
                json.dumps([r[0] for r in rows]).encode()
            ).hexdigest(),
        }
    # A fully cached run never loads the encoder. Use the same pinned tokenizer
    # as lengths.py and reject a disagreement when the model is available.
    limit = load_tokenizer(embed.MODEL).model_max_length
    if embed._model is not None and limit != embed._model.max_seq_length:
        raise ValueError("tokenizer and encoder have different input limits")
    meta["max_tokens"] = limit
    meta["finished"] = datetime.now().astimezone().isoformat()
    (OUT / "fiqa-embeddings.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
