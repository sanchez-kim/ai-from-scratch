"""Count inputs over the pinned tokenizer's limit, including special tokens."""

import json
import sys

from corpus import OUT, PART9, REVISION, fiqa


def input_stats(docs, queries, limit):
    long_docs = {i for i, n in docs if n > limit}
    return {
        "limit": limit,
        "documents": len(docs),
        "queries": len(queries),
        "documents_over": len(long_docs),
        "queries_over": sum(n > limit for _, n, _ in queries),
        "judgments_over": sum(len(long_docs.intersection(g)) for _, _, g in queries),
        "questions_with_long_label": sum(
            bool(long_docs.intersection(g)) for _, _, g in queries
        ),
    }


def load_tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model, revision=REVISION, local_files_only=True, trust_remote_code=False
    )


def main():
    sys.path.insert(0, str(PART9))
    from hybrid.embed import MODEL, QUERY_PREFIX

    tok = load_tokenizer(MODEL)

    def lengths(rows, prefix=""):
        size = 256
        for start in range(0, len(rows), size):
            texts = [(prefix + r[1]).strip() for r in rows[start : start + size]]
            output = tok(
                texts,
                add_special_tokens=True,
                padding=False,
                truncation=False,
                verbose=False,
            )
            yield from (len(ids) for ids in output["input_ids"])

    docs, qs = fiqa()
    doc_sizes = [(i, n) for (i, _), n in zip(docs, lengths(docs), strict=True)]
    query_sizes = [
        (i, n, g) for (i, _, g), n in zip(qs, lengths(qs, QUERY_PREFIX), strict=True)
    ]
    report = input_stats(doc_sizes, query_sizes, tok.model_max_length)
    (OUT / "fiqa-lengths.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
