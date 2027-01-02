"""Post-hoc diagnostic. Hitting a page does not prove the answer is on screen."""

import argparse
import json
from collections import defaultdict

from corpus import OUT, PART9, digest
from measure import METHODS, dump, validate
from rules import compare, rankings


def page_map(docs):
    keys, urls = {}, {}
    pages = []
    for doc in docs:
        root, separator, index = doc["id"].rpartition("-p")
        if not (root.isdigit() and separator and index.isdigit()):
            raise ValueError("unrecognized paragraph identifier")
        page = int(root)
        url = doc["url"]
        if keys.setdefault(page, url) != url or urls.setdefault(url, page) != page:
            raise ValueError("source URL and article ID disagree")
        pages.append(page)
    return pages


def inspect_pages(rows, pages):
    exact, same = defaultdict(list), defaultdict(list)
    total = still = gain_page = losses_page = 0
    for row in rows:
        [label] = row["gold"]
        runs = rankings(row["bm"], row["emb"])
        for method in METHODS:
            top = runs[method][:10]
            exact[method].append(label in top)
            same[method].append(pages[label] in {pages[d] for d in top})
        if label == row["emb"][0] and not exact["rrf60"][-1]:
            total += 1
            still += same["rrf60"][-1]
        if exact["pin5"][-1] and not exact["rrf60"][-1]:
            gain_page += same["rrf60"][-1]
        if exact["rrf60"][-1] and not exact["pin5"][-1]:
            losses_page += same["pin5"][-1]
    return {
        "methods": {
            k: {
                "exact": sum(exact[k]),
                "same_page": sum(same[k]),
                "page_only": sum(same[k]) - sum(exact[k]),
            }
            for k in METHODS
        },
        "rank_one_drops": {"total": total, "page_still_present": still},
        "exact_gains_already_on_page": gain_page,
        "exact_losses_page_still_present": losses_page,
        "vs_rrf": compare(same["rrf60"], same["pin5"]),
        "vs_embedding": compare(same["embedding"], same["pin5"]),
    }


def build():
    source = PART9.parent / "08-bm25/data/corpus.jsonl"
    expected = json.loads((OUT / "wiki-retrieval.json").read_text())["sources"]
    if digest(source) != expected["08-bm25/data/corpus.jsonl"]:
        raise ValueError("wrong corpus")
    pages = page_map(json.loads(line) for line in source.read_text().splitlines())
    (OUT / "wiki-pages.json").write_text(
        json.dumps(pages, separators=(",", ":")) + "\n"
    )


def analyze(folder=OUT):
    pages = json.loads((folder / "wiki-pages.json").read_text())
    if len(pages) != 10000:
        raise ValueError("wrong number of paragraphs")
    path = folder / "wiki-rankings.jsonl"
    meta = json.loads((folder / "wiki-retrieval.json").read_text())
    if digest(path) != meta["rankings_sha256"]:
        raise ValueError("wrong rank lists")
    rows = list(map(json.loads, path.read_text().splitlines()))
    report = {"paragraphs": len(pages), "pages": len(set(pages)), "groups": {}}
    for group in ("lexical", "paraphrase"):
        subset = [r for r in rows if r["group"] == group]
        validate(subset, group, 500)
        report["groups"][group] = inspect_pages(subset, pages)
    dump(folder / "wiki-page-metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="derive the mapping from Part 8"
    )
    if parser.parse_args().build:
        build()
    analyze()
