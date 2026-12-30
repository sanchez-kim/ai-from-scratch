"""Check cross-part assertions against the versioned raw results. No downloads."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
EIGHT = ROOT / "08-bm25"
NINE = ROOT / "09-hybrid-search"


METHODS = {"bm25", "embedding", "sum", "rrf60", "rrf1"}


class RetrievalEvidence(TestCase):
    def test_shared_bm25_implementation(self):
        source = (EIGHT / "bm25/bm25.py").read_text()
        header, body = (NINE / "hybrid/bm25.py").read_text().split("\n", 1)
        self.assertTrue(header.startswith("#"))
        self.assertEqual(body, source)

    def test_original_inputs_and_metrics(self):
        agreement = json.loads((EIGHT / "results/agreement.json").read_text())["retrieval_quality"]
        fusion = json.loads((NINE / "results/fusion.json").read_text())
        questions = EIGHT / "results/queries.jsonl"
        self.assertEqual(
            hashlib.sha256(questions.read_bytes()).hexdigest(),
            fusion["inputs_sha256"]["08-bm25/results/queries.jsonl"],
        )
        manifest = json.loads((EIGHT / "results/corpus-manifest.json").read_text())
        self.assertEqual(
            manifest["files"]["data/corpus.jsonl"]["sha256"],
            fusion["inputs_sha256"]["08-bm25/data/corpus.jsonl"],
        )
        answers = [
            json.loads(s) for s in (NINE / "results/per-query.jsonl").read_text().splitlines()
        ]
        expected = [json.loads(s) for s in questions.read_text().splitlines()]
        self.assertCountEqual(
            [(q["query_id"], q["kind"]) for q in expected],
            [(a["query_id"], a["kind"]) for a in answers],
        )
        self.assertEqual(len({a["query_id"] for a in answers}), len(answers))
        for row in answers:
            ranks = row["rank_top10"]
            with self.subTest(query=row["query_id"]):
                self.assertEqual(set(ranks), METHODS)
                for rank in ranks.values():
                    if rank is not None:
                        self.assertIs(type(rank), int)
                        self.assertIn(rank, range(1, 11))
                for method in ("bm25", "embedding"):
                    rank = row["rank_top100"][method]
                    if rank is not None:
                        self.assertIs(type(rank), int)
                        self.assertIn(rank, range(1, 101))
                    self.assertEqual(ranks[method], rank if rank and rank <= 10 else None)
                for k in ("1", "60"):
                    rank = ranks["rrf" + k]
                    self.assertAlmostEqual(row["rr_sweep"][k], 1 / rank if rank else 0)

        self.check_metrics(answers, fusion["all_queries"])
        for group in ("lexical", "paraphrase"):
            rows = [row for row in answers if row["kind"] == group]
            stats = fusion["results"][group]
            self.assertEqual(len(rows), 500)
            self.check_metrics(rows, stats)
            for field in ("recall@10", "mrr@10"):
                self.assertAlmostEqual(stats["methods"]["bm25"][field], agreement["ours/" + group][field])

    def check_metrics(self, rows, stats):
        self.assertEqual(stats["queries"], len(rows))
        self.assertEqual(set(stats["methods"]), METHODS)
        for method, metrics in stats["methods"].items():
            ranks = [r["rank_top10"][method] for r in rows]
            self.assertAlmostEqual(mean(r is not None for r in ranks), metrics["recall@10"])
            self.assertAlmostEqual(mean(1 / r if r else 0 for r in ranks), metrics["mrr@10"])

    def test_paired_counts_across_retrievers(self):
        records = [json.loads(s) for s in (NINE / "results/per-query.jsonl").read_text().splitlines()]
        summary = json.loads((NINE / "results/fusion.json").read_text())["results"]
        for kind in ("lexical", "paraphrase"):
            rows = [r for r in records if r["kind"] == kind]
            hits = {m: {r["query_id"] for r in rows if r["rank_top10"][m] is not None}
                    for m in METHODS}
            lexical, semantic = hits["bm25"], hits["embedding"]
            either = lexical | semantic
            paired = {
                "both": len(lexical & semantic),
                "bm25_only": len(lexical - semantic),
                "embedding_only": len(semantic - lexical),
                "neither": len(rows) - len(either),
            }
            for method in ("sum", "rrf1", "rrf60"):
                paired[method + "_lost_from_a_single"] = len(either - hits[method])
                paired[method + "_found_but_neither_single"] = len(hits[method] - either)
            self.assertEqual(paired, summary[kind]["gold_in_top10"])

    def test_paired_baselines_in_documentation(self):
        records = [
            json.loads(s) for s in (NINE / "results/per-query.jsonl").read_text().splitlines()
        ]
        rows = [a for a in records if a["kind"] == "paraphrase"]

        def hits(method):
            return {r["query_id"] for r in rows if r["rank_top10"][method] is not None}

        embedding, keyword, fused = map(hits, ("embedding", "bm25", "rrf60"))
        union = embedding | keyword

        def delta(group):
            loss, gain = len(group - fused), len(fused - group)
            return loss, gain, 100 * (loss - gain) / len(rows)

        lost, won, gap = delta(embedding)
        missing, extra, total = delta(union)
        text = " ".join((NINE / "README.md").read_text().split())
        for phrase in (
            f"Embeddings hit {len(embedding)}",
            f"hit {len(fused)}, losing {lost} and gaining {won} relative to embeddings",
            f"covers {len(union)}.",
            f"union RRF lost {missing} and gained {extra}",
            f"{gap:.1f} and {total:.1f} percentage points",
        ):
            self.assertIn(phrase, text)

    def test_two_bm25_baselines_are_distinct(self):
        stats = json.loads((EIGHT / "results/agreement.json").read_text())["retrieval_quality"]

        def hits(tag):
            r = stats[tag]
            self.assertEqual(r["queries"], 500)
            count = r["queries"] * r["recall@10"]
            self.assertTrue(math.isclose(count, round(count)))
            return round(count)

        lexical = hits("ours/lexical")
        self.assertEqual(lexical, hits("rank_bm25/lexical"))
        ours, library = hits("ours/paraphrase"), hits("rank_bm25/paraphrase")
        text = " ".join((EIGHT / "README.md").read_text().split())
        self.assertIn(f"each hit {lexical} of 500 lexical", text)
        self.assertIn(f"our BM25 hit {ours} of 500 and rank_bm25 hit {library}", text)
