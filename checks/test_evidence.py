"""Check cross-part assertions against the versioned raw results. No downloads."""

import json
import math
from pathlib import Path
from statistics import mean
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
EIGHT = ROOT / "08-bm25"
NINE = ROOT / "09-hybrid-search"


class RetrievalEvidence(TestCase):
    def test_shared_bm25_implementation(self):
        source = (EIGHT / "bm25/bm25.py").read_text()
        self.assertEqual((NINE / "hybrid/bm25.py").read_text().split("\n", 1)[1], source)

    def test_original_inputs_and_metrics(self):
        import hashlib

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
        for group in ("lexical", "paraphrase"):
            rows = [a for a in answers if a["kind"] == group]
            stats = fusion["results"][group]
            self.assertEqual(len(rows), 500)
            for method, metrics in stats["methods"].items():
                ranks = [s["rank_top10"][method] for s in rows]
                self.assertTrue(all(r is None or 1 <= r <= 10 for r in ranks))
                hit = sum(r is not None for r in ranks) / len(ranks)
                rr = mean(1 / r if r else 0 for r in ranks)
                self.assertAlmostEqual(hit, metrics["recall@10"])
                self.assertAlmostEqual(rr, metrics["mrr@10"])
                if method == "bm25":
                    self.assertAlmostEqual(hit, agreement["ours/" + group]["recall@10"])
                    self.assertAlmostEqual(rr, agreement["ours/" + group]["mrr@10"])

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
            self.assertEqual(len(group) - loss + gain, len(fused))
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
            count = r["queries"] * r["recall@10"]
            self.assertTrue(math.isclose(count, round(count)))
            return round(count)

        lexical = hits("ours/lexical")
        self.assertEqual(lexical, hits("rank_bm25/lexical"))
        ours, library = hits("ours/paraphrase"), hits("rank_bm25/paraphrase")
        text = " ".join((EIGHT / "README.md").read_text().split())
        self.assertIn(f"each hit {lexical} of 500 lexical", text)
        self.assertIn(f"our BM25 hit {ours} of 500 and rank_bm25 hit {library}", text)
