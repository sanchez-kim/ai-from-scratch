"""Reproduce the article from ranked IDs and compare the shared Part 9 queries."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
PART = ROOT / "11-rrf-top-k"
RESULTS = PART / "results"


def rows(path):
    return map(json.loads, path.read_text().splitlines())


def value(path):
    if path.suffix == ".jsonl":
        return list(rows(path))
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return path.read_bytes()


class SearchFollowup(TestCase):
    def test_part9_all_six_ranks_per_question(self):
        previous = rows(ROOT / "09-hybrid-search/results/per-query.jsonl")
        observed = (
            line
            for group in ("lexical", "paraphrase")
            for line in rows(RESULTS / f"{group}-ranks.jsonl")
        )
        for old, raw, scored in zip(
            previous, rows(RESULTS / "wiki-rankings.jsonl"), observed, strict=True
        ):
            with self.subTest(qid=old["query_id"]):
                self.assertEqual(old["kind"], raw["group"])
                self.assertEqual(old["query_id"], raw["qid"])
                self.assertEqual(raw["qid"], scored["qid"])
                self.assertEqual([old["gold"]], raw["gold"])
                for field, method in (("bm", "bm25"), ("emb", "embedding")):
                    ids = raw[field]
                    rank = ids.index(old["gold"]) + 1 if old["gold"] in ids else None
                    self.assertEqual(rank, old["rank_top100"][method], method)
                for method in ("bm25", "embedding", "rrf60", "rrf1"):
                    rank = old["rank_top10"][method]
                    self.assertEqual(
                        [rank] if rank else [], scored["ranks"][method], method
                    )

    def test_replay_from_ranked_ids_in_an_empty_directory(self):
        # 도표나 집계 파일을 미리 복사하지 않는다. 생성 단계가 빠져도 실패해야 한다.
        with tempfile.TemporaryDirectory(prefix="rrf-replay-") as tmp:
            root = Path(tmp)
            for name in ("results", "figures"):
                (root / name).mkdir()
            for file in [*PART.glob("*.py"), PART / "figures/make.py"]:
                shutil.copyfile(file, root / file.relative_to(PART))
            inputs = [
                "wiki-pages.json",
                "wiki-retrieval.json",
                "wiki-rankings.jsonl",
                "fiqa-retrieval.json",
                "fiqa-rankings.jsonl",
            ]
            for name in inputs:
                shutil.copyfile(RESULTS / name, root / "results" / name)
            for script in (
                "measure.py",
                "page_check.py",
                "audit.py",
                "figures/make.py",
            ):
                run = subprocess.run(
                    [PART / ".venv/bin/python", "-E", "-B", script],
                    check=False,
                    cwd=root,
                    timeout=180,
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1",
                    },
                )
                self.assertEqual(run.returncode, 0, f"{script}: {run.stderr[-900:]}")
            outputs = [
                f"results/{name}"
                for name in inputs
                + [
                    "lexical-ranks.jsonl",
                    "paraphrase-ranks.jsonl",
                    "fiqa-ranks.jsonl",
                    "wiki-examples.json",
                    "fiqa-examples.json",
                    "wiki-metrics.json",
                    "fiqa-metrics.json",
                    "wiki-audit.json",
                    "fiqa-audit.json",
                    "wiki-page-metrics.json",
                    "worked-moves.json",
                ]
            ] + ["figures/two-moves-v1.svg", "figures/changes-v1.svg"]
            for name in outputs:
                with self.subTest(output=name):
                    self.assertTrue(
                        value(root / name) == value(PART / name),
                        f"Replayed output differs from {name}",
                    )
