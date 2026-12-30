# AI from Scratch, Measured

Small, tested, plain-Python builds of the pieces inside LLM systems, each timed
on one machine and checked against a real tool. Companion code for the series
on [automatone.win](https://automatone.win).

| Part | Folder | Topic | Article |
|---|---|---|---|
| 1 | [`01-kv-cache/`](01-kv-cache/) | KV cache reuse and prefix invalidation, plus a prompt-cache sweep on Ollama | [Part 1](https://automatone.win/blog/kv-cache-reuse-from-scratch-prefix-invalidation) |
| 2 | [`02-bpe-tokenizer/`](02-bpe-tokenizer/) | BPE tokenizer and what Korean costs | [Part 2](https://automatone.win/blog/bpe-tokenizer-from-scratch-korean-token-cost) |
| 3 | [`03-attention/`](03-attention/) | Attention from scratch: why 1/√d_k | [Part 3](https://automatone.win/blog/attention-from-scratch-sqrt-dk-scaling-measured) |
| 4 | [`04-sampling/`](04-sampling/) | Temperature, top-k, top-p, and the order they run in | [Part 4](https://automatone.win/blog/temperature-top-k-top-p-from-scratch-sampling-order) |
| 5 | [`05-backprop/`](05-backprop/) | Backprop from scratch: the two bugs that never throw | [Part 5](https://automatone.win/blog/backpropagation-from-scratch-micrograd-two-silent-bugs) |
| 6 | [`06-mlp/`](06-mlp/) | An MLP in plain Python: init scale, log-sum-exp, NaN | [Part 6](https://automatone.win/blog/mlp-from-scratch-pure-python-init-scale-logsumexp) |
| 7 | [`07-causal-mask/`](07-causal-mask/) | Train without a causal mask | [Part 7](https://automatone.win/blog/causal-mask-missing-training-measured) |
| 8 | [`08-bm25/`](08-bm25/) | BM25 from scratch, checked against bm25s and rank_bm25 | [Part 8](https://automatone.win/blog/bm25-from-scratch-python-measured) |
| 9 | [`09-hybrid-search/`](09-hybrid-search/) | Hybrid search: BM25 + embeddings, fused with RRF | — |
| 10 | [`10-ann-recall/`](10-ann-recall/) | ANN recall: brute force, LSH and HNSW on 100K vectors | — |

Every folder is self-contained, except `09-hybrid-search/`, which reads the corpus and queries of `08-bm25/` (see its README):

```bash
cd 01-kv-cache
uv venv && uv sync
uv run pytest
```

## Check the series

Run these commands from the repository root with Python 3.12. Use the first
command for a fresh checkout or after a lock file changes.

```bash
python3 check.py --sync
python3 check.py
```

`--sync` uses uv and each part's lock file. The second command uses the
existing `.venv` in each part. Both run all part tests and the cross-part
checks in [`checks/`](checks/). The tests use small fixtures and the saved
results. They do not start a model server or rerun the benchmarks.
For a new measurement, use a separate checkout. Several scripts write
to the same paths as the published data.

Tests should identify a change that would give a wrong answer. Use a
hand-computed case, an independent implementation or a measurable property.
For a bug fix, check that the test fails on the faulty code and passes after
the fix. For example, the retrieval tests count a missed query even when
the search returns no documents. The training tests check gradients as
well as predictions.

The measurements in each `results/` directory belong to a specific version
of the code. The initial archive is [`fca3b5e`](https://github.com/sanchez-kim/ai-from-scratch/tree/fca3b5e47bda21c40ce75426120a83db2e45ecc0).
Use the revision cited by the article to reproduce that run. Current code
also tests boundary cases discovered after the measurements.

[`checks/measurements.json`](checks/measurements.json) records the original
file hashes. A changed or missing result fails the check. Keep new measurements
separate until their inputs, code revision and article have been reviewed
together. The checks also recompute retrieval scores from individual ranks
and compare the gains and losses against each baseline used in the READMEs.

MIT licensed. See [LICENSE](LICENSE).
