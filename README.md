# AI from Scratch, Measured

Build the pieces of a language model or a search engine in Python. Compare
results with a library, inspect the timings, or replay a retrieval experiment
from document IDs. Companion code for [AI from Scratch, Measured](https://automatone.win).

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
| 11 | [`11-rrf-top-k/`](11-rrf-top-k/) | Which queries gain or lose a hit when five places go to embeddings? | — |

Start in any part directory. Part 9 reuses the corpus and questions from
Part 8. Part 11 includes the ranked IDs for a standalone replay. Only a new
retrieval run needs Parts 8 and 9. For example, to try Part 1, run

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
results. Part 11 also rebuilds its per-query scores, intervals and figures
from ranked IDs in a temporary directory. The repository check compares six
ranks per shared question with Part 9. These checks run without model downloads
or a benchmark server.
For a new measurement, use a separate checkout. Several scripts write
to the same paths as the published data.

Tests should identify a change that would give a wrong answer. Use a
hand-computed case, an independent implementation or a measurable property.
For a bug fix, check that the test fails on the faulty code and passes after
the fix. For example, the retrieval tests count a missed query even when
the search returns no documents. The training tests check gradients as
well as predictions.

### Check what the tests catch

GitHub Actions also runs [mutation checks](checks/mutations.py) after the
ordinary tests. To run both locally, use the first command below. With the
locked environments already installed, the second command checks just one
part. Add `--json` to the second command to see which faults each test caught.

~~~bash
python3 check.py --sync --mutations
python3 checks/mutations.py --part 9
~~~

Each [case](checks/mutations/) changes one expression or block in a temporary
copy. For example, it can drop part of a vector, disconnect a gradient or
reuse the wrong embedding row. The runner starts a new Python process for
each change. It also tries alternative implementations that should produce
the same answers. It never writes to the original sources or measurements.

- A known fault must cause an expectation in the tests to fail. A crash or
  an assertion inside the implementation alone is insufficient. A correct
  alternative must still pass.
- Exit 1 indicates a missed fault, a rejected alternative, or a run that
  could not be verified. If a refactor moved an edit, check that the
  original mistake is still meaningful before updating its location.
- Exit 2 flags tests without a matching fault for review. Look for an
  uncovered behavior or a redundant test. A fault can be caught by several
  tests, and this check cannot prove that every test is necessary.

For a new regression, show the failure on the original bug and the passing
result after the fix. When the mistake is worth checking again, record the
smallest change that brings it back in the part's JSON Lines file. Give the
case a descriptive `id`, a relative implementation path in `file`, and
unique `old` text to replace with `new`. Use `"control": true` for a
behavior-preserving change. Each part has its own file.

The measurements in each `results/` directory belong to a specific version
of the code. The initial archive for Parts 1–10 is [`fca3b5e`](https://github.com/sanchez-kim/ai-from-scratch/tree/fca3b5e47bda21c40ce75426120a83db2e45ecc0).
Use the revision cited by the article to reproduce that run. Current code
also tests boundary cases discovered after the measurements.

[`checks/measurements.json`](checks/measurements.json) records the original
file hashes. A changed or missing result fails the check. Keep new measurements
separate until their inputs, code revision and article have been reviewed
together. The checks also recompute retrieval scores from individual ranks
and compare the gains and losses against each baseline used in the READMEs.

Code is MIT licensed. See [LICENSE](LICENSE). The [Part 11 data notes](11-rrf-top-k/#attribution-and-scope) describe the source datasets and their terms.
