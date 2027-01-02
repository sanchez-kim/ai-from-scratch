# Keeping the first five embedding results in hybrid search

Can a fixed ten-result list keep more labeled documents if it reserves five places for embeddings? Use these files to reproduce the counts, inspect individual queries and check the trade-off against both unmodified reciprocal rank fusion (RRF) and the embedding list alone.

The new ranking rule is the small `pin_five` function in [rules.py](rules.py). The remaining code loads the inputs, computes reference lists, scores them and tests the results.

## Replay without a model

Start in the root of the companion repository. The two files ending in `-rankings.jsonl` contain **numeric document IDs and relevance labels only**, with one row per question. Question IDs in the synthetic sets start with a letter. There are no article bodies, queries or model weights in this directory. A fresh [uv](https://docs.astral.sh/uv/) environment needs the packages in `uv.lock` on first use. Once Python, NumPy and pytest are installed, this replay requires no network or model.

```sh
cd 11-rrf-top-k
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python measure.py
uv run --frozen python page_check.py
uv run --frozen python audit.py
uv run --frozen python figures/make.py
```

The scripts overwrite the derived summaries and SVGs in this directory. To compare the outputs without modifying this checkout, follow the [repository checks](../README.md#check-the-series). They leave the two input ranking files unchanged. To use an existing Python 3.12 environment, run `python -m pytest -q` and the same Python commands directly. The reference package versions are in the lock file.

## What the files mean

| File | Purpose |
|---|---|
| [results/hypothesis.md](results/hypothesis.md) | What was known and fixed before testing on FiQA |
| [results/input-notes.md](results/input-notes.md) | Sensitivity check added after inspecting input structure |
| [rules.py](rules.py) | Fusion, duplicate removal and four metrics |
| [measure.py](measure.py) | Paired counts and 20,000 query resamples at seed 20261226 |
| [audit.py](audit.py) | Independent prefix implementation, integer ranking check at k = 1 and 60, and per-label metric cross-check |
| [page_check.py](page_check.py) | Exploratory check that treats any paragraph from the same page as a hit |
| [results/wiki-metrics.json](results/wiki-metrics.json) | Results for both synthetic groups |
| [results/fiqa-metrics.json](results/fiqa-metrics.json) | FiQA test results and exclusion of questions with an empty labeled answer |
| [results/wiki-page-metrics.json](results/wiki-page-metrics.json) | Exact paragraph retrieval versus finding its source page |
| [results/worked-moves.json](results/worked-moves.json) | Recomputed cutoffs for p001 and p200 |
| [results/fiqa-lengths.json](results/fiqa-lengths.json) | Token counts with the pinned tokenizer and query instruction |
| [figures/make.py](figures/make.py) | Both SVGs and the worked examples |
| [tests](tests) | Small, deterministic unit and integration checks |

Each record in `results/{wiki,fiqa}-rankings.jsonl` gives its group, question ID (`qid`), the BM25 list (`bm`), the embedding list (`emb`) and a nonempty list of positive document IDs (`gold`). All ranks start at one. Wikipedia uses zero-based paragraph row IDs as in Part 9. FiQA uses original numeric document IDs. Break score ties by smaller numeric document ID. The FiQA archive stores documents in ascending numeric ID order. A missing BM25 result receives no BM25 vote.

Files named `results/{lexical,paraphrase,fiqa}-ranks.jsonl` give the positive ranks within the top ten, in ascending order. A hit means this list contains at least one item. Macro recall divides its length by the number of positives for that query and averages over queries. Reciprocal rank uses the first positive rank, with zero when absent. For binary nDCG divide the sum of 1 / log2(1 + rank) for positive ranks by the ideal sum at the same cutoff. Unjudged documents get zero credit. The keys `rr` and `ndcg` in a summary are the query means.

The key `pin5-rrf60` means the five-slot rule minus RRF with k = 60. Gains and losses count queries. A change from one positive ID to another can keep a hit. Scores and confidence limits are in units of 0 to 1 for levels and −1 to 1 for differences. Multiply differences by 100 for percentage points. The paired percentile intervals describe resampling these questions, with no statement about other systems or the embedding model's training data.

## Exact ties and the two Part 9 revisions

The original input lists and labels predate a correction to how Part 9 breaks ties. The article figures now use the same exact ordering as the replay, including ties at the last slot. `rules.py` adds votes as fractions and uses the smaller numeric ID for equal totals. `audit.py` builds integer weights from a common denominator independently. It stops at the first differing document in either full ranking for each question, even when neither document is labeled.

On `p330`, document 2903 earns 1/4 + 1/3 and 8532 earns 1/2 + 1/12. Both equal 7/12. Adding binary floats put 8532 first. With exact scores, 2903 wins the tie. In the 1,648 saved questions, this affects 27 rankings at k = 1, including nine with a change inside the first ten. None of the labeled ranks in the first ten changed. At k = 60 every ranking was unchanged. The hit totals, metrics, paired results and figures are the same.

The original `*-retrieval.json` files record how the inputs were obtained with [the archived revision](https://github.com/sanchez-kim/ai-from-scratch/tree/fca3b5e47bda21c40ce75426120a83db2e45ecc0). Replay uses those ID lists. A new retrieval must use [the corrected fusion function](https://github.com/sanchez-kim/ai-from-scratch/blob/777aa364faa9e7dfc9c21aef8fca65aa7d7e390a/09-hybrid-search/hybrid/fusion.py) when comparing all document positions. The tests include the reduced `p330` case and a separate tenth-place tie at k = 60.

## Optional full retrieval

The replay above is the portable check. Reconstructing the ranked inputs also needs [Parts 8 and 9 at the checked revision](https://github.com/sanchez-kim/ai-from-scratch/tree/777aa364faa9e7dfc9c21aef8fca65aa7d7e390a). Use a separate working copy if you want to keep the reference outputs unchanged. The exact Part 9 cache checks are intentionally strict. A regenerated cache on another CPU or library version can have different bytes. The lightweight replay avoids that dependency.

1. Use the Part 8 README to build the 10,000-paragraph corpus. Use its committed questions.
2. Use the Part 9 README to create the model environment and its cached vectors. Set `PART9` to the absolute path of that folder if this folder is not its sibling. The model is [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Use Part 9's Python for the commands below.
3. Start in this folder and download the FiQA archive from the [BEIR data table](https://github.com/beir-cellar/beir). The loader reads the ZIP in place and checks its SHA-256. The local `data/` directory holds all downloaded documents, embeddings and resumable shards.

```sh
export PART9="${PART9:-$(cd ../09-hybrid-search && pwd)}"
py="$PART9/.venv/bin/python"
mkdir -p data
curl -fL -o data/fiqa.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
nice -n 10 "$py" retrieve.py wiki
nice -n 10 "$py" prepare.py
nice -n 10 "$py" lengths.py
nice -n 10 "$py" retrieve.py fiqa
"$py" measure.py
"$py" page_check.py --build
"$py" audit.py
"$py" figures/make.py
```

Both models receive title, newline and text. BM25 uses the complete document. The embedding encoder receives the query instruction only for queries and has a 512-token limit. The two lists each contain at most 100 IDs. The embedding scores are dot products between normalized float32 vectors converted to float64. No approximate index was used. The query labels enter only at evaluation. FiQA test IDs are selected from `qrels/test.tsv`.

The model and input SHA-256 values and vector shapes appear in `results/fiqa-embeddings.json` and the two `*-retrieval.json` files. The loader also checks numerical ID order. Metadata including local time, uptime and hardware-dependent vector bytes can differ after a fresh embedding run. No latency comparison is intended. If a completed shard fails a cache check, move the local cache aside before a fresh run.

`prepare.py` can resume from matching shards in `data/fiqa-shards/`. Keep the local tokenizer for the same model revision. Even when every vector is cached, the script reads the tokenizer limit offline so the metadata for a repeat run still includes `max_tokens`. When the encoder is loaded, its limit must agree.

## Attribution and scope

- The synthetic questions and paragraph IDs come from [Part 8](https://github.com/sanchez-kim/ai-from-scratch/tree/fca3b5e47bda21c40ce75426120a83db2e45ecc0/08-bm25) and the [Simple English Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md). The snapshot card lists CC BY-SA 3.0 and GFDL. No Wikipedia text or generated query text is redistributed here.
- FiQA-2018 was assembled for [the FiQA task](https://sites.google.com/view/fiqa/) and adapted for [BEIR](https://arxiv.org/abs/2104.08663) by Thakur et al. The [BEIR corpus card](https://huggingface.co/datasets/BeIR/fiqa) and [judgments card](https://huggingface.co/datasets/BeIR/fiqa-qrels) list [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This package reorganizes positive test IDs and adds computed rankings and metrics. Treat the FiQA ID rows and their derivatives under the same terms. Text is not bundled.
- G. V. Cormack, C. L. A. Clarke and S. Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf), SIGIR 2009.
- The [MIT license](LICENSE) covers the code. Dataset terms stay with their respective sources.
