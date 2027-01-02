# Keeping five embedding results before merging

Written on 2026-12-26T23:52:10+0900, before downloading or scoring FiQA.

This is a local plan. The rule was selected after exploring the Part 9 data. It is a new comparison on BEIR FiQA, with no claim about what BGE has seen during training. I have seen the BEIR paper's baseline table and split sizes.

## Known before this comparison

On the 500 synthetic paraphrases in Part 9, the embedding list found a labeled document in 322 top tens. Reciprocal rank fusion (RRF) with k = 60 found 239. Keeping the first five embedding results in order and filling the remaining slots from the same RRF list, skipping duplicates, found 315. The last rule gained 80 hits and lost 4 versus RRF. This is a starting observation. Replay both original sets of 500 separately, including the easy lexical queries.

## New test

Use the complete BEIR FiQA-2018 test split (648 queries, 57,638 documents). Count every positive judgment. Never use a relevance label to produce the ranked lists. Apply the same Part 9 code for BM25 (k1 1.5, b 0.75, no stemming or stopword removal) and BAAI/bge-small-en-v1.5 (Part 9 revision, query prefix, normalized vectors). Use title and body, retain the archive order for tie-breaking, use all documents, score exact vector dot products in float64, keep 100 candidates from each list. BM25 may return fewer than 100 matches. Rank 1 is the best. No new model, fine-tuning, or reranker.

Compare BM25, embeddings, RRF k = 60, and the fixed five-slot rule. Keep k = 1 as a secondary control used in Part 9. The five-slot rule does not change the requested list size of 10.

1. Primary comparison on FiQA is five slots versus RRF k = 60, counting queries with at least one labeled result in the first 10. I expect a positive difference, smaller than the 15.2 percentage points on synthetic paraphrases.
2. Compare both to embeddings alone. I expect keeping five slots to remain below embeddings on hit rate. Check how many hits are lost and gained in each direction. A change of the first relevant document without losing the last one is still a hit.
3. Report mean recall@10 per query (all labeled documents), MRR@10 (first relevant result), and binary nDCG@10 as secondary metrics. Count queries where a labeled original embedding rank 1 leaves the top ten, separately from cases where the whole query loses its hit.
4. Report a paired 95% percentile interval for the difference in hit rates, with 20,000 query resamples at seed 20261226. Use the same pairs for other metrics. These intervals describe sensitivity to resampling these queries. Do not treat the synthetic data as an independent validation set.
5. For an example of a recovery and of a new loss, use the smallest numeric FiQA query ID per direction, or report that there are none. Show ranks and document IDs, no text. Show a Part 9 rank-1 case as the first paraphrase by query ID where that result falls out, the target has no BM25 vote, and all ten documents ahead in the returned list have two votes.

No sweep of slot count on FiQA. The goal is to explain the cost of reserving space in a fixed-size result list, even if the sign reverses. No wall-clock performance claim.
