# Input checks

Added 2026-12-26T23:54:07+0900 before running any new FiQA ranking.

The archive contains 38 documents with empty bodies including one positively labeled document. Retain the full split as planned. Recount the hit differences after excluding the question with that label as a sensitivity check. Count inputs truncated by the encoder if the local tokenizer supports that check. This does not change the ranking or the primary denominator. FiQA is separate from the synthetic questions used to choose the five-slot rule. No claim about training overlap or answer correctness.
