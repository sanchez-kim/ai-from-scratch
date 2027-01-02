from lengths import input_stats


def test_over_limit_and_repeated_labels():
    docs = [(3, 512), (4, 513), (5, 3)]
    qs = [(7, 9, [3, 4]), (9, 513, [4])]
    assert input_stats(docs, qs, 512) == {
        "limit": 512,
        "documents": 3,
        "queries": 2,
        "documents_over": 1,
        "queries_over": 1,
        "judgments_over": 2,
        "questions_with_long_label": 2,
    }
