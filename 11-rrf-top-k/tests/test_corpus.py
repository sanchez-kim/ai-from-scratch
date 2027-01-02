from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from corpus import parse_fiqa, unit_vectors


def fixture(qrels):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "fiqa/corpus.jsonl",
            '{"_id":"2","title":"","text":""}\n'
            '{"_id":"10","title":"City","text":"Berlin"}\n',
        )
        archive.writestr(
            "fiqa/queries.jsonl",
            '{"_id":"1","text":"train"}\n'
            '{"_id":"11","text":"second"}\n'
            '{"_id":"5","text":"first"}\n',
        )
        archive.writestr("fiqa/qrels/test.tsv", "query-id\tcorpus-id\tscore\n" + qrels)
    return ZipFile(buffer)


def test_test_split_only_multilabel_numeric_order_and_blank_documents():
    with fixture("11\t10\t1\n5\t2\t1\n5\t10\t1\n11\t2\t0\n") as archive:
        documents, queries = parse_fiqa(archive)
    assert documents == [(2, "\n"), (10, "City\nBerlin")]
    assert queries == [(5, "first", [2, 10]), (11, "second", [10])]


@pytest.mark.parametrize("rows", ["5\t8\t1\n", "9\t2\t1\n", "5\t2\t1\n5\t2\t1\n"])
def test_invalid_judgments_fail_closed(rows):
    with fixture(rows) as archive, pytest.raises(ValueError):
        parse_fiqa(archive)


def test_vectors_match_length_dimension_and_norm():
    a = np.eye(2, 384, dtype="float32")
    unit_vectors(a, 2)
    for bad in (a[:1], a[:, :10], a * 2, a * np.nan):
        with pytest.raises(ValueError):
            unit_vectors(bad, 2)
