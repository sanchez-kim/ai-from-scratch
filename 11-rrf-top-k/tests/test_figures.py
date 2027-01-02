from xml.etree import ElementTree

import pytest
from figures.make import changes_svg, describe_move, moves_svg


def metrics(n, g, l):
    return {"questions": n, "comparisons": {"pin5-rrf60": {"gains": g, "losses": l}}}


def test_moves_cross_the_line_and_remain_visible_with_reduced_motion():
    moves = moves_svg(
        [
            {"qid": "p111", "doc": 23, "before": 11, "after": 1},
            {"qid": "p123", "doc": 60, "before": 7, "after": 11},
        ]
    )
    graphic = ElementTree.fromstring(moves)
    assert "p111" in moves and "p123" in moves
    css = "".join(graphic.find("{*}style").text.split())
    reduced = css.partition("@media(prefers-reduced-motion:reduce)")[2]
    assert ".moving{" in reduced and "animation:none" in reduced.split("}")[0]
    marks = [
        float(el.attrib["cy"])
        for el in graphic.findall("{*}circle")
        if "moving" not in el.get("class", "")
    ]
    line = float(
        next(
            el.attrib["d"].split()[1].split("h")[0]
            for el in graphic.findall("{*}path")
            if "stroke-dasharray" in el.attrib
        )
    )
    assert marks[0] > line + 10 and marks[3] > line + 10
    assert marks[1] < line - 10 and marks[2] < line - 10


def test_gains_and_losses_have_the_correct_labels_and_lengths():
    graphic = ElementTree.fromstring(
        changes_svg(metrics(100, 5, 1), metrics(200, 5, 6))
    )
    # 두 집단에서 같은 다섯 건의 막대 길이는 모수가 두 배면 절반이 된다.
    labels = [item.text for item in graphic.findall("{*}text")]
    pairs = [
        (name, labels[i + 1])
        for i, name in enumerate(labels)
        if name in ("Gained", "Lost")
    ]
    assert pairs == [
        ("Gained", "5 (5.0%)"),
        ("Lost", "1 (1.0%)"),
        ("Gained", "5 (2.5%)"),
        ("Lost", "6 (3.0%)"),
    ]
    bars = [
        float(el.attrib["width"])
        for el in graphic.findall("{*}rect")
        if el.get("fill") in ("var(--embed)", "var(--rrf)")
    ]
    assert bars[0] > 0
    assert [w / bars[0] for w in bars] == pytest.approx([1, 0.2, 0.5, 0.6])


def test_figure_uses_the_same_tiebreak_at_the_cutoff():
    # 2번과 10번이 5/198로 동점이다. 합산 과정의 반올림 때문에 도표와 표가 달라지면 안 된다.
    bm = [101, 102, 103, 104, 105, 10, 106, 107, 108, 109, 200, 2]
    emb = list(range(101, 110)) + list(range(201, 219)) + [2]
    emb += list(range(301, 311)) + [10]
    included, excluded = [
        describe_move({"qid": "p099", "gold": [doc], "bm": bm, "emb": emb})
        for doc in (2, 10)
    ]
    assert included["cutoff_doc"] == 2
    assert (included["before"], excluded["before"]) == (10, 11)
    assert included["score"] == excluded["score"] == 5 / 198
