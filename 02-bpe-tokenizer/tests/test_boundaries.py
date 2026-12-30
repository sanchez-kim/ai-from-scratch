"""Check the actual report writer offline on a four-sentence corpus."""

import json
from types import SimpleNamespace

import measure_tokens as measure


def test_even_median_in_report(monkeypatch, tmp_path):
    # With zero merges, byte lengths give ratios 1, 2, 4, 10. The median
    # is 3, their mean is 4.25, and the ratio of the totals is 27 / 5.
    entries = {"flores-eng.txt": "a\na\na\naa\n",
               "flores-kor.txt": "a\naa\naaaa\n" + "a" * 20 + "\n"}
    monkeypatch.setattr(measure, "read", lambda name: entries.get(name, "x\ny\n"))
    monkeypatch.setattr(measure, "MAX_MERGES", 0)
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    monkeypatch.setattr(measure, "SWEEP", [0])
    fake = measure.Ours({})
    fake.enc = SimpleNamespace(n_vocab=0)
    monkeypatch.setattr(measure, "Tik", lambda name: fake)
    measure.main()
    report = json.loads((tmp_path / "token-counts.json").read_text())
    ratios = report["flores_devtest"]["ours-en"]
    assert ratios["median_sentence_ratio"] == 3.0
    assert ratios["korean_over_english"] == 5.4


def test_training_budget_preserves_complete_lines_and_counts_utf8_bytes():
    # The first two lines take exactly 6 bytes. The last two characters
    # would still fit if the writer counted characters instead of bytes.
    text = "a\n가\nb\n"
    assert measure.head_bytes(text, 6) == "a\n가\n"
    assert measure.head_bytes(text, 5) == "a\n"


def test_merge_sweep_uses_exactly_the_first_k_learned_pairs():
    merges = {(97, 98): 256, (256, 99): 257}
    assert [measure.Ours(measure.first(merges, k)).count("abc") for k in (0, 1, 2)] == [3, 2, 1]
