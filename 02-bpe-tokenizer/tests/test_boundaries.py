"""Check the actual report writer offline on a two-sentence corpus."""

import json
from types import SimpleNamespace

import measure_tokens as measure


def test_even_median_in_report(monkeypatch, tmp_path):
    # With zero merges the two Korean/English token ratios are 1 and 3.
    entries = {"flores-eng.txt": "a\nb\n", "flores-kor.txt": "a\nabc\n"}
    monkeypatch.setattr(measure, "read", lambda name: entries.get(name, "x\ny\n"))
    monkeypatch.setattr(measure, "MAX_MERGES", 0)
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    fake = measure.Ours({})
    fake.enc = SimpleNamespace(n_vocab=0)
    monkeypatch.setattr(measure, "Tik", lambda name: fake)
    measure.main()
    report = json.loads((tmp_path / "token-counts.json").read_text())
    assert report["flores_devtest"]["ours-en"]["median_sentence_ratio"] == 2.0
