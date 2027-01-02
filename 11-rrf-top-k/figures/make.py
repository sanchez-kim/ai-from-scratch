"""Create self-contained article figures from the result files."""

import argparse
import json
import sys
from html import escape
from math import ceil
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
RESULTS = FOLDER.parent / "results"
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(FOLDER.parent))


def figure(title, description, height, contents, animation=""):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 {height}"
 width="540" height="{height * 1.5:g}" role="img" aria-labelledby="t d">
<title id="t">{escape(title)}</title>
<desc id="d">{escape(description)}</desc>
<style>
svg{{--bg:#fcfcfb;--ink:#0b0b0b;--sub:#52514e;--grid:#dddcd5;
--card:#f3f2ef;--embed:#eb6834;--rrf:#1baf7a;--rule:#6250d6}}
@media(prefers-color-scheme:dark){{
svg{{--bg:#1a1a19;--ink:#f0efec;--sub:#c3c2b7;--grid:#464542;
--card:#262625;--embed:#d95926;--rrf:#199e70;--rule:#9085e9}}
}}
text{{font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;
font-size:15px;font-variant-numeric:tabular-nums;fill:var(--ink)}}
.small{{font-size:14px;fill:var(--sub)}}.bold{{font-weight:650}}
.head{{font-size:19px;font-weight:720;letter-spacing:-.3px}}
.num{{font-weight:650;font-size:16px}}
.line{{stroke:var(--grid);stroke-width:1}}
{animation}
@media(prefers-reduced-motion:reduce){{.moving{{animation:none!important;opacity:0}}}}
</style>
<rect width="360" height="{height}" rx="14" fill="var(--bg)"/>
{contents}
</svg>
"""


def text(x, y, label, kind="", anchor="start"):
    return (
        f'<text x="{x}" y="{y}" class="{kind}" text-anchor="{anchor}">'
        f"{escape(str(label))}</text>"
    )


def changes_svg(wiki, fiqa):
    groups = []
    for title, stats in [("Paraphrases", wiki), ("FiQA", fiqa)]:
        counts = stats["comparisons"]["pin5-rrf60"]
        groups.append((title, stats["questions"], counts["gains"], counts["losses"]))
    largest = max(100 * max(g, l) / n for _, n, g, l in groups)
    domain = max(10, 10 * ceil(largest / 10))
    body = [
        text(16, 29, "Questions gained and lost", "head"),
        text(16, 52, "Keeping five results versus RRF", "small"),
    ]
    for i, (title, n, gains, losses) in enumerate(groups):
        y = 87 + 122 * i
        body.append(text(16, y, title, "bold"))
        body.append(text(344, y, f"{n:,} questions", "small", "end"))
        for j, (label, count, colour) in enumerate(
            [("Gained", gains, "embed"), ("Lost", losses, "rrf")]
        ):
            cy = y + 27 + 31 * j
            width = 164 * (100 * count / n) / domain
            body.extend(
                [
                    text(16, cy + 5, label),
                    f'<rect x="78" y="{cy - 8}" width="164" height="16" rx="3" fill="var(--card)"/>',
                    f'<rect x="78" y="{cy - 8}" width="{width:.5f}" height="16" rx="2" fill="var(--{colour})"/>',
                    text(
                        344, cy + 5, f"{count} ({100 * count / n:.1f}%)", "bold", "end"
                    ),
                ]
            )
        for tick in (0, domain // 2, domain):
            x = 78 + 164 * tick // domain
            body.append(text(x, y + 86, f"{tick}%", "small", "middle"))
        if i == 0:
            body.append('<path class="line" d="M16 186H344"/>')
    body.extend(
        [
            text(16, 329, "A hit needs at least one labeled result", "small"),
            text(16, 348, "in the top ten. Each bar uses all queries.", "small"),
        ]
    )
    desc = ". ".join(
        f"{s}, {g} gains and {l} losses among {n} questions" for s, n, g, l in groups
    )
    return figure("How many questions changed?", desc + ".", 366, "\n".join(body))


def moves_svg(examples):
    body = [
        text(16, 29, "One hit gained, one hit lost", "head"),
        text(16, 53, "Each chart shows a different question.", "small"),
    ]

    def rank_y(rank):
        return 150 + (rank - 1) * 17 + (14 if rank == 11 else 0)

    cutoff = (rank_y(10) + rank_y(11)) / 2
    css = []
    desc = []
    for i, case in enumerate(examples):
        x = 12 + 172 * i
        q, doc, a, b = (case[key] for key in ("qid", "doc", "before", "after"))
        if not (1 <= a <= 11 and 1 <= b <= 11):
            raise ValueError("expected a move within the displayed range")
        desc.append(f"Question {q}, paragraph {doc} moves from {a} to {b}.")
        body.extend(
            [
                f'<rect x="{x}" y="72" width="164" height="284" rx="10" fill="var(--card)"/>',
                text(x + 82, 96, f"{q}  ·  ID {doc}", "bold", "middle"),
                text(x + 37, 124, "RRF", "small", "middle"),
                text(x + 127, 124, "Keep 5", "small", "middle"),
            ]
        )
        for rank in range(1, 12):
            y = rank_y(rank)
            for dx in (37, 127):
                body.append(f'<path class="line" d="M{x + dx - 5} {y}h10"/>')
        body.append(
            f'<path d="M{x + 8} {cutoff}h148" stroke="var(--sub)" stroke-dasharray="3 4"/>'
        )
        y1 = rank_y(a)
        y2 = rank_y(b)
        body.extend(
            [
                f'<path d="M{x + 37} {y1} L{x + 127} {y2}" fill="none" stroke="var(--rule)" stroke-width="2.5"/>',
                f'<circle cx="{x + 37}" cy="{y1}" r="6" fill="var(--rrf)" stroke="var(--bg)" stroke-width="2"/>',
                f'<circle cx="{x + 127}" cy="{y2}" r="6" fill="var(--embed)" stroke="var(--bg)" stroke-width="2"/>',
                text(x + 25, y1 + 5, a, "num", "end"),
                text(x + 139, y2 + 5, b, "num"),
                f'<circle cx="{x + 37}" cy="{y1}" r="4.5" fill="var(--ink)" class="moving travel{i}"/>',
            ]
        )
        css.append(f""".travel{i}{{animation:slide{i} 5s ease-in-out infinite}}
@keyframes slide{i}{{
0%,15%{{transform:translate(0px,0px);opacity:0}}
24%{{transform:translate(0px,0px);opacity:1}}
66%{{transform:translate(90px,{y2 - y1}px);opacity:1}}
78%,100%{{transform:translate(90px,{y2 - y1}px);opacity:0}}
}}""")
    body.extend(
        [
            text(16, 382, "The dashed line marks the cutoff.", "small"),
            text(16, 402, "Rank 11 is the first result left out.", "small"),
        ]
    )
    return figure(
        "One gain and one loss", " ".join(desc), 420, "\n".join(body), "\n".join(css)
    )


def describe_move(row):
    from rules import scored_rrf

    [doc] = row["gold"]
    scores = dict(scored_rrf(row["bm"], row["emb"]))
    fused = list(scores)
    entire = list(dict.fromkeys(row["emb"][:5] + fused))
    rival = fused[9]
    return {
        "qid": row["qid"],
        "doc": doc,
        "before": fused.index(doc) + 1,
        "after": entire.index(doc) + 1,
        "bm": row["bm"].index(doc) + 1 if doc in row["bm"] else None,
        "embedding": row["emb"].index(doc) + 1,
        "score": float(scores[doc]),
        "cutoff_doc": rival,
        "cutoff_score": float(scores[rival]),
        "cutoff_bm": row["bm"].index(rival) + 1 if rival in row["bm"] else None,
        "cutoff_embedding": row["emb"].index(rival) + 1
        if rival in row["emb"]
        else None,
        "prefix_present": sum(d in fused[:10] for d in row["emb"][:5]),
    }


def select_moves():
    cases = json.loads((RESULTS / "wiki-examples.json").read_text())["paraphrase"]
    source = (RESULTS / "wiki-rankings.jsonl").read_text().splitlines()
    rows = {q["qid"]: q for q in map(json.loads, source)}
    return [describe_move(rows[cases[key]["qid"]]) for key in ("first_drop", "loss")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moves-only", action="store_true")
    args = parser.parse_args()
    moves = select_moves()
    (RESULTS / "worked-moves.json").write_text(json.dumps(moves, indent=2) + "\n")
    (FOLDER / "two-moves-v1.svg").write_text(moves_svg(moves))
    if not args.moves_only:
        wiki = json.loads((RESULTS / "wiki-metrics.json").read_text())["groups"][
            "paraphrase"
        ]
        fiqa = json.loads((RESULTS / "fiqa-metrics.json").read_text())["groups"]["fiqa"]
        (FOLDER / "changes-v1.svg").write_text(changes_svg(wiki, fiqa))


if __name__ == "__main__":
    main()
