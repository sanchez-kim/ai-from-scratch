"""Run the part tests against known mistakes in disposable copies of the code."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sources(part):
    # No private datasets, local environments, weights or measurement outputs.
    paths = [part / "pyproject.toml"]
    for base, dirs, files in part.walk():
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".") and d not in {"__pycache__", "results", "data", "checkpoints"}
        ]
        paths.extend(base / f for f in files if f.endswith(".py") and not f.startswith("."))
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError(f"{part.name}: expected regular source files")
    return {p.relative_to(part).as_posix(): p.read_text() for p in paths}


def run(python, files, edit=None):
    # A new interpreter per edit also resets extension modules and random state.
    with tempfile.TemporaryDirectory(prefix="series-check-") as tmp:
        work = Path(tmp)
        if edit:
            path, old, new = edit["file"], edit["old"], edit["new"]
            if path not in files or not path.endswith(".py") or "tests" in Path(path).parts:
                raise ValueError(f"Invalid target {path}")
            if not old or old == new or files[path].count(old) != 1:
                raise ValueError(f"Review {edit['id']} in {path}: expected one matching edit")
            source = files[path].replace(old, new)
            compile(source, path, "exec")
            files = {**files, path: source}
        for name, text in files.items():
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        result = work / "outcomes.json"
        proc = subprocess.run(
            [python, "-I", "-B", HERE / "_probe.py", result],
            cwd=work,
            env={
                **{k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ},
                "PYTEST_ADDOPTS": "",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            },
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=150,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(
                f"Incomplete run for {edit['id'] if edit else 'baseline'}\n{proc.stdout[-1600:]}"
            )
        return json.loads(result.read_text())


def audit(catalogue):
    part = ROOT / catalogue.stem
    python = part / ".venv/bin/python"
    if not python.is_file():
        raise ValueError("Prepare the locked dependencies with python3 check.py --sync")
    files = sources(part)
    rows = [json.loads(line) for line in catalogue.read_text().splitlines() if line.strip()]
    controls = sum(1 for row in rows if row.get("control"))
    if not 0 < controls < len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{part.name}: require distinct cases and both faults and controls")
    baseline = run(python, files)
    if any(v != "passed" for v in baseline.values()):
        raise RuntimeError(f"{part.name}: original code must pass in isolation first")
    hits = {name: [] for name in baseline}
    failures = []
    for edit in rows:
        outcome = run(python, files, edit)
        label = edit["id"]
        if baseline.keys() != outcome.keys():
            raise RuntimeError(f"{label}: the selected tests changed")
        if edit.get("control"):
            if outcome != baseline:
                failures.append(f"{label}: rejected an equivalent implementation")
            continue
        detected = [name for name, state in outcome.items() if state == "assertion"]
        if not detected:
            reason = "all tests passed" if outcome == baseline else "exception only"
            failures.append(f"{label} in {edit['file']}: {reason}")
        for name in detected:
            hits[name].append(label)
    unseen = [name for name, cases in hits.items() if not cases]
    print(
        f"{part.name}: {len(hits)} tests, {len(rows) - controls} faults, valid alternatives: {controls}",
        flush=True,
    )
    for problem in failures:
        print(f"  FAIL  {problem}")
    for name in unseen:
        print(f"  REVIEW  No matching fault for {name}")
    return {"tests": hits, "failures": failures, "unmatched": unseen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, help="Audit one part, for example 9")
    parser.add_argument(
        "--json", action="store_true", help="Write a per-test JSON report to stdout"
    )
    args = parser.parse_args()
    pattern = "[0-9][0-9]-*" if args.part is None else f"{args.part:02d}-*"
    parts = sorted(p for p in ROOT.glob(pattern) if p.is_dir())
    if not parts or (args.part is not None and len(parts) != 1):
        parser.error("Expected an existing part number")
    reports = {}
    for part in parts:
        catalogue = HERE / "mutations" / (part.name + ".jsonl")
        if not catalogue.is_file():
            raise ValueError(f"Missing fault catalogue for {part.name}")
        with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
            reports[part.name] = audit(catalogue)
    if args.json:
        print(json.dumps(reports, sort_keys=True))
    if any(r["failures"] for r in reports.values()):
        return 1
    if any(r["unmatched"] for r in reports.values()):
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        RuntimeError,
        SyntaxError,
        ValueError,
        KeyError,
        subprocess.TimeoutExpired,
    ) as exc:
        sys.exit(str(exc))
