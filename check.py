"""Run every part's own test suite without changing the saved measurements."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Let uv prepare the locked environments. Default uses existing .venv folders.",
    )
    parser.add_argument(
        "--mutations",
        action="store_true",
        default=os.environ.get("GITHUB_ACTIONS") == "true",
        help="Run the mutation checks after the ordinary tests. Enabled on GitHub Actions.",
    )
    args = parser.parse_args()
    parts = sorted(p for p in ROOT.glob("[0-9][0-9]-*") if p.is_dir())
    if not parts:
        parser.error("No part directories")
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    failed = []
    for folder in parts:
        print(f"\n{folder.name}", flush=True)
        local = folder / ".venv" / "bin" / "python"
        if not all((folder / name).is_file() for name in ("pyproject.toml", "uv.lock")):
            print("Missing project or lock file")
            failed.append(folder.name)
            continue
        if not args.sync and not local.is_file():
            print(
                "Missing environment. To prepare locked dependencies, run python3 check.py --sync"
            )
            failed.append(folder.name)
            continue
        prefix = (
            ["uv", "run", "--locked", "--python", "3.12", "python"] if args.sync else [str(local)]
        )
        res = subprocess.run(
            [*prefix, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=folder,
            env=env,
            check=False,
        )
        if res.returncode:
            failed.append(folder.name)
    checks = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "checks"],
        cwd=ROOT,
        env=env,
        check=False,
    )
    if checks.returncode:
        failed.append("checks")
    if failed:
        sys.exit("Failures: " + ", ".join(failed))
    print(f"{len(parts)} part suites and repository checks passed.", flush=True)
    if args.mutations:
        print("Checking known faults and equivalent implementations", flush=True)
        result = subprocess.run(
            [sys.executable, "-B", ROOT / "checks" / "mutations.py"],
            cwd=ROOT,
            env=env,
            check=False,
        )
        if result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
