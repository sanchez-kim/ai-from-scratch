"""Run one isolated part suite and distinguish failed expectations from other errors."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path.cwd().resolve()


def failed_expectation(info):
    if not isinstance(info.value, (AssertionError, pytest.fail.Exception)):
        return False
    # An assertion in the implementation itself is an error, not a test catching it.
    # Allow external assertion helpers such as numpy.testing.
    for frame in reversed(info.traceback):
        if isinstance(frame.path, Path) and frame.path.is_relative_to(ROOT):
            return frame.path.is_relative_to(ROOT / "tests")
    return False


class Results:
    def __init__(self):
        self.outcomes = {}

    def pytest_runtest_makereport(self, item, call):
        if call.when != "call":
            if call.excinfo:
                self.outcomes[item.nodeid] = "fixture error"
            return
        state = "passed"
        if call.excinfo:
            state = "assertion" if failed_expectation(call.excinfo) else call.excinfo.typename
        self.outcomes[item.nodeid] = state


if __name__ == "__main__":
    results = Results()
    status = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", "tests"], plugins=[results])
    if status not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
        sys.exit(status)
    if not results.outcomes or any(
        state in {"Skipped", "XFailed", "fixture error"} for state in results.outcomes.values()
    ):
        sys.exit("Incomplete test run")
    if bool(status) != any(state != "passed" for state in results.outcomes.values()):
        sys.exit("Unexpected pytest result")
    Path(sys.argv[1]).write_text(json.dumps(results.outcomes))
