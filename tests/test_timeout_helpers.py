"""The timeout helper without pytest-timeout (an older venv that missed ``uv sync``)."""

from __future__ import annotations

import pytest

pytest_plugins = ["pytester"]


def test_a_run_without_pytest_timeout_warns_once_and_passes(pytester: pytest.Pytester):
    pytester.makepyfile("def test_ok():\n    assert True\n")
    result = pytester.runpytest_inprocess("-p", "timeout_helpers", "-p", "no:timeout", "-n", "0")
    result.assert_outcomes(passed=1)  # no INTERNALERROR: unknown configuration value 'timeout'
    warning = [line for line in result.errlines if "pytest-timeout" in line]
    assert len(warning) == 1 and "uv sync" in warning[0]
