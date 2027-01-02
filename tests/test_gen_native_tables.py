"""tools/gen_native_tables.py: what counts as a stale file."""

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "gen_native_tables.py"


@pytest.fixture(scope="module")
def same():
    spec = importlib.util.spec_from_file_location("gen_native_tables", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool.same


def test_another_cpus_last_bits_are_not_stale(same):
    # x86 and a Pi 5
    assert same(b"{1.4818995904328163, 2.5e-05, 7}", b"{1.4818995904328176, 2.5e-05, 7}")
    assert same(b"{0.017885312502908722}", b"{0.017885312502909072}")


@pytest.mark.parametrize("a, b", [
    (b"{1.5, 7}", b"{1.5, 8}"),  # an integer
    (b"{1.5}", b"{1.5000000001}"),
    (b"{1.5}", b"{-1.5}"),
    (b"{2.5e-05}", b"{2.5e-06}"),
    (b"{1.5}", b"{1.5, 1.5}"),
    (b'{"r1/2", 1.5}', b'{"r1/3", 1.5}'),
    (b"{1.5}", None),
    (None, b"{1.5}"),
])
def test_any_other_difference_is_stale(same, a, b):
    assert not same(a, b)


def test_no_file_wanted_and_none_there(same):
    assert same(None, None)
