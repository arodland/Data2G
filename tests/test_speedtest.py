"""scripts/cpu_profile/speedtest.py end to end: a transfer that completes
reports its rate; one on a dead channel fails at connect, exit 1."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts/cpu_profile/speedtest.py"


def speedtest(*args):
    # (off unless a test asks: the suite also runs with DATA2G_SINGLE_CARRIER=1, which tags every line)
    return subprocess.run([sys.executable, str(SCRIPT), "--no-single-carrier", *args],
                          capture_output=True, text=True, timeout=600)


def test_bulk_transfer_reports_rate():
    r = speedtest("awgn", "20", "--bytes", "2000")
    assert r.returncode == 0, r.stderr
    assert "2000 B in" in r.stdout and "bit/s" in r.stdout and "B/min" in r.stdout


def test_reverse_bulk_transfer_reports_rate():
    r = speedtest("awgn", "20", "--bytes", "2000", "--reverse")
    assert r.returncode == 0, r.stderr
    assert "reverse:" in r.stdout and "2000 B in" in r.stdout and "bit/s" in r.stdout


def test_both_ways_bulk_transfer_reports_each_direction():
    r = speedtest("awgn", "20", "--bytes", "2001", "--both")
    assert r.returncode == 0, r.stderr
    assert "both:" in r.stdout and "2001 B in" in r.stdout and "A->B" in r.stdout and "B->A" in r.stdout


def test_dead_channel_fails_during_connect():
    r = speedtest("awgn", "-20", "--bytes", "2000")
    assert r.returncode == 1 and "FAILED during connect" in r.stdout


@pytest.mark.hf_only("FM has no single-carrier modes")
def test_single_carrier_reaches_both_stations():
    r = speedtest("awgn", "15", "--bytes", "6000", "--single-carrier")
    assert r.returncode == 0, r.stderr
    assert "single carrier:" in r.stdout and "sc24-" in r.stdout  # the tag, and the sender's modes
