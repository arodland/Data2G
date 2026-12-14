"""scripts/cnp_outcome.session_weights (#498): a session's failed tries of a mode
weigh as much as another session's long run of successes, and every session keeps
its row count."""

import numpy as np
import pytest

pytest.importorskip("torch")
from scripts.cnp_outcome import session_weights  # noqa: E402


def test_failed_tries_weigh_as_much_as_a_long_run():
    # session 1 (16 dB): 2 rows of r2/3, 8 of r7/12; session 2 (17 dB): 8 of r2/3, 2 of r7/12
    seeds = np.array([1] * 10 + [2] * 10)
    cands = np.array(["r2/3"] * 2 + ["r7/12"] * 8 + ["r2/3"] * 8 + ["r7/12"] * 2)
    snrs = np.array([16.0] * 10 + [17.0] * 10)
    w = session_weights(seeds, cands, snrs, 1.0)
    r23 = cands == "r2/3"
    assert w[r23 & (seeds == 1)].sum() == pytest.approx(w[r23 & (seeds == 2)].sum())
    assert w[seeds == 1].sum() == pytest.approx(10) and w[seeds == 2].sum() == pytest.approx(10)
    assert np.all(session_weights(seeds, cands, snrs, 0.0) == 1.0)


def test_snr_bins_split_a_drifting_session():
    seeds = np.array([5] * 4)
    cands = np.array(["m"] * 4)
    w = session_weights(seeds, cands, np.array([10.0, 10.2, 10.1, 14.0]), 1.0)
    assert w[:3].sum() == pytest.approx(w[3]) and w.sum() == pytest.approx(4)
