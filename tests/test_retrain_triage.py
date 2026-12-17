"""scripts/retrain_triage.py's statistic: a bin is flagged when its residual moved, and only then."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import retrain_triage as rt


def _set(rng, p_bin1, sessions=200, per=20):
    """Two bins; outcomes Bernoulli(0.8) in bin 0 and `p_bin1` in bin 1, the model predicting 0.8 everywhere."""
    seed = np.repeat(np.arange(sessions), per)
    key = np.stack([np.zeros(len(seed), int), rng.integers(0, 2, len(seed)), np.zeros(len(seed), int)], 1)
    ok = rng.random(len(seed)) < np.where(key[:, 1] == 1, p_bin1, 0.8)
    return rt.residual(key, ok - 0.8, np.ones(len(seed)), seed)


def test_only_the_bin_that_moved_is_flagged():
    rng = np.random.default_rng(1)
    rows = rt.moved(_set(rng, 0.8), _set(rng, 0.9))
    assert [(k[1], flag) for k, *_, flag in rows] == [(0, False), (1, True)]
    shift = rows[1][3]
    assert abs(shift - 0.1) < 3 * rows[1][4]


def test_sessions_that_fail_together_widen_the_se():
    """Whole sessions good or bad: the SE is the between-session one, about sqrt(per) times the row-wise."""
    rng = np.random.default_rng(2)
    seed = np.repeat(np.arange(100), 25)
    ok = np.repeat(rng.random(100) < 0.5, 25).astype(float)
    key = np.zeros((len(seed), 3), int)
    (_, se, n, w), = rt.residual(key, ok - 0.5, np.ones(len(seed)), seed).values()
    assert n == 100 and w == 2500
    assert 0.04 < se < 0.06  # 0.5 / sqrt(100) = 0.05; row-wise it would be 0.01


def test_thin_bins_are_left_out():
    rng = np.random.default_rng(3)
    assert rt.moved(_set(rng, 0.8, sessions=rt.MIN_SESSIONS - 1), _set(rng, 0.2)) == []


def test_sessions_without_weight_do_not_count():
    """The codeword head: a session whose bursts were all unusable has no codewords in the bin."""
    seed = np.arange(100)
    weight = (seed < 10).astype(float)
    (mean, _, n, w), = rt.residual(np.zeros((100, 3), int), 0.1 * weight, weight, seed).values()
    assert (n, w) == (10, 10) and abs(mean - 0.1) < 1e-12
