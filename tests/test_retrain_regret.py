"""scripts/retrain_regret.py: the regret of the ensemble-mean pick."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))  # CI's `pytest` has no repo root on sys.path
from retrain_regret import regret  # noqa: E402


def test_regret_is_zero_where_members_agree_and_counts_goodput_where_not():
    # 2 members, 2 rows, 2 choices. Row 0: both prefer choice 0. Row 1: they prefer different ones;
    # the mean picks choice 0 (55 against 50), member 1 gives up 100 - 10 there.
    value = np.array([[[10.0, 5.0], [100.0, 0.0]],
                      [[8.0, 1.0], [10.0, 100.0]]])
    reg, best = regret(value)
    assert reg.tolist() == [0.0, 45.0]
    assert best.tolist() == [9.0, 100.0]
