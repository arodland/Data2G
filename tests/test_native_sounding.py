"""native/core/arq/sounding (the GUI's and web UI's live sounding) against scripts/sounding.py, whose decode
must read a recording of it: the same bursts, payloads and audio, sample for sample."""

import sys
from pathlib import Path

import numpy as np
import pytest

from data2g.arq.modes import MODES
from data2g.config import FS, PROFILE

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))  # as the other tests reach scripts/
import sounding as S  # noqa: E402

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="the live sounding is HF only")


def modes_of(native, which):
    return [n for n in MODES if MODES[n].band in native.sounding.bands(which)]


@pytest.mark.parametrize("key", [(0, 0, 0), (0, 99, 7), (3, 300, 1), (2**32 - 1, 1, 2)])
def test_random_bytes_are_numpys(native, key):
    want = np.random.default_rng(list(key)).integers(0, 256, 61, dtype=np.uint8)
    assert native.sounding.random_bytes(*key, 61) == bytes(want)


def test_sets(native):
    assert native.sounding.bands("narrow") == ["n4", "n10", "c8r50", "c16r25", "c8w50"]
    assert native.sounding.bands("wide") == ["w", "w48", "c32r62"]
    assert set(modes_of(native, "all")) == set(S.order())  # all: the script with no --bands
    with pytest.raises(ValueError):
        native.sounding.bands("fm")


@pytest.mark.parametrize("which", ["narrow", "wide", "all"])
def test_bursts_match(native, which):
    names = S.order(modes_of(native, which)) * 2
    want = [S.tx_burst(0, n, name) for n, name in enumerate(names)]
    got = native.sounding.bursts(which)
    assert [(b.submode, b.cap, [(tuple(s.mask_id), s.payload) for s in b.slots]) for b in want] == got


@pytest.mark.parametrize("which,rounds", [("narrow", 2), ("wide", 2), ("wide", 1), ("wide", 5)])
def test_audio_matches(native, which, rounds):
    """wide x5 is over 10 minutes: an ID goes between two of its rounds."""
    want, _ = S.sequence("W1AW", reps=rounds, modes=modes_of(native, which))
    got = native.sounding.audio("W1AW", which, rounds)
    assert len(got) == len(want) == native.sounding.samples("W1AW", which, rounds)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_all_has_its_ids_within_ten_minutes(native):
    assert native.sounding.samples("VK2ABC/P", "all") / FS < 600  # a CW ID at each end only


def test_rounds_are_bounded(native):
    for rounds in (0, 11):
        with pytest.raises(ValueError):
            native.sounding.samples("W1AW", "wide", rounds)
