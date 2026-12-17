"""scripts/floor_code_study.py's kernels against the installed floor header (data2g.front)."""

import sys
from pathlib import Path

import numpy as np

from data2g import front

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import design_floor_header as old
import floor_code_study as st


def test_scores_are_the_floor_headers():
    """The Walsh-Hadamard read is the sum over each word's tones (front._words, for the words whose CRC is right)."""
    code = st.Code(st.seed_code())
    metric = np.random.default_rng(1).random((st.N_SYM, st.M))
    info = (np.arange(1 << front.HDR_K)[:, None] >> np.arange(front.HDR_K - 1, -1, -1) & 1).astype(np.uint8)
    at = np.array([v << front.HDR_CRC | int(front.crc8(b) @ (1 << np.arange(front.HDR_CRC)[::-1])) for v, b in enumerate(info)])
    np.testing.assert_allclose(code.scores(metric)[at], metric[np.arange(st.N_SYM), front._words()].sum(axis=1), atol=1e-9)
    for v in (0, 1, 0x800, 0xFFF, 1234):
        assert (code.tones(int(at[v])) == front._words()[v]).all()


def test_spectrum_is_the_exhaustive_one():
    G = st.seed_code()
    sp = st.spectrum(G)
    assert sp[0] == 1 and sp.sum() == 1 << st.K
    assert (sp[1:] == old.spectrum(G)[1:]).all()
    assert st.dmin_score(sp) == old.score(old.spectrum(G)) == (14, -1, -9)


def test_gf16_codes_are_gf16_linear():
    """Every word's GF(16) multiples are words: the weight spectrum's nonzero counts are multiples of 15."""
    g = np.random.default_rng(2).integers(0, 16, (5, st.N_SYM)).astype(np.uint8)
    sp = st.spectrum(st.gf16_binary(g))
    assert sp[0] == 1 and (sp[1:] % 15 == 0).all()


def test_pairwise_error_at_one_symbol():
    g = 10 ** 0.3
    assert np.isclose(st.pep("awgn", 3.0)[1], 0.5 * np.exp(-g / 2))
    assert np.isclose(st.pep("ray", 3.0)[1], 1 / (2 + g))
