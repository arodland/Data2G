"""scripts/floor_code_study.py's kernels against the installed floor header (data2g.front)."""

import sys
from pathlib import Path

import numpy as np

from data2g import front

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import design_floor_header as old
import floor_code_study as st


def test_scores_are_read_floor_headers():
    """The Walsh-Hadamard read is front.read_floor_header's sum over the book, word for word."""
    code = st.Code(st.seed_code())
    metric = np.random.default_rng(1).random((st.N_SYM, st.M))
    want = metric[np.arange(st.N_SYM), front._book()].sum(axis=1)
    np.testing.assert_allclose(code.scores(metric), want, atol=1e-9)
    for word in (0, 1, 0x80000, 0xFFFFF, 123456):
        assert (code.tones(word) == front._book()[word]).all()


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
