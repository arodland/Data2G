"""FM TX gain (config.fm_tx_gain, #589): a burst's level known before it is built."""

import numpy as np
import pytest

from data2g import codes, config, constellation, modem
from data2g.arq.modes import MODES, SELECTABLE

pytestmark = pytest.mark.skipif(config.PROFILE != "fm", reason="FM's fixed gain")


@pytest.mark.parametrize("path", modem.TX_PATHS)
def test_every_burst_is_at_its_modes_level(path):
    """Within 0.25 dB of unit RMS (mic: config.FM_MIC_GAIN) for every selectable mode, one codeword or many."""
    for name in SELECTABLE:
        spec = MODES[name]
        want = config.FM_MIC_GAIN[constellation.bits_per_symbol(constellation.load(spec.constellation))] if path == "mic" else 1.0
        for n in (1, 2, 12):
            if n > modem.max_codewords(spec.sync_band):
                continue
            rng = np.random.default_rng([589, n])
            x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(n)], spec, tx_path=path)
            rms = np.sqrt(np.mean(x[modem.LEADIN_SAMPLES:len(x) - modem.LEADOUT_SAMPLES] ** 2))
            assert abs(20 * np.log10(rms / want)) < 0.25, (name, n)


def test_a_study_spec_goes_out_at_unit_rms():
    """Clip settings the table was not measured at: the burst's own RMS."""
    from dataclasses import replace

    spec = replace(modem.SUBMODES["qpsk-r1/2"], clip_headroom_db=3.0)
    x = modem.modulate([bytes(codes.payload_bytes(spec))] * 2, spec, tx_path="flat")
    assert np.mean(x[modem.LEADIN_SAMPLES:len(x) - modem.LEADOUT_SAMPLES] ** 2) == pytest.approx(1.0)
