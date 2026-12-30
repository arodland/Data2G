"""data2g.modem: C++ (native/core/modem) against the Python reference.
Skips if the module isn't built; `pytest --native` errors instead.

Decisions must match exactly: header words and their order, which
hypothesis and band win, lock positions, CFO aliases, kc, shift, steps,
support, decoded payloads. Floats: the header correlation is float32 in
both, but numpy's BLAS sums in its own order, so values agree to a few
float32 ulps (CORR_TOL relative); everything downstream of the FFT-based
sync and the equalizer to 1e-9 of its scale (measured worst ~1e-12).
"""

import contextlib

import numpy as np
import pytest

from data2g import codes, config, hfchannel, modem
from data2g.config import ACQUIRE_REACH_HZ, BANDS, FS, SUBMODES

# 41 Hz on HF; inside FM's +-12.5 Hz search there (FM audio has no offset)
CFO_HZ = min(41.0, 0.8 * ACQUIRE_REACH_HZ)
from data2g.waveform import dsp

CORR_TOL = 1e-6
TOL = 1e-9
# modem's own functions: restored to Python together, so a reference call
# never reaches the native ones through module globals (--native)
OWN = ("crc6", "header_bits", "_signs", "_valid_words", "_valid_signs", "decode_header", "modulate",
       "modulate_bits", "burst_waveform", "ace_cells", "_bin_phase_step", "_demod_frames", "_read_header",
       "_copy_llr", "_best_header", "find_burst", "pilot_coherence", "find_copy", "_pilot_fold", "_cfo_aliases", "_copy_header",
       "receive", "resolve_alias", "data_channel", "noise_var", "soft_bits", "burst_soft", "slot_soft", "snr_db",
       "symbol_times", "demodulate", "decode_received")


@pytest.fixture
def py(reference):
    """py.<name>(...): modem's Python function, with every modem function
    it calls Python too."""
    class Py:
        def __getattr__(self, name):
            def call(*a, **k):
                with python_modem(reference):
                    return getattr(modem, name)(*a, **k)
            return call
    return Py()


@contextlib.contextmanager
def python_modem(reference):
    saved = {n: getattr(modem, n) for n in OWN}
    try:
        for n in OWN:
            setattr(modem, n, reference(modem, n))
        yield
    finally:
        for n, f in saved.items():
            setattr(modem, n, f)


def close(got, want, tol=TOL):
    want = np.asarray(want)
    s = max(float(np.max(np.abs(want))) if want.size else 0.0, 1.0)
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=tol * s)


def _payloads(spec, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.bytes(codes.payload_bytes(spec)) for _ in range(n)]


def _burst(name, n_cw=2, snr=12.0, preset=None, seed=1, cfo=23.0, pad=3000):
    spec = SUBMODES[name]
    from data2g import front  # (the burst behind its universal front: these read it at fixed offsets)

    x = np.concatenate([np.zeros(pad), modem.modulate(_payloads(spec, n_cw, seed), spec)[front.ofdm_lead():],
                        np.zeros(pad)])
    return hfchannel.apply_channel(x, snr_db=snr, freq_offset_hz=cfo, ppm=10, fading_preset=preset, seed=seed)


# --- header -----------------------------------------------------------------

def test_header_tables(native, py):
    N = native.modem
    assert [N.crc6(v) for v in range(1024)] == [py.crc6(v) for v in range(1024)]
    for band in modem.SYNC_BANDS:
        np.testing.assert_array_equal(N.valid_words(band), py._valid_words(band))
        np.testing.assert_array_equal(N.signs(py._valid_words(band), band), py._valid_signs(band))
        for (b, sub) in modem.BY_INDEX:
            if b == band:
                for n in (1, 7, modem.max_codewords(band)):
                    np.testing.assert_array_equal(N.header_bits(sub, n, band), py.header_bits(sub, n, band))
    acc = modem.Accept.of([n for n in ("qpsk-r1/2", "ack-1f", "w48-qpsk-r1/2", "n10-256l-r3/4", "n4-ack-2f")
                           if n in SUBMODES], max_secs=2.5,  # FM has no n4
                          min_score=0.2)
    for band in modem.SYNC_BANDS:
        np.testing.assert_array_equal(N.valid_words(band, acc), py._valid_words(band, acc))


@pytest.mark.parametrize("band", modem.SYNC_BANDS)
def test_decode_header_matches(native, py, band):
    """Random headers at -6..+3 dB per bit and pure noise: the same word,
    the score to float32 rounding. Near-ties (top two within 4 float32
    ulps, where the summation order could decide) occur in a few of these,
    mostly the noise-only reads, and are decided alike."""
    rng = np.random.default_rng(5)
    acc = modem.Accept.of(None, 4.0, 0.0)
    for i in range(300):
        words = py._valid_words(band)
        w = int(words[rng.integers(len(words))])
        x = py._signs(np.array([w]), band)[0].astype(float)
        sigma = [0.0, 0.7, 1.4, 2.0, 1e3][i % 5]
        soft = x + rng.normal(scale=sigma, size=x.shape) if sigma < 1e3 else rng.normal(size=x.shape)
        a = acc if i % 3 == 0 else None
        word, (spec, n), score = py.decode_header(soft, band, a)
        nw, (nname, nn), nscore = native.modem.decode_header(soft, band, a)
        assert (nw, nname, nn) == (word, spec.name, n)
        assert abs(nscore - score) <= CORR_TOL * max(abs(score), 1e-3)
        c_py = py._valid_signs(band, a) @ soft.astype(np.float32)
        c_n = native.modem.header_corr(soft, band, a)
        close(c_n, c_py, CORR_TOL)


# --- transmit -----------------------------------------------------------------

@pytest.mark.parametrize("name", list(SUBMODES))
def test_modulate_matches(native, py, name):
    spec = SUBMODES[name]
    pl = _payloads(spec, 2, spec.index + 1)
    want = py.modulate(pl, spec, [0, 1])
    close(native.modem.modulate(pl, name, [0, 1]), want, 1e-9)
    n_f = 2 * spec.frames_per_cw
    win, full = py.ace_cells(spec, n_f)
    np.testing.assert_array_equal(native.modem.ace_cells(name, n_f), full)


@pytest.mark.parametrize("tx_path", ["mic", "flat"])
def test_modulate_tx_path_matches(native, py, tx_path):
    """modem.TX_PATH: the FM transmit per radio path (flat: the tilt and no
    clipping from 16-QAM up; mic: the top modes' gain), every mode family;
    on HF both paths send the same."""
    for name, spec in SUBMODES.items():
        if spec.code != "ldpc" or spec.index % 3:  # every family, a third of the modes
            continue
        pl = _payloads(spec, 1, spec.index + 7)
        close(native.modem.modulate(pl, name, [0], tx_path), py.modulate(pl, spec, [0], tx_path), 1e-9)
    old = native.modem.tx_path()
    try:
        native.modem.set_tx_path(tx_path)
        assert native.modem.tx_path() == tx_path
        spec = next(s for s in SUBMODES.values() if s.code == "ldpc")
        pl = _payloads(spec, 1, 3)
        close(native.modem.modulate(pl, spec.name), py.modulate(pl, spec, None, tx_path), 1e-9)
        with pytest.raises(ValueError):
            native.modem.set_tx_path("loud")
    finally:
        native.modem.set_tx_path(old)


def test_burst_waveform_matches(native, py):
    rng = np.random.default_rng(2)
    for name in ("ack-1f", "qpsk-r1/2", "n4-ack-2f", "n10-qpsk-r1/5", "w48-16qam-r1/2"):
        if name not in SUBMODES:  # FM has no n4
            continue
        spec = SUBMODES[name]
        nc = BANDS[spec.band].nc
        data = np.exp(2j * np.pi * rng.random((3 * spec.frames_per_cw, 5, nc)))
        close(native.modem.burst_waveform(data, name), py.burst_waveform(data, spec), 1e-12)


# --- receive ------------------------------------------------------------------

RX_CASES = [("ack-1f", 1, 10.0, None), ("qpsk-r1/2", 2, 6.0, "mpp"), ("n4-ack-2f", 2, 0.0, None),
            ("n10-qpsk-r1/3", 1, 4.0, "mpp"), ("w48-16qam-r1/2", 3, 14.0, None), ("w48-64l-r1/2", 2, 20.0, "mpd"),
            ("polar-k96-f4", 3, -3.0, "mpd")]
RX_CASES = [c for c in RX_CASES if c[0] in SUBMODES]  # FM has no n4
if "f55" in BANDS:  # FM's own bands (FM profile)
    RX_CASES += [("f55-16qam-r47", 3, 16.0, None), ("f55-qpsk-r40", 2, 4.0, "mpp"), ("f108-64l-r67", 2, 22.0, None),
                 ("f108-qpsk-r21", 3, 0.0, "mpd")]


def same_received(n, r):
    for k in ("n_cw", "kc", "p0", "shift", "fold", "preamble_start", "band"):
        assert n[k] == r[k], k
    assert n["spec"] == r["spec"].name
    assert tuple(n["support"]) == tuple(r["support"])
    assert tuple(n["seen_support"]) == tuple(r["seen_support"])
    np.testing.assert_array_equal(n["steps"], r["steps"])
    s, f, metric, alts = n["acq"]
    assert (s, [a[0] for a in alts]) == (r["acq"].preamble_start, [a[0] for a in r["acq"].alternatives])
    close([f, metric, n["cfo"], n["phi_ref"]] + [a[1] for a in alts],
          [r["acq"].freq_offset, r["acq"].metric, r["cfo"], r["phi_ref"]] + [a[1] for a in r["acq"].alternatives])
    close(n["score"], r["score"], CORR_TOL)
    for k in ("raw", "hp"):
        close(n[k], r[k])
    for k in ("h", "mse", "n0", "n0_k", "n0_snr", "p_sig", "spread_hz", "filter_spread_hz", "clip_ratio", "gain"):
        close(n["est"][k], r["est"][k], 1e-8)
    assert n["est"]["band"] == r["est"]["band"] and n["est"]["slack"] == r["est"]["slack"]


@pytest.mark.skipif(config.EST_WINDOW == 0, reason="per-window channel estimates are FM's (config.EST_WINDOW)")
def test_windowed_data_channel_matches(native, py):
    """config.EST_WINDOW: each window of frames from its own pilots and one
    either side, stitched, the noise per frame; native as Python, on a
    pilot grid longer than several windows (the last one short)."""
    rng = np.random.default_rng(6)
    n_air, nc = 3 * config.EST_WINDOW + 3, BANDS["w48"].nc
    hp = (rng.normal(size=(n_air + 1, nc)) + 1j * rng.normal(size=(n_air + 1, nc))) * 0.05 + np.exp(
        2j * np.pi * rng.uniform(size=nc))
    est = py.data_channel(hp, (-3, 20), "w48", 0.1, None, None, n_air)
    nest = native.modem.data_channel(hp, (-3, 20), "w48", 0.1, None, None, n_air)
    assert est["n0_k"].shape == (n_air, 1, nc) and nest["n0_k"].shape == est["n0_k"].shape
    for k in ("h", "mse", "n0_k", "n0", "n0_snr", "p_sig", "spread_hz", "gain", "clip_ratio"):
        close(nest[k], est[k], 1e-8)
    whole = py.data_channel(hp[:config.EST_WINDOW + 2], (-3, 20), "w48", 0.1, None, None, n_air)
    assert est["n0_snr"] != whole["n0_snr"]  # every window's, not the first's


@pytest.mark.parametrize("name,n_cw,snr,preset", RX_CASES)
def test_receive_matches(native, py, name, n_cw, snr, preset):
    _receive_parity(native, py, _burst(name, n_cw, snr, preset, seed=n_cw + 3), name)


@pytest.mark.hf_only("HF w48 carrier frequencies (825/1440/2200 Hz at FS=8000)")
@pytest.mark.parametrize("tone_hz,preset", [(2200.0, None), (825.0, "mpp"), (1440.0, "mpp")])
def test_receive_matches_with_a_tone(native, py, tone_hz, preset):
    """A steady tone 25 dB over the floor in 50 Hz: the residual CFO's hot carriers, and with HF scattered pilots
    the hot carriers' noise and pilot weights."""
    from data2g.config import FS

    y = _burst("w48-qpsk-r1/3", 3, 8.0, preset, seed=4)
    sigma = np.sqrt(np.mean(y[3000:-3000] ** 2) / 10**0.8 / (2500 / (FS / 2)))  # the burst's noise, roughly
    y = y + np.sqrt(2 * sigma**2 * 50.0 / (FS / 2) * 10**2.5) * np.cos(2 * np.pi * tone_hz * np.arange(len(y)) / FS)
    _receive_parity(native, py, y, "w48-qpsk-r1/3")


@pytest.mark.hf_only("the w band's delay resolution: two paths 1.5 ms apart read as one")
def test_receive_matches_where_the_tracker_stepped_and_the_window_stayed(native, py):
    """Six codewords over two paths 1.5 ms apart: the timing tracker steps 4 samples and the window shift is 0,
    where native reuses its pilot-symbol pass and demodulates the other symbols afterwards. Those lacked
    demod_frames' phase for the steps, and raw was off by half its norm."""
    y = _burst("qpsk-r1/2", 6, 12.0, hfchannel.FadingPreset("two-path", 0.5, 1.5), seed=38)
    r = py.receive(y)
    assert r["shift"] == 0 and np.any(r["steps"])
    _receive_parity(native, py, y, "qpsk-r1/2")


def _receive_parity(native, py, y, name):
    r = py.receive(y)
    same_received(native.modem.receive(y), r)
    # the streaming path: head-limited search
    head = 3000 + config.LEADIN_SAMPLES + modem.receive_head(SUBMODES[name].sync_band)  # as receiver.Receiver
    same_received(native.modem.receive(y, [SUBMODES[name].sync_band], None, head), py.receive(
        y, [SUBMODES[name].sync_band], None, head))
    b, nb = py.decode_received(r), native.modem.decode_received(r)
    assert nb[1] == b.payloads and nb[2] == b.crc_ok
    close(nb[6], b.soft, 1e-8)
    close([nb[3], nb[5]], [b.freq_offset, b.snr_db], 1e-8)
    var = py.noise_var(r["est"]["h"], r["est"]) + r["est"]["mse"]
    close(native.modem.noise_var(r["est"]["h"], r["est"]["n0_k"], r["est"]["clip_ratio"]) + r["est"]["mse"], var)
    close(native.modem.soft_bits(r["raw"], r["est"]["h"], var, name), py.soft_bits(r["raw"], r["est"]["h"], var, r["spec"]))
    soft = py.burst_soft(r)
    close(native.modem.burst_soft(r), soft)
    for slot in {0, r["n_cw"] - 1}:
        close(py.slot_soft(r, r["est"], slot), soft[slot])
        close(native.modem.slot_soft(r, r["est"], slot), soft[slot])
    close(native.modem.snr_db(r["est"], r["band"]), py.snr_db(r["est"], r["band"]))
    for got, want in zip(native.modem.symbol_times(r), py.symbol_times(r)):
        np.testing.assert_array_equal(got, want)


def test_search_parts_match(native, py):
    """_best_header (complete and streaming), _read_header at each shift,
    the copy LLRs, _demod_frames with replayed steps, data_channel."""
    y = _burst("qpsk-r1/3", 1, 2.0, "mpd", seed=9)
    z0 = dsp.to_baseband(y)
    hd, acq, z = py._best_header(z0)
    nhd, nacq, nz = native.modem.best_header(z0)
    assert nhd["word"] == hd["word"] and nhd["start"] == hd["start"] and nacq[0] == acq.preamble_start
    close(nz, z)
    for k in (-2, 0, 1):
        a, b = native.modem.read_header(z, hd["start"] + k * config.M, "w"), py._read_header(z, hd["start"] + k * config.M, "w")
        assert (a["word"], a["pending_copy"]) == (b["word"], b["pending_copy"])
        assert (a["hdr"] is None) == (b["hdr"] is None)
        close(a["score"], b["score"], CORR_TOL)
        for f in ("y", "y_all", "h_pre", "h_first", "n0_pre", "n0_pre_k"):
            close(a[f], b[f])
    close(native.modem.copy_llr(z, hd["p0"] + config.FRAME_SAMPLES, "w", 4),
          py._copy_llr(z, hd["p0"] + config.FRAME_SAMPLES, "w", 4))
    assert native.modem.copy_llr(z, len(z), "w", 4) is None
    raw, hp, steps, slips = py._demod_frames(z, hd["p0"], 9, 3, 0.4)
    nraw, nhp, nsteps, nslips = native.modem.demod_frames(z, hd["p0"], 9, 3, 0.4)
    np.testing.assert_array_equal(nsteps, steps)
    np.testing.assert_array_equal(nslips, slips)
    close(nraw, raw)
    close(nhp, hp)
    fraw = py._demod_frames(z, hd["p0"], 9, 3, 0.4, fold=12)[0]
    close(native.modem.demod_frames(z, hd["p0"], 9, 3, 0.4, fold=12)[0], fraw)
    assert np.abs(fraw - raw).max() > 1e-3  # (the fold did something)
    replay = np.array([0, 1, 1, 0, -1, 0, 0, 2, 2, 2], float)
    close(native.modem.demod_frames(z, hd["p0"], 9, 0, 0.0, replay)[0], py._demod_frames(z, hd["p0"], 9, 0, 0.0, replay)[0])
    # a slip found (the sliding DFT against the matrix) and replayed (whole pilot rows)
    from data2g.waveform import ofdm
    bw = ofdm.band("w")
    rng_s = np.random.default_rng(3)
    syms_s = np.tile(bw.pilot, (9 * config.SYMS_PER_FRAME + 1, 1))
    for f_ in range(9):
        syms_s[f_ * config.SYMS_PER_FRAME + 1:(f_ + 1) * config.SYMS_PER_FRAME] = (
            rng_s.choice([-1, 1], (config.DATA_SYMS_PER_FRAME, bw.nc))
            + 1j * rng_s.choice([-1, 1], (config.DATA_SYMS_PER_FRAME, bw.nc))) / np.sqrt(2)
    xs = np.concatenate([np.zeros(3000), bw.modulate_symbols(syms_s), np.zeros(3000)])
    zs = dsp.to_baseband(hfchannel.awgn(xs, 15.0, seed=3))
    p0_s = 3000
    cut = p0_s + 4 * config.FRAME_SAMPLES + 300  # after frame 4's pilot
    zs = np.concatenate([zs[:cut], np.zeros(85), zs[cut:]])
    phi = py._bin_phase_step(bw.demod_window(zs, p0_s + config.NCP, modem.DEMOD_BACKOFF) / bw.pilot)
    raw, hp, steps, slips = py._demod_frames(zs, p0_s, 8, 0, phi)
    nraw, nhp, nsteps, nslips = native.modem.demod_frames(zs, p0_s, 8, 0, phi)
    assert slips[5] == 85 and not np.delete(slips, 5).any()
    np.testing.assert_array_equal(nslips, slips)
    close(nraw, raw)
    close(native.modem.demod_frames(zs, p0_s, 8, 0, phi, None, "w", slips)[0],
          py._demod_frames(zs, p0_s, 8, 0, phi, None, "w", slips)[0])
    est = py.data_channel(hp, (-3, 20), "w", 0.1, None, None, 8)
    nest = native.modem.data_channel(hp, (-3, 20), "w", 0.1, None, None, 8)
    for k in ("h", "mse", "n0", "gain", "clip_ratio"):
        close(nest[k], est[k], 1e-8)
    # a streaming buffer cut inside the header: both wait
    cut = hd["start"] + 1500
    for f in (py._best_header, native.modem.best_header):
        with pytest.raises(Exception, match="no preamble|still arriving|header decode"):
            f(z0[:cut], None, False)


def test_find_burst_and_noise(native, py):
    y = _burst("n10-qpsk-r1/5", 1, 3.0, None, seed=4)
    n = 9000 * FS // 8000  # 1.125 s
    a, b = native.modem.find_burst(y[:n]), py.find_burst(y[:n])
    assert {k: v for k, v in a.items() if k not in ("score", "cfo")} == \
        {k: (v.name if k == "spec" else v) for k, v in b.items() if k not in ("score", "cfo")}
    close([a["score"], a["cfo"]], [b["score"], b["cfo"]], CORR_TOL)
    lock = dict(b, spec=b["spec"].name)
    close(native.modem.pilot_coherence(y, lock, 8, True), py.pilot_coherence(y, b, 8, True))
    (cn, pn), (cp, pp) = native.modem.pilot_coherence(y, lock, 4, True, True), py.pilot_coherence(y, b, 4, True, True)
    close(cn, cp)
    close([pn], [pp])
    rng = np.random.default_rng(11)
    for band in modem.SYNC_BANDS:
        noise = rng.normal(size=16000)
        errs = []
        for f in (py.find_burst, native.modem.find_burst):
            try:
                f(noise, [band])
                errs.append(None)
            except Exception as e:  # modem.SyncError / native SyncError
                errs.append(str(e))
        assert errs[0] == errs[1]


@pytest.mark.parametrize("name,n_cw", [("ack-4f", 1), ("qpsk-r1/5", 1), ("w48-qpsk-r1/2", 3)])
def test_find_copy_matches(native, py, reference, name, n_cw):
    """Preamble and first header wiped: the copy lock, its CFO alias and
    the receive() it feeds."""
    spec = SUBMODES[name]
    x = modem.modulate(_payloads(spec, n_cw, 3), spec)
    h0 = config.LEADIN_SAMPLES
    x[h0:h0 + BANDS[spec.sync_band].preamble_samples + modem.header_samples(spec.sync_band)] = 0
    y = hfchannel.apply_channel(np.concatenate([np.zeros(2000), x, np.zeros(3000)]), snr_db=10, freq_offset_hz=-CFO_HZ,
                                seed=2)
    lock = py.find_copy(y, spec.sync_band)
    nlock, peak = native.modem.find_copy(y, spec.sync_band)
    assert lock is not None and nlock is not None
    for k in ("n_cw", "start", "end", "p0", "band", "copy"):
        assert nlock[k] == lock[k], k
    close([nlock["score"], nlock["cfo"], peak], [lock["score"], lock["cfo"], reference(modem, "find_copy").peak], CORR_TOL)
    same_received(native.modem.receive(y, None, None, None, nlock), py.receive(y, copy=lock))
    centre = 12.5 * np.round(lock["cfo"] / 12.5)
    d = np.exp(2j * np.pi * lock["cfo"] * config.FRAME_SAMPLES / config.FS)
    close(native.modem.cfo_aliases(d, centre), py._cfo_aliases(d, centre))


def test_pair_products_match(native, py):
    """pair_products, and find_copy from them (as from C): a burst, a tone, noise."""
    from data2g.waveform import ofdm, sync

    n = 3 * config.FS
    rng = np.random.default_rng(7)
    sigs = [_burst("qpsk-r1/2", 4, snr=-3.0, preset="mpp")[-n:],
            np.sin(2 * np.pi * 1510.0 * np.arange(n) / config.FS) + rng.normal(size=n), rng.normal(size=n)]
    for band in ("w", "n10"):
        for y in sigs:
            C = sync.repeat_corrs(dsp.to_baseband(y), sync.unit_template(ofdm.band(band)), list(sync.cfo_grid()))
            level = sync.noise_level(C)
            D = sync.pair_products(C, config.FRAME_SAMPLES, modem.COPY_PAIRS)
            close(native.waveform.pair_products(C, config.FRAME_SAMPLES, modem.COPY_PAIRS), D, CORR_TOL)
            lock, peak = native.modem.find_copy(y, band, None, C, level)  # from C, and from its products
            lock_d, peak_d = native.modem.find_copy(y, band, None, None, level, D)
            assert lock == lock_d
            close(peak_d, peak, CORR_TOL)


def test_demodulate_matches(native, py):
    y = _burst("w48-qpsk-r1/3", 4, 1.0, "mpp", seed=6)
    b, n = py.demodulate(y), native.modem.demodulate(y)
    assert n[0] == b.submode.name and n[1] == b.payloads and n[2] == b.crc_ok and n[4] == b.preamble_start


@pytest.mark.hf_only("w48/n4 HF bands and 800/825/1525 Hz tones from issue #330")
@pytest.mark.parametrize("name,n_cw,tone", [("w48-qpsk-r1/3", 4, 800.0), ("w48-qpsk-r1/3", 4, 825.0),
                                             ("n4-qpsk-r1/2", 1, 1525.0)])
def test_receive_with_in_band_tone_matches(native, py, name, n_cw, tone):
    """Python and native agree on coarse and residual CFO under strong on- and
    off-carrier tones (including n4 hosted on n10, issue #330)."""
    from scipy import signal

    spec = SUBMODES[name]
    pad = 2000
    x = np.concatenate([np.zeros(pad), modem.modulate(_payloads(spec, n_cw, 3), spec), np.zeros(pad)])
    peak = float(np.max(np.abs(signal.hilbert(x)) ** 2) / 2)
    sigma = np.sqrt(peak / 10 ** 0.5 * (FS / 2) / config.SNR_REF_BW_HZ / 10 ** (8.0 / 10))
    y = x + np.random.default_rng(5).normal(scale=sigma, size=len(x))
    amp = np.sqrt(2 * sigma**2 * 50.0 / (FS / 2) * 10 ** (25.0 / 10))
    y = y + amp * np.cos(2 * np.pi * tone * np.arange(len(y)) / FS + 0.7)
    same_received(native.modem.receive(y), py.receive(y))


def test_fold_track_matches(native):
    """The running fold: the same adds and subtractions in the same order,
    so the same sums bit for bit."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_modem import _fold_walk

    D, steps = _fold_walk(4)
    a_py, a_n = modem.FoldTrack(), native.modem.FoldTrack()
    for a, lo, hi in steps:
        np.testing.assert_array_equal(a_n.fold(D[:, a:], a, lo, hi), a_py.fold(D[:, a:], a, lo, hi))


def test_presence_matches(native, py):
    """OFDM presence helpers (presence_window, fold_presence, presence_verdict,
    pilot_presence, fold_verify, pilot_present) match Python across bursts,
    tones and noise."""
    from data2g.waveform import ofdm, sync

    n = 3 * config.FS
    win = int(1.75 * config.FS)
    rng = np.random.default_rng(19)
    sigs = [
        ("w", _burst("qpsk-r1/2", 8, snr=-3.0, preset="mpp")[2 * config.FS:2 * config.FS + n]),
        ("w", rng.normal(size=n)),
        ("w", np.sin(2 * np.pi * 1510.0 * np.arange(n) / config.FS) + rng.normal(size=n)),
        ("n10", _burst("n10-qpsk-r1/2", 8, snr=-3.0)[2 * config.FS:2 * config.FS + n]),
    ]
    if "n4-qpsk-r1/3" in SUBMODES:
        sigs.append(("n4" if "n4" in config.SC_BANDS else "n10",
                     _burst("n4-qpsk-r1/3", 8, snr=-3.0)[2 * config.FS:2 * config.FS + n]))
    for band, y in sigs:
        if band in config.SC_BANDS:
            c = modem.CombStream(band)
            c.feed(dsp.to_baseband(y, 0))
            a, D = c.products_from(0)
            xs = y[a:]
            pad_fr = (modem.COPY_PAIRS - 1) if c.intra is not None else modem.COPY_PAIRS
            D = D[:, :max(0, (len(xs) - modem.M + 1 - c.lag - pad_fr * config.FRAME_SAMPLES) // c.decim)]
            level, decim = c.level(), c.decim
            row_w = modem._copy_row_weights(c.row_levels(), c.intra[2]) if c.intra is not None else None
            assert native.modem.presence_window(D.shape[1], win, decim, pad_fr) == py.presence_window(
                D.shape[1], win, decim, pad_fr)
            t0_d, m = py.presence_window(D.shape[1], win, decim, pad_fr)
            FR_d = config.FRAME_SAMPLES // decim
            fold = D[:, t0_d:t0_d + m * FR_d].reshape(len(D), m, FR_d).sum(axis=1)
            fold = fold - fold.mean(axis=1, keepdims=True)
            close(native.modem.fold_presence(fold, level, m, row_w), py.fold_presence(fold, level, m, row_w), CORR_TOL)
            pk, ct = py.fold_presence(fold, level, m, row_w)
            assert native.modem.presence_verdict(pk, ct, m, band) == py.presence_verdict(pk, ct, m, band)
            fold_abs = np.roll(fold, (a // decim + t0_d) % FR_d, axis=1)
            assert native.modem.fold_verify(xs[t0_d * decim:], band, fold_abs, a + t0_d * decim, decim, row_w) == (
                py.fold_verify(xs[t0_d * decim:], band, fold_abs, a + t0_d * decim, decim, row_w))
            assert native.modem.pilot_present(D, level, win, xs, band, decim, a, row_w) == (
                py.pilot_present(D, level, win, xs, band, decim, a, row_w))
        else:
            C = sync.repeat_corrs(dsp.to_baseband(y), sync.unit_template(ofdm.band(band)), list(sync.cfo_grid()))
            level = sync.noise_level(C)
            D = sync.pair_products(C, config.FRAME_SAMPLES, modem.COPY_PAIRS)
            assert native.modem.presence_window(D.shape[1], win) == py.presence_window(D.shape[1], win)
            t0, m = py.presence_window(D.shape[1], win)
            fold = py._pilot_fold(D, t0, m)
            close(native.modem.fold_presence(fold, level, m), py.fold_presence(fold, level, m), CORR_TOL)
            close(native.modem.pilot_presence(D, level, win), py.pilot_presence(D, level, win), CORR_TOL)
            pk, ct = py.fold_presence(fold, level, m)
            assert native.modem.presence_verdict(pk, ct, m) == py.presence_verdict(pk, ct, m)
            assert native.modem.fold_verify(y[t0:], band, fold) == py.fold_verify(y[t0:], band, fold)
            assert native.modem.pilot_present(D, level, win, y, band) == py.pilot_present(D, level, win, y, band)


def test_connect_header_parity(native, py):
    """CONNECT header words (docs/pending-header.md): connect_hash, modulate,
    find_burst and find_copy carry and recover the callee hash identically."""
    for call in ("W1AW", " k2xyz-10 ", "n0call-15", "VE3ABC", "JA1XYZ-1"):
        for bits in (3, 5, 6):
            assert native.modem.connect_hash(call, bits) == config.connect_hash(call, bits)
    rng = np.random.default_rng(17)
    for (band, _idx), (mode, bits) in modem.CONNECT_HEADER.items():
        spec = config.SUBMODES[mode]
        h = config.connect_hash("K2XYZ-10", bits)
        payload = [rng.bytes(codes.payload_bytes(spec))]
        x_py = py.modulate(payload, spec, connect_hash=h)
        x_nat = native.modem.modulate(payload, mode, [], modem.TX_PATH, h)
        close(x_nat, x_py)
        y = np.concatenate([np.zeros(2000), x_py, np.zeros(2000)])
        l_py = py.find_burst(y)
        l_nat = native.modem.find_burst(y)
        assert l_py["spec"].name == l_nat["spec"] == mode
        assert l_py["n_cw"] == l_nat["n_cw"] == 1
        assert l_py["connect_hash"] == l_nat["connect_hash"] == h
        if band in config.HEADER_COPY_BANDS:
            # Wipe preamble and first header so find_copy recovers the connect word from the copy frame
            cut = 2000 + config.LEADIN_SAMPLES + config.BANDS[band].preamble_samples + modem.header_samples(band)
            y_cut = y.copy()
            y_cut[:cut] = 0.0
            c_py = py.find_copy(y_cut, band)
            c_nat, _ = native.modem.find_copy(y_cut, band)
            assert c_py is not None and c_nat is not None
            assert c_py["connect_hash"] == c_nat["connect_hash"] == h


@pytest.mark.parametrize("band", ["w48", "w", "n10", "n4"] if config.PROFILE == "hf" else ["f55", "f108"])
def test_header_wiener_matches(native, py, monkeypatch, band):
    """read_header with HEADER_WIENER on, from slow fading to 10 Hz and noise alone: the same word, score and
    verdict; and not simply the switch-off result (the scores move)."""
    from data2g.hfchannel import FadingPreset

    spec = next(s for s in config.SUBMODES.values() if s.band == band)
    moved = 0
    monkeypatch.setattr(modem, "HEADER_WIENER", True)
    for seed, (dop, snr) in enumerate([(0.5, 15.0), (2.0, 3.0), (10.0, 15.0), (20.0, 20.0), (1.0, -30.0)]):
        x = np.concatenate([np.zeros(2000), py.modulate([bytes(codes.payload_bytes(spec))], spec), np.zeros(2000)])
        y = hfchannel.apply_channel(x, snr_db=snr, fading_preset=FadingPreset("x", dop, 1.0), seed=seed)
        z = dsp.to_baseband(y)
        start = len(x) - 2000 - len(py.modulate_bits(np.zeros(spec.coded_bits, dtype=np.uint8), spec)) + config.LEADIN_SAMPLES
        sb = spec.sync_band
        was = native.modem.header_wiener()
        try:
            native.modem.set_header_wiener(False)
            off = native.modem.read_header(z, start, sb)
            native.modem.set_header_wiener(True)
            a = native.modem.read_header(z, start, sb)
        finally:
            native.modem.set_header_wiener(was)  # (DATA2G_HEADER_WIENER=1 runs the whole suite with it on)
        b = py._read_header(z, start, sb)
        assert (a["word"], a["hdr"] is None, a["pending_copy"]) == (b["word"], b["hdr"] is None, b["pending_copy"])
        close(a["score"], b["score"], CORR_TOL)
        moved += abs(a["score"] - off["score"]) > 1e-3
    assert moved >= 3


def test_header_wiener_default_matches(native):
    """Both sides start from the same default (or DATA2G_HEADER_WIENER): were they to differ, --native would
    quietly run modem in Python."""
    assert native.modem.header_wiener() == modem.HEADER_WIENER
