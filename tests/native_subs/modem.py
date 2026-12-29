"""`pytest --native` substitutions for data2g.modem. See __init__.py."""


def substitutions(native):
    """data2g.modem: header codes and ML decode, modulation, the burst and
    header-copy searches, receive and decode. Submodes cross by name; a spec
    that isn't the configured one, a patched PROTOCOL_VERSION or
    HEADER_MIN_SCORE (both compiled in), or a non-array input stays in
    Python. Results come back as Python's dicts, SubmodeSpecs restored."""
    import functools

    import numpy as np

    from data2g import config, front, modem
    from data2g.waveform import sync

    from . import sc_same

    N, W = native.modem, native.waveform
    names = ("crc6", "header_bits", "_signs", "_valid_words", "_valid_signs", "decode_header", "modulate",
             "modulate_bits", "burst_waveform", "ace_cells", "_bin_phase_step", "_demod_frames", "_read_header",
             "_copy_llr", "_best_header", "find_burst", "pilot_coherence", "find_copy", "presence_window",
             "fold_presence", "presence_verdict", "pilot_presence", "fold_verify", "pilot_present", "_cfo_aliases",
             "_copy_header", "receive", "resolve_alias", "data_channel", "noise_var", "soft_bits", "burst_soft",
             "slot_soft", "snr_db", "symbol_times", "demodulate", "decode_received", "sc_refine")
    py = {k: getattr(modem, k) for k in names}
    min_score = dict(modem.HEADER_MIN_SCORE)
    rotate0 = config.CELL_ROTATE  # compiled into native (codes.spread's rotation)

    def same_config():
        return (modem.PROTOCOL_VERSION == config.PROTOCOL_VERSION and modem.HEADER_MIN_SCORE == min_score
                and sc_same() and native.front.enabled() == front.ENABLED  # (the universal front's switch)
                and N.header_wiener() == modem.HEADER_WIENER  # (a test that patches one side runs in Python)
                and N.sc_var_scale() == modem.SC_VAR_SCALE
                and config.CELL_ROTATE == rotate0)  # (codes.spread's rotation, compiled in)

    def own(spec):
        return spec in config.SUBMODES if isinstance(spec, str) else config.SUBMODES.get(spec.name) == spec

    def specs(d):
        return None if d is None else dict(d, spec=config.SUBMODES[d["spec"]])

    def header(t):
        word, (name, n_cw), score = t
        return word, (config.SUBMODES[name], n_cw), score

    def hdr_dict(d):
        return dict(d, hdr=None if d["hdr"] is None else (config.SUBMODES[d["hdr"][0]], d["hdr"][1]))

    def acq(t):
        start, f, metric, alts = t
        return sync.Acquisition(preamble_start=start, freq_offset=f, metric=metric, alternatives=alts)

    def guarded(name, test=lambda *a, **k: True):
        """The decorated native function unless the config is patched or
        test(...) fails; C++ SyncError becomes modem.SyncError."""
        def wrap(fn):
            @functools.wraps(py[name])
            def call(*a, **k):
                if not (same_config() and test(*a, **k)):
                    return py[name](*a, **k)
                try:
                    return fn(*a, **k)
                except W.SyncError as e:
                    raise sync.SyncError(str(e)) from None
            return call
        return wrap

    def bands_arg(bands):
        return None if bands is None else list(bands)

    def lock_ok(lock):
        return own(lock["spec"])

    def f64(x):
        return np.asarray(x, dtype=np.float64)

    @guarded("crc6")
    def crc6(v):
        return N.crc6(int(v))

    @guarded("header_bits")
    def header_bits(submode, n_cw, band="w"):
        return N.header_bits(int(submode), int(n_cw), band)

    @guarded("_signs")
    def _signs(words, band):
        return N.signs(np.asarray(words, dtype=np.int64), band)

    @functools.lru_cache(maxsize=None)
    def _valid_words(band, accept=None):
        if not same_config():
            return py["_valid_words"](band, accept)
        out = N.valid_words(band, accept)
        out.setflags(write=False)
        return out

    @functools.lru_cache(maxsize=None)
    def _valid_signs(band, accept=None):
        if not same_config():
            return py["_valid_signs"](band, accept)
        out = N.signs(_valid_words(band, accept), band)
        out.setflags(write=False)
        return out

    @guarded("decode_header")
    def decode_header(soft, band="w", accept=None):
        return header(N.decode_header(f64(soft).reshape(-1), band, accept))

    # tx_path None: Python's station setting (modem.TX_PATH), read at each call
    @guarded("modulate", lambda payloads, submode, rvs=None, tx_path=None, connect_hash=None: own(submode))
    def modulate(payloads, submode, rvs=None, tx_path=None, connect_hash=None):
        top = config.max_codewords((config.SUBMODES[submode] if isinstance(submode, str) else submode).sync_band)
        if not 1 <= len(payloads) <= top:
            raise ValueError(f"1..{top} codewords per burst, got {len(payloads)}")
        return N.modulate([bytes(p) for p in payloads], submode, list(rvs or [0] * len(payloads)),
                          tx_path or modem.TX_PATH, connect_hash)

    @guarded("modulate_bits", lambda bits, spec, tx_path=None, connect_hash=None: own(spec) and isinstance(bits, np.ndarray))
    def modulate_bits(bits, spec, tx_path=None, connect_hash=None):
        return N.modulate_bits(np.asarray(bits, dtype=np.uint8).reshape(-1), spec, tx_path or modem.TX_PATH,
                               connect_hash)

    @guarded("burst_waveform",
             lambda data, spec, connect_hash=None, ace_dirs=None, headroom=None, bits_per_sym=0:
                 own(spec) and ace_dirs is None)
    def burst_waveform(data, spec, connect_hash=None, ace_dirs=None, headroom=None, bits_per_sym=0):
        return N.burst_waveform(np.asarray(data, dtype=complex), spec, connect_hash)

    @guarded("ace_cells", lambda spec, n_f: own(spec))
    def ace_cells(spec, n_f):
        full = N.ace_cells(spec, int(n_f))
        return full[:, config.NCP:], full

    @guarded("_demod_frames")
    def _demod_frames(z, p, n_f, shift, phi_ref, steps_in=None, band="w", slips_in=None, pil=None, close_at=None,
                      fold=0):
        return N.demod_frames(z, int(p), int(n_f), int(shift), float(phi_ref), steps_in, band, slips_in,
                              None if pil is None else np.asarray(pil, dtype=np.int64),
                              None if close_at is None else int(close_at), int(fold))

    @guarded("_read_header")
    def _read_header(z, start, band="w", accept=None):
        return hdr_dict(N.read_header(z, int(start), band, accept))

    @guarded("_copy_llr")
    def _copy_llr(z, p, band, n_hdr):
        return N.copy_llr(z, int(p), band, int(n_hdr))

    @guarded("_best_header")
    def _best_header(z0, bands=None, complete=True, accept=None, stats=None, final=False):
        hd, a, z = N.best_header(z0, bands_arg(bands), complete, accept, stats, final)
        return hdr_dict(hd), acq(a), z

    @guarded("find_burst")
    def find_burst(x, bands=None, accept=None, stats=None):
        return specs(N.find_burst(f64(x), bands_arg(bands), accept, stats))

    @guarded("pilot_coherence", lambda x, lock, *a, **k: lock_ok(lock))
    def pilot_coherence(x, lock, n_max=8, latest=False, pattern=False):
        return N.pilot_coherence(f64(x), lock, int(n_max), bool(latest), bool(pattern))

    # comb (scattered pilots' own passes): Python's recursion; native's find_copy makes them itself
    @guarded("find_copy", lambda *a, comb=None, **k: comb is None)
    def find_copy(x, band, accept=None, C=None, level=None, D=None, fold=None, comb=None):
        lock, peak = N.find_copy(f64(x), band, accept, C, level, D, fold)
        if peak is not None:
            py["find_copy"].peak = find_copy.peak = peak
        return specs(lock)

    @guarded("fold_verify")
    def fold_verify(x, band, fold, fold_phase0=0, decim=1, row_w=None):
        return N.fold_verify(f64(x), band, np.asarray(fold, dtype=complex), int(fold_phase0), int(decim),
                             None if row_w is None else f64(row_w))

    @guarded("pilot_present")
    def pilot_present(D, level, window, x=None, band=None, decim=1, stream_lo=0, row_w=None):
        return N.pilot_present(np.asarray(D, dtype=complex), float(level), int(window),
                               None if x is None else f64(x), band, int(decim), int(stream_lo),
                               None if row_w is None else f64(row_w))

    @guarded("_copy_header", lambda z, lock: lock_ok(lock))
    def _copy_header(z, lock):
        return hdr_dict(N.copy_header(z, lock))

    @guarded("receive", lambda x, bands=None, accept=None, head=None, copy=None, known=None, partial=False:
             (known is None or own(known["spec"])) and (copy is None or lock_ok(copy)))
    def receive(x, bands=None, accept=None, head=None, copy=None, known=None, partial=False):
        if known is not None:
            known = dict(start=int(known["start"]), cfo=float(known["cfo"]), spec=known["spec"].name,
                         n_cw=int(known["n_cw"]))
        d = N.receive(f64(x), bands_arg(bands), accept, None if head is None else int(head), copy, bool(partial),
                      known)
        return dict(d, spec=config.SUBMODES[d["spec"]], acq=acq(d["acq"]))

    @guarded("data_channel", lambda h_pilot, support, band="w", *a, **k: band in config.BANDS)
    def data_channel(h_pilot, support, band="w", n0_pre=np.inf, clip=None, n0_pre_k=None, n_frames=None, _whole=False):
        if _whole:  # Python's own per-window call (config.EST_WINDOW): native would window the window again
            return py["data_channel"](h_pilot, support, band, n0_pre, clip, n0_pre_k, n_frames, _whole=True)
        return N.data_channel(h_pilot, tuple(map(int, support)), band, float(n0_pre), clip, n0_pre_k, n_frames)

    @guarded("noise_var", lambda h, est: isinstance(h, np.ndarray) and h.ndim >= 1)
    def noise_var(h, est):
        n0 = f64(est.get("n0_k", est["n0"]))
        if np.ndim(n0) == 3:  # per frame (config.EST_WINDOW): native reads it by h's rows, frame = row // 5
            if h.ndim != 3 or h.shape[0] != n0.shape[0]:
                return py["noise_var"](h, est)
            return N.noise_var(h, np.ascontiguousarray(n0).reshape(-1), float(est["clip_ratio"]))
        return N.noise_var(h, np.broadcast_to(n0, h.shape[-1:]), float(est["clip_ratio"]))

    @guarded("soft_bits", lambda raw, h, var, spec: own(spec) and all(isinstance(a, np.ndarray) for a in (raw, h)))
    def soft_bits(raw, h, var, spec):
        return N.soft_bits(raw, h, np.broadcast_to(var, h.shape), spec)

    def arrays(r, est=None):
        return own(r["spec"]) and all(isinstance(e["h"], np.ndarray) for e in (r["est"], est or r["est"]))

    @guarded("burst_soft", arrays)
    def burst_soft(r, est=None):
        return N.burst_soft(r, est)

    @guarded("slot_soft", lambda r, est, slot: arrays(r, est))
    def slot_soft(r, est, slot):
        return N.slot_soft(r, est, int(slot))

    @guarded("snr_db", lambda est, band: band in config.BANDS)
    def snr_db(est, band):
        return N.snr_db(est, band)

    @guarded("symbol_times", lambda r: own(r["spec"]))
    def symbol_times(r):
        return N.symbol_times(r)

    @guarded("sc_refine", lambda r, z, w: own(r["spec"]))
    def sc_refine(r, z, w):
        return N.sc_refine(r, np.asarray(z, dtype=complex), np.asarray(w, dtype=np.float64))

    def burst(t):
        name, payloads, ok, f, start, snr, soft = t
        return modem.Burst(submode=config.SUBMODES[name], payloads=payloads, crc_ok=ok, freq_offset=f,
                           preamble_start=start, snr_db=snr, soft=soft)

    @guarded("decode_received", lambda r: own(r["spec"]) and isinstance(r["est"].get("h"), np.ndarray))
    def decode_received(r):
        return burst(N.decode_received(r))

    @guarded("demodulate")
    def demodulate(x, bands=None, accept=None):
        return burst(N.demodulate(f64(x), bands_arg(bands), accept))

    small = {
        "_bin_phase_step": lambda h: N.bin_phase_step(np.asarray(h, complex)),
        "_cfo_aliases": lambda d, centre, lag=config.FRAME_SAMPLES: N.cfo_aliases(complex(d), float(centre), int(lag)),
        "resolve_alias": lambda fine, coarse: N.resolve_alias(float(fine), float(coarse)),
        "presence_window": lambda dcols, window, decim=1, pad_frames=None: N.presence_window(
            int(dcols), int(window), int(decim), modem.COPY_PAIRS if pad_frames is None else int(pad_frames)),
        "fold_presence": lambda fold, level, m, row_w=None: N.fold_presence(
            np.asarray(fold, complex), float(level), int(m), None if row_w is None else f64(row_w)),
        "presence_verdict": lambda peak, contrast, m, band="": N.presence_verdict(float(peak), float(contrast), int(m), band),
        "pilot_presence": lambda D, level, window: N.pilot_presence(np.asarray(D, complex), float(level), int(window)),
    }
    return {
        **{(modem, k): guarded(k)(fn) for k, fn in small.items()},
        **{(modem, k): v for k, v in {
            "crc6": crc6, "header_bits": header_bits, "_signs": _signs, "_valid_words": _valid_words,
            "_valid_signs": _valid_signs, "decode_header": decode_header, "modulate": modulate,
            "modulate_bits": modulate_bits, "burst_waveform": burst_waveform, "ace_cells": ace_cells,
            "_demod_frames": _demod_frames, "_read_header": _read_header, "_copy_llr": _copy_llr,
            "_best_header": _best_header, "find_burst": find_burst, "pilot_coherence": pilot_coherence,
            "find_copy": find_copy, "fold_verify": fold_verify, "pilot_present": pilot_present,
            "_copy_header": _copy_header, "receive": receive, "data_channel": data_channel,
            "noise_var": noise_var, "soft_bits": soft_bits, "burst_soft": burst_soft, "slot_soft": slot_soft,
            "snr_db": snr_db, "symbol_times": symbol_times, "decode_received": decode_received, "sc_refine": sc_refine,
            "demodulate": demodulate}.items()},
    }
