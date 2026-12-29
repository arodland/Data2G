"""`pytest --native` substitutions for data2g.arq.phy and data2g.kisslink. See __init__.py."""


def substitutions(native):
    """data2g.arq.phy (TX audio, ModemRx with DD, measure) and
    data2g.kisslink (KissLink, AX.25 parsing, data framing) in C++. ModemRx stays Python
    for a mode that isn't the configured one, or while a test patches a
    codec function it calls (C++ never calls back into them); it reads
    phy.DD when made, and its store stays the caller's dict."""
    import time

    from data2g import codes, config, kisslink, modem, singlecarrier
    from data2g.arq import modes
    from data2g.arq import phy as PHY

    from . import sc_same

    P, K = native.phy, native.kisslink
    py_rx, py_tx, py_soft, py_measure, py_data_mer = PHY.ModemRx, PHY.tx_audio, PHY.soft_bits, PHY.measure, PHY.data_mer
    py_full = PHY.full_scale
    watched = ("decode_raw", "decode_buffer", "decode_buffer_raw", "decode_posterior", "decode_llrs", "payloads", "check", "combine", "flip",
               "encode", "encode_info", "descramble")

    rotate0 = config.CELL_ROTATE  # native's is compiled in: a test that clears it (protocol < 16) stays in Python

    def own(spec):  # (a single-carrier burst: native_turbo's)
        return modes.MODES.get(spec.name) == spec and not modes.is_single(spec) and config.CELL_ROTATE == rotate0

    def native_turbo(r):
        """A single-carrier burst's C++ decoder, every symbol looked at once; None if it has none."""
        return getattr(singlecarrier.turbo(r), "n", None) if r.get("family") == "single" else None

    def substituted(f):  # the codes provider's, not a test's patch
        return getattr(f, "__module__", None) == f"{__package__}.codes"

    class ModemRx:
        """A class, as phy.ModemRx is, so a study can wrap its methods
        (scripts/crc_exposure.py patches __init__ and decode); the decoding
        is the C++ object's."""
        __doc__ = py_rx.__doc__

        python = py_rx

        def __new__(cls, r, store, dd_budget=None):
            if (not (own(r["spec"]) or native_turbo(r)) or not all(substituted(getattr(codes, f)) for f in watched)
                    or ("sc" in r and not sc_same())):
                return cls.python(r, store, dd_budget)
            return super().__new__(cls)

        def __init__(self, r, store, dd_budget=None):
            t = native_turbo(r)
            self._n = P.ModemRx(dict(r, turbo=t, _soft=soft_bits(r)) if t else r, store, dd_budget, bool(PHY.DD))
            self.spec, self.n_cw, self.submode = r["spec"], r["n_cw"], r["spec"].name
            self.n_ctl_slots, self.store, self.r = r.get("n_ctl_slots", 0), store, r

        _spec = py_rx._spec
        _passes = property(lambda s: s._n.dd_refines)  # a single-carrier burst's

        def decode(self, slot, mask_id, rv, key):
            return self._n.decode(slot, mask_id, rv, key)

        def advance(self, r, budget_s=None):
            self.r = r
            return self._n.advance(r, budget_s)

        def raw(self, slot):
            return self._n.raw(slot)

        def raw_pair(self, slot):
            return self._n.raw_pair(slot)

        def decode_pair(self, slot, mask_id):
            return self._n.decode_pair(slot, mask_id)

        def converged(self, slot, pair=False):
            return self._n.converged(slot, pair)

        def decode_known(self, slot, mask_id, template, tmask, pair=False):
            return self._n.decode_known(slot, mask_id, template, tmask, pair)

        def decode_repeat(self, slot, mask_id, key):
            return self._n.decode_repeat(slot, mask_id, key)

        def forget(self, key):
            return self._n.forget(key)

        def measure_data(self, measured):
            return self._n.measure_data(measured)

    class NeuralRx(ModemRx):  # C++'s ModemRx does both: r's "lmmse" says which
        __doc__ = PHY.NeuralRx.__doc__
        python = PHY.NeuralRx

    def tx_audio(burst, tx_path=None, level=None):
        # tx_path None: Python's station setting (modem.TX_PATH), as the modulate substitution reads it
        return (P.tx_audio(burst, tx_path or modem.TX_PATH, level) if burst.submode in modes.MODES
                and config.CELL_ROTATE == rotate0 else py_tx(burst, tx_path=tx_path, level=level))

    def full_scale(x, burst=None):
        return P.full_scale(x, burst) if burst is None or burst.submode in modes.MODES else py_full(x, burst)

    def soft_bits(r):
        return P.soft_bits(r) if own(r["spec"]) else py_soft(r)

    def measure(r):
        if t := native_turbo(r):
            return P.measure(dict(r, turbo=t))
        return P.measure(r) if own(r["spec"]) else py_measure(r)

    def parse_ax25(frame):
        t = K.parse_ax25(bytes(frame))
        return None if t is None else kisslink.Ax25(*t)

    def KissLink(cap=2, queue=None, peers=None, me=None, clock=time.monotonic, n_sent=0, broadcast=None, **kw):
        if queue or peers or me:
            raise NotImplementedError("--native: a KissLink starts with no queue, peers or me")
        return K.KissLink(cap, clock=None if clock is time.monotonic else clock, n_sent=n_sent, broadcast=broadcast,
                          **kw)

    return {
        (PHY, "mask_value"): P.mask_value,
        (PHY, "tx_audio"): tx_audio,
        (PHY, "full_scale"): full_scale,
        (PHY, "soft_bits"): soft_bits,
        (PHY, "measure"): measure,
        (PHY, "data_mer"): lambda r, coded_bits, measured: P.data_mer(r, coded_bits, measured) if own(r["spec"]) else py_data_mer(r, coded_bits, measured),
        (PHY, "ModemRx"): ModemRx,
        (PHY, "NeuralRx"): NeuralRx,
        (kisslink, "parse_ax25"): parse_ax25,
        (kisslink, "station_hash"): K.station_hash,
        (kisslink, "cobs"): lambda frame: K.cobs(bytes(frame)),
        (kisslink, "uncobs"): lambda b: K.uncobs(bytes(b)),
        (kisslink, "uncobs_cmd"): lambda b: K.uncobs_cmd(bytes(b)),
        (kisslink, "framed_len"): K.framed_len,
        (kisslink, "pack_frames"): lambda frames, pb, cmds=None: K.pack_frames([bytes(f) for f in frames], int(pb),
                                                                               None if cmds is None else [int(c) for c in cmds]),
        (kisslink, "unpack_frames"): lambda payloads, ok: tuple(K.unpack_frames([bytes(p) for p in payloads],
                                                                                [bool(o) for o in ok])),
        (kisslink, "pack_inline"): lambda frames, cmds: K.pack_inline([bytes(f) for f in frames], [int(c) for c in cmds]),
        (kisslink, "unpack_inline"): lambda value: tuple(K.unpack_inline(bytes(value))),
        (kisslink, "KissLink"): KissLink,
    }
