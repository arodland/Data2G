"""`pytest --native` substitutions for data2g.singlecarrier. See __init__.py."""

import types


class Turbo:
    """singlecarrier.Turbo over the C++ one, `n`."""

    def __init__(self, r, n=None):
        import data2g_native

        self.n = n or data2g_native.singlecarrier.Turbo(r["spec"].name, r["n_cw"], r["cfo"])

    def first(self, y, at, over=True):
        self.n.first(y, at, over)

    def again(self, y, at, post, ok):
        self.n.again(y, at, post, ok)

    def soft(self):
        return self.n.soft()

    x = property(lambda s: s.n.x)
    var = property(lambda s: s.n.var)
    looked = property(lambda s: s.n.looked)
    dark_s = property(lambda s: s.n.dark_s)
    cfo = property(lambda s: s.n.cfo)
    # what singlecarrier.decode reads of the latest section's receiver (its mse goes in the trace alone)
    rx = property(lambda s: types.SimpleNamespace(n0=s.n.n0, spread=s.n.spread, cfo=s.n.cfo, mse=types.SimpleNamespace(mean=float)))


def substitutions(native):
    """data2g.singlecarrier's transmitter, header and turbo decoder in C++, for MODES; a spec that isn't one of them, or is one
    of the 500 Hz study's (STUDY, its band s5), stays in Python. The equalizer and channel fit inside (Rx) have no substitution of their own."""
    import numpy as np

    from data2g import singlecarrier as sc

    n = native.singlecarrier
    py_modulate, py_read, py_find, py_turbo = sc.modulate_coded, sc.read_header, sc.find_words, sc.Turbo
    ported = {b.name for b in sc.BANDS.values()} - {s.band for s in sc.STUDY.values()}

    def modulate_coded(coded, spec, with_front=True):
        if sc.MODES.get(spec.name) != spec or spec.band not in ported:
            return py_modulate(coded, spec, with_front)
        return n.modulate_coded(np.asarray(coded, np.uint8), spec.name, bool(with_front))

    def read_header(y, at, cfo, band, near=None, copies=2, **kw):
        if near not in (None, sc.LOOK) or copies != 2 or band.name not in ported:  # find_words', whose own is in C++
            return py_read(y, at, cfo, band, near, copies, **kw)
        got = n.read_header(np.asarray(y, float), int(at), float(cfo), band.front)
        return None if got is None else (sc.MODES[got[0]], *got[1:])

    def find_words(y, lo, hi, cfo, band, max_s):
        if band.name not in ported:
            return py_find(y, lo, hi, cfo, band, max_s)
        got = n.find_words(np.asarray(y, float), int(lo), int(hi), float(cfo), band.front, float(max_s))
        if got is None:
            return None
        name, n_cw, start, end, at, cfo, score = got
        return dict(family="single", spec=sc.MODES[name], n_cw=n_cw, band=band.name, at=at, cfo=cfo, score=score, start=start,
                    head=start, end=end, front=False)

    return {(sc, "find_words"): find_words, (sc, "Turbo"): Turbo if not sc.STUDY else lambda r: (Turbo if r["spec"].band in ported else py_turbo)(r), (sc, "modulate_coded"): modulate_coded, (sc, "read_header"): read_header}
