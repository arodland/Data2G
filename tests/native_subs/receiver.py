"""`pytest --native` substitutions for data2g.receiver. See __init__.py."""


def substitutions(native):
    """data2g.receiver: search_span, receive_any and the streaming Receiver.
    Receiver is the C++ one behind receiver.Receiver's interface (engine
    from-imports it, so it is listed there too); it is the Python one when a
    test patches its search (_stats, _searched) or modem's compiled-in
    constants. Specs come back by name and are restored here."""
    import numpy as np

    from data2g import config, cpm, front, handcall, modem, receiver, singlecarrier
    from data2g.arq import engine
    from data2g.waveform import sync

    from .singlecarrier import Turbo

    T = native.receiver
    PyReceiver = receiver.Receiver
    py_receive_any = receiver.receive_any
    min_score = dict(modem.HEADER_MIN_SCORE)

    def same_config():  # (the universal front: native's switch as Python's, or Python)
        return (modem.PROTOCOL_VERSION == config.PROTOCOL_VERSION and modem.HEADER_MIN_SCORE == min_score
                and native.front.enabled() == front.ENABLED)

    def header(d):
        if "call" in d:
            return dict(d, spec=handcall.SPEC)
        if d.get("family") == "single":
            return dict(d, spec=singlecarrier.MODES[d["spec"]])
        if d.get("family") == "movable":  # (its layout has the spec)
            return dict(d, spec=d["layout"].spec)
        return dict(d, spec=(cpm.SPECS if d.get("family") == "cpm" else config.SUBMODES)[d["spec"]])

    def rx(d):
        if d is None:
            return None
        if d.get("family") == "cpm":
            return dict(d, spec=cpm.SPECS[d["spec"]])
        if d.get("family") == "movable":
            return dict(d, spec=d["layout"].spec)
        if d.get("family") == "single":
            r = dict(d, spec=singlecarrier.MODES[d["spec"]])
            return dict(r, turbo=Turbo(r, d["turbo"]))
        start, f, metric, alts = d["acq"]
        return dict(d, spec=config.SUBMODES[d["spec"]],
                    acq=sync.Acquisition(preamble_start=start, freq_offset=f, metric=metric, alternatives=alts))

    def event(kind, d):
        return (kind, header(d)) if kind == "header" else (kind, dict(d, header=header(d["header"]), rx=rx(d["rx"])))

    class Receiver(PyReceiver):
        __doc__ = PyReceiver.__doc__

        def __init__(self, accept, cpm_grids=(), blank=True):
            cls = type(self)
            self._n = None
            if (cls._stats is PyReceiver._stats and cls._searched is PyReceiver._searched and same_config()):
                self.accept, self.bands = accept, accept.bands
                self._n = T.Receiver(accept, list(cpm_grids), blank)
                self._n.release_s = self.RELEASE_S  # a test's patched class value too
            else:
                super().__init__(accept, cpm_grids, blank)

        def reset(self):
            return super().reset() if self._n is None else self._n.reset()

        def expect(self, grids, lo, hi, cfo):
            return super().expect(grids, lo, hi, cfo) if self._n is None else self._n.expect(list(grids), lo, hi, cfo)

        def drop(self):
            return super().drop() if self._n is None else self._n.drop()

        @property
        def pending(self):
            if self._n is None:
                return self.__dict__.get("_pending")
            p = self._n.pending
            return None if p is None else header(p)

        @pending.setter
        def pending(self, v):
            self.__dict__["_pending"] = v

        def feed(self, x):
            if self._n is None:
                return super().feed(x)
            return [event(k, d) for k, d in self._n.feed(np.asarray(x, dtype=np.float64))]

        def take_unknown(self):
            if self._n is None:
                return super().take_unknown()
            return [dict(u, header=front.FloorHeader(*u["header"])) for u in self._n.take_unknown()]

        @property
        def narrow_head(self):
            if self._n is None:
                return self.__dict__.get("_narrow_head")
            d = self._n.narrow_head
            return None if d is None else dict(d, header=front.FloorHeader(*d["header"]))

        @narrow_head.setter
        def narrow_head(self, v):
            self.__dict__["_narrow_head"] = v

        busy = property(lambda s: PyReceiver.busy.fget(s) if s._n is None else s._n.busy)
        channel_busy = property(lambda s: PyReceiver.channel_busy.fget(s) if s._n is None else s._n.channel_busy)
        data2g_on_air = property(lambda s: PyReceiver.data2g_on_air.fget(s) if s._n is None else s._n.data2g_on_air)
        n_expected = property(lambda s: PyReceiver.n_expected.fget(s) if s._n is None else s._n.n_expected)
        on_air = property(lambda s: PyReceiver.on_air.fget(s) if s._n is None else s._n.on_air)

        @property
        def words_cfo(self):
            return self.__dict__.get("_words_cfo") if self._n is None else self._n.words_cfo

        @words_cfo.setter
        def words_cfo(self, v):
            if self._n is None:
                self.__dict__["_words_cfo"] = v
            else:
                self._n.words_cfo = v

        @property
        def words_wide(self):
            return self.__dict__.get("_words_wide", False) if self._n is None else self._n.words_wide

        @words_wide.setter
        def words_wide(self, v):
            if self._n is None:
                self.__dict__["_words_wide"] = bool(v)
            else:
                self._n.words_wide = bool(v)

        @property
        def words_band(self):
            return self.__dict__.get("_words_band", "s24") if self._n is None else self._n.words_band

        @words_band.setter
        def words_band(self, v):
            if self._n is None:
                self.__dict__["_words_band"] = v
            else:
                self._n.words_band = v

        @property
        def band_search(self):
            return self.__dict__.get("_band_search", False) if self._n is None else self._n.band_search

        @band_search.setter
        def band_search(self, v):
            if self._n is None:
                self.__dict__["_band_search"] = bool(v)
            else:
                self._n.band_search = bool(v)

        @property
        def sense(self):
            return self.__dict__.get("_sense_on", False) if self._n is None else self._n.sense

        @sense.setter
        def sense(self, v):
            if self._n is None:
                self.__dict__["_sense_on"] = bool(v)
            else:
                self._n.sense = bool(v)

        @property
        def calls(self):
            return self.__dict__.get("_calls", False) if self._n is None else self._n.calls

        @calls.setter
        def calls(self, v):
            if self._n is None:
                self.__dict__["_calls"] = bool(v)
            else:
                self._n.calls = bool(v)

    def receive_any(y, lead=0, cpm_grids=None, band_search=False):
        if not same_config():
            return py_receive_any(y, lead, cpm_grids, band_search)
        return rx(T.receive_any(np.asarray(y, dtype=np.float64), int(lead),
                                None if cpm_grids is None else list(cpm_grids), band_search,
                                singlecarrier.HF))

    return {
        (receiver, "search_span"): lambda bands, cpm_grids=(): T.search_span(list(bands), list(cpm_grids)),
        (receiver, "receive_any"): receive_any,
        (receiver, "Receiver"): Receiver,
        (engine, "Receiver"): Receiver,
    }
