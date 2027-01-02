"""Where my peer should put its FM data: the band, tilt, level and symbol of data2g.movable, chosen by the receiver from what it hears (issue
#677, docs/fm-adaptive.md; FM profile). No station is told what its radio is.

Path is one direction's model, kept by its receiver: the S/N density a tone gets, by frequency, and the distortion over the signal, by level. It
starts from any burst's S/N, taken to be flat, and then only the baseline's bands are asked for (GUESSED_TOP_HZ). A sounding (arq.probe) fills it in.
Every burst after that moves it: as the path's S/N came or went, or, on the first burst in a place wider than the baseline's, as the distortion
that a mic radio's limiter adds when pre-emphasis lifts a higher top; no top as high is then asked for again (Path.roof).

Place is the request: T_PLACE's two bytes. Its sender repeats it until the peer has acted on a burst that carried it (link.Station), and a data
burst's own header says what was used, so the two cannot come to disagree. The level is under the operator's always: the operator sets it for the baseline band, and OFFSETS holds
every other band and tilt to that one's width on the air. Nobody knows the deviation in Hz, so nobody asks for more."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .. import config, movable as mv
from ..config import SNR_REF_BW_HZ, SUBMODES, data_path
from . import predictor as P
from . import probe as PR

TILTS = (-3.0, 0.0, 3.0)  # dB an octave
BACKOFFS = (0.0, 1.5, 3.0, 5.0, 8.0)  # dB
BANDS_NONE = 63  # a request with no place in it
OFFSETS = np.array(json.loads(data_path("movable_offsets.json").read_text())["db"]) if config.PROFILE == "fm" else None
CODES = mv.CODES  # the modes that go in a place
GUESSED_LOW_HZ, GUESSED_TOP_HZ = 450, 2750  # the bands asked for before a sounding: what any radio passes
GUESSED_DISTORTION = 0.01  # over the signal: a mic radio's limiter at the operator's full level. Taken for none, 256-point bursts were lost whole


@dataclass(frozen=True)
class Place:
    low: int = 450
    top: int = 2750
    symbol: str = "fast"
    tilt: float = 0.0
    back: float = 0.0  # dB under the band's own level

    def __str__(self) -> str:
        return f"{self.low}-{self.top} Hz {self.symbol}, tilt {self.tilt:+.0f} dB/oct, {self.back:.1f} dB back"

    def layout(self, code: str) -> mv.Layout:
        return mv.Layout(self.low, self.top, self.symbol, code)

    @property
    def level_db(self) -> float:
        """Of the data against a unit-rms baseline burst."""
        return float(OFFSETS[mv.BANDS.index((self.low, self.top)), TILTS.index(self.tilt)]) - self.back


def plain(cap: int) -> Place:
    """Where a burst goes that no receiver asked for (movable.PLAIN). WIDE's is tilted for a flat receiver's f^2 noise: a mic radio passes no band as wide."""
    return Place(*mv.PLAIN[2 if cap == 2 else 1], "fast", 3.0 if cap == 2 else 0.0)


def pack(place: Place | None, sound: bool = False, late: bool = False, known: bool = False) -> bytes:
    """T_PLACE: band (6 bits), symbol (1), tilt (2), back-off (3), send a sounding (1), the start of your bursts is cut: key up earlier (1), I have your
    sounding: send none unasked (1), 1 spare."""
    v = BANDS_NONE << 6
    if place is not None:
        v = mv.BANDS.index((place.low, place.top)) << 6 | (place.symbol == "slow") << 5 | TILTS.index(place.tilt) << 3 | BACKOFFS.index(place.back)
    return (v << 4 | sound << 3 | late << 2 | known << 1).to_bytes(2, "big")


def unpack(b: bytes) -> tuple[Place | None, bool, bool, bool]:
    """-> (the place asked for, if any, a sounding wanted, my starts are cut, my path is known). A value no version has: no place."""
    if len(b) < 2:
        raise ValueError(f"T_PLACE of {len(b)} B")
    v = int.from_bytes(b[:2], "big")
    band, slow, tilt, back = v >> 10, v >> 9 & 1, v >> 7 & 3, v >> 4 & 7
    place = None
    if band < len(mv.BANDS) and tilt < len(TILTS) and back < len(BACKOFFS):
        place = Place(*mv.BANDS[band], "slow" if slow else "fast", TILTS[tilt], BACKOFFS[back])
    return place, bool(v >> 3 & 1), bool(v >> 2 & 1), bool(v >> 1 & 1)


def seconds(place: Place | None, code: str, n_cw: int) -> float:
    return mv.burst_seconds((place or Place()).layout(code), n_cw)


def short_step(place: Place, code: str, n_cw: int) -> str:
    """The code to send n_cw codewords in there when the receiver asked for `code`: the next slower if they make a short burst, which costs it
    0.1 s or so. Only its sender knows that it will be short."""
    i = CODES.index(code)
    return CODES[i - 1] if i and len(mv.shape(place.layout(code), n_cw)) < SHORT_SYMBOLS else code


# --- what a path carries --------------------------------------------------------------------

NEED = 0.03  # of information over a code's rate that it takes to read 9 in 10
LATE_DB = 0.6  # and how much later than that they are 9 in 10 in a burst of 60 symbols or more, its channel estimated (r.41 QPSK 0.5 dB, r.50 64 points 0.7)
SHORT_SYMBOLS = 20  # under it a burst takes 0.5 to 1.1 dB more: too few cells to estimate the channel on
SLOPE = {False: 1.5, True: 0.51}  # logits a dB of margin: steady, fading (predictor.FM_SLOPE_*)
FADING_DB = 3.17  # a fading path's 9 in 10 above a steady one's (codes_data/fm/mode_thresholds.json)
FADING_TAKE = 0.5  # of a burst's news, on a fading path (scripts/fm_moved_study.py, mobile cells, 8 seeds: +8% on average over all of it)
FADING_SPREAD_DB = 1.0  # n0_spread_db from which a path is taken to fade
BACK_DB = 1.0  # in hand when places are compared
STAY = 1.05  # a place has to promise this much more than the one in use
MISSED = 0.9  # of the rate promised: less, on a new wide place, is its distortion
W_OVER_DB = 1.2  # a w burst's snr_est over its power's: it is read off the pilots, which the clipper leaves alone (white noise, 0 to 16 dB)
W_MOST_DB = 20.0  # a w burst's snr_est over it says only that the path is good: it stops rising near 27
RATES = (0.2, 0.875)
SHORTLIST = 12  # places that the codes there are decide between


@lru_cache(maxsize=None)
def _carriers(low: int, top: int, symbol: str) -> tuple[np.ndarray, float]:
    """(Hz, Hz apart)"""
    lay = mv.Layout(low, top, symbol, CODES[0])
    apart = config.FS / mv.SYMBOLS[symbol][0]
    return lay.carriers * apart, apart


@lru_cache(maxsize=None)
def _share(low: int, top: int, symbol: str, tilt: float) -> np.ndarray:
    """Each carrier's share of a burst's power."""
    p = mv.tilt(mv.Layout(low, top, symbol, CODES[0]), tilt) ** 2
    return p / p.sum()


def _mean_mi(snr_db: np.ndarray, const: str) -> float:
    return float(np.mean(P.capacity(snr_db, const)))


def reach(snr_db: np.ndarray, place: Place) -> float:
    """kbit/s of a code of any rate over these carriers, BACK_DB in hand: for ranking places."""
    apart = config.FS / mv.SYMBOLS[place.symbol][0]
    size, every = mv.SYMBOLS[place.symbol]
    best = 0.0
    for c in P.CONSTS:
        r = min(_mean_mi(snr_db - BACK_DB, c) - NEED, RATES[1])
        m = {"gray-qam4": 2, "gray-qam16": 4, "c64-snr18": 6, "c256-snr26": 8}[c]
        best = max(best, r * m if r >= RATES[0] else 0.0)
    return best * len(snr_db) * apart * size / (size + mv.CP) * (1 - 1 / every) / 1000


@dataclass
class Path:
    """One direction's path, as its receiver knows it."""

    density: np.ndarray  # dB-Hz at PR.tone_hz(): a tone of all of a unit-rms burst's power over the noise density
    levels: np.ndarray  # dB from a unit-rms burst, rising
    distortion: np.ndarray  # over the signal there, a ratio
    sounded: bool = False
    shift: float = 0.0  # dB, the S/N since
    worse: float = 1.0  # on distortion
    roof: float = np.inf  # Hz: only tops under it
    used: Place | None = None  # of the last data burst

    @classmethod
    def guess(cls, snr_est: float) -> "Path":
        """From one burst's S/N (dB in SNR_REF_BW_HZ)."""
        f = PR.tone_hz()
        return cls(np.full(len(f), snr_est - W_OVER_DB + 10 * np.log10(SNR_REF_BW_HZ)), np.array([-30.0, 0.0]), np.full(2, GUESSED_DISTORTION))

    @classmethod
    def heard(cls, a: dict, level: float = PR.LEVEL) -> "Path":
        """From probe.analyse's result of a sounding sent for a mic input at `level`."""
        f, sd, st = PR.tone_hz(), a["sound"], a["steps"][PR.REF]
        sent = np.abs(np.fft.rfft(PR._period(PR.TONES)))[PR.TONES] ** 2
        sent = sent / sent.sum() * (level * 10 ** (PR.SOUND_DB / 20)) ** 2  # each tone's share of a unit-rms burst's power
        ok = sd["sig"] > 4 * sd["noise"] / PR.SOUND_MEAS
        gain = np.where(ok, sd["sig"], 1e-12 * sent) / sent
        # a tone not heard at SOUND_DB may be in the staircase, 12 dB louder
        mine = np.isin(PR.TONES, PR.stair_tones())
        loud = np.abs(np.fft.rfft(PR._stair_period()))[PR.stair_tones()] ** 2
        loud = loud / loud.sum() * level**2
        gain[mine] = np.where(ok[mine], gain[mine], np.where(st["sig"] > 4 * st["noise"] / PR.MEAS, st["sig"] / loud, 1e-12))
        density = 10 * np.log10(np.maximum(gain / np.maximum(sd["noise"], 1e-30) * PR.BIN_HZ, 1e-6))
        levels, dist = [], []
        for g, s in zip(PR.STEPS_DB[:-1], a["steps"]):  # (the last repeats the reference)
            levels.append(g + 20 * np.log10(level))
            dist.append(max(np.mean(s["hole"]) - np.mean(s["noise"]), 0.0) * len(s["sig"]) / max(s["sig"].sum(), 1e-30))
        o = np.argsort(levels)
        return cls(density, np.array(levels)[o], np.maximum(np.array(dist)[o], 1e-5), sounded=True)

    def __str__(self) -> str:
        return (f"{'sounded' if self.sounded else 'guessed'}, S/N {self.snr_w():.1f} dB in w, "
                f"distortion {10 * np.log10(self.distortion[-1] * self.worse):.1f} dB at full level")

    def snr_db(self, place: Place) -> np.ndarray:
        """Each carrier's S/N, noise and distortion both."""
        hz, apart = _carriers(place.low, place.top, place.symbol)
        lv = place.level_db
        s = np.interp(hz, PR.tone_hz(), self.density) + 10 * np.log10(_share(place.low, place.top, place.symbol, place.tilt)) + lv + self.shift - 10 * np.log10(apart)
        d = 10 ** np.interp(lv, self.levels, np.log10(self.distortion)) * self.worse
        return -10 * np.log10(10 ** (-s / 10) + d)

    def snr_w(self) -> float:
        """snr_est of a w burst."""
        f = PR.tone_hz()
        d = self.density[(f >= 950) & (f <= 2100)]
        return float(10 * np.log10(np.mean(10 ** (d / 10))) + self.shift - 10 * np.log10(SNR_REF_BW_HZ))

    def choose(self, fading: bool, most_hz: float = np.inf) -> Place:
        """The place to ask for, its top at most_hz at most: the one that promises most, or the one in use unless another promises STAY times as much."""
        symbol = "fast" if fading else "slow"

        def worth(p):
            return reach(self.snr_db(p), p)

        ranked = []
        for i, (lo, hi) in enumerate(mv.BANDS):
            if hi >= self.roof or hi > most_hz or not self.sounded and not (lo >= GUESSED_LOW_HZ and hi <= GUESSED_TOP_HZ):
                continue
            for t in TILTS if self.sounded else (0.0,):
                for b in BACKOFFS if self.sounded else (0.0,):
                    ranked.append((worth(p := Place(lo, hi, symbol, t, b)), lo, hi, t, b, p))
        ranked = [q[-1] for q in sorted(ranked, key=lambda q: q[:-1], reverse=True)[:SHORTLIST]]
        most, best = max(((self.rate(p, fading), -i) for i, p in enumerate(ranked)))
        used = self.used and replace(self.used, symbol=symbol)
        if used and used.top < self.roof and used.top <= most_hz and most < STAY * self.rate(used, fading):
            return used
        return ranked[-best]

    def rate(self, place: Place, fading: bool) -> float:
        """kbit/s of the best code there, what it is expected to lose taken off."""
        size, every = mv.SYMBOLS[place.symbol]
        cells = len(_carriers(place.low, place.top, place.symbol)[0]) * config.FS / (size + mv.CP) * (1 - 1 / every) / 1000
        best = 0.0
        for code in reversed(CODES):  # (fastest first: none under a good one is better)
            k, n, m = SUBMODES[code].k, SUBMODES[code].coded_bits, SUBMODES[code].bits_per_cu
            if cells * m * k / n <= best:
                break
            best = max(best, cells * m * k / n * self.odds(code, place, fading))
        return best

    def burst(self, place: Place, snr_db: np.ndarray, steady: bool):
        """A data burst came in `place` with these carriers' S/N: learn from it."""
        said, got = self.snr_db(place), snr_db
        if self.sounded and steady and place.top > GUESSED_TOP_HZ and (self.used is None or (self.used.low, self.used.top) != (place.low, place.top)):
            want = reach(got, place)
            if want < MISSED * reach(said, place):
                self.roof = place.top
                lo, hi = self.worse, 1000.0 * self.worse
                for _ in range(12):
                    self.worse = float(np.sqrt(lo * hi))
                    lo, hi = (lo, self.worse) if reach(self.snr_db(place), place) < want else (self.worse, hi)
                self.used = place
                return
        self._move(float(np.median(got - said)), steady)
        self.used = place

    def _move(self, db: float, steady: bool):
        self.shift = float(np.clip(self.shift + db * (1.0 if steady else FADING_TAKE), -40, 20))

    def ordinary(self, snr_est: float, steady: bool = True):
        """A w burst came, its S/N snr_est. (Against a sounding the FM channel's own ceiling hides W_OVER_DB: 0 +- 0.4 dB at 17 dB.)"""
        snr_est -= 0.0 if self.sounded else W_OVER_DB
        if snr_est < W_MOST_DB or self.snr_w() < snr_est:
            self._move(snr_est - self.snr_w(), steady)

    def odds(self, code: str, place: Place, fading: bool, boost_db: float = 0.0) -> float:
        """P(a codeword of `code` there is read). boost_db: what soft bits kept of it add."""
        spec = SUBMODES[code]
        need, snr = spec.k / spec.coded_bits + NEED, self.snr_db(place)
        down = np.arange(-20.0, 30.5, 0.5)  # dB the carriers may all lose
        mi = P.capacity((snr[None] - down[:, None]).ravel(), spec.constellation).reshape(len(down), -1).mean(1)
        margin = float(np.interp(-need, -mi, down))  # (falling)
        z = np.log(9.0) + SLOPE[fading] * (margin - LATE_DB + boost_db - FADING_DB * fading)
        return float(1 / (1 + np.exp(-np.clip(z, -40, 40))))

    def mi(self, place: Place) -> dict:
        """predictor's mi_* inputs for a burst there."""
        s = self.snr_db(place)
        return {f"mi_{c}": _mean_mi(s, c) for c in P.CONSTS}
