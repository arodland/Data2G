"""Gear-shifter phase G: whole ARQ sessions through the real modem.

scripts/linksim.py's event loop and sessions, with SimPhy swapped for
RealPhy: every burst is modulated (data2g.arq.phy.tx_audio), passed
through one continuous Watterson process for the session (hfchannel's
taps, generated once at a low rate and read at each burst's time) plus
noise, then received by the real receiver; slots decode with masked CRCs
and soft-bit combining (phy.ModemRx). Delivered bytes are checked against
what was written (linksim.run asserts it), so this is also an end-to-end
correctness test of the ARQ layer on the modem.

    uv run python scripts/phy_session.py --out runs/phy_session.csv
"""

import os

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse
import csv
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data2g import agc as AGC
from data2g import front, hfchannel, modem, neural, singlecarrier
from data2g import interference as INTF
from data2g.arq import phy as PHY
from data2g.arq.policy import MOVE
from data2g.config import BANDS, FS, LEADIN_SAMPLES, SNR_REF_BW_HZ, SUBMODES
if MOVE:
    from data2g import movable
from data2g.receiver import NoiseProfile, ReplySlot, receive_any

sys.path.insert(0, str(Path(__file__).parent))
import linksim as L  # noqa: E402

# (Doppler Hz, delay ms) by channel name: linksim's, hfchannel's and the ITU severe ones
PRESETS = {**L.PRESETS, **{k: (p.doppler_hz, p.delay_ms)
                           for k, p in {**hfchannel.FADING_PRESETS, **hfchannel.ITU_PRESETS}.items()}}
PAD_S = 0.3  # noise the receiver sees around a burst
# DATA2G_PEP_REF_DB (studies): SNR against each burst's envelope peak, as the
# average-power SNR of a burst whose peak-to-average is this many dB (PEP-fair
# between modes of different clip headroom); unset: against its own average
PEP_REF_DB = float(os.environ["DATA2G_PEP_REF_DB"]) if os.environ.get("DATA2G_PEP_REF_DB") else None


def header_time(r: dict, t0: float) -> float:
    """When the receiver knew a burst's mode and length (its header read)."""
    if r.get("family") == "cpm":
        return t0 + (r["header_end"] - int(PAD_S * FS)) / FS
    if r.get("family") == "single":
        return t0 + (front.ofdm_samples() * r.get("front", True) + r["spec"].air.samples(2 * singlecarrier.SPAN + singlecarrier.NU + singlecarrier.HDR)) / FS
    sb = BANDS[r["spec"].sync_band]
    return t0 + (LEADIN_SAMPLES + sb.preamble_samples + modem.header_samples(r["spec"].sync_band)) / FS
CFO_HZ = 4.5  # the two rigs' frequency offset, both directions
PRE_S = 30.0  # each station's receiver listened this long before the session (its noise profile)
WANDER_TAU_S = 20.0  # the floor's wander: its time constant


class ContinuousChannel:
    """Two-path Watterson fading (or hfchannel.RAY_PRESETS' four rays) for a whole session, read at any time, and
    each receiving station's own interference (data2g.interference)."""

    def __init__(self, chan: str, snr_db: float, seed: int, horizon: float, doppler=None, delay_ms=None,
                 interference=None, recorded=None, wander_db: float = 0.0, wander_tau: float = WANDER_TAU_S,
                 wander_shared: bool = False, agc=None):
        """`chan`: a preset name, unless `doppler` (Hz) and `delay_ms` are given.
        `interference`: (station 0's, station 1's) interference.Spec; None: clean.
        `recorded`: a RecordedNoise in place of the Gaussian floor.
        `wander_db`: each station's floor wanders by this (standard deviation, dB;
        `wander_tau`, s) about the cell's level; its interference doesn't.
        `wander_shared`: one wander for both stations, as a slow fade of the
        signal itself (propagation) moves the SNR both ways at once.
        `agc`: (station 0's, station 1's) receiver AGC (data2g.agc.Spec or
        None), applied to each burst it hears with its noise; None: none."""
        self.recorded = recorded
        self.agc = agc or (None, None)
        self.wander = None
        if wander_db:
            # Ornstein-Uhlenbeck in dB at 1 Hz, from -PRE_S
            n = int(PRE_S + horizon + 62)
            a = np.exp(-1.0 / wander_tau)
            self.wander = []
            for i in (0, 0) if wander_shared else (0, 1):
                e = np.random.default_rng(np.random.SeedSequence([seed, 11, i])).normal(size=n)
                w = np.empty(n)
                w[0] = wander_db * e[0]
                for k in range(1, n):
                    w[k] = a * w[k - 1] + np.sqrt(1 - a * a) * wander_db * e[k]
                self.wander.append(w)
        self.snr_db, self.rng = snr_db, np.random.default_rng(seed)
        self.seed, self.horizon = seed, horizon
        specs = interference or (INTF.Spec(), INTF.Spec())
        # each timeline from -PRE_S: the stations listened before the session
        self.intf = [INTF.Interference(sp, seed * 2 + i, PRE_S + horizon + 60) for i, sp in enumerate(specs)]
        self.rays = None
        if doppler is None and chan in hfchannel.RAY_PRESETS:
            # four-ray (hfchannel.RAY_PRESETS): one slow tap per ray, each at the session's own low rate
            self.rays = []
            for d_ms, p_db, spread, shift in hfchannel.RAY_PRESETS[chan].rays:
                rate = max(64 * spread, 8.0)
                n_low = int(np.ceil((horizon + 60) * rate)) + 2
                f = np.fft.fftfreq(n_low, 1 / rate)
                shape = np.exp(-(f**2) / (4 * (spread / 2) ** 2))
                g = np.fft.ifft(np.fft.fft(self.rng.normal(size=n_low) + 1j * self.rng.normal(size=n_low)) * shape)
                self.rays.append((int(round(d_ms * 1e-3 * FS)), 10 ** (p_db / 20), shift, rate,
                                  g / np.sqrt(2 * np.mean(shape**2))))
            dop, dly = 0.0, 0.0
        elif doppler is not None:
            dop, dly = doppler, delay_ms
        else:
            dop, dly = PRESETS[chan]
        self.doppler, self.delay = dop, int(round(dly * 1e-3 * FS))
        if dop:
            self.rate = max(64 * dop, 8.0)
            n_low = int(np.ceil((horizon + 60) * self.rate)) + 2
            f = np.fft.fftfreq(n_low, 1 / self.rate)
            shape = np.exp(-(f**2) / (4 * (dop / 2) ** 2))
            norm = np.sqrt(2 * np.mean(shape**2))
            self.g = [np.fft.ifft(np.fft.fft(self.rng.normal(size=n_low) + 1j * self.rng.normal(size=n_low)) * shape) / norm
                      for _ in range(2)]

    def floor_gain(self, station, t0: float, n: int):
        """The station's floor amplitude over n samples from session time t0 (1 without wander)."""
        if self.wander is None or station is None:
            return 1.0
        t = t0 + PRE_S + np.arange(n) / FS
        return 10 ** (np.interp(t, np.arange(len(self.wander[station])), self.wander[station]) / 20)

    def interference(self, station: int, t0: float, n: int, sigma: float) -> np.ndarray:
        """Station's interference from session time t0 (PRE_S before 0 at the earliest)."""
        return self.intf[station].render(t0 + PRE_S, n, sigma)

    def sigma(self, s_power: float) -> float:
        """The floor's standard deviation (white over FS/2) for a burst of
        signal power s_power at the current SNR (hfchannel.awgn's)."""
        return float(np.sqrt(s_power * (FS / 2) / SNR_REF_BW_HZ / 10 ** (self.snr_db / 10)))

    def floor_sigma(self) -> float:
        """The floor's standard deviation between bursts: a full-scale burst's
        (peak 1, as data2g-host sends), against its peak with PEP_REF_DB."""
        return self.sigma(0.5 / 10 ** ((PEP_REF_DB or 3.0) / 10))

    def apply(self, x: np.ndarray, t0: float, rx: int | None = None) -> np.ndarray:
        """Audio sent at t0 -> what the receiver hears, PAD_S of noise either
        side; station `rx`'s interference added when given."""
        s_power = hfchannel.active_power(x)
        z = hfchannel._analytic(x)
        if PEP_REF_DB is not None:
            # a peak-limited transmitter (data2g-host sends every burst at a
            # full-scale peak): noise against the peak, so a burst whose
            # peak-to-average is REF has the cell's SNR, a lower one more
            s_power = np.max(np.abs(z) ** 2) / 2 / 10 ** (PEP_REF_DB / 10)
        if self.rays:
            t = t0 + np.arange(len(x)) / FS
            out = np.zeros_like(z)
            for n, amp, shift, rate, g in self.rays:
                tl = t * rate
                tap = np.interp(tl, np.arange(len(g)), g.real) + 1j * np.interp(tl, np.arange(len(g)), g.imag)
                out += np.concatenate([np.zeros(n, dtype=complex), z[: len(z) - n]]) * tap * amp * np.exp(
                    2j * np.pi * shift * t)
            z = out / np.sqrt(sum(r[1] ** 2 for r in self.rays))
        if self.doppler:
            tl = (t0 + np.arange(len(x)) / FS) * self.rate
            g1, g2 = (np.interp(tl, np.arange(len(g)), g.real) + 1j * np.interp(tl, np.arange(len(g)), g.imag)
                      for g in self.g)
            z2 = np.concatenate([np.zeros(self.delay, dtype=complex), z[: len(z) - self.delay]])
            z = (z * g1 + z2 * g2) / np.sqrt(2)
        z = z * np.exp(2j * np.pi * CFO_HZ * (t0 + np.arange(len(x)) / FS))
        pad = np.zeros(int(PAD_S * FS))
        y = np.concatenate([pad, np.real(z), pad])
        if self.recorded is not None:
            self.rng.integers(1 << 31)  # the draw awgn takes: the bursts' fading and timing stay paired
            y = y + self.recorded.render(rx or 0, t0 - PAD_S, len(y), self.sigma(s_power))
        else:
            noisy = hfchannel.awgn(y, self.snr_db, seed=int(self.rng.integers(1 << 31)), s_power=s_power)
            y = noisy if self.wander is None else y + (noisy - y) * self.floor_gain(rx, t0 - PAD_S, len(y))
        if rx is not None and not self.intf[rx].spec.clean:
            y += self.interference(rx, t0 - PAD_S, len(y), self.sigma(s_power))
        if rx is not None:
            y = AGC.apply(self.agc[rx], y, self.sigma(s_power) ** 2)
        return y


class FmSessionChannel(ContinuousChannel):
    """An FM link for whole sessions (FM profile): every burst through
    data2g.fmchannel (both radios `radio`, condition `condition`, CNR fixed),
    PAD_S of the receiver's open-squelch hiss either side. The station's audio
    level is fixed: FmChannel scales each burst to its drive, so the drive is
    scaled by the burst's rms against the session's first burst's (a connect
    mode: QPSK, full level), which keeps modem.TX_PATH's per-mode gain (the
    mic path's 0.70 / 0.55); that first burst sets the drive for 15 kHz
    occupied (fmchannel.drive_for_bandwidth). Between bursts the floor is
    ContinuousChannel's (the receiver's noise profile)."""

    def __init__(self, condition: str, radio: str, cnr_db, seed: int, horizon: float, carrier_mhz: float = 146.0,
                 rx_radio=None, level_db: float = 0.0):
        """`rx_radio`: the receiver's, if not `radio` (either way: each station transmits through one and hears through the other). `level_db`: the
        operator's level against the drive 15 kHz allows. `cnr_db`: dB, or a function of the burst's start time (s) for a CNR ramp."""
        super().__init__("awgn", 30.0, seed, horizon)
        self.condition, self.radio, self.cnr_db = condition, radio, cnr_db
        self.rx_radio, self.level_db = rx_radio, level_db
        self.carrier_mhz = carrier_mhz
        self.drive_hz = self.ref_rms = None
        self.n_bursts = 0

    def apply(self, x: np.ndarray, t0: float, rx: int | None = None) -> np.ndarray:
        from data2g import fmchannel

        pad = np.zeros(int(PAD_S * FS))
        y = np.concatenate([pad, x, pad])
        rms = np.sqrt(np.mean(x[np.abs(x) > 0] ** 2))
        if self.drive_hz is None:
            self.ref_rms = rms
            self.drive_hz = fmchannel.drive_for_bandwidth(x[np.abs(x) > 0], self.radio)[0] * 10 ** (self.level_db / 20)
        cnr = self.cnr_db(t0) if callable(self.cnr_db) else self.cnr_db
        ch = fmchannel.FmChannel(self.condition, self.radio, cnr, seed=self.seed, carrier_mhz=self.carrier_mhz,
                                 duration_s=t0 + PRE_S + len(y) / FS + 1, drive_dev_hz=self.drive_hz * rms / self.ref_rms)
        self.n_bursts += 1
        if self.rx_radio is None:
            return ch.apply(y, t0 + PRE_S - PAD_S, burst=self.n_bursts)
        rx_radio = fmchannel.RADIOS[self.rx_radio] if isinstance(self.rx_radio, str) else self.rx_radio
        was, fmchannel.rx_audio = fmchannel.rx_audio, lambda z, _, *a: was(z, rx_radio, *a)  # (FmChannel has one radio at both ends)
        try:
            return ch.apply(y, t0 + PRE_S - PAD_S, burst=self.n_bursts)
        finally:
            fmchannel.rx_audio = was


class RecordedNoise:
    """Noise recorded on air (noise-only stretches of radio recordings,
    each scaled to a unit median floor), standing in for the Gaussian floor
    and any interference: the benchmark's realism test. Station i hears its
    own stretch of it, from an offset its seed picks."""

    def __init__(self, x: np.ndarray, seed: int):
        self.x = x
        r = np.random.default_rng(np.random.SeedSequence([seed, 9]))
        self.offset = [int(r.integers(len(x))), int(r.integers(len(x)))]

    def render(self, station: int, t0: float, n: int, sigma: float) -> np.ndarray:
        i = (self.offset[station] + int(round((t0 + PRE_S) * FS)) + np.arange(n)) % len(self.x)
        return sigma * self.x[i]


def load_recorded_noise(dirs, per_recording_s: float = 90.0, seed: int = 0) -> np.ndarray:
    """Noise-only stretches (no burst heard within 1 s, not our TX nor the
    second after it, at least 1 s long) of radio recordings (a floor under
    -20 dBFS; loopbacks sit near -12), up to per_recording_s from each,
    each stretch scaled to a unit median 10 ms RMS."""
    import json

    rng = np.random.default_rng(seed)
    out = []
    for d in dirs:
        x = np.fromfile(d / "audio_in.f16", dtype=np.float16).astype(np.float32)
        busy = np.zeros(len(x), bool)
        for e in map(json.loads, open(d / "events.jsonl")):
            if e["kind"] == "rx" and e["submode"] in PHY.MODES:
                t1 = e["t"]  # its end: 17 s back covers the longest burst (MAX_BURST_S 16)
                busy[max(0, int((t1 - 17) * FS)):int((t1 + 1) * FS)] = True
        zero = np.flatnonzero(x == 0)
        for z0 in zero[::FS // 10]:
            busy[max(0, z0 - FS // 5):z0 + FS] = True
        edges = np.flatnonzero(np.diff(np.r_[1, busy.astype(np.int8), 1]))
        stretches = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= FS]
        rng.shuffle(stretches)
        got = 0
        for a, b in stretches:
            s = x[a:b]
            blk = s[:len(s) // 80 * 80].reshape(-1, 80)
            floor = float(np.median(np.sqrt((blk.astype(np.float64) ** 2).mean(axis=1))))
            if floor <= 0 or 20 * np.log10(floor) > -20:
                continue
            take = s[:int(min(len(s), (per_recording_s - got) * FS))]
            out.append(take / floor)
            got += len(take) / FS
            if got >= per_recording_s:
                break
    return np.concatenate(out).astype(np.float32) if out else np.zeros(FS, np.float32)


class StationNoise:
    """What each station's receiver hears between bursts (the floor and its
    interference, not while it transmits), fed to its NoiseProfile as the
    engine does on air: its own bursts and the radio's recovery after them,
    and the bursts whose header it heard, are not noise."""

    CHUNK_S = 1.0

    def __init__(self, ch: ContinuousChannel):
        self.ch = ch
        self.profile = [NoiseProfile(), NoiseProfile()]
        self.fed = [-PRE_S, -PRE_S]  # listening before the session, as a station does before it calls
        self.tx = [[], []]  # each station's own bursts, (start, end)
        self.rng = np.random.default_rng(np.random.SeedSequence([ch.seed, 77]))  # not the bursts' noise

    def sent(self, station: int, t0: float, end: float):
        self.tx[station].append((t0, end))

    def feed(self, station: int, t: float):
        """Station's receiver up to time t."""
        a = self.fed[station]
        if t <= a:
            return
        p, clean = self.profile[station], self.ch.intf[station].spec.clean
        spans, cur = [], a
        for s0, e0 in self.tx[station]:
            if e0 <= cur or s0 >= t:
                continue
            if s0 > cur:
                spans.append((cur, s0))
            cur = max(cur, e0)
            p.mark(e0, e0 + NoiseProfile.RECOVER_S)
        if cur < t:
            spans.append((cur, t))
        self.tx[station] = [(s0, e0) for s0, e0 in self.tx[station] if e0 > t - 10]
        sigma = self.ch.floor_sigma()
        for s0, e0 in spans:
            ts = s0
            while ts < e0:
                n = int(round(min(self.CHUNK_S, e0 - ts) * FS))
                if n <= 0:
                    break
                y = (self.ch.recorded.render(station, ts, n, sigma) if self.ch.recorded is not None
                     else self.rng.normal(0, sigma, n) * self.ch.floor_gain(station, ts, n))
                if not clean:
                    y += self.ch.interference(station, ts, n, sigma)
                p.feed(y, ts)
                ts += n / FS
        self.fed[station] = t


class RealPhy:
    def __init__(self, ch: ContinuousChannel):
        self.ch, self.decode_s = ch, []
        self.noise = StationNoise(ch)
        # the expected slot (docs/arq.md §3a): each station's session (linksim.run
        # sets them), its last burst's end and what it learned of its peer's replies
        self.sessions = {}
        self.tx_end = {}
        self.slots = {0: ReplySlot(), 1: ReplySlot()}
        self.estimators = (neural.DEFAULT, neural.DEFAULT)  # each station's neural.SETTINGS

    def listen(self, burst, t0: float, end: float) -> int:
        """-> the station that hears `burst` (direction 0 is station 0's: 1
        hears), its receiver fed up to t0; the sender's transmission noted."""
        sender = burst.slots[0].mask_id[1] & 1
        self.noise.sent(sender, t0, end)
        self.noise.feed(1 - sender, t0)
        self.tx_end[sender] = end
        s = self.sessions.get(sender)
        self.slots[sender].late = s.reply_late() if s is not None else 0.0  # as the engine's
        return 1 - sender

    def heard_noise(self, rx: int, r, t0: float, end: float) -> dict | None:
        """The receiver's noise profile as it reads `r` (a heard burst is not noise)."""
        if r is not None:
            self.noise.profile[rx].mark(t0, end)  # as the engine: its lead-in to its end
        return self.noise.profile[rx].snapshot()

    def hear(self, x, t0, rx=None):
        """The receiver's result for audio x sent at t0 (either family), or None."""
        self.last_y = y = self.ch.apply(x, t0, rx)
        self.last_rx = rx
        try:
            from data2g import front
            from data2g.arq.modes import single_band

            s = self.sessions.get(rx) if rx is not None and front.ENABLED else None
            kw = dict(band_search=s.band_search()) if s is not None else {}
            lead = int(PAD_S * FS) + FS // 2
            r = None
            if MOVE:  # as the engine's receiver: movable bursts beside the ordinary
                try:
                    q = movable.find(y[: lead + movable.opening_samples() + FS // 2])
                    r = movable.soft(y, q) if q is not None and q["layout"] is not None else None
                except modem.SyncError:
                    pass
            if kw.get("band_search") and s.policy.single:  # as the engine: fronts, then words, then the bands' searches
                r = receive_any(y, lead=lead)
                if r is None:
                    w = singlecarrier.find_words(y, 0, lead, CFO_HZ, singlecarrier.BANDS[single_band(s.cap)], np.inf)
                    r = w and dict(w, audio=y, preamble_start=w["start"])
            r = neural.refine(r or receive_any(y, lead=lead, **kw), y, self.estimators[rx or 0])
            if r is not None and r["spec"].name not in PHY.MODES:  # (the engine's receiver takes no such lock: Accept.single_bands)
                r = None
        except modem.SyncError:  # ponytail: an OFDM header read past the audio
            r = None
        if r is None and rx is not None:
            r = self.primed(y, t0, rx)
        if rx is not None:
            if r is not None:
                end = self.tx_end.get(rx)
                self.slots[rx].heard(None if end is None else t0 - end, r.get("cfo") if r.get("family") == "cpm" else None)
        return r

    def primed(self, y, t0, rx):
        """The engine's expected slot (receiver.Receiver.expect): where station
        rx's session expects its peer's reply, the CPM grids it may come in,
        the peer's CFO; cpm.prime_lock there, as the engine's receiver does
        once its window has passed with no lock."""
        from data2g import cpm
        from data2g.arq import link as LK
        from data2g.arq.modes import MODES, is_cpm

        s = self.sessions.get(rx)
        w = self.slots[rx].window(self.tx_end[rx]) if rx in self.tx_end else None
        if not LK.PRIME or s is None or w is None:
            return None
        grids = dict.fromkeys(MODES[m].grid for m in s.expecting() if m in MODES and is_cpm(MODES[m]))
        lo, hi = (max(0, int(round((t - t0) * FS)) + int(PAD_S * FS)) for t in w)
        from data2g import front

        if front.ENABLED:  # the floor head for the floor grids, a light grid's own copies (front.prime_any)
            lock = front.prime_any(y, lo, hi, self.slots[rx].cfo, tuple(grids)) if grids else None
            return cpm.receive(y, lock) if lock is not None else None
        for g in grids:
            lock = cpm.prime_lock(cpm.GRIDS[g], y, lo, hi, self.slots[rx].cfo)
            if lock is not None:
                return cpm.receive(y, lock)
        return None

    def burst_energy_db(self, burst, floor_db: float | None = None) -> float | None:
        """The last burst heard, as the engine measures it (data2g.arq.engine
        Engine._energy): its blocks' in-band power over the receiving
        station's noise floor (NoiseProfile.span_snr_db), against its peak
        (PHY.peak_db). Every burst sent gets one; the engine reports a missed
        one at its timeout over the span it expected (ponytail: here the
        exact span; and a reply never sent gets none here). `floor_db`: the
        burst's snr_est if measured, the reading at least that less
        engine.ENERGY_FLOOR_DB (the engine's floor)."""
        from data2g.arq import predictor as P

        prof = self.noise.profile[self.last_rx or 0]
        pad, y = int(PAD_S * FS), self.last_y
        blocks = lambda a: [prof.spectrum(a[i:i + prof.BLOCK]) for i in range(0, len(a) - prof.BLOCK + 1, prof.BLOCK)]  # noqa: E731
        lo, hi = P.band_span_hz(PHY.MODES[burst.submode].band)
        # the floor from the burst's own pads: this sim sets each burst's noise
        # against its peak (as a full-scale transmitter in fixed noise would see)
        floor = blocks(y[:pad]) + blocks(y[len(y) - pad:])
        if self.ch.agc[self.last_rx or 0] is not None:
            floor = blocks(y[:pad])  # the end pad is in the AGC's release; the engine's floor is the idle gaps'
        snr = prof.span_snr_db(blocks(y[pad:len(y) - pad]), lo, hi, floor)
        e = None if snr is None else snr + PHY.peak_db(burst.submode, burst.cap)
        if e is not None and floor_db is not None:  # a reading floored, never one made up
            from data2g.arq.engine import ENERGY_FLOOR_DB
            e = max(e, floor_db - ENERGY_FLOOR_DB)
        return e

    def nod(self, rx: int, t0: float):
        """A nod in the audio just heard where station rx's link looks for
        one (docs/arq.md §3b): its peer's reply in the expected slot. -> its
        meaning, or None."""
        from data2g.arq import nod as N
        from data2g.arq import session as SS

        s = self.sessions.get(rx)
        st = getattr(s, "station", None)
        cfo = self.slots[rx].cfo
        if st is None or cfo is None or s.state not in (SS.CONNECTED, SS.DISCONNECTING) or rx not in self.tx_end:
            return None
        key, w = st.nod_family(), self.slots[rx].window(self.tx_end[rx])
        if key is None or w is None:
            return None
        y = self.last_y
        lo, hi = (int(round((t - t0) * FS)) + int(PAD_S * FS) for t in w)
        if hi < 0 or lo > len(y):
            return None
        got = N.detect(y, max(0, lo), hi, cfo, N.family(*key))
        return None if got is None else got[0]

    def nod_heard(self, rx, t0: float, end: float):
        """send()'s result for a nod station rx finds in the audio just heard
        (looked for whatever the blind receiver made of it, as the engine
        does), or None."""
        got = self.nod(rx, t0) if rx is not None else None
        if got is None:
            return None
        from data2g.arq import link as LK

        st = self.sessions[rx].station
        # no header to hear: known at its end; no receiver measurements (meas None)
        return end, (end, LK.NOD_MODE, 1), lambda store, stats, rng: st.nod_rx(got), None

    def send(self, burst, t0):
        """linksim.SimPhy.send's contract, on the real modem."""
        x = PHY.tx_audio(burst)
        end = t0 + len(x) / FS
        t = time.perf_counter()
        rx = self.listen(burst, t0, end)
        r = self.hear(x, t0, rx)
        noise = self.heard_noise(rx, r, t0, end)
        got = self.nod_heard(rx, t0, end)
        if got is not None:
            return got
        if r is None:
            return end, None, None, None
        spec = r["spec"]
        t_hdr = header_time(r, t0)
        soft_r = r

        def make_rx(store, stats, rng):
            t1 = time.perf_counter()
            rx = PHY.burst_rx(soft_r, store)
            self.decode_s.append(time.perf_counter() - t1)
            if burst.sounding:  # its probe, which the engine waits for
                from data2g.arq import probe

                n = probe.n_samples()
                at = int(PAD_S * FS) + len(x) - n
                rx.sounding = probe.analyse(heard[at : at + n])
            return rx

        heard = self.last_y
        self.decode_s.append(time.perf_counter() - t)
        return end, (t_hdr, spec.name, r["n_cw"]), make_rx, dict(PHY.measure(r), noise=noise)


def one(args):
    workload, policy, chan, snr, seed = args
    horizon = 300.0 if workload == "bulk" else 1800.0
    ch = ContinuousChannel(chan, snr, seed, horizon)
    phy = RealPhy(ch)
    steps = L.WORKLOADS[workload](random.Random(seed + 7))
    t0 = time.perf_counter()
    try:
        res = L.run(L.make_policy(policy), L.make_policy(policy), None, steps, seed=seed, horizon=horizon, phy=phy)
    except AssertionError as e:
        return dict(workload=workload, policy=policy, channel=chan, snr=snr, seed=seed, error=f"CORRUPT {e}"[:200])
    if workload == "bulk":
        score = res["delivered"] / horizon
    elif workload == "winlink":
        score = res["t"] if res["complete"] else horizon
    else:
        score = float(np.mean(res["latency"] + [horizon] * (len(steps) - len(res["latency"]))))
    sim = L.score(workload, policy, chan, snr, seed)
    return dict(workload=workload, policy=policy, channel=chan, snr=snr, seed=seed, score=round(score, 1),
                sim_score=round(sim, 1), bursts=res["bursts"], lost_sync=res["lost_sync"], timeouts=res["timeouts"],
                reason="|".join(res["reason"]), cpu_s=round(time.perf_counter() - t0),
                rx_cpu_max_s=round(max(phy.decode_s, default=0), 2), error="")


SCENARIOS = [("bulk", "shift", c, s) for c, s in (("awgn", 0), ("awgn", 12), ("mpg", 4), ("mpp", 8), ("mpd", 4), ("mpd", 16))] + [
    ("winlink", "shift", "awgn", 8), ("winlink", "shift", "mpp", 12),
    ("chat", "chat", "mpp", 8), ("bulk", "fixed:w48-qpsk-r1/3:20", "mpg", 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/phy_session.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(w, p, c, s, seed) for w, p, c, s in SCENARIOS for seed in range(a.seeds)]
    rows = []
    with Pool(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = None
        for r in pool.imap_unordered(one, jobs):
            rows.append(r)
            if w is None:
                w = csv.DictWriter(f, ["workload", "policy", "channel", "snr", "seed", "score", "sim_score", "bursts",
                                       "lost_sync", "timeouts", "reason", "cpu_s", "rx_cpu_max_s", "error"])
                w.writeheader()
            w.writerow(r)
            f.flush()
            print(r, flush=True)
    summarize(a.out)


def summarize(path):
    from collections import defaultdict
    g = defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[(r["workload"], r["policy"], r["channel"], r["snr"])].append(r)
    print(f"\n{'workload':8s} {'policy':24s} {'chan':5s} {'snr':>4s} |   PHY    sim | lost_sync timeouts | errors")
    for k in sorted(g):
        rs = [r for r in g[k] if not r["error"]]
        f = lambda c: np.mean([float(r[c]) for r in rs]) if rs else float("nan")  # noqa: E731
        print(f"{k[0]:8s} {k[1]:24s} {k[2]:5s} {k[3]:>4s} | {f('score'):6.1f} {f('sim_score'):6.1f} |"
              f" {f('lost_sync'):9.1f} {f('timeouts'):8.1f} | {sum(1 for r in g[k] if r['error'])}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        main()
