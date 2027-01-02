"""The live receive front end: audio in, bursts out.

Receiver is what arq.engine.Engine feeds every block it hears. It searches
a short rolling buffer for a preamble and header (modem.find_burst over
sync.StreamDetector's statistics), a CPM grid's early lock (cpm.find; a
front whose first header copy faded waits for its second, cpm.late_lock), or
a burst whose head faded (modem.find_copy, from its header copy); holds
BUSY while the burst arrives; replaces a false lock by a better header
(supersede); and hands the whole burst's audio to modem.receive /
cpm.receive once it has ended. Its input is impulse-blanked (audio.Blanker).

Here:
- search_span, receive_any: the same search offline, over a whole
  recording (replay, studies). Under the universal front
  (data2g.front, every HF burst's; native too) receive_any and Receiver
  scan the fronts instead (Receiver._find_front), then look for a
  c32r62 burst whose front faded (Receiver._find_light_mid).
- NoiseProfile: the passband's noise between bursts (the engine records it
  with each burst heard; the outcome model's noise inputs).
- Receiver: the streaming receiver.

Lock dicts (modem.Lock, cpm's) carry sample positions: start, end, p0 and
copy's pc. Inside Receiver they are stream indices (samples fed since
reset); _shift moves a lock between origins.

Native: native/core/receiver/receiver.hpp (Receiver, receive_any, and
decode: a burst's receive, split out so arq::Engine can run it on its
worker) and receiver/noise_profile.hpp. Under `pytest --native`,
tests/native_subs/receiver.py substitutes Receiver, receive_any and
search_span (and engine.Receiver) by name.
"""

from . import threads

# One thread per math library, set before numpy loads. OpenBLAS (numpy)
# and OpenMP (torch) otherwise keep a worker per core spinning between
# the receiver's many small operations: listening took 300-400% CPU on
# 1200 Hz and 600-700% on 2400 Hz, against ~10% of one core with one
# thread each (2026-09-24). Decoding single-threaded stays well inside
# real time (a 32 s burst in ~4 s). An explicit setting still wins.
threads.cap_env(1)

import os
import logging  # noqa: E402
from dataclasses import replace  # noqa: E402
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402

from . import audio, modem, singlecarrier  # noqa: E402
from .config import BANDS, DECODE_EARLY, FRAME_SAMPLES, FS, PROFILE, SNR_REF_BW_HZ, SPREAD_WINDOW  # noqa: E402
from .waveform import dsp  # noqa: E402

log = logging.getLogger("data2g.receiver")


def _shift(lock: dict, k: int) -> dict:
    """`lock` with every sample position moved by k: start, end, and p0,
    copy's pc and head where it has them (native Pending::shift; head:
    a universal front's lock, data2g.front)."""
    q = dict(lock, start=lock["start"] + k, end=lock["end"] + k)
    if "p0" in q:
        q["p0"] += k
    if "at" in q:  # a single-carrier burst's first symbol
        q["at"] += k
    if "head" in q:  # a universal front's floor lock (data2g.front)
        q["head"] += k
    if "copy" in q:
        q["copy"] = dict(q["copy"], pc=q["copy"]["pc"] + k)
    return q


SILENCE_RMS = 1e-4  # below this (-80 dBFS) the receiver's input is taken as silence: no search


def search_span(bands, cpm_grids=()) -> int:
    """Samples holding a whole preamble and header (every copy) of any of these."""
    from . import cpm, front

    n = max((modem.head_samples(b) for b in bands), default=0)
    if front.ENABLED:  # a front and what reads it: the band's head, or the floor head
        return max(n + front.ofdm_samples() + modem.LEADIN_SAMPLES,
                   front.floor_head_samples() + front.FRONT_TAIL if cpm_grids else 0)
    for g in cpm_grids:
        lay = cpm.layout(g, cpm.stream_symbols(g, 0, False))
        n = max(n, (lay.hdr_rows[0][-1] + 2) * cpm.GRIDS[g].T)
    return n


def receive_any(y: np.ndarray, lead: int = 0, cpm_grids=None, band_search: bool = False) -> dict | None:
    """One burst starting within `lead` samples of y's start, whichever
    family (OFDM first, as Receiver tries them) -> modem.receive's or
    cpm.receive's dict, or None. Offline use (sessions through the real
    modem); searches only the head, as the streaming receiver does."""
    from . import cpm, front

    if front.ENABLED:
        r = _receive_any_front(y, lead, cpm_grids)
        # band_search: a CAP_NOFRONT session's OFDM burst without its front, as below
        return r if r is not None or not band_search else _ofdm_search(y, lead)
    if PROFILE == "fm":  # data on a movable band, behind w's opening
        from . import movable

        try:
            q = movable.find(y[:lead + movable.opening_samples() + FS // 2])
            if q is not None and q["layout"] is not None:
                return movable.soft(y, q)
        except modem.SyncError:
            pass
    grids = tuple(cpm.GRIDS) if cpm_grids is None else tuple(cpm_grids)
    head = lead + search_span(tuple(BANDS), grids)
    try:
        r = modem.receive(y, head=min(head, len(y)))
        if r["score"] >= Receiver.SUSPECT_SCORE:
            return r
    except modem.SyncError:
        r = None
    for g in grids:
        lock = cpm.find(cpm.GRIDS[g], y[:head], wait=True)
        if lock is not None and lock.get("wait"):  # its first header copy faded: both, as Receiver waits for
            lock = cpm.late_lock(cpm.GRIDS[g], y, lock) if lock["header_end"] <= len(y) else None
        if lock is not None:
            return cpm.receive(y, lock)  # a CPM lock beats a suspect OFDM header
    for g in grids:  # the front missed: the mid block and both header copies (as Receiver._find_cpm)
        gr = cpm.GRIDS[g]
        lock = cpm.find_mid(gr, y[:lead + cpm.hdr_span(g, 2) + gr.T])
        if lock is not None and lock["start"] <= lead:
            return cpm.receive(y, lock)
    if r is None:
        # no preamble: the header copy of a burst whose head faded (as Receiver._find_copy)
        locks = [c for c in (modem.find_copy(y, b) for b in modem.HEADER_COPY_BANDS) if c is not None]
        locks = [c for c in locks if c["start"] <= lead and c["end"] <= len(y)]
        if locks:
            try:
                return modem.receive(y, copy=max(locks, key=lambda c: c["score"]))
            except modem.SyncError:
                pass
    return r


def _ofdm_search(y: np.ndarray, lead: int, bands=None) -> dict | None:
    """receive_any's OFDM paths alone: the preamble and header search over the head (alternatives included),
    then the header copy (modem.find_copy) on the copy bands; `bands` (default all) and starts within `lead`.
    Under the universal front: a CAP_NOFRONT session's bursts, and a front hit whose own header read failed
    (on hilat-m +4 dB they took w48-qpsk-r1/2 from 72.5% to 84.5% received, ack-1f 77.5 to 81%, 2026-11-29)."""
    bands = tuple(dict.fromkeys(BANDS[b].sync_band for b in (BANDS if bands is None else bands)))  # (n4: n10's)
    try:
        r = modem.receive(y, bands, head=min(lead + max(modem.head_samples(b) for b in bands), len(y)))
        if r["score"] >= Receiver.SUSPECT_SCORE:
            return r
    except modem.SyncError:
        r = None
    if r is None:  # (a suspect header stands, as receive_any's: its decode decides; frontless w48 on hilat-m
        # +4 dB: 77.7% received without it, 88.0% with, today's 88.0%)
        locks = [c for c in (modem.find_copy(y, b) for b in bands if b in modem.HEADER_COPY_BANDS) if c is not None]
        locks = [c for c in locks if c["start"] <= lead and c["end"] <= len(y)]
        if locks:
            try:
                return modem.receive(y, copy=max(locks, key=lambda c: c["score"]))
            except modem.SyncError:
                pass
    return r


def _receive_any_front(y: np.ndarray, lead: int, cpm_grids) -> dict | None:
    """receive_any under the universal front (data2g.front): the fronts starting within `lead` samples (a mid
    front within lead + front.FLOOR_MID_AT), earliest first; the first whose burst reads wins."""
    from . import cpm, front

    grids = tuple(cpm.GRIDS) if cpm_grids is None else tuple(cpm_grids)
    for hit in front.scan(y, 0, min(len(y), lead + front.FLOOR_MID_AT + 1)):
        try:
            if hit.light is not None and hit.start <= lead:
                lock = front.light_lock(y, hit, 1) or front.light_lock(y, hit, 2)
                if lock is not None and lock["band"] in grids:
                    return cpm.receive(y, lock)
                continue
            if singlecarrier.HF and hit.kind == "ofdm" and hit.index in singlecarrier.BY_FRONT and hit.start <= lead:
                r = singlecarrier.receive(y, hit)
                if r is not None:
                    return r
                continue
            if hit.band is not None and hit.start <= lead:
                try:
                    return modem.receive_front(y, front.ofdm_end(hit), hit.cfo, hit.band)
                except modem.SyncError:  # its own header read failed: the band's search and copy, near it
                    r = _ofdm_search(y, front.ofdm_end(hit) + modem.LEADIN_SAMPLES + 2 * modem.NSYM, [hit.band])
                    if r is not None:
                        return r
                    continue
            if hit.kind == "floor" and hit.start <= lead or hit.kind == "mid":
                lock = front.floor_lock(y, hit)
                if lock is not None and lock["band"] in grids and lock["start"] <= lead + front.floor_head_samples():
                    return cpm.receive(y, lock)
        except modem.SyncError:
            continue
    for g in front.LIGHT_GRIDS:  # its front faded: the mid block and both header copies (as Receiver._find_light_mid)
        if g not in grids:
            continue
        last = lead + front.ofdm_samples()
        lock = cpm.find_mid(cpm.GRIDS[g], y[:last + cpm.hdr_span(g, 2) + cpm.GRIDS[g].T])
        if lock is not None and lock["start"] <= last:
            return cpm.receive(y, lock)
    return None


class ReplySlot:
    """Where my peer's next burst should start and its CFO (docs/arq.md §3a,
    the expected slot): the start past my burst's end as the median of the
    last GAPS heard (PTT, sound card and decode latencies need only be
    stable, not known; Ion's calibration), the CFO of its last burst.
    Native: receiver::ReplySlot."""
    TOL_S = 0.15  # the window either side of the expected start
    GAPS = 8
    MAX_GAP_S = 3.0  # a later start was not a reply (an idle start, a wake)
    NOD_HALF_S = 0.6  # nod_window either side of the median

    def __init__(self):
        self.gaps: deque = deque(maxlen=self.GAPS)
        self.cfo: float | None = None
        # the peer may hold its reply to my last burst this long by design (session.REPLY_HOLD_S,
        # set by whoever sends): the windows reach that much later, and heard() learns a start
        # nearer the median plus `late` than the median less it
        self.late = 0.0

    def heard(self, gap_s: float | None, cfo: float | None):
        """A burst from the peer started gap_s after my burst ended (None:
        not a reply to one), its CFO."""
        if gap_s is not None and 0.0 <= gap_s < self.MAX_GAP_S:
            if self.late and self.gaps and gap_s - float(np.median(self.gaps)) > self.late / 2:
                gap_s -= self.late
            self.gaps.append(gap_s)
        if cfo is not None:
            self.cfo = cfo

    def window(self, tx_end: float) -> tuple[float, float] | None:
        """(earliest, latest) start of the peer's reply to my burst that ended
        at tx_end, or None before anything was learned."""
        if not self.gaps or self.cfo is None:
            return None
        g = float(np.median(self.gaps))
        return tx_end + g - self.TOL_S, tx_end + g + self.TOL_S + self.late

    def nod_window(self, tx_end: float) -> tuple[float, float] | None:
        """window() for a nod (docs/arq.md §3b): NOD_HALF_S either side of
        the median. On air a station's TX lag (its burst's end to its rig back
        on receive) varied 0.3-1.35 s: its peer's reply gaps spread ~1 s.
        2026-11-12: 11 of 21 nods outside window(). 2026-11-15: the last 8
        gaps' spread +-TOL_S still missed 5 of 35 on the early side (nods
        start ~0.15 s sooner than full replies); +-NOD_HALF_S caught all. A
        nod has no blind fallback; a primed lock keeps window() (its CPU grows
        with the width, nod.detect's hardly: +9% at 0.6 s)."""
        if not self.gaps or self.cfo is None:
            return None
        g = float(np.median(self.gaps))
        return tx_end + g - self.NOD_HALF_S, tx_end + g + self.NOD_HALF_S + self.late


class NoiseProfile:
    """Noise across the passband from the audio heard between bursts: per
    sub-band (BANDS_HZ, split at the modes' band edges), the median 0.1 s
    block power over the last WINDOW blocks of idle audio, and its 90th
    percentile over that median (intermittent interference: a 2.39 kHz
    signal on air, recordings/20261002-232711, was +11.6 dB there with
    the rest of the band at +2). A burst's own measurements see only its
    band; this sees the rest (the outcome model's planned inputs).

    The caller feeds what it hears (not while it transmits) and marks
    spans that are not noise: bursts heard, the radio's recovery after its
    own transmission. A block is kept once it is COMMIT_S old (a header is
    heard within ~2 s of its burst's start) and outside every marked span.

    Impulses too: per block, its 10 ms pieces whose peak is over IMPULSE_X
    times the block's median 10 ms RMS (on air, recordings 2026-09/10:
    impulses ~22 dB over the noise, 1-3 ms, clustered; Gaussian peaks over
    80 samples stay under 5x). Counted on the raw input, before the
    blanker: what is on air.

    Mutes are not noise either: a block more than MUTE_X under the kept
    blocks' median power (summed over BANDS_HZ), and MUTE_PAD_S each side
    of it, is marked. Programs sharing the radio (VARA, Winlink) mute or
    zero the input while they transmit; on two volunteer nodes, 50-86% of
    the impulses counted sat within 1 s of a mute's edges.
"""

    BANDS_HZ = ((350, 950), (950, 1300), (1300, 1750), (1750, 2100), (2100, 2700))
    BLOCK = FS // 10
    WINDOW = 600  # blocks: 60 s of idle audio
    COMMIT_S = 3.0
    MIN_BLOCKS = 20
    RECOVER_S = 0.6  # after our own transmission (the radio's receiver comes back: -86 dB on air)
    PIECE = FS // 100  # impulse detection: 10 ms pieces
    IMPULSE_X = 10.0  # 20 dB
    RECENT = 400  # blocks (40 s) of spectra kept for span energy (span_snr_db)

    # span_snr_db's AGC gauge: the passband outside the burst's band (less a
    # guard), whose level change from the floor is the receiver's AGC gain
    # change under the burst (issue #257: on air it falls about as much as
    # the burst's SNR, 5-20 dB, with a <0.1 s attack)
    GAUGE_HZ = (150.0, 3100.0)
    GAUGE_GUARD_HZ = 50.0
    GAUGE_MIN = 1e-3  # the most it scales the floor down (30 dB)

    MUTE_X = 0.01  # 20 dB under the kept median: a mute (0 turns it off)
    MUTE_PAD_S = 1.0


    def __init__(self):
        f = np.fft.rfftfreq(self.BLOCK, 1 / FS)
        self._bins = [(f >= lo) & (f < hi) for lo, hi in self.BANDS_HZ]
        self._win = np.hanning(self.BLOCK)
        # times as sample indices (round(t * FS)): exact, in Python and C++
        self._buf, self._s0 = np.zeros(0), 0  # unblocked audio and its first sample's index
        self._pending = deque()  # (start, end, band powers, impulses) not yet COMMIT_S old
        self._busy = []  # marked (start, end)
        self.kept = deque(maxlen=self.WINDOW)  # band powers
        self.kept_total = deque(maxlen=self.WINDOW)  # their sum (mutes' reference)
        self.kept_impulses = deque(maxlen=self.WINDOW)  # impulses per kept block
        self.kept_spec = deque(maxlen=self.WINDOW)  # each kept block's power spectrum (span_snr_db's floor)
        self.recent = deque(maxlen=self.RECENT)  # (start, end, power spectrum) of every block fed

    def feed(self, x: np.ndarray, t_start: float):
        """Audio heard from t_start (s). A gap since the last feed (we
        transmitted) starts a new block."""
        s = round(t_start * FS)
        if len(self._buf) and self._s0 + len(self._buf) == s:
            self._buf = np.concatenate([self._buf, x])
        else:
            self._buf, self._s0 = np.asarray(x, dtype=np.float64), s
        # kept only changes below: one reference for every block here
        ref_total = float(np.median(self.kept_total)) if len(self.kept_total) >= self.MIN_BLOCKS else 0.0
        pad = round(self.MUTE_PAD_S * FS)
        while len(self._buf) >= self.BLOCK:
            blk = self._buf[:self.BLOCK]
            spec = self.spectrum(blk)
            self.recent.append((self._s0, self._s0 + self.BLOCK, spec))
            pieces = blk.reshape(-1, self.PIECE)
            ref = np.median(np.sqrt(np.mean(pieces ** 2, axis=1)))
            imp = int(np.sum(np.max(np.abs(pieces), axis=1) > self.IMPULSE_X * ref)) if ref > 0 else 0
            p = [float(spec[b].mean()) for b in self._bins]
            if sum(p) < self.MUTE_X * ref_total:  # a mute: merged into the last mark where they overlap
                a, b = self._s0 - pad, self._s0 + self.BLOCK + pad
                if self._busy and self._busy[-1][0] <= a <= self._busy[-1][1]:
                    self._busy[-1] = (self._busy[-1][0], max(self._busy[-1][1], b))
                else:
                    self._busy.append((a, b))
            self._pending.append((self._s0, self._s0 + self.BLOCK, p, imp, spec))
            self._buf, self._s0 = self._buf[self.BLOCK:], self._s0 + self.BLOCK
        now = s + len(x)
        commit = round(self.COMMIT_S * FS)
        while self._pending and self._pending[0][1] <= now - commit:
            a, b, p, imp, spec = self._pending.popleft()
            if not any(s0 < b and a < e for s0, e in self._busy):
                self.kept.append(p)
                self.kept_total.append(sum(p))
                self.kept_impulses.append(imp)
                self.kept_spec.append(spec)
        self._busy = [(s0, e) for s0, e in self._busy if e > now - 2 * commit]

    def spectrum(self, blk: np.ndarray) -> np.ndarray:
        """A BLOCK's power spectrum (Hann window), as every block is measured."""
        return np.abs(np.fft.rfft(blk * self._win)) ** 2

    def _in_band(self, lo: float, hi: float) -> np.ndarray:
        f = np.fft.rfftfreq(self.BLOCK, 1 / FS)
        return (f >= lo) & (f < hi)

    def span_snr_db(self, spectra, lo: float, hi: float, floor_spectra=None) -> float | None:
        """A burst's in-band SNR from power alone (energy inputs, predictor.N_ENERGY):
        its blocks' mean power in lo..hi Hz over the noise floor there (the
        median of the kept blocks'), excess over 1, in SNR_REF_BW_HZ; dB.
        None without a floor or blocks. `spectra`: the burst's block power
        spectra (spectrum(); span_spectra() for audio already fed).
        `floor_spectra`: the noise to measure against instead of the kept
        blocks (the sim's noise is set per burst, against its peak).
        Receiver AGC: the floor is scaled by the out-of-band level's fall
        under the burst (GAUGE_HZ outside lo..hi; a rise is not used), so
        the noise it measures against is the burst's own."""
        ref = self.kept_spec if floor_spectra is None else floor_spectra
        if (floor_spectra is None and len(ref) < self.MIN_BLOCKS) or not len(ref) or not len(spectra):
            return None
        band = self._in_band(lo, hi)
        floor = float(np.median([s[band].mean() for s in ref]))
        power = float(np.mean([s[band].mean() for s in spectra]))
        gauge = self._in_band(*self.GAUGE_HZ) & ~self._in_band(lo - self.GAUGE_GUARD_HZ, hi + self.GAUGE_GUARD_HZ)
        if gauge.any():
            g_floor = float(np.median([s[gauge].mean() for s in ref]))
            if g_floor > 0:
                g = float(np.mean([s[gauge].mean() for s in spectra])) / g_floor
                floor *= min(1.0, max(g, self.GAUGE_MIN))
        if floor <= 0:
            return None
        return float(10 * np.log10(max(power / floor - 1, 1e-3) * (hi - lo) / SNR_REF_BW_HZ))

    def span_z(self, spectra, lo: float, hi: float) -> float | None:
        """How far `spectra`'s mean power in lo..hi Hz is over the noise
        floor, in the kept blocks' own spread (median, MAD) of one block
        scaled to the span: a carrier sense that is the same test in any
        band and any span (span_snr_db's reading scales with both: a 3.5 s
        2.4 kHz window of noise read over -18 dB 44% of the time). None
        without a floor or blocks."""
        if len(self.kept_spec) < self.MIN_BLOCKS or not len(spectra):
            return None
        band = self._in_band(lo, hi)
        ref = np.array([s[band].mean() for s in self.kept_spec])
        floor = float(np.median(ref))
        spread = 1.4826 * float(np.median(np.abs(ref - floor)))
        if spread <= 0:
            return None
        power = float(np.mean([s[band].mean() for s in spectra]))
        return (power - floor) / spread * np.sqrt(len(spectra))

    def span_spectra(self, start: float, end: float) -> list:
        """The fed blocks wholly inside start..end (s)."""
        a, b = round(start * FS), round(end * FS)
        return [s for s0, e0, s in self.recent if s0 >= a and e0 <= b]

    def mark(self, start: float, end: float):
        """Not noise from start to end (s)."""
        self._busy.append((round(start * FS), round(end * FS)))

    def snapshot(self) -> dict | None:
        """{"noise_db": per band, 10 log10 of the median block power;
        "noise_tail_db": per band, the 90th percentile over the median (dB);
        "impulses_per_min": impulses over IMPULSE_X per minute of it;
        "noise_blocks": blocks it is over}, or None with under MIN_BLOCKS."""
        if len(self.kept) < self.MIN_BLOCKS:
            return None
        P = np.array(self.kept)
        med, p90 = np.median(P, axis=0), np.percentile(P, 90, axis=0)
        med = np.maximum(med, 1e-30)  # digital silence
        return {"noise_db": [float(10 * np.log10(m)) for m in med],
                "noise_tail_db": [float(10 * np.log10(q / m)) for q, m in zip(p90, med)],
                "impulses_per_min": 60.0 * sum(self.kept_impulses) / (len(P) * self.BLOCK / FS),
                "noise_blocks": len(P)}


class Receiver:
    """Streaming receiver at FS: feed() audio as it arrives, get events
    back. Looks for a preamble and header in a short rolling buffer
    (find_burst); once one decodes, waits for the rest of the burst it
    claims, then receives it, searching only the start of the segment for
    the preamble it already found (modem.receive's `head`), so little work
    is left when the burst ends."""

    def __init__(self, accept: modem.Accept, cpm_grids=(), blank: bool = True):
        """`cpm_grids`: data2g.cpm grids to listen for too (early lock:
        front sync block and first header copy). `blank`: impulse-blank
        the input (Blanker)."""
        from . import cpm

        self.accept, self.bands = accept, accept.bands
        self.grids = [cpm.GRIDS[g] for g in cpm_grids]
        # the least audio worth searching (a whole preamble and header), and
        # what a trim keeps (so one still arriving survives it)
        self.min_search = search_span(self.bands, cpm_grids)
        self.keep = self.min_search + FS
        from . import front

        # the least audio a search hop starts on: under the universal front a front scan's tail (each hit
        # waits for its own header); else min_search. With min_search the front's first hop after a reset came
        # at 2.3 s and held data2g_on_air that long (test_sense_holds_after_a_reset_until_a_full_reading)
        self.min_scan = front.FRONT_TAIL if front.ENABLED else self.min_search
        # what a trim with nothing found holds: a CPM burst's start until its
        # mid block and second header copy are in (find_mid)

        if front.ENABLED:  # a dup floor burst's head until its second copy is in (front.floor_lock's mid path)
            self.hold = max(self.keep, front.FLOOR_MID_AT + front.floor_head_samples() + FS)
        else:
            self.hold = max([self.keep] + [cpm.hdr_span(g, 2) + FS for g in cpm_grids])
        from .waveform import ofdm, sync

        # each band's detection statistic, computed once per sample (not per search)
        self.detectors = {b: sync.StreamDetector(ofdm.band(b)) for b in self.bands}
        # per band, find_copy's fold and data2g_on_air's, kept running (modem.FoldTrack)
        self.folds = {b: (modem.FoldTrack(), modem.FoldTrack()) for b in self.bands}
        # scattered-pilot copy bands (w, w48): find_copy's comb outputs kept for the stream (modem.CombStream),
        # reused by data2g_on_air; non-copy scattered bands (n10, n4) keep sense-only CombStreams fed only when sense=True.
        self.combs = {b: modem.CombStream(b) for b in self.bands
                      if b in modem.SC_BANDS and b in modem.HEADER_COPY_BANDS}
        self.comb_folds = {b: (modem.FoldTrack(), modem.FoldTrack()) for b in self.combs}
        sense_sc = [b for b in self.bands if b in modem.SC_BANDS and b not in self.combs]
        if "n10" in self.bands and "n4" in BANDS and "n4" in modem.SC_BANDS and "n4" not in self.combs:
            sense_sc.append("n4")
        self.sense_combs = {b: (modem.CombStream(b), modem.FoldTrack()) for b in sense_sc}
        self.blanker = audio.Blanker() if blank else None
        self.band_search = False  # under the front: the band searches too (a CAP_NOFRONT session; the engine sets it)
        # the CFO near which single-carrier bursts are looked for without their fronts (as band_search; None: they aren't)
        self.words_cfo: float | None = None
        # ... or, that being None, at any CFO and in every band accepted: a monitor's, whose sessions are others'
        self.words_wide = False
        self.words_band = "s24"  # ... in this one of singlecarrier.BANDS
        self.sense = False  # read data2g_on_air (arq.engine turns it on; offline searches leave it off)
        self.calls = False  # lock on Hand calls (data2g.handcall; arq.engine turns it on)
        # the block powers the sense gate reads (_sense_gate): kept across resets, so the floor after our own
        # burst is the one before it (we are not fed our own audio), not a burst begun under ours
        self._gate_powers = deque(maxlen=self.FLOOR_BLOCKS)
        self._gate_core = deque(maxlen=self.FLOOR_BLOCKS)  # ... and their GATE_CORE_HZ band's
        self.reset()

    # new audio between preamble searches (one is ~40 ms of CPU at +-150 Hz):
    # a reply's header must be seen before the sender's deadline (the audio
    # loopback missed replies at 0.5 s and a 1.5 s first search)
    HOP = FS // 4
    # audio kept either side of an OFDM burst's span for its receive (a slip
    # moves its end up to modem.SLIP_MAX later); a burst decodes this long
    # after its closing pilot
    MARGIN = 320

    def reset(self):
        self.buf = np.zeros(0)
        self.off = 0  # stream sample index of buf[0]
        self.pending = None
        self._inc = None  # (pending start, audio fed at the last partial receive, slots ready then): _partial
        self.pilots_ok = False
        self.confirmed = False  # the pending burst's header is clear and its pilots are there
        self._dark = 0  # the pending lock's latest pilot checks in a row with its pilots measurably absent (RELEASE_S)
        self._looked = False  # the pending CPM lock's second look is done (_unconfirmed)
        self.powers = deque(maxlen=self.FLOOR_BLOCKS)  # in-band power of 0.1 s blocks (on_air)
        self._ps, self._pn = 0.0, 0  # the block being summed
        self._blk = []  # the block being summed's audio (its core power: _gate_core)
        # samples fed since the last preamble search (search at once), less
        # whole hops only: searches stay on the stream's HOP grid. Reset to 0
        # (at the first search, once min_search was in, or as a burst
        # completed: both at a chunk boundary) moved every later search with
        # the chunking
        self.fresh = self.HOP
        # stream start of the last burst handled (not to be found again); none yet: under any start, one before the stream's own too
        # (singlecarrier.find_words)
        self.last_start = -(1 << 62)
        # per band / CPM grid: starts before this stream index have been
        # searched with all the audio their header needs (not searched again)
        self.decided: dict = {}
        from . import cpm
        self.coarse = {}  # each grid's search rows (_find_cpm); a wide grid's from the on-air grid of its tones
        for g in self.grids:
            src = next((t for t in self.coarse.values()  # (a Python track: a compiled one keeps its rows to itself)
                        if hasattr(t, "_sourced") and cpm.shares_rows(g, t.g)), None)
            self.coarse[g.name] = cpm.CoarseTrack(g, source=src)
        # CPM fronts whose first header copy fell short (cpm.find's candidates,
        # stream indices): read again with both copies once the second is in
        self.cpm_wait: list = []
        # the universal front (data2g.front): starts before this stream index have been scanned, and the hits
        # waiting for their header (front.Hit, stream indices)
        self.front_lo = 0
        self.words_lo: dict[str, int] = {}  # ... and by _find_words, per band
        self.front_wait: list = []
        self.narrow_lo = 0  # ... and the 200 Hz head's (front.NARROW), its own scan
        self.narrow_wait: list = []
        self.narrow_head = None  # the latest 200 Hz head read (front.narrow_head's dict, head a stream index)
        self._unknown: list = []  # take_unknown's
        self._unknown_at = None  # the latest one's head, a stream index
        self._hold_to = 0  # the stream index the latest hold ends at (#507)
        self.expected = None  # expect()'s window, until it is looked at
        self._present = False  # data2g_on_air's latest reading with nothing locked
        # after a reset (our own transmission, unheard), data2g_on_air holds
        # until a reading can say "none" (SENSE_BLIND_S): a burst may have
        # begun while we transmitted. Not BUSY: the host would see it after
        # every one of our bursts
        self._blind = self.sense
        self._heard_to = 0  # stream index where the last burst handled ended (_sense reads past it)
        for d in getattr(self, "detectors", {}).values():
            d.reset()
        for pair in getattr(self, "folds", {}).values():
            for f in pair:
                f.reset()
        for c in getattr(self, "combs", {}).values():
            c.reset()
        for pair in getattr(self, "comb_folds", {}).values():
            for f in pair:
                f.reset()
        for c, f in getattr(self, "sense_combs", {}).values():
            c.reset()
            f.reset()

    def expect(self, grids, lo: int, hi: int, cfo: float):
        """The expected slot (docs/arq.md §3a): a burst of one of these CPM
        grids should start between stream indices lo and hi, its CFO near
        cfo. One grid per search hop, in order (the caller's likeliest
        first), once the audio holds every second header copy of a start
        there and nothing has locked: cpm.prime_lock looks there, once (42-62
        ms a grid on a Pi 4: all of them in one feed overran the hop). The
        window's audio is kept until the last is looked at. A lock found any
        other way, or reset(), drops them."""
        self.expected = (tuple(grids), lo, hi, cfo) if grids else None

    @property
    def n_expected(self) -> int:
        """Grids expect() still has queued."""
        return len(self.expected[0]) if self.expected is not None else 0

    def _primed(self) -> dict | None:
        """expect()'s lock in its next grid, buffer indices, once the window
        is complete for it."""
        from . import cpm, front

        grids, lo, hi, cfo = self.expected
        g = cpm.GRIDS[grids[0]]
        if front.ENABLED:  # every grid opens with the same head: one primed read for all of them
            if self.off + len(self.buf) < hi + front.prime_need(grids):
                return None
            self.expected = None
            lock = None if hi < self.off else front.prime_any(self.buf, max(0, lo - self.off), hi - self.off, cfo,
                                                               tuple(grids))
            if lock is None:
                return None
            log.info("expected slot: %s locked (front, score %.1f) where no blind path did", lock["spec"].name,
                     lock["header_score"])
            return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
        if self.off + len(self.buf) < hi + cpm.hdr_span(g.name, 2) + g.T:
            return None
        self.expected = (grids[1:], lo, hi, cfo) if len(grids) > 1 else None
        if hi < self.off:
            return None  # trimmed away (an expect() later than its window)
        lock = cpm.prime_lock(g, self.buf, max(0, lo - self.off), hi - self.off, cfo)
        if lock is None:
            return None
        log.info("expected slot: %s locked (score %.1f) where no blind path did", lock["spec"].name, lock["score"])
        return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])

    def drop(self):
        """Forget the pending burst: its header was no burst's (arq.engine:
        a CW ID was keyed over its preamble). The search goes on past it."""
        self.last_start = self.pending["start"]
        self.pending = None
        self.pilots_ok = self.confirmed = False
        self._dark = 0
        self._looked = False

    @property
    def busy(self) -> bool:
        """A burst is being received (our own replies wait for it)."""
        return self.pending is not None

    @property
    def channel_busy(self) -> bool:
        """What the host reports as BUSY: a burst is being received and its
        frame pilots say it is really there, or with nothing locked one is on
        the air anyway (data2g_on_air: its start missed), or a head this version
        doesn't know asked for the channel until now (_hear_unknown). A false lock (a weak
        header off noise or a missed burst's data) held BUSY for the whole
        length it claimed, up to 12 s, and a VARA client doesn't transmit under
        BUSY."""
        if self._hold_to > self.off + len(self.buf):
            return True
        if self.pending is None:
            return self._present
        return self.pilots_ok or self.on_air

    # BUSY by energy too: in-band power over the recent noise floor (the 5th
    # percentile of 0.1 s block powers over two minutes, so a long burst does
    # not lift it). A false lock whose pilots are absent keeps BUSY only while
    # something is on air: a real burst whose preamble was missed (its frame
    # grid is not the false lock's), or another station.
    ON_AIR_DB = 3.0
    FLOOR_BLOCKS = 1200  # 0.1 s blocks: two minutes

    FLOOR_MIN_BLOCKS = 50  # 5 s of block powers before on_air reads a floor
    # Under the universal front (data2g.front) _sense's readings feed the band detectors and CPM tracks, which
    # nothing else does there: it reads them only while the block power's mean over PRESENCE_S stands
    # SENSE_GATE_DB over the floor, the 5th percentile of those window means (on Gaussian noise the window's mean
    # has ~0.065 dB SD, the floor ~0.11 dB under the mean: the gate ~4 SD over it). A burst at -10 dB SNR (2500 Hz)
    # raises it ~0.4 dB. (A floor of single blocks, ~0.45 dB under, left the gates ~1 SD over the mean: open
    # ~12% of the time on white noise, data2g-bench-rx --listen --sense.)
    SENSE_GATE_DB = 0.4
    # ... or its GATE_CORE_HZ band's (the fronts', the floor grids', n10's) CORE_GATE_DB over its own floor: a
    # c16r25 burst at -12 dB moved the whole band too little (front_sense_study: awgn -12 held 0.94 today, 0.33
    # gated on the whole band); it raises the core ~1.2 dB. 51 bins of 10 Hz: the window's mean ~0.15 dB SD, its
    # floor ~0.25 dB under the mean
    GATE_CORE_HZ = (1250.0, 1750.0)
    CORE_GATE_DB = 0.85

    _core_bins = np.arange(int(np.ceil(GATE_CORE_HZ[0] / 10)), int(GATE_CORE_HZ[1] / 10) + 1)  # 10 Hz bins (0.1 s)

    def _sense_gate(self) -> bool:
        """_sense reads presence: always but under the front; there, while energy stands over the floor
        (_gate_powers', across resets; open until it has FLOOR_MIN_BLOCKS)."""
        from . import front

        if not front.ENABLED:
            return True
        p, c = self._gate_powers, self._gate_core
        if len(p) < self.FLOOR_MIN_BLOCKS or len(c) < self.FLOOR_MIN_BLOCKS:
            return True
        n = int(self.PRESENCE_S * 10)

        def over(q, db):  # the newest window's mean against the 5th percentile of every window's
            c = np.cumsum(np.concatenate([[0.0], np.asarray(q)]))  # (a prefix sum: native's, term for term)
            w = (c[n:] - c[:-n]) / n
            return float(w[-1]) > float(np.percentile(w, 5)) * 10 ** (db / 10)

        return over(p, self.SENSE_GATE_DB) or over(c, self.CORE_GATE_DB)

    def _feed_detectors(self):
        """The band detectors and their combs fed the new audio (the statistic left to _stats)."""
        for b, d in self.detectors.items():
            if d.fed < self.off:  # its audio was trimmed away: start over
                d.restart_at(self.off)
            d.feed(dsp.to_baseband(self.buf[d.fed - self.off:], d.fed))
            # no search looks further back than `keep` (the statistic grew
            # with a long burst in the buffer, and was copied every hop)
            d.trim(self.off + len(self.buf) - self.keep - d.span)
            if b in self.combs:
                c = self.combs[b]
                if c.fed < self.off:
                    c.restart_at(self.off)
                c.feed(dsp.to_baseband(self.buf[c.fed - self.off:], c.fed))
                d.trim_outputs(c.fed - len(c.tail))
                c.trim(self.off + len(self.buf) - self.keep - d.span)
            elif b in modem.SC_BANDS:
                d.trim_outputs(d.fed)

    @property
    def on_air(self) -> bool:
        if len(self.powers) < self.FLOOR_MIN_BLOCKS:
            return False
        floor = np.percentile(self.powers, 5)
        return float(np.mean(list(self.powers)[-3:])) > floor * 10 ** (self.ON_AIR_DB / 10)

    @property
    def data2g_on_air(self) -> bool:
        """A Data2G burst is on the air: one locked, or (with `sense`) the
        newest audio carries a burst's frame pilots or CPM tones, its header
        heard or not (one that began while we transmitted, or under another
        burst): modem.pilot_present over the last PRESENCE_S, cpm.present over
        the last CPM_PRESENCE_S. Read every search hop (HOP) while nothing is
        locked: a burst we never locked holds this as long as it lasts, plus up
        to its window. Unlike on_air, noise, carriers, CW, band-limited QRM or
        narrow SSB passbands can't hold it (scripts/presence_study.py)."""
        return self.pending is not None or self._present or self._blind

    # the newest audio data2g_on_air reads: the OFDM fold's and CPM tones'
    # (scripts/presence_study.py)
    PRESENCE_S = 1.75
    CPM_PRESENCE_S = 3.0
    # audio after a reset before a reading can say "none" (_blind):
    # cpm.PRESENCE_MIN_S, the longest one needs (OFDM: PRESENCE_MIN_M +
    # COPY_PAIRS frames, 0.72 s)
    SENSE_BLIND_S = 1.0
    # how far behind the newest audio _sense's detectors and combs may be before they skip: past what an open gate's
    # read leaves them (a hop and a feed), so only a reopening skips
    REOPEN_BACK = 2 * HOP

    def _sense(self):
        """data2g_on_air's reading, of audio past the last burst handled (a
        suspect one's kept tail would read its own pilots)."""
        start = max(self.off, self._heard_to)
        end = self.off + len(self.buf)
        if end >= self.SENSE_BLIND_S * FS:  # (stream indices count from the reset)
            self._blind = False
        from . import front

        if not self._present and not self._sense_gate():  # (open while a burst reads present: a floor learned
            return  # under one that began under ours, the engine just started, would close it on the burst)
        # Under the front the gate may have been shut since the last feed. Reopened, the detectors and combs skip to
        # the newest audio (REOPEN_BACK), their noise levels kept, and are fed in real time from there: the readings
        # fold what has come in since (presence_window), from PRESENCE_MIN_M frames up to PRESENCE_S. Catching up
        # on the last PRESENCE_S cost a 1.4-2.0 s feed on a CM4 (#384)
        back = end - self.REOPEN_BACK
        if front.ENABLED and not self.band_search:  # (else the band search fed them this hop)
            for b, d in self.detectors.items():
                to = max(self.off, back - 2 * d.span)  # (not before the buffer: restart_at would drop the levels)
                if d.fed < to:
                    d.skip_to(to)
                if b in self.combs and self.combs[b].fed < to:
                    self.combs[b].skip_to(to)
            self._feed_detectors()
        for band, d in self.detectors.items():
            if band in modem.SC_BANDS:
                continue
            level = d.level()
            if level is None:
                continue
            a, D = d.products_from(start, modem.FRAME_SAMPLES, modem.COPY_PAIRS)
            D = D[:, :max(0, end - a - modem.M + 1 - modem.COPY_PAIRS * modem.FRAME_SAMPLES)]
            t0, m = modem.presence_window(D.shape[1], int(self.PRESENCE_S * FS))
            if m < modem.PRESENCE_MIN_M:
                continue
            d0, kept = d.kept_products(modem.FRAME_SAMPLES, modem.COPY_PAIRS)
            lo_f = a + t0
            fold = self.folds[band][1].fold(kept, d0, lo_f, lo_f + m * modem.FRAME_SAMPLES)
            if (modem.presence_verdict(*modem.fold_presence(fold, level, m), m, band)
                    and modem.fold_verify(self.buf[lo_f - self.off:], band, fold, lo_f)):
                log.debug("data2g on air: %s pilots", band)
                self._present = True
                return
        for band, (c, pfold) in ([(b, (self.combs[b], self.comb_folds[b][1])) for b in self.combs]
                                 + list(self.sense_combs.items())):
            if band in self.sense_combs:
                if c.fed < self.off:
                    c.restart_at(self.off)
                if front.ENABLED and c.fed < max(self.off, back - c.lag - c.decim):
                    c.skip_to(max(self.off, back - c.lag - c.decim))  # (as the detectors above)
                if c.fed < end:
                    c.feed(dsp.to_baseband(self.buf[c.fed - self.off:], c.fed))
                c.trim(end - int(self.PRESENCE_S * FS) - c.lag - modem.M - c.decim)
            level = c.level()
            if level is None:
                continue
            decim = c.decim
            FR_d = modem.FRAME_SAMPLES // decim
            pad_fr = (modem.COPY_PAIRS - 1) if c.intra is not None else modem.COPY_PAIRS
            a, D = c.products_from(start)
            D = D[:, :max(0, (end - a - modem.M + 1 - c.lag - pad_fr * modem.FRAME_SAMPLES) // decim)]
            t0_d, m = modem.presence_window(D.shape[1], int(self.PRESENCE_S * FS), decim, pad_fr)
            if m < modem.PRESENCE_MIN_M:
                continue
            d0, kept = c.kept_products()
            lo_d = a // decim + t0_d
            lo_f = lo_d * decim
            fold = pfold.fold(kept, d0 // decim, lo_d, lo_d + m * FR_d, period=FR_d)
            fold = fold - fold.mean(axis=1, keepdims=True)
            row_w = modem._copy_row_weights(c.row_levels(), c.intra[2]) if c.intra is not None else None
            if (modem.presence_verdict(*modem.fold_presence(fold, level, m, row_w), m, band)
                    and modem.fold_verify(self.buf[lo_f - self.off:], band, fold, lo_f, decim, row_w)):
                log.debug("data2g on air: %s pilots", band)
                self._present = True
                return
        lo = max(start, end - int(self.CPM_PRESENCE_S * FS))
        for g in self.grids:
            tr = self.coarse[g.name]
            tr.feed(self.buf, self.off)
            if tr.present(lo, end):
                log.debug("data2g on air: %s tones", g.name)
                self._present = True
                return
        self._present = False

    def _partial(self, out: list, p: dict) -> None:
        """Decoding while the burst arrives (config.SPREAD_WINDOW): with a
        window's frames more of a pending OFDM burst in since the last
        look, receive what is in (modem.receive(partial=True)) and, if
        codeword groups have completed, report it: ("partial", {header,
        rx}), the same burst's "burst" event following at its end. Copy
        locks (preamble lost) wait for the end as before. A single-carrier burst gets its first look here."""
        if p.get("family") == "single":
            if "turbo" not in p:
                p["turbo"] = singlecarrier.Turbo(p)
            p["turbo"].first(self.buf, p["at"] - self.off, over=False)
            return
        if p.get("family") == "movable":
            from . import movable

            # ponytail: each look starts again from the burst's first symbol (a 4 s burst's groups: 2.5 times its work in all); keep
            # the symbols' spectra between looks if a Pi cannot afford that
            size = movable.SYMBOLS[p["layout"].symbol][0] + movable.CP
            n = sum(p["at"] + q[1] * size + movable.CP <= self.off + len(self.buf) for q in movable.ready(p["layout"], p["n_cw"])[:-1])
            if n > p.get("looked", 0):
                p["looked"] = n
                out.append(("partial", {"header": p, "rx": movable.soft(self.buf, _shift(p, -self.off), partial=True)}))
            return
        if not (DECODE_EARLY and SPREAD_WINDOW) or p.get("family") == "cpm" or "copy" in p:
            return
        now = self.off + len(self.buf)
        if self._inc is None or self._inc[0] != p["start"]:
            self._inc = (p["start"], now, 0)
            return
        if now - self._inc[1] < SPREAD_WINDOW * FRAME_SAMPLES:
            return
        s0 = max(0, p["start"] - self.MARGIN - self.off)
        seg = self.buf[s0:]
        head = p["start"] - self.off - s0 + modem.receive_head(p["band"])
        try:
            r = modem.receive(seg, [p["band"]], self.accept, head=min(head, len(seg)), partial=True)
        except modem.SyncError:
            self._inc = (p["start"], now, self._inc[2])
            return
        ready, before = len(modem.ready_slots(r)), self._inc[2]
        self._inc = (p["start"], now, max(ready, before))
        if ready > before:  # codeword groups newly complete
            out.append(("partial", {"header": p, "rx": r}))

    def _check_pilots(self):
        """pilots_ok from the newest PILOT_PAIRS frame pilot pairs: under the
        band's noise level, nothing is there (any more)."""
        p = self.pending
        if p.get("family") == "movable":
            from . import movable

            n, like = movable.pilots_there(self.buf, _shift(p, -self.off))
            if n > p.get("pilots", 0):  # a new one: there are 1 to 8 a second
                p["pilots"], self.pilots_ok = n, like > movable.PILOTS_MIN
                p["seen"] = self.off + len(self.buf) if self.pilots_ok else p.get("seen", p["at"])
                self.confirmed = self.pilots_ok and p["score"] >= self.SUSPECT_SCORE
            return
        if p.get("family") == "cpm" or "p0" not in p:
            return
        # only p0 (the pilots' grid) is read: the native port shifts just it too
        c, pat = modem.pilot_coherence(self.buf, dict(p, p0=p["p0"] - self.off), modem.PILOT_PAIRS, latest=True,
                                       pattern=True)
        if len(c) >= modem.PILOT_PAIRS:
            band = p["spec"].band
            ok = float(np.mean(c)) > modem.PILOT_NOISE[band] and pat > modem.PILOT_PATTERN[band]
            self._dark = 0 if ok else self._dark + 1
            # a copy lock is one header copy: confirmed (no further search) at
            # the single-copy commit score
            self.confirmed = ok and p["score"] >= (modem.COPY_COMMIT_SCORE if "copy" in p else self.SUSPECT_SCORE)
            if ok != self.pilots_ok:
                log.info("%s burst: pilots %s (coherence %.2f)", p["spec"].name, "back" if ok else "gone", np.mean(c))
            self.pilots_ok = ok

    def _trim(self, n: int):
        if n < len(self.buf):
            self.off += len(self.buf) - n
            self.buf = self.buf[len(self.buf) - n:]  # not [-n:], which for n = 0 is everything
        for d in self.detectors.values():
            d.trim(self.off)
        for c in self.combs.values():
            c.trim(self.off)
        for c, _ in self.sense_combs.values():
            c.trim(self.off)

    def _stats(self, w0: int = 0) -> dict:
        """Per band, the detection statistic for buf[w0:]'s starts (new audio
        fed first), starts already decided masked out (-1)."""
        out = {}
        self._feed_detectors()
        for b, d in self.detectors.items():
            n = len(self.buf) - w0 - d.span + 1
            if n <= 0:
                continue
            lo = self.off + w0
            S = d.stat(lo, lo + n)
            S[:, :max(0, self.decided.get(b, 0) - lo)] = -1.0
            out[b] = S
        return out

    # a decided start stays searchable this much longer: the old whole-buffer
    # search met each start ~4 times, which rescued weak preambles now and
    # then (n10-ack-4f AWGN -9 dB: 64/80 found, 60-62 once each)
    REVISIT = 2 * HOP

    def _searched(self):
        """Every start whose whole head (both header copies) is in the buffer
        is decided: a later search of it would read the same."""
        from . import cpm

        end = self.off + len(self.buf)
        for b in self.detectors:
            self.decided[b] = max(self.decided.get(b, 0),
                                  end - modem.head_samples(b) - BANDS[b].preamble_samples - self.REVISIT)
        for g in self.grids:
            self.decided[g.name] = max(self.decided.get(g.name, 0), end - search_span((), (g.name,)) - g.T)
            # a mid block is decided once its second header copy is in
            self.decided[g.name + "/mid"] = max(self.decided.get(g.name + "/mid", 0),
                                                end - (len(cpm.mid_block(g)) + cpm.hdr_len(g)) * g.T - g.T)

    CPM_TAIL = FS // 20  # kept before a CPM burst's end (Receiver.feed): 440 ppm over a 90 s burst
    SUPERSEDE_MARGIN = 0.05  # header score a later header needs over the pending one
    SUSPECT_SCORE = 0.36  # below it a header may be a false lock (false ones score 0.19-0.34)
    # A suspect OFDM lock (a header copy under COPY_COMMIT_SCORE, the
    # confirmed rule's) whose frame pilots have measurably not been there
    # for this long in a row (pilot checks, one a HOP) is let go: reported
    # lost, and the search goes on past it. In a row, not "never": a false
    # lock on another burst's data sees that burst's pilots on its frame grid
    # until the data ends. A false lock held this
    # station's replies for the length its header claimed (an n4 one 52 s).
    # 0: never (scripts/false_lock_study.py, docs/arq.md §7b).
    RELEASE_S = 3.0

    def _release(self, out: list) -> bool:
        p = self.pending
        single = p.get("family") == "single"
        dark = p["turbo"].dark_s if single and "turbo" in p else self._dark * self.HOP / FS
        if p.get("family") == "movable" and not self.pilots_ok:
            dark = (self.off + len(self.buf) - p.get("seen", p["at"])) / FS
        if (not self.RELEASE_S or p.get("family") == "cpm" or dark < self.RELEASE_S
                or not single and p["score"] >= (modem.COPY_COMMIT_SCORE if "copy" in p else self.SUSPECT_SCORE)):
            return False
        log.info("%s header (score %.2f): no pilots in %.1f s, let go", p["spec"].name, p["score"], dark)
        out.append(("burst", {"header": p, "rx": None, "audio": self.buf[max(0, p["start"] - self.off):]}))
        self.drop()
        # as a suspect burst's end: keep the last search window (a real
        # preamble inside the false one's span) and every CPM front waiting
        self._trim(max([self.keep] + [len(self.buf) - (c["first"] - self.off) for c in self.cpm_wait]))
        return True

    def _unconfirmed(self, out: list) -> bool:
        """A CPM early lock (front + header copy 1), once its mid block and
        second header copy are in: under cpm.CONFIRM_LLR there they say the
        burst is not there (it stopped, or the lock is on someone's data),
        and it is let go as _release lets an OFDM one. Once per lock; a lock
        read from both copies already has had its look."""
        from . import cpm

        from . import front

        p = self.pending
        if p.get("family") != "cpm" or self._looked or cpm.CONFIRM_LLR is None or front.ENABLED:
            return False
        if p.get("copies", cpm.HDR_COPIES) >= cpm.HDR_COPIES:  # (a late, mid or primed lock)
            self._looked = True
            return False
        g = cpm.GRIDS[p["band"]]
        if self.off + len(self.buf) < cpm.confirm_end(p) + g.T:
            return False
        self._looked = True
        c = cpm.confirm(g, self.buf, dict(p, start=p["start"] - self.off))
        if c >= cpm.CONFIRM_LLR:
            return False
        log.info("%s lock: its mid block and second header copy read %.1f, let go", p["spec"].name, c)
        out.append(("burst", {"header": p, "rx": None, "audio": self.buf[max(0, p["start"] - self.off):]}))
        self.drop()
        self._trim(max([self.keep] + [len(self.buf) - (w["first"] - self.off) for w in self.cpm_wait]))
        return True

    def _supersede(self, out: list, whole: bool = False) -> bool:
        """While committed to a burst, keep looking in the newer audio: a
        header past the pending one's, scoring clearly better, replaces it.
        A false lock (data whose preamble was missed reads as a header half
        the time at a 0.25 score floor) then costs a short BUSY, not the
        real burst that follows; the margin keeps a real burst's own data
        from replacing it (false headers score 0.19-0.34, real ones mostly
        0.4-0.6). Under a suspect header, any CPM lock replaces it: a false
        n4 header claiming 52 s hid three FSK bursts (recordings/20261024-190009,
        19:27:36). `whole`: search everything after the pending header (as it
        completes), not just the newest audio."""
        from . import front

        self.fresh %= self.HOP
        p = self.pending
        if p.get("family") in ("cpm", "single"):
            return False  # scores aren't comparable across families; CPM bursts are long and certain
        q = None
        suspect = "copy" in p or p["score"] < self.SUSPECT_SCORE
        if front.ENABLED:
            # under the universal front: a front's lock past the pending one's start (a burst's own data raises
            # no front) replaces it if it is CPM or the pending one suspect, or scores SUPERSEDE_MARGIN better;
            # else, in a CAP_NOFRONT session, the band search below as today
            q = self._find_front(before=p["end"])
            if q is not None:
                q = _shift(q, self.off)
                if q["start"] <= p["start"] or not (q.get("family") in ("cpm", "single") or suspect
                                                    or q["score"] >= p["score"] + self.SUPERSEDE_MARGIN):
                    q = None
            if q is None and not self.band_search:
                return False
        if q is None and not front.ENABLED and "copy" not in p and p["score"] < self.SUSPECT_SCORE:
            q = self._find_cpm()
            if q is not None:  # (else the OFDM search below marks both searched)
                self._searched()
                q = _shift(q, self.off)
        if q is None:
            hdr_end = p["start"] + BANDS[p["band"]].preamble_samples + modem.header_samples(p["band"]) - self.off
            if p.get("family") == "movable":
                hdr_end = p["at"] - self.off
            w0 = hdr_end if whole else max(hdr_end, len(self.buf) - self.keep)
            if len(self.buf) - w0 < self.keep // 2:
                return False
            try:
                q = modem.find_burst(self.buf[w0:], self.bands, self.accept, stats=self._stats(w0))
                q = _shift(q, w0)
            except modem.SyncError:
                pass
            finally:
                q, _ = self._find_movable(q, w0)
                q = q and _shift(q, self.off)
                self._searched()
            if "copy" in p and (q is None or q["score"] < p["score"] + self.SUPERSEDE_MARGIN):
                # a copy lock can be a copy read off the wrong frame, taken before
                # the burst's own copy arrived (at the header floor, 0.26-0.33):
                # the true one, later, replaces it
                c = self._find_copy()
                if c is not None:
                    q = _shift(c, self.off)
            if q is None or q["score"] < p["score"] + self.SUPERSEDE_MARGIN or q["start"] == p["start"]:
                return False
        log.info("%s header (score %.2f) superseded by %s (score %.2f)", p["spec"].name, p["score"],
                 q["spec"].name, q["score"])
        if not whole:  # completing: the caller has already handled p
            out.append(("burst", {"header": p, "rx": None,
                                  "audio": self.buf[max(0, p["start"] - self.off):max(0, q["start"] - self.off)]}))
        self.pending = q
        self._present = False  # (read again once nothing is locked)
        self.pilots_ok = q.get("family") in ("cpm", "single", "movable") or "copy" in q or q["score"] >= self.SUSPECT_SCORE
        self.confirmed = False
        self._dark = 0
        self._looked = False
        out.append(("header", dict(q, stream_end=self.off + len(self.buf))))
        return True

    def _find_copy(self) -> dict | None:
        """A burst whose preamble and header faded, found from its frame
        pilots and header copy (modem.find_copy) on the bands that carry a
        copy, from the detectors' kept matched filter outputs: the best
        lock, as find_burst's dict (buffer indices), or None."""
        best = None
        for band in modem.HEADER_COPY_BANDS:
            if band in self.combs:  # the coherent combs' outputs, kept for the stream (modem.CombStream)
                c = self.combs[band]
                level = c.level()
                if level is None:
                    continue
                D_dec = c.decim
                FR_d = modem.FRAME_SAMPLES // D_dec
                a, D = c.products_from(self.off)
                x = self.buf[a - self.off:]
                D = D[:, :max(0, (len(x) - modem.M + 1 - c.lag - modem.COPY_PAIRS * modem.FRAME_SAMPLES) // D_dec)]
                m = D.shape[1] // FR_d
                fold = None
                if m >= 1:
                    d0, kept = c.kept_products()
                    R = self.comb_folds[band][0].fold(kept, d0 // D_dec, a // D_dec, a // D_dec + m * FR_d, period=FR_d)
                    fold = np.roll(R, -((a // D_dec) % FR_d), axis=1)
                lock = modem.find_copy(x, band, self.accept, level=level, D=D, fold=fold, comb=True, decim=D_dec,
                                       row_level=c.row_levels())
                if lock is not None and (best is None or lock["score"] > best[0]["score"]):
                    best = (lock, a - self.off)
                continue
            d = self.detectors.get(band)
            level = d.level() if d is not None else None
            if level is None:
                continue
            # from the stream index both the buffer and the products cover
            a, D = d.products_from(self.off, modem.FRAME_SAMPLES, modem.COPY_PAIRS)
            x = self.buf[a - self.off:]
            D = D[:, :max(0, len(x) - modem.M + 1 - modem.COPY_PAIRS * modem.FRAME_SAMPLES)]
            m = D.shape[1] // modem.FRAME_SAMPLES
            fold = None
            if m >= 1:
                d0, kept = d.kept_products(modem.FRAME_SAMPLES, modem.COPY_PAIRS)
                R = self.folds[band][0].fold(kept, d0, a, a + m * modem.FRAME_SAMPLES)
                fold = np.roll(R, -(a % modem.FRAME_SAMPLES), axis=1)
            lock = modem.find_copy(x, band, self.accept, level=level, D=D, fold=fold)
            if lock is not None and (best is None or lock["score"] > best[0]["score"]):
                best = (lock, a - self.off)
        if best is None:
            return None
        lock, k = best
        return _shift(lock, k)

    def _find_narrow(self):
        """The 200 Hz head (#508): scan the starts not yet scanned, and read each hit once its header is in. Every
        mode under it is reserved, so a read is kept (narrow_head) and holds BUSY for the time it states
        (_hear_unknown)."""
        from . import front

        end = self.off + len(self.buf)
        lo, hi = max(self.narrow_lo, self.off), (end - front.NARROW_TAIL) // front.SCAN_STEP * front.SCAN_STEP
        if hi > lo:
            for h in front.scan(self.buf, lo - self.off, hi - self.off, narrow=True):
                self.narrow_wait.append(front.shifted(h, self.off))
            self.narrow_lo = hi
        wait = []
        for h in self.narrow_wait:
            if end < h.start + front.narrow_head_samples():
                wait.append(h)
                continue
            r = front.narrow_head(self.buf, front.shifted(h, -self.off))
            if r is not None:
                self.narrow_head = dict(r, head=r["head"] + self.off)
                self._hear_unknown(r, True)
        self.narrow_wait = wait

    def _hear_unknown(self, r: dict, narrow: bool):
        """A head this version doesn't know (front.narrow_head's or unknown_head's dict, a buffer index): BUSY for the
        time it states, if it states one (front.hold_s), from its start. Nothing else: no lock, no event."""
        from . import front

        at = self.off + r["head"]
        if self._unknown_at is not None and abs(at - self._unknown_at) < front.FLOOR_GRID.T:
            return  # the same head, found in two scans' windows
        self._unknown_at = at
        s = front.hold_s(r["header"], narrow)
        to = at + (0 if s is None else round(s * FS))
        self._hold_to = max(self._hold_to, to)
        self._unknown.append(dict(header=r["header"], narrow=narrow, left=max(0, to - self.off - len(self.buf))))

    def take_unknown(self) -> list[dict]:
        """The heads heard since the last call whose mode or version this one doesn't know: header, narrow (a 200 Hz
        head) and left, how many samples past the audio fed its hold still runs (0: none, or over)."""
        out, self._unknown = self._unknown, []
        return out

    def _find_front(self, before: int | None = None) -> dict | None:
        """Under the universal front (data2g.front): scan the starts not yet scanned, and return the first waiting
        hit whose header reads, as find_burst's / cpm's lock dict (buffer indices), or None. An OFDM hit waits for
        its band's header; a FLOOR hit for its own, and then (failing) for a dup burst's second copy; a mid hit for
        the second copy; a single-carrier one for its header, and unless that is clear for both copies. A reserved
        pattern is logged and dropped. `before` (stream index): only hits starting before it are read (_supersede: a
        later burst's stays waiting)."""
        from . import cpm, front

        end = self.off + len(self.buf)
        lo, hi = max(self.front_lo, self.off), (end - front.FRONT_TAIL) // front.SCAN_STEP * front.SCAN_STEP
        if hi > lo:
            for h in front.scan(self.buf, lo - self.off, hi - self.off):
                self.front_wait.append(front.shifted(h, self.off))
            self.front_lo = hi
        self._find_narrow()
        self.front_wait = [h for h in self.front_wait if h.start >= self.off]
        for h in sorted(self.front_wait, key=lambda h: h.start):
            if before is not None and h.start >= before:
                continue  # (supersede's: a burst after the pending one's span keeps its hit)
            loc = front.shifted(h, -self.off)
            if h.kind == "ofdm" and h.light is not None:  # a LIGHT_GRIDS burst: its own header copies
                g = cpm.GRIDS[h.light]
                if end < front.ofdm_end(h) + cpm.hdr_span(g.name, 1):
                    continue
                lock = front.light_lock(self.buf, loc, 1)
                if lock is None and end < front.ofdm_end(h) + cpm.hdr_span(g.name, 2):
                    continue  # its second copy still arriving
                if lock is None:
                    lock = front.light_lock(self.buf, loc, 2)
                self.front_wait.remove(h)
                if lock is not None and lock["band"] in {gg.name for gg in self.grids}:
                    return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
                continue
            if h.kind == "ofdm":
                if h.index in singlecarrier.BY_FRONT and self.accept.takes_single(singlecarrier.BY_FRONT[h.index].name):
                    if end < singlecarrier.header_end(h, 1):
                        continue
                    lock = singlecarrier.lock(self.buf, loc, self.accept.single_s)
                    if (lock is None or lock["score"] < singlecarrier.HDR_SURE) and end < singlecarrier.header_end(h, 2):
                        continue  # its second copy still arriving
                    self.front_wait.remove(h)
                    if lock is not None:
                        return lock
                    continue
                if h.band is None:
                    log.info("front: reserved pattern %d at %.2f s (unknown waveform)", h.index, h.start / FS)
                    self.front_wait.remove(h)
                    continue
                need = front.ofdm_end(h) + modem.LEADIN_SAMPLES + modem.head_samples(h.band) + modem.NSYM
                if end < need:
                    continue
                self.front_wait.remove(h)
                try:
                    return dict(modem.find_front(self.buf, front.ofdm_end(loc), h.cfo, h.band, self.accept),
                                head=loc.start)  # (its transmission's start: the engine's span)
                except modem.SyncError:
                    pass
                # its own header read failed: the band's search and copy in its window (_ofdm_search's rescue)
                w0 = max(0, front.ofdm_end(loc) - self.MARGIN)
                win = self.buf[w0:front.ofdm_end(loc) + modem.LEADIN_SAMPLES + modem.head_samples(h.band) + 4 * modem.M]
                try:  # (a suspect header stands: the front says a burst is there, and pilots / release judge it)
                    return dict(_shift(modem.find_burst(win, [h.band], self.accept), w0), head=loc.start)
                except modem.SyncError:
                    pass
                if h.band in modem.HEADER_COPY_BANDS:
                    c = modem.find_copy(self.buf[w0:], h.band, self.accept)
                    if c is not None and c["start"] < front.ofdm_end(loc) - w0 + 2 * modem.NSYM + modem.LEADIN_SAMPLES:
                        return dict(_shift(c, w0), head=loc.start)
                continue
            last = h.start + front.floor_head_samples()  # its header (a mid hit's: the second copy's)
            if end < last + front.FLOOR_MID_AT * h.tried:
                continue
            lock = front.floor_lock(self.buf, loc, front.FLOOR_LLR, front.FLOOR_MARGIN, self.calls)
            self.front_wait.remove(h)
            if lock is None and h.kind == "floor" and not h.tried:
                u = front.unknown_head(self.buf, loc)
                if u is not None:
                    self._hear_unknown(u, False)  # (and its second copy still gets its read: a known one misread)
            if lock is None and h.kind == "floor" and end < last + front.FLOOR_MID_AT:
                self.front_wait.append(replace(h, tried=True))  # its dup copy still arriving: read again only with it
                continue
            if lock is not None and lock["band"] in {g.name for g in self.grids}:
                return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
        return None

    def _find_light_mid(self) -> dict | None:
        """A LIGHT_GRIDS burst whose front faded (#598), by its mid block and both header copies (cpm.find_mid), as
        find_burst's dict. Read with nothing pending only (a burst's own data then never meets it), and while energy
        stands over the floor (_sense_gate): its search rows are _sense's (coarse), so a quiet channel costs nothing
        (scripts/light_mid_study.py: ungated, 1.3% of a CM4 core more, to miss 1 burst of 1000 instead of 2)."""
        from . import cpm, front

        if not self._sense_gate():
            return None
        end = self.off + len(self.buf)
        for g in self.grids:
            if g.name not in front.LIGHT_GRIDS:
                continue
            key, n = g.name + "/mid", (len(cpm.mid_block(g)) + cpm.hdr_len(g)) * g.T
            self.coarse[g.name].feed(self.buf, self.off)
            lock = cpm.find_mid(g, self.buf, lo=max(0, self.decided.get(key, 0) - self.off),
                                hi=len(self.buf) - n + g.T, track=self.coarse[g.name], x0=self.off)
            self.decided[key] = max(self.decided.get(key, 0), end - n - g.T)
            if lock is not None:
                return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"], head=lock["start"] - front.ofdm_samples())
        return None

    def _find_words(self) -> dict | None:
        """A single-carrier burst sent without its front (singlecarrier.find_words): by a session's peer, or (words_wide) by anyone."""
        if not self.accept.single_s:
            return None
        names = [self.words_band] if self.words_cfo is not None else [b for b in singlecarrier.BANDS if self.accept.takes_single(b)]
        for band in map(singlecarrier.BANDS.get, names):
            # (from before the buffer: right behind another burst, that one's end may have taken this one's pulse edge with it)
            lo = max(self.words_lo.get(band.name, 0), self.off - band.samples(band.span))
            hi = self.off + len(self.buf) - singlecarrier.words_end(band)
            if hi <= lo:
                continue
            self.words_lo[band.name] = hi
            lock = singlecarrier.find_words(self.buf, lo - self.off, hi - self.off, self.words_cfo, band, self.accept.single_s)
            if lock is not None:
                return lock
        return None

    def _find_movable(self, p: dict | None, w0: int = 0) -> tuple[dict | None, bool]:
        """p, the ordinary lock this search of buf[w0:] made or None, or a movable burst's (data2g.movable) that reads better -> (the lock, whether a movable
        burst's opening is still arriving: p, if it reads worse than that, is that opening misread)."""
        if not self.accept.movable_s:
            return p, False
        from . import movable

        try:
            q = movable.find(self.buf[w0:], self._stats(w0).get(movable.OPENING))
        except modem.SyncError:
            return p, False
        if q is None:
            return None, True
        if p is not None and p["score"] >= q["score"]:
            return p, False
        if q["layout"] is None or q["end"] - q["start"] > self.accept.movable_s * FS:
            log.info("a movable burst that is not taken (score %.2f): %s", q["score"], q["layout"] or "a later version's code")
            return None, True  # (nothing else is to be read from its opening)
        return _shift(q, w0), False

    def _find_cpm(self) -> dict | None:
        """A lock on any listened-for CPM grid, as find_burst's dict: a
        waiting candidate's (both header copies) once its second copy is in,
        else an early lock. A front whose first copy fell short waits."""
        from . import cpm

        end = self.off + len(self.buf)
        self.cpm_wait = [c for c in self.cpm_wait if c["first"] >= self.off]  # trimmed with a burst handled
        for c in [c for c in self.cpm_wait if c["header_end"] <= end]:
            self.cpm_wait.remove(c)
            g = cpm.GRIDS[c["band"]]
            lock = cpm.late_lock(g, self.buf, dict(c, start=c["start"] - self.off))
            if lock is not None:
                return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
        for g in self.grids:
            self.coarse[g.name].feed(self.buf, self.off)
            lock = cpm.find(g, self.buf, lo=max(0, self.decided.get(g.name, 0) - self.off),
                            hi=len(self.buf) - search_span((), (g.name,)) + 2 * g.T, wait=True,
                            track=self.coarse[g.name], x0=self.off)
            if lock is None:
                continue
            if not lock.get("wait"):
                return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
            c = dict(lock, start=lock["start"] + self.off, header_end=lock["header_end"] + self.off)
            c["first"] = c["header_end"] - cpm.hdr_span(g.name, 2)  # its earliest tile start: kept until read
            # the next search may meet the same front again before it is decided
            if not any(w["band"] == g.name and abs(w["start"] - c["start"]) < cpm.hdr_span(g.name, 1)
                       for w in self.cpm_wait):
                self.cpm_wait.append(c)
        for g in self.grids:  # the front missed: the mid block and both header copies
            lock = cpm.find_mid(g, self.buf, lo=max(0, self.decided.get(g.name + "/mid", 0) - self.off),
                                hi=len(self.buf) - (len(cpm.mid_block(g)) + cpm.hdr_len(g) - 1) * g.T,
                                track=self.coarse[g.name], x0=self.off)
            if lock is not None:
                return dict(lock, n_cw=1 + lock["dup"] + lock["n_data"])
        return None

    def feed(self, x: np.ndarray) -> list[tuple[str, dict]]:
        """-> events in order: ("header", find_burst's dict) as a burst
        starts, then ("burst", {"header": that dict, "rx": modem.receive's
        dict or None if it was lost, "audio": the segment received}). The dicts' start/end are stream
        sample indices (samples fed since reset). A Hand call (`calls`): its header has "call", and its
        burst's rx is None, "call" handcall.receive's dict or None. A single-carrier burst's rx (Accept.single_s) has had
        its first look as it arrived (singlecarrier.Turbo)."""
        if self.blanker is not None:
            x = self.blanker(x)
        # 0.1 s block powers for the noise floor (feeds may be any size)
        from . import front

        xs = np.asarray(x, dtype=np.float64)
        sq = xs ** 2
        while len(sq):
            take = min(len(sq), FS // 10 - self._pn)
            if front.ENABLED:  # the block's audio, for its GATE_CORE_HZ power (_sense_gate)
                self._blk.append(xs[:take])
            self._ps, self._pn, sq, xs = self._ps + float(np.sum(sq[:take])), self._pn + take, sq[take:], xs[take:]
            if self._pn == FS // 10:
                self.powers.append(self._ps / self._pn)
                self._gate_powers.append(self.powers[-1])
                self._ps = self._pn = 0
                if front.ENABLED:
                    Z = np.fft.fft(np.concatenate(self._blk))
                    self._gate_core.append(float(np.sum(Z.real[self._core_bins] ** 2 + Z.imag[self._core_bins] ** 2)))
                    self._blk = []
        self.buf = np.concatenate([self.buf, x])
        self.fresh += len(x)
        out = []
        while True:
            if self.pending is None:
                # a burst's end is checked on every call (the reply waits on
                # it); new preambles only every HOP samples
                if len(self.buf) < self.min_scan or self.fresh < self.HOP:
                    break
                self.fresh %= self.HOP
                # digital silence (a muted or looped-back input) has no noise
                # to normalize by, and filter ringing then reads as preambles
                # (a burst's own tail read as a header at 1e-6 noise). A
                # radio's noise at the sound card is far above -80 dBFS.
                if np.sqrt(np.mean(self.buf[-self.min_scan :] ** 2)) < SILENCE_RMS:
                    self._present = self._blind = False
                    self._trim(self.keep)
                    for d in self.detectors.values():  # no noise level in silence: skip it
                        d.restart_at(self.off + len(self.buf))
                    break
                from . import front

                if front.ENABLED:
                    p = self._find_front() or self._find_light_mid()
                    if p is None and (self.words_cfo is not None or self.words_wide):
                        p = self._find_words()
                    if p is None and self.band_search:  # a session peer's OFDM bursts without their fronts
                        try:
                            p = modem.find_burst(self.buf, self.bands, self.accept, stats=self._stats())
                        except modem.SyncError:
                            p = None
                        finally:
                            self._searched()
                        if p is None:
                            p = self._find_copy()  # the preamble faded: the frame pilots and header copy
                    if p is None and self.expected is not None:
                        p = self._primed()
                else:
                    p = None
                    try:
                        try:
                            p = modem.find_burst(self.buf, self.bands, self.accept, stats=self._stats())
                            if p["score"] < self.SUSPECT_SCORE:
                                p = self._find_cpm() or p  # a strong CPM burst read as a weak OFDM header
                        except modem.SyncError:
                            p = self._find_cpm()
                    finally:
                        p, coming = self._find_movable(p)
                        self._searched()
                    if p is None and not coming:
                        p = self._find_copy()  # the preamble faded: the frame pilots and header copy
                    if p is None and self.expected is not None:
                        p = self._primed()
                if p is not None and p["start"] + self.off <= self.last_start:
                    p = None  # the suspect burst just handled, still in the kept window
                if p is None:
                    if self.sense:
                        self._sense()
                    else:
                        self._present = False
                    # (a waiting candidate's start is within it; and the expected window, while queued)
                    self._trim(self.hold if self.expected is None else
                               max(self.hold, self.off + len(self.buf) - self.expected[1]))
                    break
                self.expected = None
                self.pending = _shift(p, self.off)
                self._present = False  # (read again once nothing is locked)
                # BUSY at once on a clear header (or a copy lock: its pilots
                # passed already); a suspect one waits for its pilots
                self.pilots_ok = p.get("family") in ("cpm", "single", "movable") or "copy" in p or p["score"] >= self.SUSPECT_SCORE
                self.confirmed = False
                self._dark = 0
                self._looked = False
                log.debug("receiving %s burst: %d codeword(s), %.1f s, %s score %.2f", p["spec"].name,
                         p["n_cw"], (p["end"] - p["start"]) / FS,
                         "sync" if p.get("family") == "cpm" else "header copy" if "copy" in p else "header", p["score"])
                # stream_end: the stream index of the audio fed so far (the caller's now)
                out.append(("header", dict(self.pending, stream_end=self.off + len(self.buf))))
            p = self.pending
            if self.off + len(self.buf) < p["end"] + self.MARGIN:
                self._partial(out, p)
                if self.fresh >= self.HOP:
                    self._check_pilots()
                    # the later-header search is for false locks: a confirmed
                    # burst skips it (it was 30% of a Pat exchange's CPU)
                    if self.confirmed:
                        self.fresh %= self.HOP
                    elif self._supersede(out):
                        continue
                    elif self._release(out) or self._unconfirmed(out):
                        continue
                break
            if p.get("family") == "cpm":
                from . import cpm, handcall

                loc = dict(p, start=p["start"] - self.off)
                got = {"rx": None, "call": handcall.receive(self.buf, loc)} if "call" in p else {"rx": cpm.receive(self.buf, loc)}
                out.append(("burst", {"header": p, **got, "audio": self.buf[max(0, p["start"] - self.off):
                                                                             p["end"] - self.off]}))
                self.last_start, self._heard_to = p["start"], p["end"]
                # keep a little before its end: a CPM burst has no lead-out silence,
                # and with the sender's clock fast (30 ppm) the next back-to-back
                # burst's front began 4 samples before this one's computed end; cut
                # there, every second burst was missed (data2g-bulk)
                self._trim(len(self.buf) - (p["end"] - self.CPM_TAIL - self.off))
                self.pending = None
                continue
            s0 = max(0, p["start"] - self.MARGIN - self.off)
            seg = self.buf[s0 : p["end"] + self.MARGIN - self.off]
            if p.get("family") == "single":
                r = dict(p, audio=seg, at=p["at"] - self.off - s0, preamble_start=p["start"] - self.off - s0)
                singlecarrier.turbo(r)
                out.append(("burst", {"header": p, "rx": r, "audio": seg}))
                self.last_start, self._heard_to = p["start"], p["end"]
                self._trim(len(self.buf) - (p["end"] - self.off))
                self.pending = None
                continue
            head = p["start"] - self.off - s0 + modem.receive_head(p["band"])
            try:
                if p.get("family") == "movable":
                    from . import movable

                    r = movable.soft(seg, dict(_shift(p, -self.off - s0), preamble_start=p["start"] - self.off - s0))
                elif "copy" in p:
                    at = self.off + s0  # seg's stream index
                    r = modem.receive(seg, accept=self.accept, copy=_shift(p, -at))
                else:
                    r = modem.receive(seg, [p["band"]], self.accept, head=min(head, len(seg)))
            except modem.SyncError as e:
                log.warning("burst lost: %s", e)
                r = None
            out.append(("burst", {"header": p, "rx": r, "audio": seg}))
            self.last_start, self._heard_to = p["start"], p["end"]
            # a better header inside this burst's span (it was a false lock,
            # and the real one began before it ended) is next, not trimmed away
            if not self.confirmed and self._supersede(out, whole=True):
                self._trim(len(self.buf) - max(0, self.pending["start"] - self.MARGIN - self.off))
                continue
            # a suspect (possibly false) burst may have claimed an end past a
            # real preamble that began inside it: keep the last search window
            # (a confident one keeps nothing of itself: its own data would
            # false-lock and hold BUSY after every real burst), and every
            # CPM front waiting inside it for its second header copy
            cut = p["end"] - self.off
            if p["score"] < self.SUSPECT_SCORE:
                cut = min([cut, len(self.buf) - self.keep] + [c["first"] - self.off for c in self.cpm_wait])
            self._trim(len(self.buf) - max(0, cut))
            self.pending = None
        return out

