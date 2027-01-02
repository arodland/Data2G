"""Link prediction for the gear shifter.

- The outcome model (below; codes_data/outcome_predictor.npz, trained by
  scripts/train_outcome.py on real decodes, ARQ sessions included): per
  submode, P(its next burst is usable) and P(a codeword decodes | usable)
  from the receiver's last two measurements. Plain numpy at runtime.
- The measurement features it takes: effective MI per constellation
  (MIESM over the AWGN BICM capacity tables).
- The link abstraction (codes_data/link_abstraction.json): per submode,
  P(decode) as a sigmoid in effective MI, for scripts/linksim.py.

(An MI-forecasting MLP, link_predictor.npz, was the shifter's fallback
without the outcome model; it is gone, as the outcome model always ships.)

Native: arq/predictor.hpp (the live path: features and the outcome
model); the link abstraction is Python only.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import codes
from ..config import BANDS as CFG_BANDS, PROFILE, RS, SNR_REF_BW_HZ, SUBMODES, data_path

DATA = Path(__file__).parent.parent / "codes_data"
BANDS = ("w", "n10", "n4", "w48")
CONSTS = ("gray-qam4", "gray-qam16", "c64-snr18", "c256-snr26")


@lru_cache(maxsize=None)
def _capacity():
    d = np.load(DATA / "capacity_tables.npz")
    return d["grid"], {c: d[c] for c in CONSTS}


def effective_mi(h: np.ndarray, var: np.ndarray, const: str) -> float:
    """Mean AWGN BICM capacity (bits per coded bit) at |h|^2 / var over
    the channel uses: the MIESM feature (scripts/rx_audit.py measured it
    against the genie BMI of real LLRs: within +-0.01 median)."""
    grid, tables = _capacity()
    snr = 10 * np.log10(np.maximum(np.abs(h) ** 2 / var, 1e-6))
    return float(np.mean(np.interp(snr, grid, tables[const_family(const)])))


def capacity(snr_db, const: str):
    """AWGN BICM capacity (bits per coded bit) at snr_db, per channel use."""
    grid, tables = _capacity()
    return np.interp(snr_db, grid, tables[const_family(const)])


def inv_capacity(mi: float, const: str) -> float:
    """Invert AWGN BICM capacity: effective MI -> equivalent per-cell SNR (dB).
    Returns +inf when `mi` sits at the constellation's ceiling (saturated)."""
    grid, tables = _capacity()
    t = tables[const_family(const)]
    if mi >= float(t[-1]) - 1e-5:
        return float("inf")
    return float(np.interp(mi, t, grid))


def band_bw_db(band: str) -> float:
    """10 log10(occupied bandwidth / SNR_REF_BW_HZ) for an OFDM band."""
    return float(10.0 * np.log10(CFG_BANDS[band].nc * RS / SNR_REF_BW_HZ))


def const_family(name: str) -> str:
    """A submode's constellation -> the capacity table standing in for it
    (learned 64/256-point sets use the design ones' tables; single carrier's
    8 to 64 points the nearest one with as many or more)."""
    if name.startswith(("c8-", "c16-")):
        return "gray-qam16"
    if name.startswith("c32-"):
        return "c64-snr18"
    if name.startswith("c64"):
        return "c64-snr18"
    if name.startswith("c256"):
        return "c256-snr26"
    return name


@lru_cache(maxsize=None)
def abstraction(path: str = str(DATA / "link_abstraction.json")) -> dict:
    return json.load(open(path))


# --- outcome model: P(decode) learned from real decodes -------------------------------
# codes_data/outcome_predictor.npz (scripts/outcome_data.py, train_outcome.py):
# per submode, P(a next burst of it is usable: synced, header right, first
# codeword decoded) and P(one of its other codewords decodes | usable), from
# the receiver's last two measurements. No link abstraction, clip-noise or
# estimation-loss model in the loop: the real receiver made the labels.

OUTCOME_MODES = tuple(SUBMODES)  # a model file without its own list (the OFDM-only v2)


# The link history's inputs (policy.GearShifter.link_features): of the last
# LINK_HIST peer bursts I expected, the fraction heard but lost (control
# failed) and the fraction missed outright (my timeouts), how full that window
# is, and 1; all 0 without a history (offline rows, older session data). A
# receiver measures only the bursts that synced: at MPP -8 dB its snr_est read
# +3.7 dB (median) over the true SNR, so it looked like -4 dB, where QPSK works.
N_LINK = 4
# The energy inputs (policy.GearShifter.energy_features): the peer's last
# ENERGY_HIST bursts' in-band SNR from power alone (whole bursts, synced or
# not; dB, mean over them in power), how many, and 1; all 0 without any.
N_ENERGY = 3
# The history inputs (policy.GearShifter.hist_features, studies): the median
# spread_est of the peer's last GATE_HIST bursts and median snr_est of its
# last CPM_FLOOR_HIST (what the gate and the CPM floor read; one burst's
# spread_est is noisy at low SNR), the spread window's fill, and 1; all 0
# without any.
N_HIST = 4

# receiver.NoiseProfile.BANDS_HZ (tests/test_noise_profile.py holds them equal; receiver can't import arq)
NOISE_BANDS_HZ = ((350, 950), (950, 1300), (1300, 1750), (1750, 2100), (2100, 2700))
N_NOISE = 2 * len(NOISE_BANDS_HZ) + 2


@lru_cache(maxsize=None)
def band_span_hz(band: str) -> tuple[float, float]:
    """What a sync band (OFDM band or CPM grid) occupies, Hz."""
    from .. import cpm, singlecarrier
    from ..waveform import ofdm

    if band in singlecarrier.BANDS:
        b = singlecarrier.BANDS[band]
        return b.fc - b.width / 2, b.fc + b.width / 2
    if band in cpm.GRIDS:
        g = cpm.GRIDS[band]
        return g.f0 - g.bp, g.f0 + (g.m - 1) * g.rate + g.bp
    f = np.sort(ofdm.band(band).freqs)
    half = (f[1] - f[0]) / 2 if len(f) > 1 else 25.0
    return float(f[0] - half), float(f[-1] + half)


def noise_features(noise: dict | None, band: str) -> list[float]:
    """The receiver's noise profile (receiver.NoiseProfile.snapshot()) as model
    inputs: each sub-band's median over the noise in the band `band`'s burst
    was measured in (power-weighted over the sub-bands it overlaps), each
    sub-band's p90/median, log10(1 + impulses per minute), and 1; all 0
    without a profile."""
    if not noise:
        return [0.0] * N_NOISE
    db = np.asarray(noise["noise_db"], dtype=np.float64)
    ref = _band_level(db, band)
    return [*(db - ref), *noise["noise_tail_db"], float(np.log10(1 + noise["impulses_per_min"])), 1.0]


def _band_level(db: np.ndarray, band: str) -> float:
    """Noise power over a band's span, power-weighted over the NOISE_BANDS_HZ it overlaps (dB)."""
    lo, hi = band_span_hz(band)
    w = np.array([max(0.0, min(hi, b) - max(lo, a)) for a, b in NOISE_BANDS_HZ])
    if w.sum() <= 0:
        return float(np.median(db))
    return float(10 * np.log10(np.sum(w * 10 ** (db / 10)) / np.sum(w)))


def noise_shift_db(noise: dict | None, measured_band: str, band: str, tail_weight: float = 0.5,
                   deadband_db: float = 1.0) -> float:
    """How much worse a burst in `band` should fare than the one measured in
    `measured_band`, from the receiver's noise profile, as an SNR drop (dB,
    never a gain): the median noise over its span above the measured
    band's, plus tail_weight of how much louder its often-loud moments (p90)
    are beyond that. Under deadband_db: 0 (a flat profile changes nothing)."""
    if not noise:
        return 0.0
    db, tail = np.asarray(noise["noise_db"], float), np.asarray(noise["noise_tail_db"], float)
    med = _band_level(db, band) - _band_level(db, measured_band)
    loud = _band_level(db + tail, band) - _band_level(db + tail, measured_band)
    shift = max(0.0, med) + tail_weight * max(0.0, loud - max(0.0, med))
    return shift if shift >= deadband_db else 0.0


def shifted(measured: dict, shift_db: float) -> dict:
    """The measurements as if the SNR were shift_db lower: snr_est, and each
    MI feature moved along its capacity curve."""
    if not shift_db:
        return measured
    grid, tables = _capacity()
    m = dict(measured, snr_est=measured["snr_est"] - shift_db)
    for c in CONSTS:
        t = tables[const_family(c)]
        snr = np.interp(measured[f"mi_{c}"], t, grid)  # the curve is increasing
        m[f"mi_{c}"] = float(np.interp(snr - shift_db, grid, t))
    return m


HARQ_IR_LOSS = 0.06  # combining loss relative to exact slice MI (scripts/ir_study.py, runs/ir_study.csv)
HARQ_MAX_BOOST_DB = 8.0  # cap on effective single-shot SNR boost, dB (runs/ir_study.csv: r3/4 IR ~8 dB)
HARQ_MI_FLOOR = 1e-6  # bits/coded-bit guard above capacity table bottom (-30 dB) before inverting
HARQ_MI_CEIL_MARGIN = 1e-3  # bits/coded-bit guard below constellation saturation so inverted SNR stays finite


def harq_boost_db(spec, txs, cur_mi: float) -> float:
    """Effective per-cell SNR boost (dB, >= 0) of combining stored HARQ
    receptions `txs` [(rv, mi), ...] with a next transmission at `cur_mi` in
    `spec`: exact mother-buffer slice MI over [0, buffer_len / soft_len),
    Chase where RVs overlap and additive MI on fresh parity, inverted back
    along the constellation's capacity curve."""
    if not txs:
        return 0.0
    cf = "gray-qam4" if getattr(spec, "family", "") == "cpm" else const_family(spec.constellation)
    grid, tables = _capacity()
    tab = tables[cf]
    lo, hi = float(tab[0]) + HARQ_MI_FLOOR, float(tab[-1]) - HARQ_MI_CEIL_MARGIN
    snr_cur = float(np.interp(np.clip(cur_mi, lo, hi), tab, grid))
    cyc = codes.rv_cycle(spec)
    rv_next = (txs[-1][0] + 1) % cyc
    B = codes.buffer_len(spec) / codes.soft_len(spec)
    segs = []
    pts = {0.0, B}
    for rv, mi in (*txs, (rv_next, cur_mi)):
        g = 10.0 ** (float(np.interp(np.clip(mi, lo, hi), tab, grid)) / 10.0)
        a = float((rv % cyc) % B)
        rem = 1.0
        while rem > 1e-9:
            step = min(rem, B - a)
            b = a + step
            segs.append((a, b, g))
            pts.add(a)
            pts.add(b)
            rem -= step
            a = 0.0 if abs(b - B) < 1e-9 else b
    xs = sorted(pts)
    mi_comb = 0.0
    for u0, u1 in zip(xs[:-1], xs[1:]):
        w = u1 - u0
        if w < 1e-9:
            continue
        mid = 0.5 * (u0 + u1)
        g_tot = sum(g for a, b, g in segs if a <= mid < b)
        if g_tot > 0.0:
            mi_comb += w * float(np.interp(10.0 * np.log10(g_tot), grid, tab))
    mi_comb = min(hi, mi_comb * (1.0 - HARQ_IR_LOSS))
    snr_eq = float(np.interp(mi_comb, tab, grid))
    return float(np.clip(snr_eq - snr_cur, 0.0, HARQ_MAX_BOOST_DB))


def outcome_inputs(measured: dict, band: str, gap: float, seconds: float, prev=None, bands=BANDS,
                   noise: bool = False, link: bool = False, energy: bool = False, hist: bool = False) -> np.ndarray:
    """measured, prev: as inputs(); `seconds`: the next burst's length on air;
    `bands`: the model's band one-hot (OFDM bands, then CPM grids); `noise`:
    a model with the noise profile's inputs (measured["noise"], noise_features)."""
    x = [measured["snr_est"], np.log(0.05 + measured["spread_est"]), measured["delay_est_ms"]]
    x += [measured[f"mi_{c}"] for c in CONSTS]
    x += [measured.get("headroom", 0.0), np.log2(measured.get("frames", 16))]
    x += [float(band == b) for b in bands]
    pm, pb, age = prev if prev is not None else (measured, band, 0.0)
    x += [float(prev is not None), *(pm[f"mi_{c}"] for c in CONSTS), pm["snr_est"], np.log(0.05 + pm["spread_est"]),
          np.log2(1 + age), float(pb == band), np.log2(pm.get("frames", 16))]
    x += [gap, np.log2(seconds)]
    if link:  # before the noise inputs: clip_noise takes the last N_NOISE
        x += list(measured.get("link") or [0.0] * N_LINK)
    if energy:
        x += list(measured.get("energy") or [0.0] * N_ENERGY)
    if hist:
        x += list(measured.get("hist") or [0.0] * N_HIST)
    if noise:
        x += noise_features(measured.get("noise"), band)
    return np.array(x, dtype=np.float64)


@dataclass
class OutcomeMlp:
    mean: np.ndarray
    std: np.ndarray
    layers: list
    modes: tuple = OUTCOME_MODES  # its outputs' order
    bands: tuple = tuple(BANDS)  # its band one-hot
    noise: bool = False  # takes the noise profile's inputs (outcome_inputs)
    link: bool = False  # takes the link history's inputs (N_LINK)
    energy: bool = False  # takes the energy inputs (N_ENERGY)
    hist: bool = False  # takes the history inputs (N_HIST)
    noise_lo: np.ndarray | None = None  # its noise inputs clipped to these (clip_noise)
    noise_hi: np.ndarray | None = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """-> (..., 2 * len(OUTCOME_MODES)) logits: burst ok, then codeword ok."""
        if self.noise and self.noise_lo is not None:
            x = clip_noise(x, self.noise_lo, self.noise_hi)
        # float32 layers, as the C++ core's (inputs scaled in float64 first)
        h = ((x - self.mean) / self.std).astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return h.astype(np.float64)


@dataclass
class OutcomeCNP:
    """An encoder of the measured conditions and a query head per mode
    (scripts/cnp_outcome.py): a mode's logits from its descriptor row and the
    burst's length. Outputs in `modes` order, as OutcomeMlp's.

    With four outputs a mode (cnp_outcome --sigma) the head gives each logit's
    mean and standard deviation over the ensemble it was distilled from, and
    the logits are mean - QUERY_LCB * deviation, taken here."""
    p: dict  # torch state dict as float32 arrays: enc.{0,2,4}, head.{0,2,4} (weight, bias), mean, std
    desc: np.ndarray  # (modes, n_desc), normalized
    secs_col: int
    modes: tuple = OUTCOME_MODES
    bands: tuple = tuple(BANDS)
    noise: bool = False
    link: bool = False
    energy: bool = True
    hist: bool = False

    def __call__(self, x: np.ndarray) -> np.ndarray:
        mu, sd = self.stats(x)
        return mu if sd is None else mu - QUERY_LCB * sd

    def stats(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(the logits' means, their standard deviations), as __call__'s logits; None: a model without them."""
        if x.ndim == 1:  # one input, as OutcomeMlp takes it: one row of logits back
            mu, sd = self.stats(x[None])
            return mu[0], None if sd is None else sd[0]
        secs = x[:, self.secs_col].astype(np.float32)
        h = ((np.delete(x, self.secs_col, axis=1) - self.p["mean"]) / self.p["std"]).astype(np.float32)
        for i in (0, 2, 4):
            h = np.tanh(h @ self.p[f"enc.{i}.weight"].T + self.p[f"enc.{i}.bias"])
        B, M = len(h), len(self.desc)
        q = np.concatenate([np.repeat(h[:, None], M, 1), np.repeat(self.desc[None], B, 0).astype(np.float32),
                            np.repeat(secs[:, None, None], M, 1)], -1)
        for i in (0, 2, 4):
            q = q @ self.p[f"head.{i}.weight"].T + self.p[f"head.{i}.bias"]
            if i < 4:
                q = np.tanh(q)
        q = q.astype(np.float64)
        sd = np.log1p(np.exp(q[..., 2:])) if q.shape[-1] == 4 else None  # softplus: positive
        return np.concatenate([q[..., 0], q[..., 1]], -1), None if sd is None else np.concatenate([sd[..., 0], sd[..., 1]], -1)


@lru_cache(maxsize=None)
def outcome_model(path: str = os.environ.get("DATA2G_OUTCOME_MODEL") or str(DATA / "outcome_predictor.npz")
                  ) -> OutcomeMlp | None:
    """The installed model, or DATA2G_OUTCOME_MODEL's file (studies: two
    models side by side, paired, without swapping the installed one)."""
    p = Path(path)
    if not p.exists():
        return None
    d = np.load(p)
    if "m0_mean" in d.files or "m0_kind" in d.files:  # an ensemble (scripts/train_outcome.py --ensemble)
        members = sorted({k.split("_", 1)[0] for k in d.files})
        return OutcomeEnsemble([_member({k.split("_", 1)[1]: d[k] for k in d.files if k.startswith(m + "_")})
                                for m in members])
    return _member({k: d[k] for k in d.files})


def _member(d: dict):
    """One model's arrays: a CNP (kind=cnp, scripts/cnp_outcome.py) or an MLP."""
    if "kind" in d and str(d["kind"]) == "cnp":
        return OutcomeCNP({k[2:]: v for k, v in d.items() if k.startswith("p_")}, (d["desc"] - d["dmean"]) / d["dstd"],
                          int(d["secs_col"]), tuple(str(m) for m in d["modes"]), tuple(str(b) for b in d["bands"]))
    return _mlp(d)


def clip_noise(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The noise profile's inputs (the last N_NOISE) clipped to [lo, hi], where
    there is a profile (its flag, the last, 1): a model reads interference
    stronger than it trained on as its strongest, not as something to
    extrapolate from (round 3: carriers past the training range took one
    from 359 to 3 bps). Without a profile the inputs stay 0."""
    x = np.array(x, dtype=np.float64)
    has = x[..., -1:] > 0.5
    x[..., -N_NOISE:] = np.where(has, np.clip(x[..., -N_NOISE:], lo, hi), x[..., -N_NOISE:])
    return x


def _mlp(d: dict) -> OutcomeMlp:
    n = sum(1 for k in d if k.startswith("W"))
    extra = {k: tuple(str(v) for v in d[k]) for k in ("modes", "bands") if k in d}  # older files: OFDM only
    clip = {k: d[k] for k in ("noise_lo", "noise_hi") if k in d}
    return OutcomeMlp(d["mean"], d["std"], [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32))
                                            for i in range(n)],
                      noise=bool(d["noise_inputs"]) if "noise_inputs" in d else False,
                      link=bool(d["link_inputs"]) if "link_inputs" in d else False,
                      energy=bool(d["energy_inputs"]) if "energy_inputs" in d else False,
                      hist=bool(d["hist_inputs"]) if "hist_inputs" in d else False, **clip, **extra)


# DATA2G_OUTCOME_LCB=k (studies): an ensemble's logits minus k times its
# members' standard deviation, a lower confidence bound. The shifter picks
# the best of many noisy predictions, so its pick is the one most likely
# over-predicted (on explored rows v10 is near calibrated; on its own picks
# it is not); this discounts where the members disagree, in any channel,
# instead of per-mode constants (LOGIT_OFFSETS).
LCB = float(os.environ.get("DATA2G_OUTCOME_LCB") or 0)
# The same for a model that gives the deviation itself (OutcomeCNP.stats): what the ensembles were distilled at, taken at the query.
QUERY_LCB = float(os.environ.get("DATA2G_OUTCOME_LCB") or 0.5)


@dataclass
class OutcomeEnsemble:
    """Bootstrap members; their probabilities averaged (returned as logits).
    Where the data are thin the members disagree, and the average stays
    away from 0 and 1 (single models put 0.9+ on contradictory inputs)."""
    members: list

    @property
    def modes(self):
        return self.members[0].modes

    @property
    def bands(self):
        return self.members[0].bands

    @property
    def noise(self):
        return self.members[0].noise

    @property
    def link(self):
        return self.members[0].link

    @property
    def energy(self):
        return self.members[0].energy

    @property
    def hist(self):
        return self.members[0].hist

    def __call__(self, x: np.ndarray) -> np.ndarray:
        mu, sd = self.stats(x)
        return mu - LCB * sd if LCB else mu

    def stats(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the mean probabilities' logits, the members' logits' standard deviations)."""
        z = np.array([np.clip(m(x), -40, 40) for m in self.members])
        p = np.clip(np.mean(1 / (1 + np.exp(-z)), axis=0), 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p)), np.std(z, axis=0)


# FM (plan M6): no outcome model has seen an FM channel, so the FM gear
# shifter predicts P(codeword decodes) from snr_est against each mode's row of
# codes_data/fm/mode_thresholds.json, a per-burst calibration
# (scripts/fm_regime_study.py calib: 10636 bursts, every mode and path, five
# conditions, CNRs around its knee; scripts/fm_threshold_table.py fit): the
# static column is snr_est at P = 0.9 on steady noise, the mobile column on
# fading noise, FM_SLOPE_* logits per dB either side. The regime is the
# per-window noise spread (phy.n0_spread_db, the shifter's median over the
# peer's last bursts; fading from FM_FADING_SPREAD_DB): static 0.35 dB,
# flutter 0.27, slow fading 1.04, mobile 1.77 (medians, scripts/fm_regime_study.py); HF's Doppler spread
# reads about zero on FM audio. A reading on another band than the mode's is
# moved by the bands' snr_est offsets on the same channel
# (scripts/fm_band_offsets.py, static, median of mic and flat).
# Studies: DATA2G_FM_PREDICTOR=prov, the first stand-in (static column, 2
# logits per dB, a flat 6 dB for any other band); DATA2G_FM_REGIME=0, every
# burst steady; DATA2G_FM_THRESHOLDS, another table.
FM_THRESHOLD = PROFILE == "fm"
FM_PROV = os.environ.get("DATA2G_FM_PREDICTOR") == "prov"
FM_REGIME = os.environ.get("DATA2G_FM_REGIME", "1") == "1"
FM_SLOPE_STEADY = float(os.environ.get("DATA2G_FM_SLOPE_STEADY", "1.50"))  # env: studies
FM_SLOPE_FADING = 0.51
# 1.0 dB, not the 0.7 the regime study split at: flutter bursts reach 0.7 (p90),
# and at 0.7 the shifter read flutter as fading (sessions at 1.0: flutter -797 -> -257 bps
# flat at CNR 32, -567 -> +102 mic at 14, against the provisional predictor)
FM_FADING_SPREAD_DB = float(os.environ.get("DATA2G_FM_FADING_SPREAD_DB", "1.0"))  # env: studies
FM_BAND_OFFSET_DB = {"w": 0.8, "n10": -3.9, "f55": 0.0, "f108": -3.9}  # snr_est against f55's, same channel
# DATA2G_FM_BAND_OFFSET="band:dB,..." (studies): these entries instead
FM_BAND_OFFSET_DB.update({b: float(v) for b, v in (e.split(":") for e in
                                                    os.environ.get("DATA2G_FM_BAND_OFFSET", "").split(",") if e)})
# On steady noise only, a reading on another band moves this much more for a mode
# on these bands. f55 and w readings overstate f108 by 0.5-1.2 dB at CNR 8-12 on
# flat (static; scripts/fm_band_predict.py), where a full f108 burst then failed
# once a session; mobile has its own column. Sessions (scripts/fm_session_study.py
# off1s, 8 paired seeds): flat static CNR 10 +584 bps, flutter +453, ramp +756,
# CNR 16-32 -53..-85, mic unchanged, flat mobile 32 -835. A short first burst on a
# new band instead lost 0.6-1.5 kbps at every flat CNR above 10 (one per session).
# DATA2G_FM_STEADY_OFFSET="band:dB,..." (studies): this table instead.
FM_STEADY_OFFSET_DB = {"f108": -1.0}
if os.environ.get("DATA2G_FM_STEADY_OFFSET") is not None:
    FM_STEADY_OFFSET_DB = {b: float(v) for b, v in (e.split(":") for e in
                                                    os.environ["DATA2G_FM_STEADY_OFFSET"].split(",") if e)}
# Data-aided MER (issue #290): DATA2G_DATA_MER=0 disables it (paired studies).
DATA_MER = os.environ.get("DATA2G_DATA_MER", "1") == "1"
# FM: mode_thresholds.json is calibrated in pilot snr_est, which sits ~2-2.5 dB
# above data-cell MER/MIESM at the top of f108 due to the 15 kHz IF filter.
# Adding this offset before capping snr_est keeps healthy flat/mic links on
# their calibrated thresholds while dropping distorted or rolled-off paths.
FM_MER_OFFSET_DB = float(os.environ.get("DATA2G_FM_MER_OFFSET", "2.0"))
_FM_THR = (json.loads(Path(os.environ.get("DATA2G_FM_THRESHOLDS") or data_path("mode_thresholds.json")).read_text())
           ["modes"] if FM_THRESHOLD else {})


def fm_outcome(snr_est: float, submode: str, measured_band: str | None = None, n0_spread_db: float = 0.0,
               measured: dict | None = None) -> float:
    spec = SUBMODES[submode]
    band = spec.band
    thr = _FM_THR[submode]
    if FM_PROV:
        if measured_band is not None and band != measured_band:
            snr_est -= 6.0
        z = np.log(9.0) + 2.0 * (snr_est - thr[0])
    else:
        fading = FM_REGIME and n0_spread_db >= FM_FADING_SPREAD_DB
        if DATA_MER and measured is not None and measured_band is not None and band == measured_band:
            cf = const_family(spec.constellation)
            mi = measured.get(f"mi_{cf}")
            if mi is not None:
                eq = inv_capacity(mi, cf)
                if np.isfinite(eq):
                    snr_est = min(snr_est, eq + band_bw_db(band) + FM_MER_OFFSET_DB)
        if measured_band is not None:
            snr_est += FM_BAND_OFFSET_DB.get(band, 0.0) - FM_BAND_OFFSET_DB.get(measured_band, 0.0)
            if band != measured_band and not fading:
                snr_est += FM_STEADY_OFFSET_DB.get(band, 0.0)
        z = np.log(9.0) + (FM_SLOPE_FADING if fading else FM_SLOPE_STEADY) * (snr_est - thr[2 if fading else 0])
    return float(1 / (1 + np.exp(-np.clip(z, -40, 40))))


def outcome_knows(submode: str) -> bool:
    if FM_THRESHOLD:
        return submode in _FM_THR
    m = outcome_model()
    return m is not None and submode in m.modes


# Logit offsets on P(burst usable), per submode, for the installed model.
# v7 needed six (2026-09-28); v12 kept two (w48-16qam-r1/2: -1.0,
# n10-256l-r3/4: -0.5). Retired on `next` after the #346 retrain
# (nextd_lcb025): paired confirmation on fresh seeds 3000..3023 (36 cells,
# 2400 Hz cap) was +20.29% without offsets vs +20.21% with them, and
# identical (+1.44%) on seeds 4000..4023 (18 cells, 500 Hz cap).
LOGIT_OFFSETS: dict[str, float] = {}
# DATA2G_LOGIT_OFFSETS="mode:logit,..." (studies): this table instead, for
# whatever model is loaded ("" = none); unset, LOGIT_OFFSETS apply to the
# installed model only.
_ENV_OFFSETS = os.environ.get("DATA2G_LOGIT_OFFSETS")
if _ENV_OFFSETS is not None:
    LOGIT_OFFSETS = {m: float(v) for m, v in (e.rsplit(":", 1) for e in _ENV_OFFSETS.split(",") if e)}


# The gate: a second model, used when the median spread_est of the peer's last
# GATE_HIST bursts is under GATE_SPREAD_HZ and snr_est under GATE_SNR_DB
# (policy.GearShifter.gate); the installed one otherwise. The gate's model
# (runs/n10f_round.sh's n10qf: AWGN and slow-fading coverage the installed v12
# lacks) against the installed one alone, 26 cells x 12 seeds
# (runs/n10g_round.sh): AWGN 0 +35%, AWGN +4/+8 +3.6/+1.8%, MPG -4/+8 +2-3%;
# no cell worse beyond its SE (worst MPP -8 -3.4 +- 5.1%). Not shipped since
# one model replaced the router (gate + fast region): a 512x3 student distilled
# from it (scripts/distill_outcome.py), level with it on fresh seeds. The gate
# and the fast region stay as the way to fit a new model to where it wins
# before distilling again; each is off while its model file is absent.
# DATA2G_OUTCOME_GATE (studies): "path:spread:snr", or '' for none; unset, the
# gate applies to the installed model only (not to DATA2G_OUTCOME_MODEL's).
GATE_MODEL = DATA / "outcome_predictor_gate.npz"
GATE_SPREAD_HZ, GATE_SNR_DB = 0.5, 12.0
GATE_HIST = 5
_GATE = os.environ.get("DATA2G_OUTCOME_GATE")
if _GATE is not None:
    _g = _GATE.split(":")
    # an optional 4th field: the gate also needs the peer's last GATE_HIST
    # snr_est readings steady, standard deviation under it (dB): AWGN reads
    # steady, MPG's fades swing it (studies)
    GATE = ((_g[0], float(_g[1]), float(_g[2])) + ((float(_g[3]),) if len(_g) > 3 else ())) if _GATE else None
else:
    GATE = None if os.environ.get("DATA2G_OUTCOME_MODEL") or not GATE_MODEL.exists() else (
        str(GATE_MODEL), GATE_SPREAD_HZ, GATE_SNR_DB)

# The fast region: a third model, used when the median spread_est of the
# peer's last GATE_HIST bursts is at least FAST_SPREAD_HZ and snr_est is in
# [FAST_SNR_LO_DB, FAST_SNR_HI_DB) (policy.GearShifter.gate). None is
# installed (FAST_MODEL absent): r427s_lcb05 was routed here from 6 Hz up
# (#368) until r2s_lcb05, retrained at the cells where it was in doubt
# (#487, docs/outcome-training-data.md), matched the routed pair as one model.
# DATA2G_OUTCOME_FAST (studies): "path:spread:lo:hi", or '' for none; unset,
# it applies to the installed model only, as the gate does.
FAST_MODEL = DATA / "outcome_predictor_fast.npz"
FAST_SPREAD_HZ, FAST_SNR_LO_DB, FAST_SNR_HI_DB = 6.0, -99.0, 99.0  # +-99 dB: every SNR
_FAST = os.environ.get("DATA2G_OUTCOME_FAST")
if _FAST is not None:
    _f = _FAST.split(":")
    FAST = (_f[0], float(_f[1]), float(_f[2]), float(_f[3])) if _FAST else None
else:
    FAST = None if os.environ.get("DATA2G_OUTCOME_MODEL") or not FAST_MODEL.exists() or FM_THRESHOLD else (  # FM: none
        str(FAST_MODEL), FAST_SPREAD_HZ, FAST_SNR_LO_DB, FAST_SNR_HI_DB)


def predict_outcome(measured: dict, band: str, gap: float, seconds: float, submodes=None,
                    prev=None, model=None, extra: dict | None = None) -> dict[str, tuple[float, float]]:
    """-> {submode: (P(burst usable), P(codeword decodes | usable))} for a
    next burst `seconds` long. `model`: another than the installed one (a gate's).
    `extra`: {mode: logit} added to P(usable) on top of LOGIT_OFFSETS (the
    shifter's conditional offsets, policy.COND_OFFSETS)."""
    if FM_THRESHOLD:  # the provisional threshold predictor (fm_outcome)
        return {s.name: (fm_outcome(measured["snr_est"], s.name, band, measured.get("n0_spread_db", 0.0), measured),) * 2
                for s in (submodes or SUBMODES.values()) if s.name in _FM_THR}
    model = model or outcome_model()
    z = model(outcome_inputs(measured, band, gap, seconds, prev, model.bands, model.noise, model.link,
                             model.energy, model.hist))
    n, idx = len(model.modes), {m: i for i, m in enumerate(model.modes)}
    if LOGIT_OFFSETS and (_ENV_OFFSETS is not None or not os.environ.get("DATA2G_OUTCOME_MODEL")):
        z = z.copy()
        for m, off in LOGIT_OFFSETS.items():
            if m in idx:
                z[idx[m]] += off
    if extra:
        z = z.copy()
        for m, off in extra.items():
            if m in idx:
                z[idx[m]] += off
    p = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
    return {s.name: (float(p[idx[s.name]]), float(p[n + idx[s.name]]))
            for s in (submodes or SUBMODES.values()) if s.name in idx}  # a model knows the modes it was trained on
