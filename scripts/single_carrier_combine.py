"""Slow modes without a front: found by the opening alone, by either copy alone, by both added. Scores at the true place, and the
highest in noise and OFDM data (0.2 h of each band).

    DATA2G_SC500=1 python -m scripts.single_carrier_combine JOBS OUT.json
"""
from data2g import threads
threads.limit(1)
import json, sys
from multiprocessing import Pool
import numpy as np
from data2g import codes, config, front, hfchannel, modem
from data2g import singlecarrier as sc
from data2g.config import FS
sc.HEAD2 = 2
# 10% points, dB PEP, awgn mpg mpp mpd
M = {"sc24-4-r1/12": (1, (-5.6, .4, -2.4, -2.4)), "sc24-4-r1/6": (2, (-2.8, 3.1, .4, .1)), "sc24-4-r1/4": (1, (-1.1, 4.8, 2.1, 1.8)),
     "sc24-4-r1/3": (1, (.2, 6.2, 3.8, 3.4)), "sc5-4-r1/5": (3, (-7, -1, -5, -4)), "sc5-4-r1/3": (3, (-6.6, .5, -4.2, -4.3))}
CH = ("awgn", "mpg", "mpp", "mpd")

def pairs(s, i0, i1, band):
    """best place in s[i0:i1], and its two paths' sum (find_words)"""
    i = i0 + int(np.argmax(s[i0:i1])); a = max(0, i - band.pair_near[0]); near = s[a:i + band.pair_near[1]].copy()
    near[max(0, i - a - 1):i - a + 2] = 0
    return i, float(s[i] + near.max(initial=0))

def head(y, at, cfos, band, copies):
    got = [q for g in cfos if (q := sc.read_header(y, at, g, band, band.pair_near, copies=copies, least=0.0))]
    return max(got, key=lambda q: q[3]) if got else None

def cfos(f, band, cfo):
    t = band.rate / band.pair
    return [g for g in f + t * np.arange(-3, 4) if abs(g - cfo) <= max(band.pair_cfo) + 1e-6]

def scores(y, cfo, band, lo, hi):
    """for starts of the first symbol in y[lo:hi]: [(pair, header, its (mode, n, at))] of the opening, the second copy, both"""
    D = band.nu + band.hdr + band.copy_at * (band.nu + band.nd)
    s, f = sc.pair_scores(y, cfo, band); d = D * sc.OS
    k = lambda t: int(round(t / FS * band.rate * sc.OS))
    i0, i1 = max(0, k(lo)), min(k(hi), len(s) - d - 1)
    if i1 <= i0: return None
    out = []
    for name in ("one", "two", "both"):
        t = s if name == "one" else np.r_[s[d:], np.zeros(d)] if name == "two" else (s + np.r_[s[d:], np.zeros(d)]) / 2
        i, p = pairs(t, i0, i1, band)
        at = int(round(i / sc.OS * band.up / band.down))
        g = f[i] if name != "two" else f[i + d]
        if name == "both":  # the two copies' CFOs may differ by a hair: both tried
            q = max((x for x in (head(y, at, cfos(c, band, cfo), band, 2) for c in {f[i], f[i + d]}) if x), key=lambda q: q[3], default=None)
        else:
            q = head(y, at + (band.samples(D) if name == "two" else 0), cfos(g, band, cfo), band, 1)
        out.append((p, q[3] if q else 0.0, (q[0].name, q[1], q[2]) if q else None))
    return out

def trial(j):
    m, c, off, seed = j; spec, band = sc.MODES[m], sc.MODES[m].air; n, near = M[m]; rng = np.random.default_rng(seed)
    x = sc.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(n)], spec) / sc.full_level(spec)
    nf, lead = front.ofdm_samples(), 4000; x[:nf] = 0; cfo = float(rng.uniform(-60, 60))
    snr = near[CH.index(c)] + off
    y = hfchannel.apply_channel(np.pad(x, (lead, 4000)), snr_db=None, freq_offset_hz=cfo, fading_preset=None if c == "awgn" else c, seed=seed)
    y = y + rng.normal(scale=np.sqrt(.25 * FS / config.SNR_REF_BW_HZ / 10 ** (snr / 10)), size=len(y))
    want = lead + nf + band.samples(band.span)
    r = scores(y, cfo + float(rng.normal(0, 2)), band, want - 60, want + 60)
    return m, c, off, [(p, h, bool(k and k[0] == m and k[1] == n and abs(k[2] - want) < 64)) for p, h, k in r]

def false(j):
    kind, b, seed = j; rng = np.random.default_rng(seed); band = sc.BANDS[b]; y = rng.normal(size=60 * FS) * .1
    if kind == "ofdm":
        names = [m for m in modem.SUBMODES if modem.SUBMODES[m].sync_band in ("w", "w48", "n10")]; at = 0
        while at < len(y):
            m = names[rng.integers(len(names))]; x = modem.modulate([rng.bytes(codes.payload_bytes(modem.SUBMODES[m])) for _ in range(int(rng.integers(2, 12)))], m)[front.ofdm_samples():]
            x = x[:len(y) - at]; y[at:at + len(x)] += 3 * x / np.std(x); at += len(x) + int(rng.integers(0, 4000))
    out = []
    for lo in range(4000, len(y) - 3 * FS, 2000):  # a hop's best place
        r = scores(y[lo - 2000:lo + 3 * FS], 0.0, band, 2000, 4000)
        out.append([(p, h) for p, h, _ in r])
    return kind, b, out

if __name__ == "__main__":
    jobs = [(m, c, o, 996000 + i) for m in M for c in CH for o in (0., 3.) for i in range(60)]
    with Pool(int(sys.argv[1])) as p:
        json.dump([p.map(trial, jobs, chunksize=4), p.map(false, [(k, b, 996500 + i) for k in ("noise", "ofdm") for b in ("s24", "s5") for i in range(6)], chunksize=1)], open(sys.argv[2], "w"))
