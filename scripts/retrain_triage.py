"""Does a receiver change call for an outcome-model retrain, and where? (#487)

Run before any training. Takes the outcome rows of the previous receiver
(`--old`) and of the changed one (`--new`), and a model (`--model`: the
installed one, or better the label ensemble it was distilled from, which
carries no LCB). Per bin (mode family x snr_est x spread_est) and per head it
prints the model's residual, observed minus predicted, on both sets, and
flags the bins where the residual moved: there the receiver's outcomes at
the same inputs changed, and a retrain has something to learn. The model is
only the covariate adjustment between the two sets; its own miscalibration
in a bin is on both sides and cancels.

Only unsteered rows count: session_data's `explored` rows (a uniform random
mode) and outcome_data's (no steering model). A steered row succeeds less
often than an explored one at the same inputs and mode, by an amount that
depends on the steering model (#487: P(codeword | usable) 4 points between
two steering models on steered rows, 0.6 on explored ones), so a steered
row's residual moves when the steering does, receiver or no.

Not here: whether the readings themselves (snr_est, spread_est) moved, as
in #427. Between sets with different seeds and steering the measured modes
differ, and a per-kind comparison flagged 26 of its cells on the next ->
front rounds. That check waits for a paired corpus (#487).

    PYTHONPATH=. .venv/bin/python -m scripts.retrain_triage --model runs/next_retrain/nextle12.npz \\
        --old runs/outcome-data/session_data_next.csv,... --new runs/front_retrain/session_data_front.csv,...

Exit status 0; the last line says whether any bin was flagged.
"""

import argparse

if __name__ == "__main__":  # a study run: the thread caps go on before numpy loads (the tests import this after it)
    from data2g import threads

    threads.limit(4)

import numpy as np  # noqa: E402

SNR_BIN_DB = 4.0  # snr_est bin width: the round reports' (docs/outcome-training-data.md calibration notes)
SPREAD_EDGES_HZ = (1.0, 6.0)  # spread_est bins: slow / mid / fast; 6 Hz is predictor.FAST's edge (PR #433)
MIN_SESSIONS = 30  # per bin and set: under this the between-session SE is itself unreliable
MIN_SHIFT = 0.03  # of probability: the round reports call the model "within 0.03" where it is left alone (pri, cohm)
Z_FLAG = 3.0  # SEs: about 150 bin x head tests a run, so 3 SE leaves under one false flag in two runs


def residual(key, resid, weight, seed):
    """Per bin of `key` (rows of a 2-D int array): the mean residual
    sum(resid) / sum(weight), its SE from the spread between sessions (`seed`:
    a session's rows and a burst's codewords fail together, so rows are not
    independent trials), and the session count (sessions with weight in the
    bin). -> {bin tuple: (mean, se, n_sessions, weight)}"""
    out = {}
    has = weight > 0
    key, resid, weight, seed = key[has], resid[has], weight[has], seed[has]
    bins, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    for b, k in enumerate(bins):
        s = inv == b
        _, cl = np.unique(seed[s], return_inverse=True)
        r, w = np.bincount(cl, resid[s]), np.bincount(cl, weight[s])
        mean = r.sum() / w.sum()
        n = len(r)
        se = np.sqrt(n / max(n - 1, 1) * np.sum((r - mean * w) ** 2)) / w.sum()
        out[tuple(int(v) for v in k)] = (mean, se, n, w.sum())
    return out


def moved(old: dict, new: dict):
    """The bins both sets cover with MIN_SESSIONS: (bin, old mean, new mean,
    shift, its SE, flagged), `old` and `new` from residual()."""
    rows = []
    for k in sorted(set(old) & set(new)):
        (mo, so, no, _), (mn, sn, nn, _) = old[k], new[k]
        if min(no, nn) < MIN_SESSIONS:
            continue
        d, se = mn - mo, float(np.hypot(so, sn))
        rows.append((k, mo, mn, d, se, bool(abs(d) >= MIN_SHIFT and abs(d) >= Z_FLAG * se)))
    return rows


def _load(path, model):
    """A set's rows scored by `model`: bin keys, both heads' residuals and weights, and seeds."""
    from data2g.config import SUBMODES
    from scripts import train_outcome as T

    assert tuple(model.modes) == T.MODES, "the model's modes are not this checkout's"
    x, mode, bok, dsent, dok, rows, _ = T.load(path, energy=True)
    z = np.concatenate([model(x[i:i + 4096]) for i in range(0, len(x), 4096)])
    n = len(T.MODES)
    p_use = 1 / (1 + np.exp(-z[np.arange(len(x)), mode]))
    p_cw = 1 / (1 + np.exp(-z[np.arange(len(x)), n + mode]))
    fams = sorted({SUBMODES[m].band if m in SUBMODES else "cpm" for m in T.MODES})
    fam = np.array([fams.index(SUBMODES[m].band if m in SUBMODES else "cpm") for m in T.MODES])[mode]
    col = lambda c: np.array([float(r[c]) for r in rows])  # noqa: E731
    snr_est, spread = col("snr_est"), col("spread_est")
    key = np.stack([fam, np.floor(snr_est / SNR_BIN_DB).astype(int), np.searchsorted(SPREAD_EDGES_HZ, spread, "right")], 1)
    free = np.array([r.get("explored", "1") == "1" for r in rows])  # outcome_data rows have no column: never steered
    use = bok * (dsent > 0)  # the codeword head's rows, as train_labels weighs them
    return dict(fams=fams, key=key, free=free, seed=np.array([int(r["seed"]) for r in rows]),
                heads={"usable": (bok - p_use, np.ones(len(x))), "codeword": (use * (dok - p_cw * dsent), use * dsent)})


def _bin_name(fams, k):
    lo = k[1] * SNR_BIN_DB
    sp = ("slow", "mid", "fast")[k[2]]
    return f"{fams[k[0]]:6s} {lo:+4.0f}..{lo + SNR_BIN_DB:+4.0f} dB {sp:4s}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="npz: the installed model or its label ensemble")
    ap.add_argument("--old", required=True, help="the previous receiver's rows: csv, or several comma-separated")
    ap.add_argument("--new", required=True, help="the changed receiver's rows")
    ap.add_argument("--all", action="store_true", help="print every bin, not only the flagged ones")
    a = ap.parse_args()
    from data2g.arq import predictor as P

    model = P.outcome_model(a.model)
    assert model is not None, a.model
    old, new = _load(a.old, model), _load(a.new, model)
    assert old["fams"] == new["fams"]
    flagged = 0
    for head in ("usable", "codeword"):
        res = []
        for d in (old, new):
            r, w = d["heads"][head]
            f = d["free"]
            res.append(residual(d["key"][f], r[f], w[f], d["seed"][f]))
        rows = moved(*res)
        flagged += sum(r[-1] for r in rows)
        print(f"\nP({head}), unsteered rows: observed - predicted; {len(rows)} bins, {sum(r[-1] for r in rows)} moved")
        print(f"{'bin':27s} {'old':>7s} {'new':>7s} {'shift':>7s} {'SE':>6s}")
        for k, mo, mn, dlt, se, flag in rows:
            if flag or a.all:
                print(f"{_bin_name(old['fams'], k)} {mo:+7.3f} {mn:+7.3f} {dlt:+7.3f} {se:6.3f}{'  MOVED' if flag else ''}")
    print(f"\n{flagged} bins moved: " + ("retrain where they moved" if flagged else "no retrain"))


if __name__ == "__main__":
    main()
