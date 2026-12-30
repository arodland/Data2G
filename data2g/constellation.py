"""Constellations: 2^m complex points indexed by their bit label.

Point i carries the bits of i, most significant first. A learned
constellation moves the points and so learns the labelling too; the
index-to-bits rule never changes. Points are unit average power.

Frozen point sets live in data2g/constellations/<name>.npy (complex128).
`gray-qamN` names are built in: Gray-labelled square QAM, the baseline
every learned set is judged against.

Native: native/core/constellation (the frozen sets compiled in,
tables::CONSTELLATIONS). Parity: tests/test_native_constellation.py;
under `pytest --native` tests/native_subs/base.py substitutes load,
ace_dirs, modulate, llr and ace_project.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent / "constellations"


def label_bits(m: int) -> np.ndarray:
    """(2^m, m) array of 0/1: row i is i's bits, MSB first."""
    return (np.arange(2**m)[:, None] >> np.arange(m - 1, -1, -1)) & 1


def gray_qam(m: int) -> np.ndarray:
    """Square QAM, Gray-labelled per axis: first m/2 bits pick I, rest Q."""
    if m % 2:
        raise ValueError("square QAM needs even m")
    k = m // 2
    n = 2**k
    levels = 2 * np.arange(n) - (n - 1)  # -(n-1)..(n-1), step 2
    gray = np.arange(n) ^ (np.arange(n) >> 1)
    amp = np.empty(n)
    amp[gray] = levels  # label g sits at the g-th Gray position
    idx = np.arange(2**m)
    pts = amp[idx >> k] + 1j * amp[idx & (n - 1)]
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


_QPSK = gray_qam(2)
_QPSK.setflags(write=False)


@lru_cache(maxsize=None)
def load(name: str) -> np.ndarray:
    if name.startswith("gray-qam"):
        pts = gray_qam(int(np.log2(int(name[len("gray-qam"):]))))
        pts.setflags(write=False)  # cached: shared by every caller
        return pts
    pts = np.load(DIR / f"{name}.npy")
    pts.setflags(write=False)
    return pts


@lru_cache(maxsize=None)
def ace_dirs(name: str) -> np.ndarray:
    """(2^m, 2) complex unit rays (r1, r2) ordered CCW spanning each point's
    outward Voronoi normal cone (active constellation extension; zero: interior
    point; r1 == r2: 1D edge ray). Moving inside the cone never decreases the
    distance to any Voronoi bisector (decision boundary).
    - Square QAM (gray-qam*): corners get their two orthogonal outward axes
      (ordered CCW), edges get their outward normal twice.
    - Learned sets: each convex-hull vertex gets the two outward unit normals
      of its two incident hull edges (ordered CCW)."""
    pts = load(name)
    d = np.zeros((len(pts), 2), dtype=complex)
    if name.startswith("gray-qam"):
        top = np.max(np.abs(pts.real))
        re, im = np.isclose(np.abs(pts.real), top), np.isclose(np.abs(pts.imag), top)
        for i in range(len(pts)):
            if re[i] and im[i]:
                a, b = complex(np.sign(pts[i].real), 0.0), complex(0.0, np.sign(pts[i].imag))
                if (a.conjugate() * b).imag < 0:
                    a, b = b, a
                d[i, 0], d[i, 1] = a, b
            elif re[i]:
                u = complex(np.sign(pts[i].real), 0.0)
                d[i, 0], d[i, 1] = u, u
            elif im[i]:
                u = complex(0.0, np.sign(pts[i].imag))
                d[i, 0], d[i, 1] = u, u
    else:
        from scipy.spatial import ConvexHull

        xy = np.c_[pts.real, pts.imag]
        verts = ConvexHull(xy).vertices  # CCW order in 2D
        nv = len(verts)
        for k in range(nv):
            idx = verts[k]
            p, p_prev, p_next = xy[idx], xy[verts[(k - 1) % nv]], xy[verts[(k + 1) % nv]]
            e1 = p - p_prev  # (math.hypot: np.linalg.norm's last bits depend on the BLAS, and native compiles these in)
            n1 = np.array([e1[1], -e1[0]]) / math.hypot(*e1)
            e2 = p_next - p
            n2 = np.array([e2[1], -e2[0]]) / math.hypot(*e2)
            a, b = complex(n1[0], n1[1]), complex(n2[0], n2[1])
            if (a.conjugate() * b).imag < 0:
                a, b = b, a
            d[idx, 0], d[idx, 1] = a, b
    d.setflags(write=False)
    return d


def ace_project(got: np.ndarray, want: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """ACE's exact Euclidean projection of `got` onto the 2D convex cone around
    `want` spanned by `dirs` (CCW unit rays (r1, r2) per cell, or 0). Works for
    numpy and torch alike."""
    e = got - want
    r1, r2 = dirs[..., 0], dirs[..., 1]
    c1 = (e * r1.conj()).real
    c1 = c1 * (c1 > 0)
    c2 = (e * r2.conj()).real
    c2 = c2 * (c2 > 0)
    use1 = c1 >= c2
    ray = use1 * (c1 * r1) + (~use1) * (c2 * r2)
    sin_t = (r1.conj() * r2).imag
    has_2d = sin_t > 1e-6
    safe_sin = has_2d * sin_t + (~has_2d)
    a1 = (e.conj() * r2).imag / safe_sin
    a2 = (r1.conj() * e).imag / safe_sin
    inside = has_2d & (a1 >= 0) & (a2 >= 0)
    return want + inside * e + (~inside) * ray


def bits_per_symbol(points: np.ndarray) -> int:
    return int(np.log2(len(points)))


def modulate(bits: np.ndarray, points: np.ndarray) -> np.ndarray:
    m = bits_per_symbol(points)
    idx = bits.reshape(-1, m) @ (1 << np.arange(m - 1, -1, -1))
    return points[idx]


def llr(y: np.ndarray, h: np.ndarray, var: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Exact bit LLRs (log P0/P1) for y = h x + n, n ~ CN(0, var), every
    point equally likely. y, h, var share a shape; returns shape + (m,)
    flattened to (..., m) then to one row of bits in symbol order."""
    m = bits_per_symbol(points)
    if m == 2 and np.allclose(points, _QPSK):
        # Gray QPSK: each bit rides one axis and the other axis's terms cancel,
        # so the exact LLR is linear: -4a Re|Im(y conj h) / var (a = 1/sqrt 2).
        # The general path below took 13% of a Pat exchange's CPU.
        u = y * np.conj(h) * (-2 * np.sqrt(2) / var)
        return np.stack([u.real, u.imag], axis=-1).reshape(-1)
    if m % 2 == 0 and m <= 8 and np.allclose(points, _square(m)):
        return _llr_square(y, h, var, m)
    d = -np.abs(y[..., None] - h[..., None] * points) ** 2 / var[..., None]  # (..., 2^m)
    # one exp per point, then each bit's sums as a matmul: 9x faster than an
    # LSE per bit over masked (..., m, 2^m) copies (256l: 0.52 -> 0.057 s per
    # 12 s burst), the same to 1e-14. A half underflowing (|LLR| > ~690,
    # far past the decoders' clamp of 16) is floored there.
    e = np.exp(d - d.max(axis=-1, keepdims=True))
    lb = label_bits(m).astype(float)  # (2^m, m)
    return (np.log(np.maximum(e @ (1 - lb), 1e-300)) - np.log(np.maximum(e @ lb, 1e-300))).reshape(-1)


@lru_cache(maxsize=None)
def _square(m: int) -> np.ndarray:
    pts = gray_qam(m)
    pts.setflags(write=False)
    return pts


def _llr_square(y, h, var, m):
    """Exact LLRs for Gray square QAM, one axis at a time: -|y - h x|^2 / var
    = -(|h|^2 / var) |y / h - x|^2, which splits into I and Q terms, and the
    first m/2 bits ride I, the rest Q, so each bit's LLR needs its own axis's
    2^(m/2) levels (16-QAM: 4 levels, not 16 points)."""
    k = m // 2
    pts = _square(m)
    amp = pts[:: 2**k].real  # I level of each I label (index = I label << k)
    g2 = np.abs(h) ** 2
    w = g2 / var
    z = np.where(g2 > 0, y * np.conj(h) / np.where(g2 > 0, g2, 1), 0)
    lb = label_bits(k).astype(bool)  # (levels, k)
    out = []
    for t in (z.real, z.imag):
        d = -w[..., None] * (t[..., None] - amp) ** 2  # (..., levels)
        l0 = _lse(np.where(~lb.T, d[..., None, :], -np.inf))
        l1 = _lse(np.where(lb.T, d[..., None, :], -np.inf))
        out.append(l0 - l1)  # (..., k)
    return np.concatenate(out, axis=-1).reshape(-1)


def _lse(a: np.ndarray) -> np.ndarray:
    mx = np.max(a, axis=-1, keepdims=True)
    return (mx + np.log(np.sum(np.exp(a - mx), axis=-1, keepdims=True)))[..., 0]
