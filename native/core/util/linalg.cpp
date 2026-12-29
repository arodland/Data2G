#include "util/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "util/simd.hpp"

namespace data2g::linalg {

namespace {
// Right-looking outer-product Cholesky kernels (SIMD-vectorizable, exact same m = 0..j-1
// subtraction order as left-looking -> bit-exact). No std::vector inside DATA2G_SIMD_CLONES.
DATA2G_SIMD_CLONES bool cholesky_cd_impl(double* __restrict a, double* __restrict cr, double* __restrict ci, int n) {
    const std::size_t un = static_cast<std::size_t>(n);
    for (std::size_t j = 0; j < un; ++j) {
        const double d = a[2 * (j * un + j)];
        if (!(d > 0.0)) return false;
        const double ljj = std::sqrt(d), inv = 1.0 / ljj;
        a[2 * (j * un + j)] = ljj;
        a[2 * (j * un + j) + 1] = 0.0;
        for (std::size_t i = j + 1; i < un; ++i) {
            cr[i] = (a[2 * (i * un + j)] *= inv);
            ci[i] = (a[2 * (i * un + j) + 1] *= inv);
        }
        for (std::size_t i = j + 1; i < un; ++i) {
            const double xr = cr[i], xi = ci[i];
            double* __restrict ri = a + 2 * i * un;
            for (std::size_t k = j + 1; k <= i; ++k) {
                ri[2 * k] -= xr * cr[k] + xi * ci[k];
                ri[2 * k + 1] -= xi * cr[k] - xr * ci[k];
            }
        }
    }
    return true;
}

DATA2G_SIMD_CLONES bool cholesky_d_impl(double* __restrict a, double* __restrict c, int n) {
    const std::size_t un = static_cast<std::size_t>(n);
    for (std::size_t j = 0; j < un; ++j) {
        const double d = a[j * un + j];
        if (!(d > 0.0)) return false;
        const double ljj = std::sqrt(d), inv = 1.0 / ljj;
        a[j * un + j] = ljj;
        for (std::size_t i = j + 1; i < un; ++i) c[i] = (a[i * un + j] *= inv);
        for (std::size_t i = j + 1; i < un; ++i) {
            const double x = c[i];
            double* __restrict ri = a + i * un;
            for (std::size_t k = j + 1; k <= i; ++k) ri[k] -= x * c[k];
        }
    }
    return true;
}

DATA2G_SIMD_CLONES void forward_solve_cd_impl(const double* __restrict l, int n, double* __restrict b, int nrhs) {
    const std::size_t un = static_cast<std::size_t>(n), m = static_cast<std::size_t>(nrhs);
    for (std::size_t i = 0; i < un; ++i) {
        double* __restrict bi = b + 2 * i * m;
        for (std::size_t j = 0; j < i; ++j) {
            const double lr = l[2 * (i * un + j)], li = l[2 * (i * un + j) + 1];
            const double* __restrict bj = b + 2 * j * m;
            for (std::size_t c = 0; c < m; ++c) {
                bi[2 * c] -= lr * bj[2 * c] - li * bj[2 * c + 1];
                bi[2 * c + 1] -= lr * bj[2 * c + 1] + li * bj[2 * c];
            }
        }
        const double inv = 1.0 / l[2 * (i * un + i)];
        for (std::size_t c = 0; c < 2 * m; ++c) bi[c] *= inv;
    }
}

DATA2G_SIMD_CLONES void forward_solve_d_impl(const double* __restrict l, int n, double* __restrict b, int nrhs) {
    const std::size_t un = static_cast<std::size_t>(n), m = static_cast<std::size_t>(nrhs);
    for (std::size_t i = 0; i < un; ++i) {
        double* __restrict bi = b + i * m;
        for (std::size_t j = 0; j < i; ++j) {
            const double lij = l[i * un + j];
            const double* __restrict bj = b + j * m;
            for (std::size_t c = 0; c < m; ++c) bi[c] -= lij * bj[c];
        }
        const double inv = 1.0 / l[i * un + i];
        for (std::size_t c = 0; c < m; ++c) bi[c] *= inv;
    }
}
}  // namespace

bool cholesky(cd* a, int n) {
    thread_local std::vector<double> cr, ci;
    if (static_cast<int>(cr.size()) < n) cr.resize(static_cast<std::size_t>(n)), ci.resize(static_cast<std::size_t>(n));
    return cholesky_cd_impl(reinterpret_cast<double*>(a), cr.data(), ci.data(), n);
}

void forward_solve(const cd* l, int n, cd* b, int nrhs) {
    forward_solve_cd_impl(reinterpret_cast<const double*>(l), n, reinterpret_cast<double*>(b), nrhs);
}

bool cholesky(double* a, int n) {
    thread_local std::vector<double> c;
    if (static_cast<int>(c.size()) < n) c.resize(static_cast<std::size_t>(n));
    return cholesky_d_impl(a, c.data(), n);
}

void forward_solve(const double* l, int n, double* b, int nrhs) {
    forward_solve_d_impl(l, n, b, nrhs);
}

// Cyclic Jacobi, after SSTVAE's real jacobi_eigen (native/core/modem/
// modem.cpp), made Hermitian: each rotation first turns a_pq real with a
// phase e on q, then is the real one. Only rows p and q are read (columns
// follow by symmetry), and V is kept transposed, so every loop is contiguous.
std::vector<double> hermitian_eigen(std::vector<cd>& a, std::vector<cd>& v, int n) {
    const auto N = static_cast<std::size_t>(n);
    auto row = [N](std::vector<cd>& m, int r) { return reinterpret_cast<double*>(m.data() + static_cast<std::size_t>(r) * N); };
    auto at = [N](std::vector<cd>& m, int r, int c) -> cd& {
        return m[static_cast<std::size_t>(r) * N + static_cast<std::size_t>(c)];
    };
    std::vector<cd> vt(N * N, cd(0.0));
    for (int i = 0; i < n; ++i) at(vt, i, i) = 1.0;
    double norm = 0.0;
    for (const cd& x : a) norm += std::norm(x);
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += std::norm(at(a, p, q));
        if (off <= 1e-30 * norm) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double* ap = row(a, p);
                double* aq = row(a, q);
                const double mag = std::hypot(ap[2 * q], ap[2 * q + 1]);
                if (mag == 0.0) continue;
                const double er = ap[2 * q] / mag, ei = ap[2 * q + 1] / mag;  // e = a_pq / |a_pq|
                const double theta = (aq[2 * q] - ap[2 * p]) / (2.0 * mag);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                const double app = ap[2 * p] - t * mag, aqq = aq[2 * q] + t * mag;
                // rows: a_pk' = c a_pk - s e a_qk, a_qk' = s a_pk + c e a_qk
                for (int k = 0; k < n; ++k) {
                    const double pr = ap[2 * k], pi = ap[2 * k + 1];
                    const double qr = er * aq[2 * k] - ei * aq[2 * k + 1], qi = er * aq[2 * k + 1] + ei * aq[2 * k];
                    ap[2 * k] = c * pr - s * qr;
                    ap[2 * k + 1] = c * pi - s * qi;
                    aq[2 * k] = s * pr + c * qr;
                    aq[2 * k + 1] = s * pi + c * qi;
                }
                for (int k = 0; k < n; ++k) {  // columns by symmetry: a_kp = conj(a_pk)
                    at(a, k, p) = cd(ap[2 * k], -ap[2 * k + 1]);
                    at(a, k, q) = cd(aq[2 * k], -aq[2 * k + 1]);
                }
                at(a, p, p) = app;
                at(a, q, q) = aqq;
                at(a, p, q) = at(a, q, p) = 0.0;
                // V's columns: v_kp' = c v_kp - s conj(e) v_kq, v_kq' = s v_kp + c conj(e) v_kq
                double* vp = row(vt, p);
                double* vq = row(vt, q);
                for (int k = 0; k < n; ++k) {
                    const double pr = vp[2 * k], pi = vp[2 * k + 1];
                    const double qr = er * vq[2 * k] + ei * vq[2 * k + 1], qi = er * vq[2 * k + 1] - ei * vq[2 * k];
                    vp[2 * k] = c * pr - s * qr;
                    vp[2 * k + 1] = c * pi - s * qi;
                    vq[2 * k] = s * pr + c * qr;
                    vq[2 * k + 1] = s * pi + c * qi;
                }
            }
        }
    }
    v.resize(N * N);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) at(v, i, j) = at(vt, j, i);
    std::vector<double> lam(N);
    for (int i = 0; i < n; ++i) lam[static_cast<std::size_t>(i)] = at(a, i, i).real();
    return lam;
}

namespace {

inline double re(double x) { return x; }
inline double re(const cd& x) { return x.real(); }
inline double cj(double x) { return x; }
inline cd cj(const cd& x) { return std::conj(x); }
inline double sq(double x) { return x * x; }
inline double sq(const cd& x) { return std::norm(x); }

// y += s x, plain loops over doubles, so they vectorize.
inline void axpy(double* __restrict y, const double* __restrict x, double s, int n) {
    for (int i = 0; i < n; ++i) y[i] += s * x[i];
}
inline void axpy(cd* yc, const cd* xc, cd s, int n) {
    double* __restrict y = reinterpret_cast<double*>(yc);
    const double* __restrict x = reinterpret_cast<const double*>(xc);
    const double a = s.real(), b = s.imag();
    for (int i = 0; i < n; ++i) {
        y[2 * i] += a * x[2 * i] - b * x[2 * i + 1];
        y[2 * i + 1] += a * x[2 * i + 1] + b * x[2 * i];
    }
}

}  // namespace

template <typename T>
std::vector<double> eigh_ql(std::vector<T>& a, std::vector<T>& v, int n) {
    const auto N = static_cast<std::size_t>(n);
    auto A = [&](int i) { return a.data() + static_cast<std::size_t>(i) * N; };
    std::vector<double> d(N), e(N, 0.0);
    std::vector<T> tau(N, T(0)), p(N);
    // A = H_0 .. H_{n-3} T H_{n-3} .. H_0, H_k = I - u u^H (u kept in row k past the diagonal, conjugated)
    std::vector<T> sub(N, T(0));  // T's subdiagonal, still with its phase
    for (int k = 0; k + 1 < n; ++k) {
        T* rk = A(k);  // row k: conj of column k
        double norm2 = 0.0;
        for (int j = k + 1; j < n; ++j) norm2 += sq(rk[j]);
        const T x0 = cj(rk[k + 1]);
        double rest = 0.0;
        for (int j = k + 2; j < n; ++j) rest += sq(rk[j]);
        if (rest <= 0.0) {
            sub[static_cast<std::size_t>(k)] = x0;
            for (int j = k + 1; j < n; ++j) rk[j] = T(0);
            continue;
        }
        const double norm = std::sqrt(norm2), ax = std::sqrt(sq(x0));
        const T ph = ax > 0.0 ? x0 / ax : T(1);
        // u = (x + ph |x| e1) / sqrt(|x| (|x| + |x0|)): H x = -ph |x| e1
        const double s = 1.0 / std::sqrt(norm * (norm + ax));
        std::vector<T> u(N, T(0));
        for (int j = k + 1; j < n; ++j) u[static_cast<std::size_t>(j)] = cj(rk[j]) * s;
        u[static_cast<std::size_t>(k) + 1] = ph * ((ax + norm) * s);
        sub[static_cast<std::size_t>(k)] = ph * -norm;
        // A' = H A H on the trailing block: p = A u, w = p - u (u^H p) / 2, A -= u w^H + w u^H
        std::fill(p.begin(), p.end(), T(0));
        for (int i = k + 1; i < n; ++i)  // p = sum over rows: A is Hermitian, so column i is conj of row i
            axpy(p.data() + k + 1, A(i) + k + 1, cj(u[static_cast<std::size_t>(i)]), n - k - 1);
        T h = T(0);
        for (int i = k + 1; i < n; ++i) h += cj(p[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(i)]);
        // (p holds conj(A u))
        std::vector<T> w(N, T(0));
        for (int i = k + 1; i < n; ++i) w[static_cast<std::size_t>(i)] = cj(p[static_cast<std::size_t>(i)]) - u[static_cast<std::size_t>(i)] * (0.5 * re(h));
        std::vector<T> uc(N), wc(N);
        for (int i = k + 1; i < n; ++i) uc[static_cast<std::size_t>(i)] = cj(u[static_cast<std::size_t>(i)]), wc[static_cast<std::size_t>(i)] = cj(w[static_cast<std::size_t>(i)]);
        for (int i = k + 1; i < n; ++i) {
            axpy(A(i) + k + 1, wc.data() + k + 1, -u[static_cast<std::size_t>(i)], n - k - 1);
            axpy(A(i) + k + 1, uc.data() + k + 1, -w[static_cast<std::size_t>(i)], n - k - 1);
        }
        for (int j = k + 1; j < n; ++j) rk[j] = uc[static_cast<std::size_t>(j)];
        tau[static_cast<std::size_t>(k)] = T(1);
    }
    for (int i = 0; i < n; ++i) d[static_cast<std::size_t>(i)] = re(A(i)[i]);
    // the subdiagonal made real by a diagonal of phases D: T = D R D^H
    std::vector<T> phase(N, T(1));
    for (int k = 0; k + 1 < n; ++k) {
        const auto K = static_cast<std::size_t>(k);
        const double m = std::sqrt(sq(sub[K]));
        phase[K + 1] = m > 0.0 ? phase[K] * (sub[K] / m) : phase[K];
        e[K] = m;
    }
    // R = Z diag(d) Z^T by implicit QL; Z transposed (rows rotated), real
    std::vector<double> z(N * N, 0.0);
    for (std::size_t i = 0; i < N; ++i) z[i * N + i] = 1.0;
    for (int l = 0; l < n; ++l)
        for (int iter = 0;; ++iter) {
            int m = l;
            for (; m + 1 < n; ++m) {
                const double dd = std::abs(d[static_cast<std::size_t>(m)]) + std::abs(d[static_cast<std::size_t>(m) + 1]);
                if (std::abs(e[static_cast<std::size_t>(m)]) <= 2.3e-16 * dd) break;
            }
            if (m == l) break;
            if (iter == 60) throw std::runtime_error("eigh_ql: no convergence");
            const auto L = static_cast<std::size_t>(l), M = static_cast<std::size_t>(m);
            double g = (d[L + 1] - d[L]) / (2.0 * e[L]), r = std::hypot(g, 1.0);
            g = d[M] - d[L] + e[L] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, q = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                const auto I = static_cast<std::size_t>(i);
                const double f = s * e[I], b = c * e[I];
                r = std::hypot(f, g);
                e[I + 1] = r;
                if (r == 0.0) {
                    d[I + 1] -= q;
                    e[M] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[I + 1] - q;
                r = (d[I] - g) * s + 2.0 * c * b;
                q = s * r;
                d[I + 1] = g + q;
                g = c * r - b;
                double* __restrict z0 = z.data() + I * N;
                double* __restrict z1 = z0 + N;
                for (std::size_t k = 0; k < N; ++k) {
                    const double t = z1[k];
                    z1[k] = s * z0[k] + c * t;
                    z0[k] = c * z0[k] - s * t;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[L] -= q;
            e[L] = g;
            e[M] = 0.0;
        }
    // V = H_0 .. H_{n-3} D Z, kept transposed (a row an eigenvector) while the reflections go on
    std::vector<T> vt(N * N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) vt[i * N + j] = phase[j] * z[i * N + j];
    for (int k = n - 2; k >= 0; --k) {
        if (tau[static_cast<std::size_t>(k)] == T(0)) continue;
        const T* uh = A(k);  // u^H
        std::vector<T> u(N);
        for (int j = k + 1; j < n; ++j) u[static_cast<std::size_t>(j)] = cj(uh[j]);
        for (std::size_t i = 0; i < N; ++i) {
            T* r = vt.data() + i * N;
            T s = T(0);
            for (int j = k + 1; j < n; ++j) s += uh[j] * r[j];
            axpy(r + k + 1, u.data() + k + 1, -s, n - k - 1);
        }
    }
    v.resize(N * N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) v[j * N + i] = vt[i * N + j];
    return d;
}
template std::vector<double> eigh_ql(std::vector<double>&, std::vector<double>&, int);
template std::vector<double> eigh_ql(std::vector<cd>&, std::vector<cd>&, int);

}  // namespace data2g::linalg
