"""Spherical (or plane-parallel) LTE radiative transfer with coherent scattering.

The method follows MARCS and Auer (1971): ray-by-ray Feautrier formal
solutions along impact-parameter rays give the variable Eddington factor
f = K/J, the sphericity factor q and the surface ratio h = H/J.  With those
fixed, the second-order moment equation

    d²(f q r² J)/dX² = (r²/q) ε (J − B),    dX = −q χ dr,

includes isotropic coherent scattering exactly.  A few alternating formal
and moment solutions converge J, H and the Eddington factors.  All loops
are compiled with numba and run in parallel over wavelength.

Arrays are depth-major: shape (n_depth, n_wavelength), with depth index 0
at the outer boundary.  Radii are in cm, extinction per cm and intensities
per unit wavelength (any consistent unit).
"""

from dataclasses import dataclass
import math

import numpy as np
import numba
from numba import njit, prange


@dataclass
class Geometry:
    radius: np.ndarray        # (n,) cm, decreasing inward
    ray_shells: np.ndarray    # (n_ray, n) shell index along each ray, -1 padded
    ray_length: np.ndarray    # (n_ray,) number of points on each ray
    ray_dz: np.ndarray        # (n_ray, n) path length between points i and i+1
    ray_core: np.ndarray      # (n_ray,) True when the ray reaches the inner boundary
    ray_mu_core: np.ndarray   # (n_ray,) direction cosine at the inner boundary
    weight_j: np.ndarray      # (n_ray, n) quadrature weights for J at each shell
    weight_k: np.ndarray      # (n_ray, n) weights for K
    weight_h: np.ndarray      # (n_ray,) weights for the surface flux H
    spherical: bool
    ray_mu_surface: np.ndarray = None  # (n_ray,) direction cosine at the outer shell


def _trapezoid_weights(mu):
    """Trapezoid weights for points mu (ascending)."""
    w = np.zeros(len(mu))
    d = np.diff(mu)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


def spherical_geometry(radius, core_rays=12):
    """Tangent rays at every shell plus core rays through the inner boundary."""
    r = np.asarray(radius, dtype=float)
    n = len(r)
    rc = r[-1]
    # Core rays: uniform in mu at the inner boundary, including mu = 1.
    mu_c = np.linspace(1.0, 0.0, core_rays + 1)[:-1]
    mu_c = np.sort(np.concatenate([mu_c, [0.5 * mu_c[-1]]]))[::-1]
    p_core = rc * np.sqrt(1 - mu_c**2)
    impacts = np.concatenate([p_core, r[::-1]])  # ascending p, last is r[0]
    core = np.concatenate([np.ones(len(p_core), bool), np.zeros(n, bool)])
    n_ray = len(impacts)
    shells = -np.ones((n_ray, n), np.int64)
    length = np.zeros(n_ray, np.int64)
    dz = np.zeros((n_ray, n))
    mu_core = np.zeros(n_ray)
    for j, p in enumerate(impacts):
        if core[j]:
            ks = np.arange(n)
            mu_core[j] = math.sqrt(max(0.0, 1 - (p / rc)**2))
        else:
            kmax = n - 1 - (j - len(p_core))
            ks = np.arange(kmax + 1)
        z = np.sqrt(np.maximum(r[ks]**2 - p**2, 0.0))
        shells[j, :len(ks)] = ks
        length[j] = len(ks)
        dz[j, :len(ks) - 1] = z[:-1] - z[1:]
    # Angular quadrature at each shell: rays with p <= r_k.
    wj = np.zeros((n_ray, n))
    wk = np.zeros((n_ray, n))
    for k in range(n):
        rays = [j for j in range(n_ray) if length[j] > k]
        mu = np.sqrt(np.maximum(1 - (impacts[rays] / r[k])**2, 0.0))
        order = np.argsort(mu)
        w = _trapezoid_weights(mu[order])
        for idx, wt, m in zip(np.array(rays)[order], w, mu[order]):
            wj[idx, k] = wt
            wk[idx, k] = wt * m * m
    mu0 = np.sqrt(np.maximum(1 - (impacts / r[0])**2, 0.0))
    order = np.argsort(mu0)
    w0 = np.zeros(n_ray)
    w0[order] = _trapezoid_weights(mu0[order]) * mu0[order]
    return Geometry(r, shells, length, dz, core, mu_core, wj, wk, w0, True, mu0)


def plane_parallel_geometry(depth, n_mu=8):
    """Gauss–Legendre angles on a plane-parallel depth grid (``depth`` in cm, increasing)."""
    z = np.asarray(depth, dtype=float)
    n = len(z)
    x, w = np.polynomial.legendre.leggauss(2 * n_mu)
    mu, w = x[n_mu:], w[n_mu:]
    n_ray = n_mu
    shells = np.tile(np.arange(n), (n_ray, 1))
    length = np.full(n_ray, n)
    dz = np.zeros((n_ray, n))
    for j in range(n_ray):
        dz[j, :n - 1] = np.diff(z) / mu[j]
    wj = np.tile(w[:, None], (1, n))
    wk = wj * (mu**2)[:, None]
    r = -z  # decreasing inward, so radius differences are depth steps
    return Geometry(r, shells, length, dz, np.ones(n_ray, bool), mu.copy(), wj, wk, w * mu,
                    False, mu.copy())


# ---------------------------------------------------------------------------
# Compiled kernels.
#
# Arrays are depth-major (n, nλ).  Each thread works on a contiguous range
# of wavelengths with scratch arrays allocated once.  The formal and moment
# solutions advance _W neighbouring wavelengths together, so their
# tridiagonal recurrences run in SIMD lanes instead of one serial chain per
# wavelength; the linearization works on wavelength-major copies (nλ, n),
# where each wavelength's n×n response matrix stays in cache.  The
# arithmetic per wavelength is that of the original one-wavelength kernels.


def _nchunk(nl):
    return max(1, min(numba.get_num_threads(), nl))


@njit(cache=True, parallel=True)
def _transpose(a):
    n, nl = a.shape
    out = np.empty((nl, n))
    nblock = (nl + 63) // 64
    for blk in prange(nblock):
        l0 = blk * 64
        l1 = min(nl, l0 + 64)
        for k in range(n):
            for l in range(l0, l1):
                out[l, k] = a[k, l]
    return out


def _lm(a):
    """Wavelength-major contiguous copy of a depth-major (n, nλ) array."""
    return _transpose(np.asarray(a, dtype=np.float64))


_W = 8   # wavelengths solved together (independent recurrences fill the SIMD lanes)


@njit(cache=True, fastmath=False)
def _formal_block(chi, source, planck, l0, nw, ray_shells, ray_length, ray_dz, ray_core,
                  ray_mu_core, wj, wk, weight_h, ray_mu_surface, top_tau, J, K, H,
                  dtau, s, u, b, c, d, inner, incident):
    n_ray = ray_shells.shape[0]
    for w in range(nw):
        H[l0 + w] = 0.0
    for j in range(n_ray):
        m = ray_length[j]
        for i in range(m):
            k = ray_shells[j, i]
            for w in range(nw):
                s[i, w] = source[k, l0 + w]
        for i in range(m - 1):
            k0 = ray_shells[j, i]
            k1 = ray_shells[j, i + 1]
            dz = ray_dz[j, i]
            for w in range(nw):
                dtau[i, w] = max(0.5 * (chi[k0, l0 + w] + chi[k1, l0 + w]) * dz, 1e-12)
        if ray_core[j]:
            kb = ray_shells[j, m - 1]
            # radial optical depth of the last step: the ray step times mu
            mu = max(ray_mu_core[j], 1e-6)
            for w in range(nw):
                dtr_rad = dtau[m - 2, w] * mu
                grad = (planck[kb, l0 + w] - planck[kb - 1, l0 + w]) / max(dtr_rad, 1e-12)
                inner[w] = planck[kb, l0 + w] + mu * grad
        else:
            for w in range(nw):
                inner[w] = 0.0
        mus = max(ray_mu_surface[j], 1e-3)
        for w in range(nw):
            tt = top_tau[l0 + w]
            incident[w] = s[0, w] * (1.0 - math.exp(-tt / mus)) if tt > 0.0 else 0.0
        if m == 1:
            for w in range(nw):
                u[0, w] = incident[w]
        else:
            # Feautrier equations, assembled and eliminated in one sweep
            # Surface: (u1 - u0)/dt = u0 - I⁻ + dt/2 (u0 - S0)
            for w in range(nw):
                dt = dtau[0, w]
                b[0, w] = 1.0 / dt + 1.0 + 0.5 * dt
                c[0, w] = -1.0 / dt
                d[0, w] = 0.5 * dt * s[0, w] + incident[w]
            for i in range(1, m - 1):
                for w in range(nw):
                    dm = dtau[i - 1, w]
                    dp = dtau[i, w]
                    di = 0.5 * (dm + dp)
                    ai = -1.0 / (dm * di)
                    ci = -1.0 / (dp * di)
                    c[i, w] = ci
                    f = ai / b[i - 1, w]
                    b[i, w] = (1.0 - ai - ci) - f * c[i - 1, w]
                    d[i, w] = s[i, w] - f * d[i - 1, w]
            core = ray_core[j]
            for w in range(nw):
                dt = dtau[m - 2, w]
                ai = -1.0 / dt
                if core:
                    # (u_m - u_{m-1})/dt = I+ - u_m - dt/2 (u_m - S_m)
                    bm = 1.0 / dt + 1.0 + 0.5 * dt
                    dmm = inner[w] + 0.5 * dt * s[m - 1, w]
                else:
                    # symmetry at the tangent point: du/dt = 0
                    bm = 1.0 / dt + 0.5 * dt
                    dmm = 0.5 * dt * s[m - 1, w]
                f = ai / b[m - 2, w]
                bb = bm - f * c[m - 2, w]
                u[m - 1, w] = (dmm - f * d[m - 2, w]) / bb
            for i in range(m - 2, -1, -1):
                for w in range(nw):
                    u[i, w] = (d[i, w] - c[i, w] * u[i + 1, w]) / b[i, w]
        for i in range(m):
            k = ray_shells[j, i]
            a1 = wj[j, i]
            a2 = wk[j, i]
            for w in range(nw):
                J[k, l0 + w] += a1 * u[i, w]
                K[k, l0 + w] += a2 * u[i, w]
        hw = weight_h[j]
        for w in range(nw):
            H[l0 + w] += hw * (u[0, w] - incident[w])


@njit(cache=True, parallel=True)
def _formal_dm(chi, source, planck, ray_shells, ray_length, ray_dz, ray_core, ray_mu_core,
               weight_j, weight_k, weight_h, ray_mu_surface, top_tau, nchunk):
    """Formal solution on depth-major arrays (n, nλ)."""
    n, nl = chi.shape
    n_ray = ray_shells.shape[0]
    J = np.zeros((n, nl))
    K = np.zeros((n, nl))
    H = np.zeros(nl)
    wj = np.zeros((n_ray, n))
    wk = np.zeros((n_ray, n))
    for j in range(n_ray):
        for i in range(ray_length[j]):
            wj[j, i] = weight_j[j, ray_shells[j, i]]
            wk[j, i] = weight_k[j, ray_shells[j, i]]
    nblock = (nl + _W - 1) // _W
    for t in prange(nchunk):
        lo = t * nblock // nchunk
        hi = (t + 1) * nblock // nchunk
        dtau = np.zeros((n, _W))
        s = np.zeros((n, _W))
        u = np.zeros((n, _W))
        b = np.zeros((n, _W))
        c = np.zeros((n, _W))
        d = np.zeros((n, _W))
        inner = np.zeros(_W)
        incident = np.zeros(_W)
        for blk in range(lo, hi):
            l0 = blk * _W
            nw = min(_W, nl - l0)
            _formal_block(chi, source, planck, l0, nw, ray_shells, ray_length, ray_dz, ray_core,
                          ray_mu_core, wj, wk, weight_h, ray_mu_surface, top_tau, J, K, H,
                          dtau, s, u, b, c, d, inner, incident)
    return J, K, H


def formal_solution(chi, source, planck, ray_shells, ray_length, ray_dz, ray_core,
                    ray_mu_core, weight_j, weight_k, weight_h, ray_mu_surface, top_tau):
    """Return J, K (n, nλ) and surface H (nλ) for given extinction and source.

    ``top_tau`` (nλ) is the radial optical depth above the outermost shell;
    that material is taken to have the source function of the top layer."""
    f64 = lambda x: np.ascontiguousarray(x, dtype=np.float64)
    return _formal_dm(f64(chi), f64(source), f64(planck), ray_shells, ray_length, ray_dz,
                      ray_core, ray_mu_core, weight_j, weight_k, weight_h, ray_mu_surface,
                      f64(top_tau), _nchunk(chi.shape[1]))


@njit(cache=True)
def _sphericity_into(radius, logr2, f, spherical, q, lnqr2):
    n = radius.shape[0]
    if not spherical:
        for k in range(n):
            q[k] = 1.0
        return
    # ln(q r²) = ∫_{r_c}^{r} (3f - 1)/(f r') dr' + ln r_c² ; q(r_c) = 1
    lnqr2[n - 1] = logr2[n - 1]
    for k in range(n - 2, -1, -1):
        g0 = (3 * f[k] - 1) / (f[k] * radius[k])
        g1 = (3 * f[k + 1] - 1) / (f[k + 1] * radius[k + 1])
        lnqr2[k] = lnqr2[k + 1] + 0.5 * (g0 + g1) * (radius[k] - radius[k + 1])
    for k in range(n):
        q[k] = math.exp(lnqr2[k] - logr2[k])


@njit(cache=True)
def sphericity(radius, f, spherical):
    """Sphericity factor q (Auer 1971) for one wavelength column f (n,)."""
    n = radius.shape[0]
    q = np.ones(n)
    logr2 = np.empty(n)
    for k in range(n):
        logr2[k] = 2 * math.log(radius[k]) if spherical else 0.0
    _sphericity_into(radius, logr2, f, spherical, q, np.zeros(n))
    return q


@njit(cache=True)
def _moment_matrix(radius, r2, chi, eps, f, q, h, planck, a, b, c, d, dx):
    """Tridiagonal moment equation for one wavelength (rows of the
    wavelength-major arrays: chi, eps, f, planck all (n,))."""
    n = radius.shape[0]
    for k in range(n - 1):
        dr = abs(radius[k] - radius[k + 1])
        dx[k] = 0.5 * (q[k] * chi[k] + q[k + 1] * chi[k + 1]) * dr
    # Interior: (y_{k+1}-y_k)/dx+ - (y_k-y_{k-1})/dx- = Δ_k (r²/q) ε (J - B)
    for k in range(1, n - 1):
        dm = dx[k - 1]
        dp = dx[k]
        dk = 0.5 * (dm + dp)
        coef = dk * r2[k] / q[k] * eps[k]
        a[k] = f[k - 1] * q[k - 1] * r2[k - 1] / dm
        c[k] = f[k + 1] * q[k + 1] * r2[k + 1] / dp
        b[k] = -f[k] * q[k] * r2[k] * (1 / dm + 1 / dp) - coef
        d[k] = -coef * planck[k]
    # Top: (y1 - y0)/dx = r² h J0 + dx/2 (r²/q) ε (J0 - B0)
    dt = dx[0]
    coef = 0.5 * dt * r2[0] / q[0] * eps[0]
    b[0] = -f[0] * q[0] * r2[0] / dt - r2[0] * h - coef
    c[0] = f[1] * q[1] * r2[1] / dt
    d[0] = -coef * planck[0]
    # Bottom: (y_n - y_{n-1})/dx = r² H_b - dx/2 (r²/q) ε (J - B)
    dt = dx[n - 2]
    coef = 0.5 * dt * r2[n - 1] / q[n - 1] * eps[n - 1]
    hb = (planck[n - 1] - planck[n - 2]) / (3 * dt)
    a[n - 1] = -f[n - 2] * q[n - 2] * r2[n - 2] / dt
    b[n - 1] = f[n - 1] * q[n - 1] * r2[n - 1] / dt + coef
    d[n - 1] = r2[n - 1] * hb + coef * planck[n - 1]


@njit(cache=True)
def _radial_factors(radius, spherical):
    n = radius.shape[0]
    r2 = np.ones(n)
    logr2 = np.zeros(n)
    rm2 = np.ones(n - 1)
    if spherical:
        for k in range(n):
            r2[k] = radius[k] * radius[k]
            logr2[k] = 2 * math.log(radius[k])
        for k in range(n - 1):
            rm2[k] = (0.5 * (radius[k] + radius[k + 1]))**2
    return r2, logr2, rm2


@njit(cache=True)
def _moment_block(radius, r2, logr2, rm2, spherical, chi, eps, feddington, hsurf, planck, l0, nw,
                  J, Hint, Q, a, b, c, d, dx, lnq):
    """Moment equation for wavelengths l0 .. l0+nw-1 of depth-major arrays."""
    n = radius.shape[0]
    # sphericity factor q (Auer 1971): ln(q r²) = ∫ (3f − 1)/(f r') dr' + ln r_c²
    if spherical:
        for w in range(nw):
            lnq[n - 1, w] = logr2[n - 1]
        for k in range(n - 2, -1, -1):
            for w in range(nw):
                f0 = feddington[k, l0 + w]
                f1 = feddington[k + 1, l0 + w]
                g0 = (3 * f0 - 1) / (f0 * radius[k])
                g1 = (3 * f1 - 1) / (f1 * radius[k + 1])
                lnq[k, w] = lnq[k + 1, w] + 0.5 * (g0 + g1) * (radius[k] - radius[k + 1])
        for k in range(n):
            for w in range(nw):
                Q[k, l0 + w] = math.exp(lnq[k, w] - logr2[k])
    else:
        for k in range(n):
            for w in range(nw):
                Q[k, l0 + w] = 1.0
    for k in range(n - 1):
        dr = abs(radius[k] - radius[k + 1])
        for w in range(nw):
            l = l0 + w
            dx[k, w] = 0.5 * (Q[k, l] * chi[k, l] + Q[k + 1, l] * chi[k + 1, l]) * dr
    # Interior: (y_{k+1}-y_k)/dx+ - (y_k-y_{k-1})/dx- = Δ_k (r²/q) ε (J - B)
    for k in range(1, n - 1):
        for w in range(nw):
            l = l0 + w
            dm = dx[k - 1, w]
            dp = dx[k, w]
            dk = 0.5 * (dm + dp)
            coef = dk * r2[k] / Q[k, l] * eps[k, l]
            a[k, w] = feddington[k - 1, l] * Q[k - 1, l] * r2[k - 1] / dm
            c[k, w] = feddington[k + 1, l] * Q[k + 1, l] * r2[k + 1] / dp
            b[k, w] = -feddington[k, l] * Q[k, l] * r2[k] * (1 / dm + 1 / dp) - coef
            d[k, w] = -coef * planck[k, l]
    for w in range(nw):
        l = l0 + w
        # Top: (y1 - y0)/dx = r² h J0 + dx/2 (r²/q) ε (J0 - B0)
        dt = dx[0, w]
        coef = 0.5 * dt * r2[0] / Q[0, l] * eps[0, l]
        b[0, w] = -feddington[0, l] * Q[0, l] * r2[0] / dt - r2[0] * hsurf[l] - coef
        c[0, w] = feddington[1, l] * Q[1, l] * r2[1] / dt
        d[0, w] = -coef * planck[0, l]
        # Bottom: (y_n - y_{n-1})/dx = r² H_b - dx/2 (r²/q) ε (J - B)
        dt = dx[n - 2, w]
        coef = 0.5 * dt * r2[n - 1] / Q[n - 1, l] * eps[n - 1, l]
        hb = (planck[n - 1, l] - planck[n - 2, l]) / (3 * dt)
        a[n - 1, w] = -feddington[n - 2, l] * Q[n - 2, l] * r2[n - 2] / dt
        b[n - 1, w] = feddington[n - 1, l] * Q[n - 1, l] * r2[n - 1] / dt + coef
        d[n - 1, w] = r2[n - 1] * hb + coef * planck[n - 1, l]
    # Thomas algorithm
    for i in range(1, n):
        for w in range(nw):
            f = a[i, w] / b[i - 1, w]
            b[i, w] -= f * c[i - 1, w]
            d[i, w] -= f * d[i - 1, w]
    for w in range(nw):
        J[n - 1, l0 + w] = d[n - 1, w] / b[n - 1, w]
    for i in range(n - 2, -1, -1):
        for w in range(nw):
            J[i, l0 + w] = (d[i, w] - c[i, w] * J[i + 1, l0 + w]) / b[i, w]
    for k in range(n - 1):
        for w in range(nw):
            l = l0 + w
            y1 = feddington[k + 1, l] * Q[k + 1, l] * r2[k + 1] * J[k + 1, l]
            y0 = feddington[k, l] * Q[k, l] * r2[k] * J[k, l]
            Hint[k, l] = (y1 - y0) / (dx[k, w] * rm2[k])


@njit(cache=True, parallel=True)
def _moment_dm(radius, chi, eps, feddington, hsurf, planck, spherical, nchunk):
    """Moment solution on depth-major arrays (n, nλ)."""
    n, nl = chi.shape
    J = np.zeros((n, nl))
    Hint = np.zeros((n - 1, nl))
    Q = np.ones((n, nl))
    r2, logr2, rm2 = _radial_factors(radius, spherical)
    nblock = (nl + _W - 1) // _W
    for t in prange(nchunk):
        lo = t * nblock // nchunk
        hi = (t + 1) * nblock // nchunk
        a = np.zeros((n, _W))
        b = np.zeros((n, _W))
        c = np.zeros((n, _W))
        d = np.zeros((n, _W))
        dx = np.zeros((n, _W))
        lnq = np.zeros((n, _W))
        for blk in range(lo, hi):
            l0 = blk * _W
            nw = min(_W, nl - l0)
            _moment_block(radius, r2, logr2, rm2, spherical, chi, eps, feddington, hsurf, planck,
                          l0, nw, J, Hint, Q, a, b, c, d, dx, lnq)
    return J, Hint, Q


def moment_solution(radius, chi, eps, feddington, hsurf, planck, spherical):
    """Solve the moment equation; return J (n, nλ), interface H (n-1, nλ), q (n, nλ)."""
    f64 = lambda x: np.ascontiguousarray(x, dtype=np.float64)
    r = np.asarray(radius, dtype=np.float64)
    d = np.diff(r)
    if not np.all(np.isfinite(r)) or not (np.all(d < 0) or np.all(d > 0)):
        # the compiled kernel would divide by zero (and surface as SystemError)
        raise RuntimeError("depth scale collapsed (layers with zero or negative thickness)")
    return _moment_dm(f64(radius), f64(chi), f64(eps), f64(feddington), f64(hsurf), f64(planck),
                      spherical, _nchunk(chi.shape[1]))


@njit(cache=True, parallel=True)
def _linearize_lm(radius, chi, eps, kappa, dkappa, feddington, hsurf, planck, dplanck, J, Hint,
                  dlnchi, weights, spherical, chi_terms, dlnchi_j, nchunk):
    nl, n = chi.shape
    r2, logr2, rm2 = _radial_factors(radius, spherical)
    re_p = np.zeros((nchunk, n))
    dre_p = np.zeros((nchunk, n, n))     # [t, e, k] = ∂RE_k/∂T_e
    f_p = np.zeros((nchunk, n - 1))
    df_p = np.zeros((nchunk, n, n - 1))  # [t, e, k] = ∂F_k/∂T_e
    for t in prange(nchunk):
        lo = t * nl // nchunk
        hi = (t + 1) * nl // nchunk
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)
        dx = np.zeros(n - 1)
        q = np.zeros(n)
        lnq = np.zeros(n)
        coefs = np.zeros(n)
        wl = np.zeros(n)
        ib = np.zeros(n)
        G = np.zeros((n, n))      # G[col, row]: column col of the inverse
        dJ = np.zeros((n, n))     # dJ[e, k] = ∂J_k/∂T_e
        rhs = np.zeros(n)
        for l in range(lo, hi):
            w = weights[l]
            f = feddington[l]
            ch = chi[l]
            ep = eps[l]
            pl = planck[l]
            dpl = dplanck[l]
            kap = kappa[l]
            Jl = J[l]
            _sphericity_into(radius, logr2, f, spherical, q, lnq)
            _moment_matrix(radius, r2, ch, ep, f, q, hsurf[l], pl, a, b, c, d, dx)
            for k in range(1, n - 1):
                coefs[k] = 0.5 * (dx[k - 1] + dx[k]) * r2[k] / q[k] * ep[k]
            coefs[0] = 0.5 * dx[0] * r2[0] / q[0] * ep[0]
            coefs[n - 1] = 0.5 * dx[n - 2] * r2[n - 1] / q[n - 1] * ep[n - 1]
            # inverse of the tridiagonal operator: factor once, then one
            # forward/back substitution per unit column
            for i in range(1, n):
                wl[i] = a[i] / b[i - 1]
                b[i] -= wl[i] * c[i - 1]
            for i in range(n):
                ib[i] = 1.0 / b[i]
            for col in range(n):
                g = G[col]
                for i in range(col):
                    d[i] = 0.0
                d[col] = 1.0
                for i in range(col + 1, n):
                    d[i] = -wl[i] * d[i - 1]
                g[n - 1] = d[n - 1] * ib[n - 1]
                for i in range(n - 2, -1, -1):
                    g[i] = (d[i] - c[i] * g[i + 1]) * ib[i]
            hb = r2[n - 1] / (3 * dx[n - 2])
            for e in range(n):
                if e == n - 1:
                    rhs[e] = (coefs[e] + hb) * dpl[e]
                else:
                    rhs[e] = -coefs[e] * dpl[e]
            for e in range(n):
                ge = G[e]
                de = dJ[e]
                re_ = rhs[e]
                for k in range(n):
                    de[k] = ge[k] * re_
            extra = -hb * dpl[n - 2]
            gl = G[n - 1]
            de = dJ[n - 2]
            for k in range(n):
                de[k] += gl[k] * extra
            if chi_terms:
                # ∂R/∂dx_i for each row using step i, R = M J − d; then
                # dJ[e] −= G (∂R/∂dx_i)(∂dx_i/∂lnχ_e) dlnchi_e
                for e in range(n):
                    se = dlnchi_j[l, e]
                    if se == 0.0:
                        continue
                    de = dJ[e]
                    for i in range(max(e - 1, 0), min(e, n - 2) + 1):
                        sx = q[i] * ch[i] + q[i + 1] * ch[i + 1]
                        ddx = dx[i] * q[e] * ch[e] / sx * se
                        di2 = 1.0 / (dx[i] * dx[i])
                        yi = f[i] * q[i] * r2[i] * Jl[i]
                        yj = f[i + 1] * q[i + 1] * r2[i + 1] * Jl[i + 1]
                        # row i (uses dx[i] as its outer step: top row or "dp")
                        ri = -(yj - yi) * di2 - 0.5 * r2[i] / q[i] * ep[i] * (Jl[i] - pl[i])
                        # row i+1 (uses dx[i] as its inner step: "dm" or bottom row)
                        j = i + 1
                        if j == n - 1:
                            rj = (-(yj - yi) * di2 + 0.5 * r2[j] / q[j] * ep[j] * (Jl[j] - pl[j])
                                  + r2[j] * (pl[j] - pl[j - 1]) / 3.0 * di2)
                        else:
                            rj = -(yi - yj) * di2 - 0.5 * r2[j] / q[j] * ep[j] * (Jl[j] - pl[j])
                        gi = G[i]
                        gj = G[j]
                        for k in range(n):
                            de[k] -= (gi[k] * ri + gj[k] * rj) * ddx
            # radiative-equilibrium rows
            for k in range(n):
                wk = w * kap[k]
                re_p[t, k] += wk * (Jl[k] - pl[k])
                wl[k] = wk          # reuse as Σ weights
            for e in range(n):
                de = dJ[e]
                acc = dre_p[t, e]
                for k in range(n):
                    acc[k] += wl[k] * de[k]
            dk = dkappa[l]
            for k in range(n):
                dre_p[t, k, k] += w * (dk[k] * (Jl[k] - pl[k]) - kap[k] * dpl[k])
            # interface fluxes
            Hl = Hint[l]
            dl = dlnchi[l]
            for k in range(n - 1):
                f_p[t, k] += w * Hl[k]
                denom = dx[k] * rm2[k]
                y0 = f[k] * q[k] * r2[k]
                y1 = f[k + 1] * q[k + 1] * r2[k + 1]
                coefs[k] = w * y1 / denom   # reuse as flux-row factors
                d[k] = w * y0 / denom
            for e in range(n):
                de = dJ[e]
                acc = df_p[t, e]
                for k in range(n - 1):
                    acc[k] += coefs[k] * de[k + 1] - d[k] * de[k]
            for k in range(n - 1):
                sx = q[k] * ch[k] + q[k + 1] * ch[k + 1]
                df_p[t, k, k] -= w * Hl[k] * q[k] * ch[k] * dl[k] / sx
                df_p[t, k + 1, k] -= w * Hl[k] * q[k + 1] * ch[k + 1] * dl[k + 1] / sx
    return re_p.sum(axis=0), dre_p.sum(axis=0), f_p.sum(axis=0), df_p.sum(axis=0)


def linearize(radius, chi, eps, kappa, dkappa, feddington, hsurf, planck, dplanck, J, Hint,
              dlnchi, weights, spherical, chi_terms=False, dlnchi_j=None, gpu=None):
    """Response of the energy constraints to temperature changes at each depth.

    Holding the Eddington factors, ε and the optical-depth scale of the
    moment equation fixed, J responds to the Planck function through the
    inverse of the moment operator.  The interface fluxes also respond to
    the local change of extinction.  With ``chi_terms`` J also responds to
    the change of the optical-depth steps (dlnchi: χ_λ/χ_R per K at each
    layer, ``dlnchi_j``, which may be dlnchi restricted to some layers),
    which couples a layer's temperature to J in the layers above and below
    it.  Returns

      RE  (n,)      Σ_λ w κ (J − B)       κ = absorption per gram
      dRE (n, n)    ∂RE_k/∂T_e
      F   (n-1,)    Σ_λ w H_{k+½}
      dF  (n-1, n)  ∂F_k/∂T_e

    Arrays are depth-major (n, nλ); wavelength-major (nλ, n) copies are
    also accepted through ``_linearize_lm``.  ``gpu`` (a gpu.Backend) runs
    it on a CUDA device.
    """
    if gpu is not None:
        return gpu.linearize(radius, chi, eps, kappa, dkappa, feddington, hsurf, planck, dplanck,
                             J, Hint, dlnchi, weights, spherical, bool(chi_terms),
                             dlnchi_j if chi_terms else None)
    lm = {name: _lm(arr) for name, arr in
          (("chi", chi), ("eps", eps), ("kappa", kappa), ("dkappa", dkappa),
           ("f", feddington), ("B", planck), ("dB", dplanck), ("J", J), ("H", Hint),
           ("dlnchi", dlnchi))}
    if chi_terms:
        lm["dlnchi_j"] = lm["dlnchi"] if dlnchi_j is None or dlnchi_j is dlnchi else _lm(dlnchi_j)
    else:
        lm["dlnchi_j"] = np.zeros((1, 1))
    re, dre, f, df = _linearize_lm(np.asarray(radius, dtype=np.float64), lm["chi"], lm["eps"],
                                   lm["kappa"], lm["dkappa"], lm["f"],
                                   np.ascontiguousarray(hsurf, dtype=np.float64), lm["B"], lm["dB"],
                                   lm["J"], lm["H"], lm["dlnchi"],
                                   np.ascontiguousarray(weights, dtype=np.float64), spherical,
                                   bool(chi_terms), lm["dlnchi_j"], _nchunk(chi.shape[1]))
    return re, dre.T.copy(), f, df.T.copy()


def solve(geometry, chi, eps, planck, feddington=None, hsurf=None, iterations=3, top_tau=None,
          gpu=None):
    """Iterate formal and moment solutions; return a result dict.

    ``gpu`` (a gpu.Backend) runs the same iteration on a CUDA device."""
    n, nl = chi.shape
    if top_tau is None:
        top_tau = np.zeros(nl)
    if feddington is None:
        feddington = np.full((n, nl), 1.0 / 3.0)
    if hsurf is None:
        hsurf = np.full(nl, 0.5)
    if gpu is not None:
        return gpu.solve(geometry, np.asarray(chi, dtype=np.float64), np.asarray(eps, dtype=np.float64),
                         np.asarray(planck, dtype=np.float64), np.asarray(feddington, dtype=np.float64),
                         np.asarray(hsurf, dtype=np.float64), iterations,
                         np.asarray(top_tau, dtype=np.float64))
    g = geometry
    J = None
    for it in range(iterations):
        J, Hint, Q = moment_solution(g.radius, chi, eps, feddington, hsurf, planck, g.spherical)
        source = eps * planck + (1 - eps) * J
        Jf, Kf, Hs = formal_solution(chi, source, planck, g.ray_shells, g.ray_length, g.ray_dz,
                                     g.ray_core, g.ray_mu_core, g.weight_j, g.weight_k, g.weight_h,
                                     g.ray_mu_surface, top_tau)
        with np.errstate(divide="ignore", invalid="ignore"):
            fe = np.where(Jf > 0, Kf / Jf, 1.0 / 3.0)
            hs = np.where(Jf[0] > 0, Hs / Jf[0], 0.5)
        feddington = np.clip(fe, 0.05, 1.0)
        hsurf = np.clip(hs, 0.05, 1.0)
    J, Hint, Q = moment_solution(g.radius, chi, eps, feddington, hsurf, planck, g.spherical)
    return {"J": J, "H": Hint, "q": Q, "f": feddington, "h": hsurf, "H_surface": hsurf * J[0],
            "J_formal": Jf}
