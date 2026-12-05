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


@njit(cache=True)
def _solve_ray(m, dtau, source, inner_intensity, core, u, incident=0.0):
    """Feautrier solution on one ray with m points. dtau has m-1 entries.

    ``incident`` is the inward intensity I⁻ at the outer point."""
    a = np.zeros(m)
    b = np.zeros(m)
    c = np.zeros(m)
    d = np.zeros(m)
    if m == 1:
        u[0] = incident
        return
    # Surface: (u1 - u0)/dt = u0 - I⁻ + dt/2 (u0 - S0)
    dt = dtau[0]
    b[0] = 1.0 / dt + 1.0 + 0.5 * dt
    c[0] = -1.0 / dt
    d[0] = 0.5 * dt * source[0] + incident
    for i in range(1, m - 1):
        dm = dtau[i - 1]
        dp = dtau[i]
        di = 0.5 * (dm + dp)
        a[i] = -1.0 / (dm * di)
        c[i] = -1.0 / (dp * di)
        b[i] = 1.0 - a[i] - c[i]
        d[i] = source[i]
    dt = dtau[m - 2]
    a[m - 1] = -1.0 / dt
    if core:
        # (u_m - u_{m-1})/dt = I+ - u_m - dt/2 (u_m - S_m)
        b[m - 1] = 1.0 / dt + 1.0 + 0.5 * dt
        d[m - 1] = inner_intensity + 0.5 * dt * source[m - 1]
    else:
        # symmetry at the tangent point: du/dt = 0
        b[m - 1] = 1.0 / dt + 0.5 * dt
        d[m - 1] = 0.5 * dt * source[m - 1]
    # Thomas algorithm
    for i in range(1, m):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    u[m - 1] = d[m - 1] / b[m - 1]
    for i in range(m - 2, -1, -1):
        u[i] = (d[i] - c[i] * u[i + 1]) / b[i]


@njit(cache=True, parallel=True)
def formal_solution(chi, source, planck, ray_shells, ray_length, ray_dz, ray_core,
                    ray_mu_core, weight_j, weight_k, weight_h, ray_mu_surface, top_tau):
    """Return J, K (n, nλ) and surface H (nλ) for given extinction and source.

    ``top_tau`` (nλ) is the radial optical depth above the outermost shell;
    that material is taken to have the source function of the top layer."""
    n, nl = chi.shape
    n_ray = ray_shells.shape[0]
    J = np.zeros((n, nl))
    K = np.zeros((n, nl))
    H = np.zeros(nl)
    for l in prange(nl):
        dtau = np.zeros(n)
        s = np.zeros(n)
        u = np.zeros(n)
        # Inner boundary diffusion gradient dB/dτ (radial).
        dtr = 0.5 * (chi[n - 1, l] + chi[n - 2, l])
        for j in range(n_ray):
            m = ray_length[j]
            for i in range(m):
                k = ray_shells[j, i]
                s[i] = source[k, l]
            for i in range(m - 1):
                k0 = ray_shells[j, i]
                k1 = ray_shells[j, i + 1]
                dtau[i] = max(0.5 * (chi[k0, l] + chi[k1, l]) * ray_dz[j, i], 1e-12)
            inner = 0.0
            if ray_core[j]:
                kb = ray_shells[j, m - 1]
                # radial optical depth of the last radial step
                # use the last ray step converted to radial with mu
                mu = max(ray_mu_core[j], 1e-6)
                dtr_rad = dtau[m - 2] * mu
                grad = (planck[kb, l] - planck[kb - 1, l]) / max(dtr_rad, 1e-12)
                inner = planck[kb, l] + mu * grad
            incident = 0.0
            if top_tau[l] > 0.0:
                mus = max(ray_mu_surface[j], 1e-3)
                incident = s[0] * (1.0 - math.exp(-top_tau[l] / mus))
            _solve_ray(m, dtau, s, inner, ray_core[j], u, incident)
            for i in range(m):
                k = ray_shells[j, i]
                J[k, l] += weight_j[j, k] * u[i]
                K[k, l] += weight_k[j, k] * u[i]
            H[l] += weight_h[j] * (u[0] - incident)
    return J, K, H


@njit(cache=True)
def sphericity(radius, f, spherical):
    """Sphericity factor q (Auer 1971) for one wavelength column f (n,)."""
    n = radius.shape[0]
    q = np.ones(n)
    if not spherical:
        return q
    # ln(q r²) = ∫_{r_c}^{r} (3f - 1)/(f r') dr' + ln r_c² ; q(r_c) = 1
    lnqr2 = np.zeros(n)
    lnqr2[n - 1] = 2 * math.log(radius[n - 1])
    for k in range(n - 2, -1, -1):
        g0 = (3 * f[k] - 1) / (f[k] * radius[k])
        g1 = (3 * f[k + 1] - 1) / (f[k + 1] * radius[k + 1])
        lnqr2[k] = lnqr2[k + 1] + 0.5 * (g0 + g1) * (radius[k] - radius[k + 1])
    for k in range(n):
        q[k] = math.exp(lnqr2[k] - 2 * math.log(radius[k]))
    return q


@njit(cache=True)
def _moment_matrix(radius, chi, eps, f, q, h, planck, spherical, l, a, b, c, d, dx):
    """Assemble the tridiagonal moment equation for wavelength index l."""
    n = radius.shape[0]
    r2 = np.empty(n)
    for k in range(n):
        r2[k] = radius[k] * radius[k] if spherical else 1.0
    for k in range(n - 1):
        dr = abs(radius[k] - radius[k + 1])
        dx[k] = 0.5 * (q[k] * chi[k, l] + q[k + 1] * chi[k + 1, l]) * dr
    # Interior: (y_{k+1}-y_k)/dx+ - (y_k-y_{k-1})/dx- = Δ_k (r²/q) ε (J - B)
    for k in range(1, n - 1):
        dm = dx[k - 1]
        dp = dx[k]
        dk = 0.5 * (dm + dp)
        coef = dk * r2[k] / q[k] * eps[k, l]
        a[k] = f[k - 1] * q[k - 1] * r2[k - 1] / dm
        c[k] = f[k + 1] * q[k + 1] * r2[k + 1] / dp
        b[k] = -f[k] * q[k] * r2[k] * (1 / dm + 1 / dp) - coef
        d[k] = -coef * planck[k, l]
    # Top: (y1 - y0)/dx = r² h J0 + dx/2 (r²/q) ε (J0 - B0)
    dt = dx[0]
    coef = 0.5 * dt * r2[0] / q[0] * eps[0, l]
    b[0] = -f[0] * q[0] * r2[0] / dt - r2[0] * h - coef
    c[0] = f[1] * q[1] * r2[1] / dt
    d[0] = -coef * planck[0, l]
    # Bottom: (y_n - y_{n-1})/dx = r² H_b - dx/2 (r²/q) ε (J - B)
    dt = dx[n - 2]
    coef = 0.5 * dt * r2[n - 1] / q[n - 1] * eps[n - 1, l]
    hb = (planck[n - 1, l] - planck[n - 2, l]) / (3 * dt)
    a[n - 1] = -f[n - 2] * q[n - 2] * r2[n - 2] / dt
    b[n - 1] = f[n - 1] * q[n - 1] * r2[n - 1] / dt + coef
    d[n - 1] = r2[n - 1] * hb + coef * planck[n - 1, l]


@njit(cache=True)
def _thomas(a, b, c, d, x):
    n = b.shape[0]
    bb = b.copy()
    dd = d.copy()
    for i in range(1, n):
        w = a[i] / bb[i - 1]
        bb[i] -= w * c[i - 1]
        dd[i] -= w * dd[i - 1]
    x[n - 1] = dd[n - 1] / bb[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (dd[i] - c[i] * x[i + 1]) / bb[i]


@njit(cache=True, parallel=True)
def moment_solution(radius, chi, eps, feddington, hsurf, planck, spherical):
    """Solve the moment equation; return J (n, nλ), interface H (n-1, nλ), q (n, nλ)."""
    n, nl = chi.shape
    J = np.zeros((n, nl))
    Hint = np.zeros((n - 1, nl))
    Q = np.ones((n, nl))
    for l in prange(nl):
        f = feddington[:, l].copy()
        q = sphericity(radius, f, spherical)
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)
        dx = np.zeros(n - 1)
        x = np.zeros(n)
        _moment_matrix(radius, chi, eps, f, q, hsurf[l], planck, spherical, l, a, b, c, d, dx)
        _thomas(a, b, c, d, x)
        for k in range(n):
            J[k, l] = x[k]
            Q[k, l] = q[k]
        for k in range(n - 1):
            if spherical:
                rm2 = (0.5 * (radius[k] + radius[k + 1]))**2
            else:
                rm2 = 1.0
            qm = 0.5 * (q[k] + q[k + 1])
            y1 = f[k + 1] * q[k + 1] * (radius[k + 1]**2 if spherical else 1.0) * x[k + 1]
            y0 = f[k] * q[k] * (radius[k]**2 if spherical else 1.0) * x[k]
            Hint[k, l] = (y1 - y0) / (dx[k] * rm2)
    return J, Hint, Q


@njit(cache=True, parallel=True)
def linearize(radius, chi, eps, kappa, dkappa, feddington, hsurf, planck, dplanck, J, Hint,
              dlnchi, weights, spherical, chi_terms=False, dlnchi_j=None):
    """Response of the energy constraints to temperature changes at each depth.

    Holding the Eddington factors, ε and the optical-depth scale of the
    moment equation fixed, J responds to the Planck function through the
    inverse of the moment operator.  The interface fluxes also respond to
    the local change of extinction.  With ``chi_terms`` J also responds to
    the change of the optical-depth steps (dlnchi: χ_λ/χ_R per K at each
    layer, ``dlnchi_j``, which may be dlnchi restricted to some layers),
    which couples a layer's temperature to J in the layers above and below
    it; this enters the RE rows only.  Returns

      RE  (n,)      Σ_λ w κ (J − B)       κ = absorption per gram
      dRE (n, n)    ∂RE_k/∂T_e
      F   (n-1,)    Σ_λ w H_{k+½}
      dF  (n-1, n)  ∂F_k/∂T_e
    """
    n, nl = chi.shape
    nchunk = numba.get_num_threads()
    re_p = np.zeros((nchunk, n))
    dre_p = np.zeros((nchunk, n, n))
    f_p = np.zeros((nchunk, n - 1))
    df_p = np.zeros((nchunk, n - 1, n))
    for t in prange(nchunk):
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)
        dx = np.zeros(n - 1)
        G = np.zeros((n, n))
        coefs = np.zeros(n)
        r2 = np.ones(n)
        dJ = np.zeros((n, n))
        dJc = np.zeros((n, n))
        for l in range(t, nl, nchunk):
            w = weights[l]
            f = feddington[:, l].copy()
            q = sphericity(radius, f, spherical)
            _moment_matrix(radius, chi, eps, f, q, hsurf[l], planck, spherical, l, a, b, c, d, dx)
            for k in range(n):
                r2[k] = radius[k]**2 if spherical else 1.0
            for k in range(1, n - 1):
                coefs[k] = 0.5 * (dx[k - 1] + dx[k]) * r2[k] / q[k] * eps[k, l]
            coefs[0] = 0.5 * dx[0] * r2[0] / q[0] * eps[0, l]
            coefs[n - 1] = 0.5 * dx[n - 2] * r2[n - 1] / q[n - 1] * eps[n - 1, l]
            _tridiag_inverse(a, b, c, G)
            hb = r2[n - 1] / (3 * dx[n - 2])
            # dJ[k, e] = ∂J_k/∂T_e
            for e in range(n):
                if e == n - 1:
                    rhs = (coefs[e] + hb) * dplanck[e, l]
                else:
                    rhs = -coefs[e] * dplanck[e, l]
                for k in range(n):
                    dJ[k, e] = G[k, e] * rhs
                if e == n - 2:
                    extra = -hb * dplanck[e, l]
                    for k in range(n):
                        dJ[k, e] += G[k, n - 1] * extra
            if chi_terms:
                for k in range(n):
                    for e in range(n):
                        dJc[k, e] = 0.0
                # ∂R/∂dx_i for each row using step i, R = M J − d; then
                # dJ[:, e] −= G (∂R/∂dx_i)(∂dx_i/∂lnχ_e) dlnchi_e
                Jl = J[:, l]
                for e in range(n):
                    se = dlnchi_j[e, l]
                    if se == 0.0:
                        continue
                    for i in range(max(e - 1, 0), min(e, n - 2) + 1):
                        sx = q[i] * chi[i, l] + q[i + 1] * chi[i + 1, l]
                        ddx = dx[i] * q[e] * chi[e, l] / sx * se
                        di2 = 1.0 / (dx[i] * dx[i])
                        yi = f[i] * q[i] * r2[i] * Jl[i]
                        yj = f[i + 1] * q[i + 1] * r2[i + 1] * Jl[i + 1]
                        # row i (uses dx[i] as its outer step: top row or "dp")
                        ri = -(yj - yi) * di2 - 0.5 * r2[i] / q[i] * eps[i, l] * (Jl[i] - planck[i, l])
                        # row i+1 (uses dx[i] as its inner step: "dm" or bottom row)
                        j = i + 1
                        if j == n - 1:
                            rj = (-(yj - yi) * di2 + 0.5 * r2[j] / q[j] * eps[j, l] * (Jl[j] - planck[j, l])
                                  + r2[j] * (planck[j, l] - planck[j - 1, l]) / 3.0 * di2)
                        else:
                            rj = -(yi - yj) * di2 - 0.5 * r2[j] / q[j] * eps[j, l] * (Jl[j] - planck[j, l])
                        for k in range(n):
                            dJc[k, e] -= (G[k, i] * ri + G[k, j] * rj) * ddx
            for k in range(n):
                wk = w * kappa[k, l]
                re_p[t, k] += wk * (J[k, l] - planck[k, l])
                for e in range(n):
                    dre_p[t, k, e] += wk * (dJ[k, e] + dJc[k, e])
                dre_p[t, k, k] += w * (dkappa[k, l] * (J[k, l] - planck[k, l])
                                       - kappa[k, l] * dplanck[k, l])
            for k in range(n - 1):
                rm2 = (0.5 * (radius[k] + radius[k + 1]))**2 if spherical else 1.0
                qm = 0.5 * (q[k] + q[k + 1])
                denom = dx[k] * rm2
                f_p[t, k] += w * Hint[k, l]
                y0 = f[k] * q[k] * r2[k]
                y1 = f[k + 1] * q[k + 1] * r2[k + 1]
                for e in range(n):
                    df_p[t, k, e] += w * (y1 * dJ[k + 1, e] - y0 * dJ[k, e]) / denom
                sx = q[k] * chi[k, l] + q[k + 1] * chi[k + 1, l]
                df_p[t, k, k] -= w * Hint[k, l] * q[k] * chi[k, l] * dlnchi[k, l] / sx
                df_p[t, k, k + 1] -= w * Hint[k, l] * q[k + 1] * chi[k + 1, l] * dlnchi[k + 1, l] / sx
    return re_p.sum(axis=0), dre_p.sum(axis=0), f_p.sum(axis=0), df_p.sum(axis=0)


@njit(cache=True)
def _tridiag_inverse(a, b, c, G):
    """Full inverse of a tridiagonal matrix (a sub, b diag, c super)."""
    n = b.shape[0]
    e = np.zeros(n)
    x = np.zeros(n)
    for col in range(n):
        for i in range(n):
            e[i] = 0.0
        e[col] = 1.0
        _thomas(a, b, c, e, x)
        for i in range(n):
            G[i, col] = x[i]


def solve(geometry, chi, eps, planck, feddington=None, hsurf=None, iterations=3, top_tau=None):
    """Iterate formal and moment solutions; return a result dict."""
    n, nl = chi.shape
    if top_tau is None:
        top_tau = np.zeros(nl)
    if feddington is None:
        feddington = np.full((n, nl), 1.0 / 3.0)
    if hsurf is None:
        hsurf = np.full(nl, 0.5)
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
