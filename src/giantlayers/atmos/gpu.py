"""Optional CUDA backend for the opacity sums and the radiative transfer.

Enabled with ``giantlayers-atmos model --gpu``.  The kernels do the same
arithmetic, in the same order, as the CPU kernels in ``continuum``,
``opacity`` and ``transfer``.  The only differences are in the last bits
of ``exp``/``expm1`` on the device.  Every thread handles one wavelength
(transfer) or one (layer, wavelength) point (opacities).  The line tables
and continuum component tables are copied to the device once per run.

Requires numba's CUDA target (``pip install numba-cuda[cu12]`` with recent
numba) and an NVIDIA GPU.  The kernels can also run in numba's CUDA
simulator (``NUMBA_ENABLE_CUDASIM=1``), which the tests use, but the
simulator is far too slow for real models.
"""

import math

import numpy as np
from numba import cuda, float64

HC_K = 1.438776877e8       # hc/k in Å K (continuum.HC_K)
LN10 = 2.302585092994046
MAX_DEPTH = 160            # largest number of depth points the transfer kernels take
_TPB = 128                 # threads per block
_LIN_BLOCKS = 512          # wavelength groups (blocks) of the linearization kernel


def available():
    """True if a CUDA device can be used."""
    try:
        return bool(cuda.is_available())
    except Exception:   # pragma: no cover - missing driver or toolkit
        return False


def _blocks(n):
    return (n + _TPB - 1) // _TPB


# --------------------------------------------------------------- line opacity

@cuda.jit
def _lines_kernel(values, pos, offsets, species_np, n_t, its, fts, ips, fps, weights, out):
    m, layer = cuda.grid(2)
    n_layers, nl = out.shape
    if m >= nl or layer >= n_layers:
        return
    it = its[layer]
    ft = fts[layer]
    acc = 0.0
    for s in range(species_np.shape[0]):
        w = weights[layer, s]
        if w <= 0.0:
            continue
        j = pos[s, m]
        if j < 0:
            continue
        npp = species_np[s]
        start = offsets[s]
        nnz = (offsets[s + 1] - start) // (n_t * npp)
        if npp == 1:
            ip = 0
            fp = 0.0
        else:
            ip = ips[layer]
            fp = fps[layer]
        b00 = start + (it * npp + ip) * nnz
        b10 = start + ((it + 1) * npp + ip) * nnz
        w00 = (1 - ft) * (1 - fp)
        w10 = ft * (1 - fp)
        v = w00 * float64(values[b00 + j]) + w10 * float64(values[b10 + j])
        if npp > 1:
            w01 = (1 - ft) * fp
            w11 = ft * fp
            v += w01 * float64(values[b00 + nnz + j]) + w11 * float64(values[b10 + nnz + j])
        if v > -36.0:
            acc += w * math.exp(LN10 * v)
    out[layer, m] = acc


def _brackets(grid, x, n):
    """Lower grid index and clipped fraction, as in opacity._line_sum."""
    idx = np.zeros(len(x), np.int64)
    frac = np.zeros(len(x))
    for k, v in enumerate(x):
        i = 0
        while i < n - 2 and grid[i + 1] < v:
            i += 1
        idx[k] = i
        frac[k] = min(max((v - grid[i]) / (grid[i + 1] - grid[i]), 0.0), 1.0)
    return idx, frac


class Backend:
    """Device copies of the tables and the kernel launches.

    Opacity calls smaller than ``min_points`` (layers × wavelengths), such as
    the single-layer evaluations of the convection-zone integration, stay on
    the CPU: a launch that small leaves the device mostly idle."""

    def __init__(self, min_points=200_000):
        self.min_points = min_points

    def worth(self, n_layers, n_lambda):
        return n_layers * n_lambda >= self.min_points

    # ------------------------------------------------------------- lines
    def _line_state(self, lt):
        state = lt.__dict__.get("_gpu_state")
        if state is None:
            nl = len(lt.wavelengths)
            ns = len(lt.species_np)
            pos = np.full((ns, nl), -1, np.int32)
            for s in range(ns):
                idx = lt.indices[lt.idx_offsets[s]:lt.idx_offsets[s + 1]]
                pos[s, idx] = np.arange(len(idx), dtype=np.int32)
            state = lt._gpu_state = dict(
                values=cuda.to_device(np.ascontiguousarray(lt.values, dtype=np.float32)),
                pos=cuda.to_device(pos),
                offsets=cuda.to_device(np.ascontiguousarray(lt.offsets, dtype=np.int64)),
                species_np=cuda.to_device(np.ascontiguousarray(lt.species_np, dtype=np.int64)))
        return state

    def lines(self, lt, temperatures, log_pressures, weights):
        st = self._line_state(lt)
        its, fts = _brackets(lt.theta_grid, 5040.0 / temperatures, lt.n_t)
        ips, fps = _brackets(lt.logp_grid, log_pressures, len(lt.logp_grid))
        n_layers, nl = len(temperatures), len(lt.wavelengths)
        out = cuda.device_array((n_layers, nl))
        _lines_kernel[(_blocks(nl), n_layers), (_TPB, 1)](
            st["values"], st["pos"], st["offsets"], st["species_np"], lt.n_t,
            cuda.to_device(its), cuda.to_device(fts), cuda.to_device(ips), cuda.to_device(fps),
            cuda.to_device(weights), out)
        return out.copy_to_host()

    # --------------------------------------------------------- continuum
    def _continuum_state(self, c):
        state = c.__dict__.get("_gpu_state")
        if state is None:
            if not hasattr(c, "_cia_stack"):
                c._cia_start = np.cumsum([0] + [r[0].shape[0] for _, r in c._cia_rows])[:-1]
                c._cia_stack = np.ascontiguousarray(np.concatenate([r[0] for _, r in c._cia_rows]))
            state = c._gpu_state = {name: cuda.to_device(np.ascontiguousarray(arr)) for name, arr in (
                ("rows", c._rows), ("log_t", c._log_t), ("zero", c._zero),
                ("any_zero", c._any_zero_np), ("cls", c._cls), ("wavelengths", c.wavelengths),
                ("lambda3", c.lambda3), ("lambda3_rydberg", c.lambda3_rydberg),
                ("cia", c._cia_stack), ("rayleigh_h", c.rayleigh_h),
                ("rayleigh_h2", c.rayleigh_h2), ("rayleigh_he", c.rayleigh_he))}
        return state

    def continuum(self, c, idx, cw, nw, fakts, temperatures, hrest, cia_lo, cia_hi, cia_qt,
                  cia_w, rho, scat_e, scat_h, scat_h2, scat_he):
        st = self._continuum_state(c)
        n_layers, nl = len(temperatures), len(c.wavelengths)
        absorption = cuda.device_array((n_layers, nl))
        scattering = cuda.device_array((n_layers, nl))
        d = cuda.to_device
        _continuum_kernel[(_blocks(nl), n_layers), (_TPB, 1)](
            st["rows"], d(idx), d(cw), d(nw), st["log_t"], st["zero"], st["any_zero"], d(fakts),
            st["cls"], d(temperatures), st["wavelengths"], st["lambda3"], st["lambda3_rydberg"],
            d(hrest), st["cia"], d(cia_lo), d(cia_hi), d(cia_qt), d(cia_w), d(rho), d(scat_e),
            d(scat_h), d(scat_h2), d(scat_he), st["rayleigh_h"], st["rayleigh_h2"],
            st["rayleigh_he"], absorption, scattering)
        return absorption.copy_to_host(), scattering.copy_to_host()

    # ---------------------------------------------------------- transfer
    def solve(self, geometry, chi, eps, planck, feddington, hsurf, iterations, top_tau):
        """transfer.solve on the device (same iteration and outputs)."""
        g = geometry
        n, nl = chi.shape
        if n > MAX_DEPTH:
            raise ValueError(f"the GPU transfer handles at most {MAX_DEPTH} depth points")
        d = lambda a: cuda.to_device(np.ascontiguousarray(a))
        n_ray = g.ray_shells.shape[0]
        wj = np.zeros((n_ray, n))
        wk = np.zeros((n_ray, n))
        for j in range(n_ray):
            for i in range(g.ray_length[j]):
                wj[j, i] = g.weight_j[j, g.ray_shells[j, i]]
                wk[j, i] = g.weight_k[j, g.ray_shells[j, i]]
        radius = np.asarray(g.radius, dtype=np.float64)
        r2 = radius * radius if g.spherical else np.ones(n)
        logr2 = 2 * np.log(radius) if g.spherical else np.zeros(n)
        rm2 = (0.5 * (radius[1:] + radius[:-1]))**2 if g.spherical else np.ones(n - 1)
        geo = (d(radius), d(r2), d(logr2), d(rm2), bool(g.spherical))
        rays = (d(g.ray_shells), d(g.ray_length), d(g.ray_dz), d(g.ray_core), d(g.ray_mu_core),
                d(wj), d(wk), d(g.weight_h), d(g.ray_mu_surface))
        chi_d, eps_d, b_d = d(chi), d(eps), d(planck)
        f_d, h_d, tt_d = d(feddington), d(hsurf), d(top_tau)
        J = cuda.device_array((n, nl))
        H = cuda.device_array((n - 1, nl))
        Q = cuda.device_array((n, nl))
        Jf = cuda.device_array((n, nl))
        Kf = cuda.device_array((n, nl))
        Hs = cuda.device_array(nl)
        grid = _blocks(nl)
        for _ in range(iterations):
            _moment_kernel[grid, _TPB](*geo, chi_d, eps_d, f_d, h_d, b_d, J, H, Q)
            _formal_kernel[grid, _TPB](chi_d, eps_d, b_d, J, *rays, tt_d, Jf, Kf, Hs)
            _eddington_kernel[grid, _TPB](Jf, Kf, Hs, f_d, h_d)
        _moment_kernel[grid, _TPB](*geo, chi_d, eps_d, f_d, h_d, b_d, J, H, Q)
        J, h = J.copy_to_host(), h_d.copy_to_host()
        return {"J": J, "H": H.copy_to_host(), "q": Q.copy_to_host(), "f": f_d.copy_to_host(),
                "h": h, "H_surface": h * J[0],
                "J_formal": Jf.copy_to_host() if iterations > 0 else None}


    def linearize(self, radius, chi, eps, kappa, dkappa, feddington, hsurf, planck, dplanck, J,
                  Hint, dlnchi, weights, spherical, chi_terms, dlnchi_j):
        """transfer.linearize on the device (same outputs; depth-major inputs).

        One block per group of wavelengths, one thread per perturbed layer
        e: the thread builds column e of the inverse moment operator and
        accumulates row e of ∂RE/∂T and ∂F/∂T.  Each block keeps its own
        partial sums, which a second kernel adds up in a fixed order."""
        n, nl = chi.shape
        if n > MAX_DEPTH:
            raise ValueError(f"the GPU transfer handles at most {MAX_DEPTH} depth points")
        d = lambda a: cuda.to_device(np.ascontiguousarray(a, dtype=np.float64))
        radius = np.asarray(radius, dtype=np.float64)
        r2 = radius * radius if spherical else np.ones(n)
        logr2 = 2 * np.log(radius) if spherical else np.zeros(n)
        rm2 = (0.5 * (radius[1:] + radius[:-1]))**2 if spherical else np.ones(n - 1)
        if chi_terms:
            dj = dlnchi if dlnchi_j is None else dlnchi_j
        else:
            dj = np.zeros((n, 1))
        nblk = min(nl, _LIN_BLOCKS)
        tpb = ((n + 31) // 32) * 32
        G = cuda.device_array((nblk, n, n))
        re_p = cuda.device_array((nblk, n))
        f_p = cuda.device_array((nblk, n))
        dre_p = cuda.device_array((nblk, n, n))
        df_p = cuda.device_array((nblk, n, n))
        _linearize_kernel[nblk, tpb](
            d(radius), d(r2), d(logr2), d(rm2), bool(spherical), d(chi), d(eps), d(kappa),
            d(dkappa), d(feddington), d(hsurf), d(planck), d(dplanck), d(J), d(Hint), d(dlnchi),
            d(weights), bool(chi_terms), d(dj), G, re_p, f_p, dre_p, df_p)
        re = cuda.device_array(n)
        f = cuda.device_array(n)
        dre = cuda.device_array((n, n))
        df = cuda.device_array((n, n))
        _block_sum_kernel[_blocks(n * n), _TPB](re_p, f_p, dre_p, df_p, re, f, dre, df)
        # partials are stored [k, e]: dre[k, e] = ∂RE_k/∂T_e, as transfer.linearize returns
        return (re.copy_to_host(), dre.copy_to_host(), f.copy_to_host()[:n - 1],
                df.copy_to_host()[:n - 1].copy())

@cuda.jit(device=True, inline=True)
def _stim(wavelength, t):
    return -math.expm1(-HC_K / (wavelength * t))


@cuda.jit
def _continuum_kernel(rows, idx, comp_w, comp_nw, log_t, zero, any_zero, fakt, cls, temps,
                      wavelengths, lambda3, lambda3_rydberg, hrest, cia_rows, cia_lo, cia_hi,
                      cia_qt, cia_weight, rho, scat_e, scat_h, scat_h2, scat_he, rayleigh_h,
                      rayleigh_h2, rayleigh_he, absorption, scattering):
    """One (layer, wavelength) point of continuum._continuum_layers."""
    m, layer = cuda.grid(2)
    n_layers, nl = absorption.shape
    if m >= nl or layer >= n_layers:
        return
    t = temps[layer]
    tot = 0.0
    for c in range(fakt.shape[1]):
        f = fakt[layer, c]
        nw = comp_nw[layer, c]
        if f == 0.0 or nw == 0:
            continue
        if any_zero[c] and zero[c, m]:
            continue
        v = 0.0
        v += comp_w[layer, c, 0] * rows[idx[layer, c, 0], m]
        if nw > 1:
            v += comp_w[layer, c, 1] * rows[idx[layer, c, 1], m]
        if nw > 2:
            v += comp_w[layer, c, 2] * rows[idx[layer, c, 2], m]
        if log_t[c]:
            v = math.exp(v)
        v *= f
        k = cls[c]
        if k == 1:
            v *= lambda3[m]
        elif k == 2:
            v /= _stim(wavelengths[m], t)
        elif k == 3:
            v *= lambda3_rydberg[m]
        tot += v
    stim = _stim(wavelengths[m], t)
    total = tot + hrest[layer] * lambda3[m]
    rh = rho[layer]
    for i in range(cia_lo.shape[1]):
        wt = cia_weight[layer, i]
        if wt > 0:
            qt = cia_qt[layer, i]
            v = qt * cia_rows[cia_hi[layer, i], m] + (1 - qt) * cia_rows[cia_lo[layer, i], m]
            val = math.exp(min(v, 700.0)) if v > -70 else 0.0
            total = total + val * wt / rh / stim
    absorption[layer, m] = total * stim
    scattering[layer, m] = (scat_e[layer] + rayleigh_h[m] * 2 * scat_h[layer]
                            + rayleigh_h2[m] * scat_h2[layer] + rayleigh_he[m] * scat_he[layer])


@cuda.jit
def _moment_kernel(radius, r2, logr2, rm2, spherical, chi, eps, fedd, hsurf, planck, J, Hint, Q):
    """transfer._moment_block for one wavelength per thread."""
    l = cuda.grid(1)
    n, nl = chi.shape
    if l >= nl:
        return
    a = cuda.local.array(MAX_DEPTH, float64)
    b = cuda.local.array(MAX_DEPTH, float64)
    c = cuda.local.array(MAX_DEPTH, float64)
    d = cuda.local.array(MAX_DEPTH, float64)
    dx = cuda.local.array(MAX_DEPTH, float64)
    lnq = cuda.local.array(MAX_DEPTH, float64)
    if spherical:
        lnq[n - 1] = logr2[n - 1]
        for k in range(n - 2, -1, -1):
            f0 = fedd[k, l]
            f1 = fedd[k + 1, l]
            g0 = (3 * f0 - 1) / (f0 * radius[k])
            g1 = (3 * f1 - 1) / (f1 * radius[k + 1])
            lnq[k] = lnq[k + 1] + 0.5 * (g0 + g1) * (radius[k] - radius[k + 1])
        for k in range(n):
            Q[k, l] = math.exp(lnq[k] - logr2[k])
    else:
        for k in range(n):
            Q[k, l] = 1.0
    for k in range(n - 1):
        dr = abs(radius[k] - radius[k + 1])
        dx[k] = 0.5 * (Q[k, l] * chi[k, l] + Q[k + 1, l] * chi[k + 1, l]) * dr
    for k in range(1, n - 1):
        dm = dx[k - 1]
        dp = dx[k]
        dk = 0.5 * (dm + dp)
        coef = dk * r2[k] / Q[k, l] * eps[k, l]
        a[k] = fedd[k - 1, l] * Q[k - 1, l] * r2[k - 1] / dm
        c[k] = fedd[k + 1, l] * Q[k + 1, l] * r2[k + 1] / dp
        b[k] = -fedd[k, l] * Q[k, l] * r2[k] * (1 / dm + 1 / dp) - coef
        d[k] = -coef * planck[k, l]
    dt = dx[0]
    coef = 0.5 * dt * r2[0] / Q[0, l] * eps[0, l]
    b[0] = -fedd[0, l] * Q[0, l] * r2[0] / dt - r2[0] * hsurf[l] - coef
    c[0] = fedd[1, l] * Q[1, l] * r2[1] / dt
    d[0] = -coef * planck[0, l]
    dt = dx[n - 2]
    coef = 0.5 * dt * r2[n - 1] / Q[n - 1, l] * eps[n - 1, l]
    hb = (planck[n - 1, l] - planck[n - 2, l]) / (3 * dt)
    a[n - 1] = -fedd[n - 2, l] * Q[n - 2, l] * r2[n - 2] / dt
    b[n - 1] = fedd[n - 1, l] * Q[n - 1, l] * r2[n - 1] / dt + coef
    d[n - 1] = r2[n - 1] * hb + coef * planck[n - 1, l]
    for i in range(1, n):
        f = a[i] / b[i - 1]
        b[i] -= f * c[i - 1]
        d[i] -= f * d[i - 1]
    J[n - 1, l] = d[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        J[i, l] = (d[i] - c[i] * J[i + 1, l]) / b[i]
    for k in range(n - 1):
        y1 = fedd[k + 1, l] * Q[k + 1, l] * r2[k + 1] * J[k + 1, l]
        y0 = fedd[k, l] * Q[k, l] * r2[k] * J[k, l]
        Hint[k, l] = (y1 - y0) / (dx[k] * rm2[k])


@cuda.jit
def _formal_kernel(chi, eps, planck, Jm, ray_shells, ray_length, ray_dz, ray_core, ray_mu_core,
                   wj, wk, weight_h, ray_mu_surface, top_tau, J, K, H):
    """transfer._formal_block for one wavelength per thread; the source
    function ε B + (1 − ε) J is formed from the moment solution Jm."""
    l = cuda.grid(1)
    n, nl = chi.shape
    if l >= nl:
        return
    dtau = cuda.local.array(MAX_DEPTH, float64)
    s = cuda.local.array(MAX_DEPTH, float64)
    u = cuda.local.array(MAX_DEPTH, float64)
    b = cuda.local.array(MAX_DEPTH, float64)
    c = cuda.local.array(MAX_DEPTH, float64)
    d = cuda.local.array(MAX_DEPTH, float64)
    for k in range(n):
        J[k, l] = 0.0
        K[k, l] = 0.0
    hl = 0.0
    tt = top_tau[l]
    for j in range(ray_shells.shape[0]):
        m = ray_length[j]
        for i in range(m):
            k = ray_shells[j, i]
            e = eps[k, l]
            s[i] = e * planck[k, l] + (1 - e) * Jm[k, l]
        for i in range(m - 1):
            k0 = ray_shells[j, i]
            k1 = ray_shells[j, i + 1]
            dtau[i] = max(0.5 * (chi[k0, l] + chi[k1, l]) * ray_dz[j, i], 1e-12)
        inner = 0.0
        if ray_core[j]:
            kb = ray_shells[j, m - 1]
            mu = max(ray_mu_core[j], 1e-6)
            dtr_rad = dtau[m - 2] * mu
            grad = (planck[kb, l] - planck[kb - 1, l]) / max(dtr_rad, 1e-12)
            inner = planck[kb, l] + mu * grad
        incident = 0.0
        if tt > 0.0:
            mus = max(ray_mu_surface[j], 1e-3)
            incident = s[0] * (1.0 - math.exp(-tt / mus))
        if m == 1:
            u[0] = incident
        else:
            dt = dtau[0]
            b[0] = 1.0 / dt + 1.0 + 0.5 * dt
            c[0] = -1.0 / dt
            d[0] = 0.5 * dt * s[0] + incident
            for i in range(1, m - 1):
                dm = dtau[i - 1]
                dp = dtau[i]
                di = 0.5 * (dm + dp)
                ai = -1.0 / (dm * di)
                ci = -1.0 / (dp * di)
                c[i] = ci
                f = ai / b[i - 1]
                b[i] = (1.0 - ai - ci) - f * c[i - 1]
                d[i] = s[i] - f * d[i - 1]
            dt = dtau[m - 2]
            ai = -1.0 / dt
            if ray_core[j]:
                bm = 1.0 / dt + 1.0 + 0.5 * dt
                dmm = inner + 0.5 * dt * s[m - 1]
            else:
                bm = 1.0 / dt + 0.5 * dt
                dmm = 0.5 * dt * s[m - 1]
            f = ai / b[m - 2]
            bb = bm - f * c[m - 2]
            u[m - 1] = (dmm - f * d[m - 2]) / bb
            for i in range(m - 2, -1, -1):
                u[i] = (d[i] - c[i] * u[i + 1]) / b[i]
        for i in range(m):
            k = ray_shells[j, i]
            J[k, l] += wj[j, i] * u[i]
            K[k, l] += wk[j, i] * u[i]
        hl += weight_h[j] * (u[0] - incident)
    H[l] = hl


@cuda.jit
def _eddington_kernel(Jf, Kf, Hs, fedd, hsurf):
    """f = K/J and h = H/J at the surface, clipped to [0.05, 1] (as transfer.solve)."""
    l = cuda.grid(1)
    n, nl = Jf.shape
    if l >= nl:
        return
    for k in range(n):
        jv = Jf[k, l]
        fe = Kf[k, l] / jv if jv > 0 else 1.0 / 3.0
        fedd[k, l] = min(max(fe, 0.05), 1.0)
    j0 = Jf[0, l]
    hs = Hs[l] / j0 if j0 > 0 else 0.5
    hsurf[l] = min(max(hs, 0.05), 1.0)


# ------------------------------------------------------------- linearization


@cuda.jit
def _linearize_kernel(radius, r2, logr2, rm2, spherical, chi, eps, kappa, dkappa, fedd, hsurf,
                      planck, dplanck, J, Hint, dlnchi, weights, chi_terms, dlnchi_j, G,
                      re_p, f_p, dre_p, df_p):
    """transfer._linearize_lm: block = wavelengths blk, blk + nblk, ...;
    thread e = perturbed layer.  Partials are [blk, k, e] (k = constraint row)."""
    blk = cuda.blockIdx.x
    nblk = cuda.gridDim.x
    e = cuda.threadIdx.x
    n, nl = chi.shape
    act = e < n
    sq = cuda.shared.array(MAX_DEPTH, float64)
    sch = cuda.shared.array(MAX_DEPTH, float64)
    sep = cuda.shared.array(MAX_DEPTH, float64)
    sf = cuda.shared.array(MAX_DEPTH, float64)
    spl = cuda.shared.array(MAX_DEPTH, float64)
    sJ = cuda.shared.array(MAX_DEPTH, float64)
    sdx = cuda.shared.array(MAX_DEPTH, float64)
    sa = cuda.shared.array(MAX_DEPTH, float64)
    sb = cuda.shared.array(MAX_DEPTH, float64)
    sc = cuda.shared.array(MAX_DEPTH, float64)
    swl = cuda.shared.array(MAX_DEPTH, float64)
    sib = cuda.shared.array(MAX_DEPTH, float64)
    scoef = cuda.shared.array(MAX_DEPTH, float64)
    sW = cuda.shared.array(MAX_DEPTH, float64)
    scf = cuda.shared.array(MAX_DEPTH, float64)
    sd0 = cuda.shared.array(MAX_DEPTH, float64)
    dcol = cuda.local.array(MAX_DEPTH, float64)
    if act:
        re_p[blk, e] = 0.0
        f_p[blk, e] = 0.0
        for k in range(n):
            dre_p[blk, k, e] = 0.0
            df_p[blk, k, e] = 0.0
    for l in range(blk, nl, nblk):
        w = weights[l]
        if act:
            sch[e] = chi[e, l]
            sep[e] = eps[e, l]
            sf[e] = fedd[e, l]
            spl[e] = planck[e, l]
            sJ[e] = J[e, l]
        cuda.syncthreads()
        if e == 0:
            # sphericity factor (a scan from the bottom)
            if spherical:
                lnq = logr2[n - 1]
                sq[n - 1] = math.exp(lnq - logr2[n - 1])
                for k in range(n - 2, -1, -1):
                    g0 = (3 * sf[k] - 1) / (sf[k] * radius[k])
                    g1 = (3 * sf[k + 1] - 1) / (sf[k + 1] * radius[k + 1])
                    lnq = lnq + 0.5 * (g0 + g1) * (radius[k] - radius[k + 1])
                    sq[k] = math.exp(lnq - logr2[k])
            else:
                for k in range(n):
                    sq[k] = 1.0
        cuda.syncthreads()
        if e < n - 1:
            dr = abs(radius[e] - radius[e + 1])
            sdx[e] = 0.5 * (sq[e] * sch[e] + sq[e + 1] * sch[e + 1]) * dr
        cuda.syncthreads()
        if act:
            k = e
            if 0 < k < n - 1:
                dm = sdx[k - 1]
                dp = sdx[k]
                dk = 0.5 * (dm + dp)
                coef = dk * r2[k] / sq[k] * sep[k]
                sa[k] = sf[k - 1] * sq[k - 1] * r2[k - 1] / dm
                sc[k] = sf[k + 1] * sq[k + 1] * r2[k + 1] / dp
                sb[k] = -sf[k] * sq[k] * r2[k] * (1 / dm + 1 / dp) - coef
                scoef[k] = 0.5 * (sdx[k - 1] + sdx[k]) * r2[k] / sq[k] * sep[k]
            elif k == 0:
                dt = sdx[0]
                coef = 0.5 * dt * r2[0] / sq[0] * sep[0]
                sb[0] = -sf[0] * sq[0] * r2[0] / dt - r2[0] * hsurf[l] - coef
                sc[0] = sf[1] * sq[1] * r2[1] / dt
                scoef[0] = 0.5 * sdx[0] * r2[0] / sq[0] * sep[0]
            else:
                dt = sdx[n - 2]
                coef = 0.5 * dt * r2[n - 1] / sq[n - 1] * sep[n - 1]
                sa[n - 1] = -sf[n - 2] * sq[n - 2] * r2[n - 2] / dt
                sb[n - 1] = sf[n - 1] * sq[n - 1] * r2[n - 1] / dt + coef
                scoef[n - 1] = 0.5 * sdx[n - 2] * r2[n - 1] / sq[n - 1] * sep[n - 1]
            sW[k] = w * kappa[k, l]
            if k < n - 1:
                denom = sdx[k] * rm2[k]
                scf[k] = w * sf[k + 1] * sq[k + 1] * r2[k + 1] / denom
                sd0[k] = w * sf[k] * sq[k] * r2[k] / denom
        cuda.syncthreads()
        if e == 0:
            for i in range(1, n):
                swl[i] = sa[i] / sb[i - 1]
                sb[i] -= swl[i] * sc[i - 1]
            for i in range(n):
                sib[i] = 1.0 / sb[i]
        cuda.syncthreads()
        if act:
            # column e of the inverse, stored G[blk, row, e]
            for i in range(e):
                dcol[i] = 0.0
            dcol[e] = 1.0
            for i in range(e + 1, n):
                dcol[i] = -swl[i] * dcol[i - 1]
            gnext = dcol[n - 1] * sib[n - 1]
            G[blk, n - 1, e] = gnext
            for i in range(n - 2, -1, -1):
                gnext = (dcol[i] - sc[i] * gnext) * sib[i]
                G[blk, i, e] = gnext
        cuda.syncthreads()
        if act:
            hb = r2[n - 1] / (3 * sdx[n - 2])
            dpe = dplanck[e, l]
            if e == n - 1:
                rhs = (scoef[e] + hb) * dpe
            else:
                rhs = -scoef[e] * dpe
            extra = -hb * dplanck[n - 2, l] if e == n - 2 else 0.0
            # χ-response rows (at most two steps i = e − 1, e)
            n_i = 0
            i0 = 0
            ri0 = 0.0
            rj0 = 0.0
            dd0 = 0.0
            ri1 = 0.0
            rj1 = 0.0
            dd1 = 0.0
            se = dlnchi_j[e, l] if chi_terms else 0.0
            if se != 0.0:
                i0 = max(e - 1, 0)
                for i in range(i0, min(e, n - 2) + 1):
                    sx = sq[i] * sch[i] + sq[i + 1] * sch[i + 1]
                    ddx = sdx[i] * sq[e] * sch[e] / sx * se
                    di2 = 1.0 / (sdx[i] * sdx[i])
                    yi = sf[i] * sq[i] * r2[i] * sJ[i]
                    yj = sf[i + 1] * sq[i + 1] * r2[i + 1] * sJ[i + 1]
                    ri = -(yj - yi) * di2 - 0.5 * r2[i] / sq[i] * sep[i] * (sJ[i] - spl[i])
                    j = i + 1
                    if j == n - 1:
                        rj = (-(yj - yi) * di2 + 0.5 * r2[j] / sq[j] * sep[j] * (sJ[j] - spl[j])
                              + r2[j] * (spl[j] - spl[j - 1]) / 3.0 * di2)
                    else:
                        rj = -(yi - yj) * di2 - 0.5 * r2[j] / sq[j] * sep[j] * (sJ[j] - spl[j])
                    if n_i == 0:
                        ri0 = ri
                        rj0 = rj
                        dd0 = ddx
                    else:
                        ri1 = ri
                        rj1 = rj
                        dd1 = ddx
                    n_i += 1
            prev = 0.0
            for k in range(n):
                djk = G[blk, k, e] * rhs
                if e == n - 2:
                    djk += G[blk, k, n - 1] * extra
                if n_i > 0:
                    djk -= (G[blk, k, i0] * ri0 + G[blk, k, i0 + 1] * rj0) * dd0
                if n_i > 1:
                    djk -= (G[blk, k, i0 + 1] * ri1 + G[blk, k, i0 + 2] * rj1) * dd1
                dre_p[blk, k, e] += sW[k] * djk
                if k > 0:
                    df_p[blk, k - 1, e] += scf[k - 1] * djk - sd0[k - 1] * prev
                prev = djk
            # diagonal terms and the sums themselves (layer e)
            jm = sJ[e] - spl[e]
            re_p[blk, e] += sW[e] * jm
            dre_p[blk, e, e] += w * (dkappa[e, l] * jm - kappa[e, l] * dpe)
            if e < n - 1:
                h = Hint[e, l]
                f_p[blk, e] += w * h
                sx = sq[e] * sch[e] + sq[e + 1] * sch[e + 1]
                df_p[blk, e, e] -= w * h * sq[e] * sch[e] * dlnchi[e, l] / sx
            if e > 0:
                h = Hint[e - 1, l]
                sx = sq[e - 1] * sch[e - 1] + sq[e] * sch[e]
                df_p[blk, e - 1, e] -= w * h * sq[e] * sch[e] * dlnchi[e, l] / sx
        cuda.syncthreads()


@cuda.jit
def _block_sum_kernel(re_p, f_p, dre_p, df_p, re, f, dre, df):
    """Sum the per-block partials in block order."""
    t = cuda.grid(1)
    nblk, n, _ = dre_p.shape
    if t >= n * n:
        return
    k = t // n
    e = t - k * n
    s1 = 0.0
    s2 = 0.0
    for b in range(nblk):
        s1 += dre_p[b, k, e]
        s2 += df_p[b, k, e]
    dre[k, e] = s1
    df[k, e] = s2
    if e == 0:
        s1 = 0.0
        s2 = 0.0
        for b in range(nblk):
            s1 += re_p[b, k]
            s2 += f_p[b, k]
        re[k] = s1
        f[k] = s2
