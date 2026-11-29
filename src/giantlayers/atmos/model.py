"""MARCS-like model atmosphere: hydrostatic, radiative + convective equilibrium.

The model is computed on a fixed Rosseland optical-depth grid.  Each
iteration

1. integrates hydrostatic equilibrium for the current T(τ_R), including the
   radiative acceleration of the previous transfer solution and, for
   spherical models, g(r) = GM/r² with r(τ_R=1) = R;
2. evaluates the opacity-sampling opacities and solves the spherical
   (or plane-parallel) transfer with variable Eddington factors;
3. evaluates Henyey mixing-length convection between the layers;
4. corrects T with a Newton step: radiative equilibrium Σ κ (J − B) = 0 in the
   upper layers and constancy of r²(F_rad + F_conv) deeper down, both
   linearized with the inverse of the moment operator.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from ..lte_chemistry import Thermochemistry
from ..mixing_length import Enthalpy, henyey_flux
from . import transfer as tr
from .opacity import Opacity, planck_lambda

SIGMA = 5.670374419e-5
C_LIGHT = 2.99792458e10
G_GRAV = 6.67430e-8
M_SUN = 1.98847e33


def marcs_tau_grid():
    """The 56-point log τ_Ross grid of the standard MARCS models."""
    return _default_grid()


@dataclass
class Settings:
    teff: float
    logg: float
    mass: float = 1.0                 # M_sun; None/0 → plane-parallel
    spherical: bool = True
    vmic: float = 2.0                 # km/s (built into the line tables)
    alpha: float = 1.5
    nu: float = 8.0
    y: float = 0.076
    log_tau: np.ndarray = field(default_factory=lambda: None)
    hse_stride: int = 20              # sampling stride of the cheap κ_R used for HSE
    re_switch_tau: float = 1.0        # RE rows above, flux rows below
    max_dlnT: float = 0.05
    dT_fraction: float = 1e-3         # finite-difference step for ∂κ/∂T
    core_rays: int = 12
    top_optical_depth: bool = True    # material above the top layer (τ_λ = τ_R χ_λ/χ_R)
    n_mu: int = 8


class Atmosphere:
    """State + iteration machinery for one model."""

    def __init__(self, settings, opacity, abundances, log_tau=None, temperature=None,
                 chemistry=None):
        self.s = settings
        self.op = opacity
        self.cheap = opacity.subset(settings.hse_stride)
        self.abundances = dict(abundances)
        self.chem = chemistry or opacity.chemistry
        self.enthalpy = Enthalpy(self.chem)
        self.log_tau = np.asarray(log_tau if log_tau is not None else
                                  (settings.log_tau if settings.log_tau is not None else _default_grid()))
        self.tau = 10**self.log_tau
        n = len(self.tau)
        self.T = np.asarray(temperature, float).copy()
        self.gravity = 10**settings.logg
        self.radius_ref = (math.sqrt(G_GRAV * settings.mass * M_SUN / self.gravity)
                           if settings.spherical else None)
        self.kappa_correction = np.ones(n)
        self.grad = np.zeros(n)
        self.prad = np.zeros(n)
        self.Pg = None
        self.history = []
        self.feddington = None
        self.hsurf = None

    # ------------------------------------------------------------------ HSE
    def _kappa_coarse(self, T, P):
        res = self.cheap.evaluate(T, P)
        return self.cheap.rosseland(T, res["absorption"], res["scattering"]), res["density"]

    def hydrostatic(self, sweeps=6, tol=1e-5):
        """Integrate dPg/dτ = (g(r) − g_rad)/κ_R on the τ_R grid."""
        T, tau = self.T, self.tau
        n = len(T)
        P = self.Pg if self.Pg is not None else self.gravity * tau / np.full(n, 1e-2) + 1e-3
        if self.Pg is None:
            # crude start: κ ≈ const per layer from one coarse evaluation, iterate.
            P = np.maximum(self.gravity * tau / 1e-3, 1e-2)
        lf = np.log(np.array([1 / 1.6, 1.0, 1.6]))
        for sweep in range(sweeps):
            TT = np.concatenate([T, T, T])
            PP = np.concatenate([P * math.exp(lf[0]), P, P * math.exp(lf[2])])
            PP = np.clip(PP, 1e-6, 1e9)
            kr, rho = self._kappa_coarse(TT, PP)
            lk = np.log(kr.reshape(3, n) * self.kappa_correction)
            lr = np.log(rho.reshape(3, n))
            lp0 = np.log(P)

            def interp(arr, k, lp):
                # quadratic through the three samples in ln P (clipped extrapolation)
                x = np.clip(lp - lp0[k], 2 * lf[0], 2 * lf[2])
                a0, a1, a2 = arr[:, k]
                h = lf[2]
                c1 = (a2 - a0) / (2 * h)
                c2 = (a2 - 2 * a1 + a0) / (2 * h * h)
                return a1 + c1 * x + c2 * x * x

            newP = np.empty(n)
            g = self.local_gravity()
            # top: P0 = τ0 (g − grad)/κ(P0)
            p = P[0]
            # κ ∝ P^a above the top point gives P0 = (1 + a) τ0 (g − g_rad)/κ0.
            slope = float(np.clip((lk[2, 0] - lk[0, 0]) / (lf[2] - lf[0]), 0.0, 2.0))
            for _ in range(30):
                pn = (1 + slope) * tau[0] * max(g[0] - self.grad[0], 0.05 * g[0]) / math.exp(interp(lk, 0, math.log(p)))
                if abs(pn / p - 1) < 1e-8:
                    p = pn
                    break
                p = math.sqrt(p * pn)
            newP[0] = p
            for k in range(1, n):
                dt = tau[k] - tau[k - 1]
                fprev = max(g[k - 1] - self.grad[k - 1], 0.05 * g[k - 1]) / math.exp(interp(lk, k - 1, math.log(newP[k - 1])))
                p = newP[k - 1] + dt * fprev
                for _ in range(40):
                    fk = max(g[k] - self.grad[k], 0.05 * g[k]) / math.exp(interp(lk, k, math.log(p)))
                    pn = newP[k - 1] + 0.5 * dt * (fprev + fk)
                    if abs(pn / p - 1) < 1e-10:
                        p = pn
                        break
                    p = 0.5 * (p + pn)
                newP[k] = p
            change = np.max(np.abs(np.log(newP / P)))
            P = newP
            rho_k = np.exp(np.array([interp(lr, k, math.log(P[k])) for k in range(n)]))
            kap_k = np.exp(np.array([interp(lk, k, math.log(P[k])) for k in range(n)]))
            self._update_radius(kap_k, rho_k)
            if change < tol and sweep > 0:
                break
        self.Pg = P
        return change

    def local_gravity(self):
        if not self.s.spherical or getattr(self, "radius", None) is None:
            return np.full(len(self.T), self.gravity)
        return self.gravity * (self.radius_ref / self.radius)**2

    def _update_radius(self, kappa, rho):
        """r(τ) from dr = −dτ/(κρ), anchored at r(τ_R = 1) = R (or z(τ=1) = 0)."""
        tau = self.tau
        inv = 1.0 / (kappa * rho)
        dz = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tau))])
        z1 = np.interp(0.0, self.log_tau, dz)
        depth = dz - z1   # positive inward, 0 at τ_R = 1
        self.depth = depth
        if self.s.spherical:
            self.radius = self.radius_ref - depth
        else:
            self.radius = None

    # ------------------------------------------------------------ transfer
    def radiation(self, formal_iterations=2):
        """Opacities, transfer, derivatives.  Fills self.rt."""
        T, P = self.T, self.Pg
        n = len(T)
        lam = self.op.wavelengths
        res = self.op.evaluate(T, P)
        dT = self.s.dT_fraction * T
        res2 = self.op.evaluate(T + dT, P)
        rho = res["density"]
        absn, sca = res["absorption"], res["scattering"]
        chi = (absn + sca) * rho[:, None]
        chi2 = (res2["absorption"] + res2["scattering"]) * res2["density"][:, None]
        eps = absn / (absn + sca)
        B = np.empty((n, len(lam)))
        dB = np.empty_like(B)
        for k in range(n):
            B[k], dB[k] = planck_lambda(lam, T[k])
        kr_full = self.op.rosseland(T, absn, sca)
        kr_cheap = self.cheap.rosseland(T, *self._cheap_parts(T, P))
        self.kappa_correction = kr_full / kr_cheap
        # depth scale consistent with the full κ_R
        self._update_radius(kr_full, rho)
        if self.s.spherical:
            geom = tr.spherical_geometry(self.radius, self.s.core_rays)
            radius = self.radius
        else:
            geom = tr.plane_parallel_geometry(self.depth, self.s.n_mu)
            radius = -self.depth
        # optical depth above the top layer: τ_λ = τ_R χ_λ/χ_R (MARCS-like)
        top_tau = self.tau[0] * chi[0] / (kr_full[0] * rho[0]) if self.s.top_optical_depth else None
        sol = tr.solve(geom, chi, eps, B, self.feddington, self.hsurf, iterations=formal_iterations,
                       top_tau=top_tau)
        self.feddington, self.hsurf = sol["f"], sol["h"]
        w = self.op.weights
        dkappa = (res2["absorption"] - absn) / dT[:, None]
        dlnchi = (np.log(chi2) - np.log(chi)) / dT[:, None]
        RE, dRE, F, dF = tr.linearize(radius, chi, eps, absn, dkappa, sol["f"], sol["h"], B, dB,
                                      sol["J"], sol["H"], dlnchi, w, self.s.spherical)
        # radiative acceleration and pressure
        Hlay = np.empty_like(sol["J"])
        Hlay[0] = sol["H_surface"]
        Hlay[1:-1] = 0.5 * (sol["H"][1:] + sol["H"][:-1])
        Hlay[-1] = sol["H"][-1]
        ext = absn + sca
        self.grad = 4 * math.pi / C_LIGHT * np.sum(w * ext * Hlay, axis=1)
        self.prad = 4 * math.pi / C_LIGHT * np.sum(w * sol["f"] * sol["J"], axis=1)
        i5 = int(np.argmin(np.abs(lam - 5001.4)))   # 5000 Å air
        self.rt = dict(res=res, kr=kr_full, rho=rho, RE=RE, dRE=dRE, F=F, dF=dF, chi5000=chi[:, i5],
                       norm=np.sum(w * absn * B, axis=1), sol=sol,
                       Hsurf=float(np.sum(w * sol["H_surface"])))
        return self.rt

    def _cheap_parts(self, T, P):
        r = self.cheap.evaluate(T, P)
        return r["absorption"], r["scattering"]

    # ----------------------------------------------------------- convection
    def convection(self):
        """Henyey MLT flux at the interfaces, with ∂F/∂T_k and ∂F/∂T_{k+1}."""
        T, Pg = self.T, self.Pg
        Ptot = Pg + self.prad
        kr = self.rt["kr"]
        g = self.local_gravity()
        n = len(T)
        Fc = np.zeros(n - 1)
        dFa = np.zeros(n - 1)
        dFb = np.zeros(n - 1)
        vel = np.zeros(n - 1)
        nabla = np.zeros(n - 1)
        nad = np.zeros(n - 1)
        params = [None] * (n - 1)
        for i in range(n - 1):
            Ti = math.sqrt(T[i] * T[i + 1])
            Pi = math.sqrt(Pg[i] * Pg[i + 1])
            Pt = math.sqrt(Ptot[i] * Ptot[i + 1])
            dlnP = math.log(Ptot[i + 1] / Ptot[i])
            grad = math.log(T[i + 1] / T[i]) / dlnP
            nabla[i] = grad
            try:
                rho, cp, q, ad = self.enthalpy.derivatives(min(Ti, 9990.0), Pi, self.abundances,
                                                          include_radiation=True)
            except ValueError:
                continue
            nad[i] = ad
            ki = math.sqrt(kr[i] * kr[i + 1])
            gi = math.sqrt(g[i] * g[i + 1])
            args = (Pt, rho, gi, ki)

            def flux(Ta, Tb):
                gr = math.log(Tb / Ta) / dlnP
                tm = math.sqrt(Ta * Tb)
                return henyey_flux(tm, Pt, rho, gi, ki, gr, cp, q, ad,
                                   alpha=self.s.alpha, y=self.s.y, nu=self.s.nu)

            params[i] = (Ti, Pt, rho, gi, ki, cp, q, ad)
            Fc[i], vel[i] = flux(T[i], T[i + 1])
            h = 1e-3
            dFa[i] = (flux(T[i] * (1 + h), T[i + 1])[0] - flux(T[i] * (1 - h), T[i + 1])[0]) / (2 * h * T[i])
            dFb[i] = (flux(T[i], T[i + 1] * (1 + h))[0] - flux(T[i], T[i + 1] * (1 - h))[0]) / (2 * h * T[i + 1])
        self.conv = dict(F=Fc, dFa=dFa, dFb=dFb, v=vel, nabla=nabla, nabla_ad=nad, params=params)
        return self.conv

    # ------------------------------------------------------------- correction
    def flux_target(self):
        """Target Eddington flux H at the interfaces."""
        H0 = SIGMA * self.s.teff**4 / (4 * math.pi)
        if self.s.spherical:
            rm = 0.5 * (self.radius[1:] + self.radius[:-1])
            return H0 * (self.radius_ref / rm)**2
        return np.full(len(self.T) - 1, H0)

    def correction(self):
        """Newton ΔT from RE (upper) and flux (lower) equations."""
        rt, cv = self.rt, self.conv
        n = len(self.T)
        Ht = self.flux_target()
        Hc = cv["F"] / (4 * math.pi)
        Htot = rt["F"] + Hc
        ferr = Htot / Ht - 1
        fconv = Hc / Ht
        tau_if = np.sqrt(self.tau[1:] * self.tau[:-1])
        k0 = int(np.searchsorted(self.tau, self.s.re_switch_tau))
        conv_start = np.flatnonzero(fconv > 1e-3)
        if len(conv_start):
            k0 = min(k0, int(conv_start[0]))
        k0 = max(k0, 1)
        A = np.zeros((n, n))
        b = np.zeros(n)
        for k in range(k0):
            A[k] = rt["dRE"][k] / rt["norm"][k]
            b[k] = -rt["RE"][k] / rt["norm"][k]
        for k in range(k0, n):
            i = k - 1
            row = rt["dF"][i].copy()
            row[i] += cv["dFa"][i] / (4 * math.pi)
            row[i + 1] += cv["dFb"][i] / (4 * math.pi)
            A[k] = row / Ht[i]
            b[k] = -ferr[i]
        # Deep layers: choose the gradient ∇ at each interface so that
        # F_rad(∇) + F_conv(∇) = F_target, with F_rad ∝ ∇ (diffusion), and
        # impose it as a row  δlnT_k − δlnT_{k−1} = ∇_new ΔlnP − ΔlnT.
        kc = self._gradient_start(Ht)
        lnP = np.log(self.Pg + self.prad)
        lnT = np.log(self.T)
        for k in range(max(kc, k0), n):
            i = k - 1
            target = self._target_gradient(i, Ht[i])
            if target is None:
                continue
            A[k] = 0.0
            A[k, k] = 1.0 / self.T[k]
            A[k, k - 1] = -1.0 / self.T[k - 1]
            b[k] = target * (lnP[k] - lnP[k - 1]) - (lnT[k] - lnT[k - 1])
        dT = np.linalg.solve(A, b)
        lim = self.s.max_dlnT * self.T
        scale = min(1.0, float(np.min(lim / np.maximum(np.abs(dT), 1e-30))))
        self.last = dict(ferr=ferr, fconv=fconv, k0=k0, re=rt["RE"] / rt["norm"], dT=dT,
                         scale=scale, tau_if=tau_if)
        return dT * scale

    def _gradient_start(self, Ht):
        """First layer index of the region handled by gradient rows."""
        cv = self.conv
        n = len(self.T)
        for i in range(n - 1):
            if self.tau[i] < 1.0 or cv["params"][i] is None:
                continue
            frad = self.rt["F"][i]
            nab = cv["nabla"][i]
            if nab <= 0 or frad <= 0:
                continue
            nabla_rad = nab * Ht[i] / frad
            if nabla_rad > cv["nabla_ad"][i] or cv["F"][i] > 0:
                return i + 1
        return n

    def _target_gradient(self, i, Ht):
        cv = self.conv
        par = cv["params"][i]
        frad = self.rt["F"][i]
        nab = cv["nabla"][i]
        if par is None or frad <= 0 or nab <= 0:
            return None
        Ti, Pt, rho, gi, ki, cp, q, ad = par

        def total(x):
            fc = henyey_flux(Ti, Pt, rho, gi, ki, x, cp, q, ad,
                             alpha=self.s.alpha, y=self.s.y, nu=self.s.nu)[0] / (4 * math.pi)
            return frad * x / nab + fc - Ht

        x_rad = nab * Ht / frad
        if x_rad <= ad or total(ad) >= 0:
            new = x_rad
        else:
            lo, hi = ad, x_rad
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if total(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            new = 0.5 * (lo + hi)
        # damp: at most a factor 1.5 change of the gradient per iteration
        return float(np.clip(new, nab / 1.5, nab * 1.5))

    # --------------------------------------------------------------- driver
    def iterate(self, n_iter=20, tol_T=0.5, verbose=True, formal_iterations=2):
        import time
        if self.Pg is None:
            self.hydrostatic(sweeps=10)
        for it in range(n_iter):
            t0 = time.time()
            self.radiation(formal_iterations)
            self.convection()
            dT = self.correction()
            self.T = self.T + dT
            self.T = np.maximum(self.T, 1000.0)
            self.hydrostatic()
            L = self.last
            info = dict(iteration=it, max_dT=float(np.max(np.abs(dT))),
                        flux_err=float(np.max(np.abs(L["ferr"][L["k0"]:]))) if L["k0"] < len(L["ferr"]) else 0.0,
                        re_err=float(np.max(np.abs(L["re"][:L["k0"]]))), scale=L["scale"],
                        seconds=time.time() - t0)
            self.history.append(info)
            if verbose:
                kmax = int(np.argmax(np.abs(dT)))
                print(f"it {it:2d} max|dT| {info['max_dT']:7.2f} K at k={kmax}  flux err {info['flux_err']:.2e}  "
                      f"RE err {info['re_err']:.2e}  damp {info['scale']:.2f}  {info['seconds']:.0f}s  "
                      f"T0 {self.T[0]:.0f} T(τ=1) {np.interp(0.0, self.log_tau, self.T):.0f}",
                      flush=True)
            if info["max_dT"] < tol_T:
                break
        # final consistent state (diagnostics only; T is not changed)
        self.radiation(formal_iterations)
        self.convection()
        self.correction()
        return self

    # -------------------------------------------------------------- output
    def structure(self):
        rt = self.rt
        gases = rt["res"]["gases"]
        k_b = 1.380649e-16
        pe = np.array([g.electron_density for g in gases]) * k_b * self.T
        Ht = self.flux_target()
        fc = np.concatenate([self.conv["F"] / (4 * math.pi) / Ht, [self.conv["F"][-1] / (4 * math.pi) / Ht[-1]]])
        return dict(log_tau=self.log_tau, T=self.T.copy(), Pg=self.Pg.copy(), Pe=pe,
                    Prad=self.prad.copy(), rho=rt["rho"].copy(), kappa_ross=rt["kr"].copy(),
                    depth=self.depth.copy(), fconv=fc)


def _default_grid():
    return np.array([-5.0, -4.8, -4.6, -4.4, -4.2, -4.0, -3.8, -3.6, -3.4, -3.2, -3.0,
                     -2.8, -2.6, -2.5, -2.4, -2.3, -2.2, -2.1, -2.0, -1.9, -1.8, -1.7,
                     -1.6, -1.5, -1.4, -1.3, -1.2, -1.1, -1.0, -0.9, -0.8, -0.7, -0.6,
                     -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                     0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
