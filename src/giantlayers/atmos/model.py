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
from .opacity import Opacity, planck_lambda, planck_layers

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
    switch_fconv: float = 2e-2        # convective flux fraction that moves the RE/flux split up
    switch_min_tau: float = 1e-3      # ... but never above this τ
    re_convective: bool = True        # RE rows include the convective flux divergence
    max_dlnT: float = 0.05
    # Opacity-sensitivity limiter (0 = off): per layer, |dlnT| is also kept
    # below kappa_limit / |d ln κ_P / d ln T|, with κ_P the Planck-weighted
    # absorption.  Keeps the Newton step in the linear regime where the
    # opacity changes steeply with T (C3 dissociation near 2000 K in
    # carbon-rich gas).
    kappa_limit: float = 0.3
    kappa_limit_min_tau: float = 1e-4  # the limiter acts only at Rosseland τ >= this
    # RE Jacobian safeguard: where the opacity term Σ w (∂κ/∂T)(J − B) of
    # ∂RE_k/∂T_k cancels or flips the Planck term, drop it for that row
    # (a Λ-iteration-like step with the opacity held fixed).
    re_safeguard: bool = True
    # Spherical hydrostatics: hold g_rad/g (not g_rad) fixed while r(τ)
    # moves between transfer solutions.  The flux, and so g_rad, falls as
    # 1/r² like gravity; holding g_rad fixed while g drops as layers move
    # out drives a runaway extension of the outer layers.
    grad_dilution: bool = False
    # Relaxed convergence test for the outermost layers (0 = off): layers
    # with τ_R < top_tau only need |ΔT| and the undamped step below top_tol
    # (K); the usual tolerance applies everywhere else.  For models whose
    # top one or two layers creep or oscillate by a few K indefinitely.
    top_tau: float = 0.0
    top_tol: float = 20.0
    # Aitken (geometric-series) extrapolation of slowly creeping layers:
    # where a layer's last three corrections keep their sign and shrink by a
    # steady factor r (0.5-0.97), its step is extrapolated to dT/(1 - r),
    # capped at max_dlnT.  Applied at most every third iteration.
    accelerate: bool = False
    # Modified Newton: once the undamped step of the previous iteration is
    # below this (K), keep the radiative Jacobian (∂RE/∂T, ∂F/∂T and the
    # opacity derivatives) of the last full linearization instead of
    # rebuilding it, for at most jacobian_reuse_max iterations in a row.
    # The residuals are always fresh, so the fixed point (the converged
    # model) is the same; a reused iteration skips the second opacity
    # evaluation and the linearization.  0 = off (rebuild every iteration).
    jacobian_reuse_dT: float = 0.0
    jacobian_reuse_max: int = 3
    geff_min: float = 0.5             # effective gravity g − g_rad is kept ≥ geff_min·g in hydrostatic
                                      # equilibrium (g_rad capped at (1 − geff_min) g) in the outer layers;
                                      # larger values give a pseudo-static outer atmosphere for
                                      # super-Eddington layers (0.5 binds where g_rad > 0.5 g, i.e. log τ ≲ −2.5
                                      # in the coolest metal/carbon-rich giants; ≤ 15 K there)
    geff_min_deep: float = 0.05       # ... the floor below geff_split_log_tau (0.05: g_rad capped at 0.95 g).
                                      # With one floor at every depth (0.2.0) the 0.5 g cap also bound in the
                                      # radiation-dominated deepest layers of metal-rich low-g models and made
                                      # T jump at log τ 1.8–2 (by up to ~4000 K); set equal to geff_min for that.
    geff_split_log_tau: float = 0.0   # ... centre of the transition from geff_min to geff_min_deep (log τ_R),
    geff_split_width: float = 0.5     # ... over this width in log τ_R (linear in log τ)
    anderson: int = 0                 # Anderson mixing depth for the Newton fixed point (0 = off)
    anderson_start_dT: float = 30.0   # ... switched on once the undamped step is below this (K)
    anderson_beta: float = 1.0        # ... mixing parameter
    # Local radiative-equilibrium solve in the outermost layers (0 = off):
    # above this Rosseland τ (and above the RE/flux split), each layer's T
    # is set by solving Σ w κ(T) (J − B(T)) = 0 with J and P_g held fixed,
    # using the full κ(T) on a small bracket of trial temperatures, instead
    # of the coupled Newton step.  The optically thin top layers barely
    # affect J, and their coupled Newton steps can wander in limit cycles.
    local_re_tau: float = 0.0
    # Under-relaxation of the Eddington factors f and surface factor h
    # carried from one formal solution to the next (1 = none).
    edd_relax: float = 1.0
    # Include the response of J to the optical-depth steps (χ_λ/χ_R per
    # layer) in the Jacobian; without it the RE rows miss the coupling of a
    # layer's T to J in the layers above, and the cool top layers of some
    # models fall into a limit cycle.
    chi_jacobian: bool = True
    chi_jacobian_tau: float = 1e-2    # apply it only to layers with τ_R below this (0 = all)
    chi_jacobian_max_logg: float = 1.5  # and only for log g at or below this (slows cool dwarfs)
    chi_off_dT: float = 1000.0        # drop the term if the undamped step stays above this (K)
    osc_damping: bool = True          # per-layer damping of sign-flipping Newton corrections
    radius_relax: float = 0.3         # under-relaxation of r(τ) updates in spherical models
    dT_fraction: float = 1e-3         # finite-difference step for ∂κ/∂T
    core_rays: int = 12
    top_optical_depth: bool = True
    gradient_min_tau: float = 3.0     # shallowest interface handled by gradient rows
    fconv_threshold: float = 0.3      # convective flux fraction that starts the deep treatment
    deep_start: str = "convective"    # "convective" or "tau" (see Atmosphere._gradient_start)
    gradient_relax: float = 0.7       # under-relaxation of the target gradient
    secant: bool = False              # secant update of the target gradient
    deep_integration: bool = True     # integrate T and P inward in the convective zone
    relax: float = 1.0                # factor applied to the Newton ΔT
    flux_tol: float = 5e-3            # convergence also needs max |flux error| below this
    re_tol: float = 0.0               # if > 0, convergence also needs max |RE residual| (RE rows) below this
    flux_tol_all: float = 2e-2        # ... and the total (radiative + convective) flux error at
                                      # every depth with τ ≥ switch_min_tau, including the RE rows
                                      # (MLT blips in the outermost layers are ignored, as in the split)
    limiter: str = "hybrid"           # "global" (scale the whole step), "layer" or "hybrid"    # material above the top layer (τ_λ = τ_R χ_λ/χ_R)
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
        """Integrate dPg/dτ = (g(r) − g_rad)/κ_R on the τ_R grid.

        In spherical models P(τ) and r(τ) are coupled: low g in the outer
        layers lowers P and ρ, which stretches the layers and lowers g
        further.  Sweeping the two alternately oscillates and diverges at
        log g ≲ 0.5, so the first call converges the plane-parallel
        structure, and later radius updates are under-relaxed."""
        if self.s.spherical and getattr(self, "radius", None) is None:
            self._flat = True
            self._hydrostatic(max(sweeps, 10), tol)
            self._flat = False
            sweeps = max(sweeps, 40)
        return self._hydrostatic(sweeps, tol)

    def _hydrostatic(self, sweeps, tol):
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
            grad = self._grad_now(g)
            gfl = self._geff_floor(g)
            # top: P0 = τ0 (g − grad)/κ(P0)
            p = P[0]
            # κ ∝ P^a above the top point gives P0 = (1 + a) τ0 (g − g_rad)/κ0.
            slope = float(np.clip((lk[2, 0] - lk[0, 0]) / (lf[2] - lf[0]), 0.0, 2.0))
            for _ in range(30):
                pn = (1 + slope) * tau[0] * max(g[0] - grad[0], gfl[0]) / math.exp(interp(lk, 0, math.log(p)))
                if abs(pn / p - 1) < 1e-8:
                    p = pn
                    break
                p = math.sqrt(p * pn)
            newP[0] = p
            for k in range(1, n):
                dt = tau[k] - tau[k - 1]
                fprev = max(g[k - 1] - grad[k - 1], gfl[k - 1]) / math.exp(interp(lk, k - 1, math.log(newP[k - 1])))
                p = newP[k - 1] + dt * fprev
                for _ in range(40):
                    fk = max(g[k] - grad[k], gfl[k]) / math.exp(interp(lk, k, math.log(p)))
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
            r_old = getattr(self, "radius", None)
            self._update_radius(kap_k, rho_k)
            if r_old is not None and self.radius is not None:
                change = max(change, float(np.max(np.abs(np.log(self.radius / r_old)))))
            if change < tol and sweep > 0:
                break
        self.Pg = P
        return change

    def _geff_floor(self, g):
        """Lowest effective gravity g − g_rad allowed in hydrostatic equilibrium at each depth: geff_min·g in the
        outer layers, geff_min_deep·g below log τ_R = geff_split_log_tau, linear in log τ across geff_split_width."""
        lt = np.log10(self.tau)
        w = self.s.geff_split_width
        if w > 0:
            f = np.clip((lt - (self.s.geff_split_log_tau - 0.5 * w)) / w, 0.0, 1.0)
        else:
            f = (lt >= self.s.geff_split_log_tau).astype(float)
        return (self.s.geff_min * (1.0 - f) + self.s.geff_min_deep * f) * g

    def _grad_now(self, g):
        """g_rad for the current radii (see Settings.grad_dilution)."""
        gamma = getattr(self, "_gamma", None)
        if self.s.grad_dilution and self.s.spherical and gamma is not None and len(gamma) == len(g):
            return gamma * g
        return self.grad

    def local_gravity(self):
        if not self.s.spherical or getattr(self, "radius", None) is None or getattr(self, "_flat", False):
            return np.full(len(self.T), self.gravity)
        return self.gravity * (self.radius_ref / self.radius)**2

    def _update_radius(self, kappa, rho, relax=None):
        """r(τ) from dr = −dτ/(κρ), anchored at r(τ_R = 1) = R (or z(τ=1) = 0).

        In spherical models the new depth scale is mixed with the old one
        (factor relax) to keep the P–r coupling from oscillating."""
        if relax is None:
            relax = self.s.radius_relax
        tau = self.tau
        inv = 1.0 / (kappa * rho)
        dz = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tau))])
        z1 = np.interp(0.0, self.log_tau, dz)
        depth = dz - z1   # positive inward, 0 at τ_R = 1
        old = getattr(self, "depth", None)
        if (self.s.spherical and old is not None and len(old) == len(depth)
                and not getattr(self, "_flat", False)):
            depth = old + relax * (depth - old)
        if self.s.spherical:
            # keep r > 0 and the outer extension bounded (g ≥ g_ref/16)
            self._extension_clipped = bool(np.any(depth <= -3.0 * self.radius_ref))
            depth = np.clip(depth, -3.0 * self.radius_ref, 0.9 * self.radius_ref)
        self.depth = depth
        if self.s.spherical:
            self.radius = self.radius_ref - depth
        else:
            self.radius = None

    # ------------------------------------------------------------ transfer
    def _check_depth_scale(self, radius):
        """Raise RuntimeError("depth scale collapsed ...") if any layer has zero or negative
        thickness (the CLI recognizes this message and tries continuation/collapse retry)."""
        steps = np.diff(radius) if self.s.spherical else np.diff(self.depth)
        if np.all(np.isfinite(radius)) and (np.all(steps < 0) if self.s.spherical
                                            else np.all(steps > 0)):
            return
        grad = getattr(self, "grad", None)
        try:
            edd = float(np.max(grad / self.local_gravity())) if grad is not None else float("nan")
        except Exception:
            edd = float("nan")
        raise RuntimeError("depth scale collapsed (layers with zero or negative thickness); "
                           f"max g_rad/g = {edd:.2f}" +
                           (" - radiation pressure exceeds gravity (super-Eddington) in the "
                            "current structure" if edd >= 1 else "") +
                           (" - the hydrostatic atmosphere extends beyond 3 stellar radii "
                            "(effectively unbound)" if getattr(self, "_extension_clipped", False)
                            else ""))

    def radiation(self, formal_iterations=2, derivatives=True):
        """Opacities, transfer, derivatives.  Fills self.rt.

        With ``derivatives=False`` the radiative Jacobian (dRE, dF, re_dk
        and the opacity derivatives) is carried over from the last call that
        built one (or built, if there is none of the right size); with
        ``derivatives=None`` it is not needed at all (carried over if
        possible, else left as None).  RE and F are always those of the
        current state."""
        T, P = self.T, self.Pg
        n = len(T)
        lam = self.op.wavelengths
        prev = getattr(self, "rt", None)
        have = prev is not None and prev["dRE"] is not None and prev["dRE"].shape[0] == n
        if derivatives is False and not have:
            derivatives = True
        res = self.op.evaluate(T, P)
        # (evaluated here, before the cheap opacities, so that the chemistry
        # warm starts are the same as without Jacobian reuse)
        res2 = self.op.evaluate(T + self.s.dT_fraction * T, P) if derivatives else None
        rho = res["density"]
        absn, sca = res["absorption"], res["scattering"]
        chi = (absn + sca) * rho[:, None]
        eps = absn / (absn + sca)
        B, dB = planck_layers(lam, np.asarray(T, dtype=np.float64))
        kr_full = self.op.rosseland(T, absn, sca)
        kr_cheap = self.cheap.rosseland(T, *self._cheap_parts(T, P))
        self.kappa_correction = kr_full / kr_cheap
        # depth scale consistent with the full κ_R
        self._update_radius(kr_full, rho)
        radius = self.radius if self.s.spherical else -self.depth
        # check before the transfer kernels, which cannot handle zero-thickness layers
        self._check_depth_scale(radius)
        if self.s.spherical:
            geom = tr.spherical_geometry(self.radius, self.s.core_rays)
        else:
            geom = tr.plane_parallel_geometry(self.depth, self.s.n_mu)
        # optical depth above the top layer: τ_λ = τ_R χ_λ/χ_R (MARCS-like)
        top_tau = self.tau[0] * chi[0] / (kr_full[0] * rho[0]) if self.s.top_optical_depth else None
        sol = tr.solve(geom, chi, eps, B, self.feddington, self.hsurf, iterations=formal_iterations,
                       top_tau=top_tau, gpu=self.op.__dict__.get("gpu"))
        a = self.s.edd_relax
        if a < 1.0 and getattr(self, "_edd_set", False) and self.feddington is not None \
                and self.hsurf is not None:
            self.feddington = self.feddington + a * (sol["f"] - self.feddington)
            self.hsurf = self.hsurf + a * (sol["h"] - self.hsurf)
        else:
            self.feddington, self.hsurf = sol["f"], sol["h"]
        self._edd_set = True
        w = self.op.weights
        if derivatives:
            RE, dRE, F, dF, re_dk = self._linearize(T, res, res2, chi, eps, kr_full, B, dB, sol,
                                                    radius)
        else:
            RE = np.sum(w * absn * (sol["J"] - B), axis=1)
            F = np.sum(w * sol["H"], axis=1)
            dRE, dF, re_dk = (prev["dRE"], prev["dF"], prev["re_dk"]) if have else (None,) * 3
        self.jacobian_fresh = bool(derivatives)
        # radiative acceleration and pressure
        Hlay = np.empty_like(sol["J"])
        Hlay[0] = sol["H_surface"]
        Hlay[1:-1] = 0.5 * (sol["H"][1:] + sol["H"][:-1])
        Hlay[-1] = sol["H"][-1]
        ext = absn + sca
        self.grad = 4 * math.pi / C_LIGHT * np.sum(w * ext * Hlay, axis=1)
        self._gamma = self.grad / self.local_gravity()
        self.prad = 4 * math.pi / C_LIGHT * np.sum(w * sol["f"] * sol["J"], axis=1)
        i5 = int(np.argmin(np.abs(lam - 5001.4)))   # 5000 Å air
        self.rt = dict(res=res, kr=kr_full, rho=rho, RE=RE, dRE=dRE, F=F, dF=dF, chi5000=chi[:, i5],
                       re_dk=re_dk,
                       norm=np.sum(w * absn * B, axis=1), sol=sol,
                       Hsurf=float(np.sum(w * sol["H_surface"])))
        return self.rt

    def _linearize(self, T, res, res2, chi, eps, kr_full, B, dB, sol, radius):
        """Radiative Jacobian from the opacities at T + dT (res2) and the transfer linearization.
        Returns RE, dRE, F, dF and re_dk = Σ w ∂κ/∂T (J − B)."""
        w = self.op.weights
        absn, rho = res["absorption"], res["density"]
        dT = self.s.dT_fraction * T
        chi2 = (res2["absorption"] + res2["scattering"]) * res2["density"][:, None]
        dkappa = (res2["absorption"] - absn) / dT[:, None]
        wB = w * B
        self._dlnkap_dlnT = T * np.sum(wB * dkappa, axis=1) / np.maximum(np.sum(wB * absn, axis=1), 1e-300)
        # On the fixed τ_R grid the optical-depth steps scale with χ_λ/χ_R,
        # not with χ_λ: a hotter layer is also geometrically thinner.
        chiR = kr_full * rho
        chiR2 = self.op.rosseland(T + dT, res2["absorption"], res2["scattering"]) * res2["density"]
        dlnchi = (np.log(chi2) - np.log(chi) - (np.log(chiR2) - np.log(chiR))[:, None]) / dT[:, None]
        self._check_depth_scale(radius)
        # χ-response columns only above chi_jacobian_tau (0 = every layer)
        dlnchi_j = dlnchi
        chi_on = (self.s.chi_jacobian and self.s.logg <= self.s.chi_jacobian_max_logg
                  and getattr(self, "_chi_active", True))
        if chi_on and self.s.chi_jacobian_tau > 0:
            dlnchi_j = np.where((self.tau < self.s.chi_jacobian_tau)[:, None], dlnchi, 0.0)
        RE, dRE, F, dF = tr.linearize(radius, chi, eps, absn, dkappa, sol["f"], sol["h"], B, dB,
                                      sol["J"], sol["H"], dlnchi, w, self.s.spherical,
                                      chi_on, dlnchi_j, gpu=self.op.__dict__.get("gpu"))
        re_dk = np.sum(w * dkappa * (sol["J"] - B), axis=1)
        return RE, dRE, F, dF, re_dk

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
                rho, cp, q, ad = self.enthalpy.derivatives(min(Ti, self.chem.temperatures[-1] - 10.0), Pi, self.abundances,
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
        # convective blips in the outermost layers (τ < 10⁻³) are ignored
        conv_start = np.flatnonzero((fconv > self.s.switch_fconv) & (tau_if >= self.s.switch_min_tau))
        if len(conv_start):
            k0 = min(k0, int(conv_start[0]))
        k0 = max(k0, 1)
        # A weak convective layer high up can switch on and off between
        # iterations; moving the RE/flux split with it makes the Newton
        # step cycle.  Let the split move only upward.
        prev_k0 = getattr(self, "_k0_prev", None)
        if prev_k0 is not None:
            k0 = min(k0, prev_k0)
        self._k0_prev = k0
        A = np.zeros((n, n))
        b = np.zeros(n)
        self._re_guarded = []
        for k in range(k0):
            row = rt["dRE"][k].copy()
            if self.s.re_safeguard:
                d0 = row[k] - rt["re_dk"][k]
                if row[k] * d0 <= 0 or abs(row[k]) < 0.5 * abs(d0):
                    row[k] = d0
                    self._re_guarded.append(k)
            A[k] = row / rt["norm"][k]
            b[k] = -rt["RE"][k] / rt["norm"][k]
        if self.s.re_convective and k0 > 0:
            # Energy balance with convection: Σ w κ (J − B) = (1/ρ) dH_conv/dr,
            # so convective flux above the RE/flux split is not ignored.
            rr = self.radius if self.s.spherical else -self.depth
            r_if = 0.5 * (rr[:-1] + rr[1:])
            rho = rt["rho"]
            # Ignore convective flux at interfaces above switch_min_tau, as the
            # RE/flux split does: there MLT gives tiny, intermittent fluxes
            # (1e-5..1e-3 of the total) whose divergence, divided by the low
            # density, swamps the radiative terms and props up the top layers
            # far from radiative equilibrium.
            use = tau_if >= self.s.switch_min_tau
            for k in range(min(k0, n - 1)):
                r_up = rr[0] if k == 0 else r_if[k - 1]
                dr = r_up - r_if[k]
                if not dr > 0:
                    continue
                up_ok = k > 0 and use[k - 1]
                if not (up_ok or use[k]):
                    continue
                c = 1.0 / (rho[k] * dr * rt["norm"][k])
                h_up = Hc[k - 1] if up_ok else 0.0
                h_dn = Hc[k] if use[k] else 0.0
                b[k] += (h_up - h_dn) * c
                if up_ok:
                    A[k, k - 1] -= cv["dFa"][k - 1] / (4 * math.pi) * c
                    A[k, k] -= cv["dFb"][k - 1] / (4 * math.pi) * c
                if not use[k]:
                    continue
                A[k, k] += cv["dFa"][k] / (4 * math.pi) * c
                A[k, k + 1] += cv["dFb"][k] / (4 * math.pi) * c
        # energy-balance residual of the RE rows, including the convective
        # flux divergence when re_convective is on (diagnostic)
        re_resid = rt["RE"] / rt["norm"]
        re_resid[:k0] = -b[:k0]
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
        prev = getattr(self, "_secant", None)
        self._secant = (cv["nabla"].copy(), Htot / Ht)
        self._kc = kc
        if self.s.deep_integration and kc < n:
            # Diffusion-to-transfer flux ratio at each interface, used by
            # the inward integration of the convective zone.
            g = self.local_gravity()
            Pt = self.Pg + self.prad
            kr = rt["kr"]
            self._diff_ratio = np.ones(n - 1)
            for i in range(n - 1):
                hd = self._diffusion_h(math.sqrt(self.T[i] * self.T[i + 1]), math.sqrt(g[i] * g[i + 1]),
                                       math.sqrt(kr[i] * kr[i + 1]), math.sqrt(Pt[i] * Pt[i + 1]),
                                       cv["nabla"][i])
                if hd > 0 and rt["F"][i] > 0:
                    self._diff_ratio[i] = rt["F"][i] / hd
            for k in range(kc, n):
                A[k] = 0.0
                A[k, k] = 1.0 / self.T[k]
                A[k, k - 1] = -1.0 / self.T[k - 1]
                b[k] = 0.0
        for k in range(kc, n) if not self.s.deep_integration else ():
            i = k - 1
            target = self._target_gradient(i, Ht[i])
            if target is not None and prev is not None and self.s.secant:
                # Secant on the realised total flux vs ∇ from the previous iteration.
                dn = cv["nabla"][i] - prev[0][i]
                df = Htot[i] / Ht[i] - prev[1][i]
                if abs(dn) > 1e-4 * cv["nabla"][i] and df / dn > 0:
                    nab = cv["nabla"][i]
                    sec = nab + (1 - Htot[i] / Ht[i]) / (df / dn)
                    target = float(np.clip(sec, nab / 1.5, nab * 1.5))
            if target is None:
                continue
            target = cv["nabla"][i] + self.s.gradient_relax * (target - cv["nabla"][i])
            A[k] = 0.0
            A[k, k] = 1.0 / self.T[k]
            A[k, k - 1] = -1.0 / self.T[k - 1]
            b[k] = target * (lnP[k] - lnP[k - 1]) - (lnT[k] - lnT[k - 1])
        dT = self.s.relax * np.linalg.solve(A, b)
        if self.s.local_re_tau > 0:
            top = np.flatnonzero(self.tau < self.s.local_re_tau)
            top = top[top < k0]
            if len(top):
                dT[top] = self._local_re_dT(top, dT[top])
        self._raw_dT = dT.copy()
        lim = self.s.max_dlnT * self.T
        if self.s.limiter == "layer":
            # per-layer soft limiter
            limited = lim * np.tanh(dT / lim)
            scale = float(np.min(np.where(np.abs(dT) > 0, np.abs(limited) / np.maximum(np.abs(dT), 1e-30), 1.0)))
            dT = limited
        elif self.s.limiter == "hybrid":
            # global scaling, but never below 0.3: a few layers asking for
            # huge steps (often the top layers in the first iterations)
            # would otherwise freeze the whole model; those layers are
            # clipped individually instead.
            scale = max(0.3, min(1.0, float(np.min(lim / np.maximum(np.abs(dT), 1e-30)))))
            dT = lim * np.tanh(dT * scale / lim)
        else:
            # global scaling keeps the Newton direction
            scale = min(1.0, float(np.min(lim / np.maximum(np.abs(dT), 1e-30))))
            dT = dT * scale
        if self.s.kappa_limit > 0 and getattr(self, "_dlnkap_dlnT", None) is not None:
            # applied per layer after the main limiter, so a few opacity-stiff
            # layers do not shrink the whole step
            klim = np.minimum(lim, self.s.kappa_limit * self.T
                              / np.maximum(np.abs(self._dlnkap_dlnT), 1e-30))
            klim = np.where(self.tau >= self.s.kappa_limit_min_tau, klim, lim)
            dT = klim * np.tanh(dT / klim)
        self.last = dict(ferr=ferr, fconv=fconv, k0=k0, re=re_resid, dT=dT,
                         scale=scale, tau_if=tau_if)
        return dT

    @staticmethod
    def _diffusion_h(T, g, kappa, Ptot, nabla):
        """Eddington flux of radiative diffusion for gradient ∇ (per unit ∇ scaling)."""
        return 4 * SIGMA * T**4 * g * nabla / (3 * math.pi * kappa * Ptot)

    def integrate_deep(self, kc, inner_iterations=12):
        """March T and P inward from layer kc − 1 through the convective zone.

        At each interface ∇ solves  c·H_diff(∇) + F_conv(∇)/4π = H_target,
        where c is the transfer/diffusion flux ratio of the last radiation
        solution, and T_k = T_{k−1} (P_k/P_{k−1})^∇ is integrated together
        with hydrostatic equilibrium."""
        n = len(self.T)
        if kc >= n:
            return
        T, P, tau = self.T, self.Pg, self.tau
        g = self.local_gravity()
        Ht = self.flux_target()
        prad = self.prad
        kap = np.empty(n)
        rho = np.empty(n)

        def kappa_at(t, p, k):
            kr, rh = self._kappa_coarse(np.array([t]), np.array([p]))
            return kr[0] * self.kappa_correction[k], rh[0]

        kap[kc - 1], rho[kc - 1] = kappa_at(T[kc - 1], P[kc - 1], kc - 1)
        self._deep_pred = {}
        gfl = self._geff_floor(g)
        for k in range(kc, n):
            i = k - 1
            tk, pk = T[k], P[k]
            geff_prev = max(g[i] - self.grad[i], gfl[i])
            geff = max(g[k] - self.grad[k], gfl[k])
            c = self._diff_ratio[i] if hasattr(self, "_diff_ratio") else 1.0
            for _ in range(inner_iterations):
                kk, rk = kappa_at(tk, pk, k)
                p_new = P[i] + (tau[k] - tau[i]) * 0.5 * (geff_prev / kap[i] + geff / kk)
                ti = math.sqrt(T[i] * tk)
                pgi = math.sqrt(P[i] * p_new)
                pti = math.sqrt((P[i] + prad[i]) * (p_new + prad[k]))
                ki = math.sqrt(kap[i] * kk)
                gi = math.sqrt(g[i] * g[k])
                try:
                    rho_i, cp, q, ad = self.enthalpy.derivatives(min(ti, self.chem.temperatures[-1] - 10.0), pgi, self.abundances,
                                                                 include_radiation=True)
                except ValueError:
                    rho_i, cp, q, ad = None, None, None, None

                def total(x):
                    h = c * self._diffusion_h(ti, gi, ki, pti, x)
                    if rho_i is not None:
                        h += henyey_flux(ti, pti, rho_i, gi, ki, x, cp, q, ad, alpha=self.s.alpha,
                                         y=self.s.y, nu=self.s.nu)[0] / (4 * math.pi)
                    return h - Ht[i]

                lo, hi = 1e-4, 30.0
                if total(hi) < 0:
                    nab = hi
                else:
                    for _ in range(60):
                        mid = math.sqrt(lo * hi)
                        if total(mid) > 0:
                            hi = mid
                        else:
                            lo = mid
                    nab = math.sqrt(lo * hi)
                t_new = T[i] * math.exp(nab * math.log((p_new + prad[k]) / (P[i] + prad[i])))
                done = abs(t_new / tk - 1) < 1e-6 and abs(p_new / pk - 1) < 1e-6
                tk = 0.5 * (tk + t_new)
                pk = 0.5 * (pk + p_new)
                if done:
                    break
            T[k], P[k] = tk, pk
            kap[k], rho[k] = kappa_at(tk, pk, k)
            self._deep_pred[i] = (nab, c, c * self._diffusion_h(ti, gi, ki, pti, nab) / Ht[i],
                                  total(nab) / Ht[i] + 1)

    def _gradient_start(self, Ht):
        """First layer handled by the inward integration of the convection zone.

        Mode "tau": below the first interface deeper than gradient_min_tau.
        Mode "convective": below the first interface (τ ≥ gradient_min_tau)
        carrying more than fconv_threshold of the flux; the choice is frozen
        once made so the split between Newton rows and the integration does
        not move between iterations."""
        n = len(self.T)
        if self.s.deep_start == "convective":
            if getattr(self, "_kc_frozen", None) is not None:
                return self._kc_frozen
            cv = self.conv
            for i in range(n - 1):
                if self.tau[i] < self.s.gradient_min_tau or cv["params"][i] is None:
                    continue
                if cv["F"][i] / (4 * math.pi) > self.s.fconv_threshold * Ht[i]:
                    self._kc_count = getattr(self, "_kc_count", 0) + 1
                    if self._kc_count >= 2:
                        self._kc_frozen = i + 1
                    return i + 1
        for i in range(n - 1):
            if self.tau[i] >= self.s.gradient_min_tau and self.conv["params"][i] is not None:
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

    def _oscillation_damping(self, dT, floor=0.1, key="newton"):
        """Per-layer under-relaxation of corrections that flip sign.

        Strongly non-linear layers (the top layers of warm low-gravity
        models, for example) can make the Newton step overshoot and
        alternate.  A layer whose correction changes sign is damped by half,
        and the factor recovers by 1.5 per iteration while the sign holds."""
        n = len(dT)
        state = self.__dict__.setdefault("_osc_state", {})
        prev, w = state.get(key, (None, None))
        if prev is None or len(prev) != n:
            w = np.ones(n)
        else:
            flip = (dT * prev < 0) & (np.abs(dT) > 0.5)
            w = np.where(flip, np.maximum(0.5 * w, floor), np.minimum(1.5 * w, 1.0))
        dT = dT * w
        state[key] = (dT, w)
        return dT

    # --------------------------------------------------------------- driver
    def _local_re_dT(self, top, newton):
        """Per-layer root of Σ w κ(T)(J − B(T)) at fixed J and P_g (see Settings.local_re_tau)."""
        f = np.array([0.94, 0.96, 0.98, 0.99, 1.0, 1.01, 1.02, 1.04, 1.06])
        T0, P0 = self.T[top], self.Pg[top]
        TT = (T0[:, None] * f[None, :]).ravel()
        res = self.op.evaluate(TT, np.repeat(P0, len(f)))
        lam, w = self.op.wavelengths, self.op.weights
        kap = res["absorption"].reshape(len(top), len(f), -1)
        B = np.array([planck_lambda(lam, t)[0] for t in TT]).reshape(kap.shape)
        J = self.rt["sol"]["J"][top]
        re = np.sum(w * kap * (J[:, None, :] - B), axis=2)
        out = newton.copy()
        self._local_re_used = 0
        c = len(f) // 2
        for i in range(len(top)):
            r = re[i]
            js = np.flatnonzero(r[:-1] * r[1:] <= 0)
            if not len(js):
                continue
            j = js[np.argmin(np.abs(js + 0.5 - c))]
            t1, t2 = T0[i] * f[j], T0[i] * f[j + 1]
            root = t1 if r[j] == r[j + 1] else t1 - r[j] * (t2 - t1) / (r[j + 1] - r[j])
            out[i] = root - T0[i]
            self._local_re_used += 1
        return out

    def _accelerate(self, dT):
        """Aitken extrapolation of layers whose corrections shrink geometrically."""
        hist = getattr(self, "_acc_hist", [])
        hist = (hist + [dT.copy()])[-3:]
        self._acc_hist = hist
        self._acc_wait = getattr(self, "_acc_wait", 0) + 1
        if len(hist) < 3 or self._acc_wait < 3:
            return dT
        d0, d1, d2 = hist
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = d1 / d0
            r2 = d2 / d1
        ok = ((r1 > 0.5) & (r1 < 0.97) & (r2 > 0.5) & (r2 < 0.97) & (np.abs(r1 - r2) < 0.1)
              & (np.abs(d2) > 0.5))
        kc = getattr(self, "_kc", len(dT))
        ok[kc:] = False
        if not np.any(ok):
            return dT
        lim = self.s.max_dlnT * self.T
        ext = dT.copy()
        ext[ok] = np.clip(dT[ok] / (1.0 - r2[ok]), -lim[ok], lim[ok])
        self._acc_wait = 0
        self._acc_hist = []
        self._accelerated = int(np.count_nonzero(ok))
        return ext

    def _anderson(self, dT):
        """Anderson mixing (type II) of the radiative-layer Newton fixed point.

        Treats the undamped Newton step f(T) as the residual of the map
        T -> T + f(T) and combines the last ``anderson`` iterates to land on
        its fixed point.  Aimed at models that settle into a few-K limit cycle
        in the upper layers, where single Newton steps overshoot and return."""
        kc = getattr(self, "_kc", len(dT))
        if kc <= 1:
            return dT
        f = np.asarray(self._raw_dT[:kc], dtype=float)
        x = np.asarray(self.T[:kc], dtype=float)
        hist = getattr(self, "_and_hist", [])
        if (float(np.max(np.abs(f))) > self.s.anderson_start_dT
                or (hist and len(hist[-1][0]) != kc)):
            self._and_hist = []
            return dT
        hist = (hist + [(x.copy(), f.copy())])[-(self.s.anderson + 1):]
        self._and_hist = hist
        if len(hist) < 2:
            return dT
        X = np.array([h[0] for h in hist]).T
        F = np.array([h[1] for h in hist]).T
        dX, dF = np.diff(X, axis=1), np.diff(F, axis=1)
        gamma, *_ = np.linalg.lstsq(dF, f, rcond=1e-10)
        b = self.s.anderson_beta
        step = b * f - (dX + b * dF) @ gamma
        if not np.all(np.isfinite(step)) or np.max(np.abs(step)) > 3.0 * max(np.max(np.abs(f)), 1.0):
            self._and_hist = hist[-1:]
            return dT
        lim = self.s.max_dlnT * self.T[:kc]
        out = dT.copy()
        out[:kc] = np.clip(step, -lim, lim)
        self._anderson_used = getattr(self, "_anderson_used", 0) + 1
        return out

    def iterate(self, n_iter=20, tol_T=0.5, verbose=True, formal_iterations=2, give_up_after=None):
        """Iterate to convergence.  With ``give_up_after`` the loop stops early
        (``converged`` stays False) once that many iterations have passed and
        the undamped step is still above 100 K, so a caller can restart from
        a better structure instead of spending the remaining iterations."""
        import time
        self.converged = False
        if self.Pg is None:
            self.hydrostatic(sweeps=10)
        reused = 0
        for it in range(n_iter):
            t0 = time.time()
            fresh = True
            if (self.s.jacobian_reuse_dT > 0 and self.history and reused < self.s.jacobian_reuse_max
                    and self.history[-1]["max_dT_undamped"] < self.s.jacobian_reuse_dT):
                fresh = False
            try:
                self.radiation(formal_iterations, derivatives=fresh)
                reused = 0 if self.jacobian_fresh else reused + 1
            except ValueError as err:
                if "NaN" not in str(err):
                    raise
                raise RuntimeError(f"non-finite opacities or state in the radiation step ({err})") from err
            # Diagnostic only: g_rad > g in some layer of an intermediate
            # structure does not mean that no hydrostatic solution exists
            # (5500 K, log g 0 models pass through g_rad/g ≈ 2 and converge).
            self.eddington_ratio = float(np.max((self.grad / self.local_gravity())[1:]))
            self.convection()
            dT = self.correction()
            if self.s.osc_damping:
                dT = self._oscillation_damping(dT)
            if not np.all(np.isfinite(dT)):
                raise RuntimeError("the temperature correction is non-finite (singular "
                                   "linearization); max g_rad/g = "
                                   f"{self.eddington_ratio:.2f}")
            if self.s.accelerate:
                dT = self._accelerate(dT)
            if self.s.anderson > 0:
                dT = self._anderson(dT)
            self.T = self.T + dT
            self.T = np.maximum(self.T, 1000.0)
            self.hydrostatic()
            if not (np.all(np.isfinite(self.Pg)) and np.all(np.isfinite(self.T))):
                raise RuntimeError("hydrostatic equilibrium produced non-finite pressures")
            deep_raw = 0.0
            if self.s.deep_integration and self._kc < len(self.T):
                T_before = self.T.copy()
                self.integrate_deep(self._kc)
                if not np.all(np.isfinite(self.T)):
                    raise RuntimeError("the convection-zone integration produced non-finite "
                                       "temperatures (no consistent deep structure)")
                deep_raw = float(np.max(np.abs(self.T - T_before)))
                # The integration uses the transfer/diffusion flux ratio of the
                # previous iteration; where that lags, the deep layers can swing
                # back and forth.  Damp layers whose change flips sign.
                self.T = T_before + self._oscillation_damping(self.T - T_before, key="deep")
                self.hydrostatic()
                dT = dT + (self.T - T_before)
            L = self.last
            info = dict(iteration=it, max_dT=float(np.max(np.abs(dT))),
                        flux_err=float(np.max(np.abs(L["ferr"][L["k0"]:]))) if L["k0"] < len(L["ferr"]) else 0.0,
                        flux_err_all=float(np.max(np.abs(L["ferr"][L["tau_if"] >= self.s.switch_min_tau]), initial=0.0)),
                        re_err=float(np.max(np.abs(L["re"][:L["k0"]]))), scale=L["scale"],
                        max_dT_undamped=max(float(np.max(np.abs(self._raw_dT[:self._kc]))) if self._kc > 0 else 0.0,
                                            deep_raw),
                        seconds=time.time() - t0, jacobian_fresh=self.jacobian_fresh)
            self.history.append(info)
            if verbose:
                kmax = int(np.argmax(np.abs(dT)))
                print(f"it {it:2d} max|dT| {info['max_dT']:7.2f} K at k={kmax}  flux err {info['flux_err']:.2e} (all {info['flux_err_all']:.1e})  "
                      f"RE err {info['re_err']:.2e}  undamped {info['max_dT_undamped']:.2f} K  damp {info['scale']:.2f}  {info['seconds']:.0f}s  "
                      f"T0 {self.T[0]:.0f} T(τ=1) {np.interp(0.0, self.log_tau, self.T):.0f}  k0 {L['k0']} kc {self._kc}"
                      f"  g_rad/g {self.eddington_ratio:.2f}" + ("" if self.jacobian_fresh else "  (Jacobian reused)"),
                      flush=True)
            # Converged only if the undamped Newton step is small too, so
            # that damping cannot make a stalled model look converged.
            # ... and only once the flux is conserved to flux_tol.
            if self.s.top_tau > 0:
                top = self.tau < self.s.top_tau
                raw = np.zeros_like(dT)
                raw[:self._kc] = np.abs(self._raw_dT[:self._kc])
                body_dT = float(np.max(np.abs(dT[~top]), initial=0.0))
                body_raw = max(float(np.max(raw[~top], initial=0.0)), deep_raw)
                top_dT = float(np.max(np.maximum(np.abs(dT[top]), raw[top]), initial=0.0))
                self.top_relaxed = top_dT >= tol_T
                ok_T = body_dT < tol_T and body_raw < tol_T and top_dT < self.s.top_tol
            else:
                ok_T = info["max_dT"] < tol_T and info["max_dT_undamped"] < tol_T
            if (ok_T
                    and info["flux_err"] < self.s.flux_tol
                    and info["flux_err_all"] < self.s.flux_tol_all
                    and (self.s.re_tol <= 0 or info["re_err"] < self.s.re_tol)):
                self.converged = True
                break
            # iteration 0 from a template is always large; look at 1-3
            if (self.s.chi_jacobian and self.s.logg <= self.s.chi_jacobian_max_logg
                    and getattr(self, "_chi_active", True) and len(self.history) >= 4
                    and min(h["max_dT_undamped"] for h in self.history[-3:]) > self.s.chi_off_dT):
                # the χ term can make the Newton matrix near-singular (seen in a
                # warm metal-poor model); fall back to the plain Jacobian
                self._chi_active = False
                self._giveup_from = it + 1   # restart the stall count
                if verbose:
                    print(f"undamped step > {self.s.chi_off_dT:g} K for 3 iterations; "
                          "dropping the chi-response Jacobian term", flush=True)
            if (give_up_after is not None and it + 1 - getattr(self, "_giveup_from", 0) >= give_up_after
                    and min(h["max_dT_undamped"] for h in self.history[-3:]) > 100.0):
                if verbose:
                    print(f"stalled after {it + 1} iterations (undamped step > 100 K)", flush=True)
                break
        # final consistent state (diagnostics only; T is not changed, and
        # the correction below only fills the diagnostics, so the Jacobian
        # of the last iteration is enough)
        self.radiation(formal_iterations, derivatives=False)
        self.convection()
        self.correction()
        return self

    def resample(self, log_tau, formal_iterations=2):
        """Interpolate T(τ) onto a new τ grid and rebuild a consistent state
        (hydrostatics, transfer, convection) without further correction."""
        log_tau = np.asarray(log_tau, float)
        self.T = np.interp(log_tau, self.log_tau, self.T)
        for name in ("grad", "prad", "kappa_correction"):
            setattr(self, name, np.interp(log_tau, self.log_tau, getattr(self, name)))
        if self.Pg is not None:
            self.Pg = np.exp(np.interp(log_tau, self.log_tau, np.log(self.Pg)))
        if getattr(self, "depth", None) is not None:
            self.depth = np.interp(log_tau, self.log_tau, self.depth)
            self.radius = self.radius_ref - self.depth if self.s.spherical else None
        else:
            self.radius = None
        self.log_tau = log_tau
        self.tau = 10**log_tau
        self.feddington = self.hsurf = None
        self.hydrostatic(sweeps=10)
        self.radiation(formal_iterations, derivatives=None)
        self.hydrostatic()
        self.radiation(formal_iterations, derivatives=None)
        self.convection()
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
    """The 56-point MARCS log τ_Ross grid."""
    return np.concatenate([np.round(np.arange(-5.0, -2.95, 0.2), 1),
                           np.round(np.arange(-2.9, 1.05, 0.1), 1),
                           [1.2, 1.4, 1.6, 1.8, 2.0]])


def computation_grid(deep_step=0.05, start=0.5):
    """MARCS grid above log τ = ``start``, refined to ``deep_step`` below.

    The 0.1–0.2 dex MARCS spacing cannot resolve the steep, inefficient top
    of the convection zone in the coolest giants (log τ ≈ 1); the result
    then depends on the discretization of ∇ by several hundred K."""
    g = _default_grid()
    deep = np.round(np.arange(start, g[-1] + 1e-9, deep_step), 3)
    return np.unique(np.concatenate([g[g < start], deep]))
