"""Command line interface: ``giantlayers-atmos tables …`` and ``giantlayers-atmos model …``."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def _abundances(args, chemistry):
    """Abundance mixture (log ε, H = 12) from a JSON file, a MARCS model, or GS98,
    then scaled by [M/H] and [α/M] and individual overrides."""
    if args.abundances and args.abundances.endswith((".mod", ".mod.gz")):
        from ..marcs_writer import read_document
        m = read_document(args.abundances)
        ab = {e: m.abundances[a["atomic_number"] - 1] for e, a in chemistry.atoms.items()}
    else:
        from importlib.resources import files
        path = args.abundances or files("giantlayers.examples").joinpath("solar-gs98.json")
        ab = json.load(open(path))
    alpha_elements = {"O", "Ne", "Mg", "Si", "S", "Ar", "Ca", "Ti"}
    for e in list(ab):
        if e in ("H", "He") or ab[e] <= -99.0:   # MARCS marks absent elements with −100
            continue
        ab[e] += args.metallicity + (args.alpha if e in alpha_elements else 0.0)
    for item in args.set or []:
        e, v = item.split("=")
        ab[e] = float(v)
    return ab


# Grevesse, Asplund & Sauval (2007), the MARCS solar mixture: the zero point of
# the [M/H] and [α/M] labels in the start-grid index.
_MARCS_SOLAR = {"Fe": 7.45, "O": 8.66, "Ne": 7.84, "Mg": 7.53, "Si": 7.51, "S": 7.14,
                "Ar": 6.18, "Ca": 6.31, "Ti": 4.90}


def _composition(args, ab):
    """[M/H] and [α/M] on the MARCS label scale, for the start-grid lookup.

    Without --abundances the labels are the --metallicity/--alpha scalings
    themselves.  A mixture given through --abundances is measured against the
    MARCS solar mixture: [M/H] from Fe, [α/M] from the mean of the α elements.
    """
    if not args.abundances:
        return args.metallicity, args.alpha
    sol = _MARCS_SOLAR
    mh = ab.get("Fe", sol["Fe"]) - sol["Fe"]
    alpha = [ab[e] - sol[e] for e in sol if e != "Fe" and e in ab and ab[e] > -99.0]
    am = (float(np.mean(alpha)) - mh) if alpha else 0.0
    return mh, am


CHEMISTRY_TOP = 20000.0   # K; Barklem & Collet tables end at 10 000 K


def build_tables(args):
    from ..lte_chemistry import Thermochemistry
    from . import linetables as lt
    from .hydrogen import build_species_hydrogen
    from .linelists import read_kurucz_molecular, read_synspec, split_species

    chem = Thermochemistry(extend_to=CHEMISTRY_TOP)
    ab = _abundances(args, chem)
    grid = lt.wavelength_grid(resolution=args.resolution)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    keys = ("wavelength", "log_gf", "lower_ev", "gamma_rad", "gamma_stark", "gamma_vdw", "upper_ev")
    merged = {}
    for path in args.synspec or []:
        lines = read_synspec(path)
        for name, idx in split_species(lines):
            part = {k: lines[k][idx] for k in keys if lines[k] is not None}
            merged.setdefault(name, []).append(part)
    for path in args.kurucz or []:
        lines = read_kurucz_molecular(path)
        for name, idx in split_species(lines):
            part = {k: lines[k][idx] for k in keys if lines[k] is not None}
            if args.kurucz_replaces:
                merged[name] = [p for p in merged.get(name, []) if p.get("_kurucz")]
            part["_kurucz"] = True
            merged.setdefault(name, []).append(part)
    for spec in args.exomol_lines or []:
        # SPECIES=STATES,TRANS[,g_ns]; replaces any other list for that species
        from .linelists import read_exomol
        name, files = spec.split("=", 1)
        parts = files.split(",")
        gns = float(parts[2]) if len(parts) > 2 else 1.0
        lines = read_exomol(parts[0], parts[1], nuclear_spin_degeneracy=gns)
        merged[name] = [{k: lines[k] for k in keys if lines[k] is not None}]
    known = set(chem.atoms) | {a + "+" for a in chem.atoms} | set(chem.molecules)
    skipped = sorted(n for n in merged if n not in known)
    if skipped:
        print("no partition function, skipped: " + " ".join(skipped), flush=True)
    for name, parts in sorted(merged.items()):
        if name not in known or (args.only and name not in args.only):
            continue
        common = set.intersection(*(set(p) for p in parts)) - {"_kurucz"}
        data = {k: np.concatenate([p[k] for p in parts]) for k in common}
        t0 = time.time()
        if name == "H":
            temps, logp, table, floor = build_species_hydrogen(data, grid, chem, ab, args.vmic)
        else:
            temps, logp, table, floor = lt.build_species(data, name, grid, chem, ab, args.vmic)
        np.savez(out / f"{name}.npz", temps=temps, log_p=logp, log_sigma=table, grid=grid, floor=floor)
        print(f"{name:6s} {len(data['wavelength']):9d} lines  {time.time() - t0:6.1f} s", flush=True)
    for spec in args.exomol_xsec or []:
        name, path = spec.split("=", 1)
        if args.only and name not in args.only:
            continue
        from .xsec import build_species_xsec
        temps, logp, table, floor = build_species_xsec(path, grid)
        np.savez(out / f"{name}.npz", temps=temps, log_p=logp, log_sigma=table, grid=grid, floor=floor)
        print(f"{name:6s} ExoMol cross-sections from {path}", flush=True)


def _start_grid_path(value):
    """Resolve --start-grid: a path, 'auto' (packaged index if present) or 'none'."""
    if value is None or str(value).lower() == "none":
        return None
    if str(value).lower() == "auto":
        from importlib.resources import files
        for name in ("atmos_emulator.npz", "atmos_startgrid.npz"):
            packaged = files("giantlayers.data") / name
            if packaged.is_file():
                return str(packaged)
        return None
    return value


def _give_up(args):
    """Iteration after which a run whose undamped step stays above 100 K stops early."""
    n = getattr(args, "give_up_after", None)
    if n is None:   # default: only when continuation can take over
        return 15 if (args.continuation > 0 and not args.start) else None
    return n if n > 0 else None


def _residual(atm):
    """How far an iterated model is from convergence (K); 0 if converged."""
    if atm.converged:
        return 0.0
    if not atm.history:
        return float("inf")
    h = atm.history[-1]
    return max(h["max_dT"], h["max_dT_undamped"])


_OPACITY_CACHE = {}


def _table_cache(args):
    """Directory of the prepared line-table cache (--table-cache or $GIANTLAYERS_TABLE_CACHE)."""
    import os
    value = getattr(args, "table_cache", None) or os.environ.get("GIANTLAYERS_TABLE_CACHE")
    return value or None


def compute_model(args):
    from ..lte_chemistry import Thermochemistry
    from .export import write_marcs
    from .model import Atmosphere, Settings, _default_grid, computation_grid
    from .opacity import Opacity

    scales = tuple(getattr(args, "scale_species", None) or [])
    chem = _OPACITY_CACHE.get("chem") or Thermochemistry(extend_to=CHEMISTRY_TOP)
    _OPACITY_CACHE["chem"] = chem
    ab = _abundances(args, chem)
    # Continuation and the plane-parallel fallback call compute_model again
    # with the same composition; reuse the line tables (GBs) instead of
    # loading a second copy alongside the first.
    key = (str(args.tables), tuple(sorted(ab.items())), scales)
    if _OPACITY_CACHE.get("key") == key:
        op = _OPACITY_CACHE["op"]
        # start the chemistry from scratch, as a fresh load would, so a
        # reused table set gives the same iteration path
        op.__dict__.pop("_gas_cache", None)
    else:
        _OPACITY_CACHE.pop("op", None)
        op = Opacity(args.tables, ab, chem, table_cache=_table_cache(args))
        for item in scales:
            name, factor = item.split("=")
            op.species_scale = {**getattr(op, "species_scale", {}), name: float(factor)}
        _OPACITY_CACHE.update(key=key, op=op)
    if getattr(args, "gpu", False) and op.__dict__.get("gpu") is None:
        from . import gpu
        if not gpu.available():
            raise SystemExit("--gpu: no usable CUDA device (needs an NVIDIA GPU and numba-cuda)")
        op.use_gpu(gpu.Backend())
    spherical = args.mass > 0
    s = Settings(teff=args.teff, logg=args.logg, mass=args.mass if spherical else 1.0,
                 spherical=spherical, vmic=args.vmic, alpha=args.mlt_alpha,
                 limiter=args.limiter, deep_start=args.deep_start,
                 switch_fconv=args.switch_fconv, switch_min_tau=args.switch_min_tau,
                 re_convective=args.re_convective, re_tol=args.re_tol, anderson=args.anderson, geff_min=args.geff_min,
                 geff_min_deep=args.geff_min_deep, geff_split_log_tau=args.geff_split_log_tau,
                 anderson_start_dT=args.anderson_start_dT, anderson_beta=args.anderson_beta,
                 jacobian_reuse_dT=args.jacobian_reuse_dT, jacobian_reuse_max=args.jacobian_reuse_max,
                 kappa_limit=getattr(args, "kappa_limit", 0.3),
                 kappa_limit_min_tau=getattr(args, "kappa_limit_min_tau", 1e-4),
                 re_safeguard=getattr(args, "re_safeguard", True),
                 grad_dilution=getattr(args, "grad_dilution", False),
                 radius_relax=getattr(args, "radius_relax", 0.3),
                 accelerate=getattr(args, "accelerate", False),
                 local_re_tau=getattr(args, "local_re_tau", 0.0),
                 edd_relax=getattr(args, "edd_relax", 1.0),
                 osc_damping=getattr(args, "osc_damping", True),
                 chi_jacobian=getattr(args, "chi_jacobian", True),
                 chi_jacobian_tau=getattr(args, "chi_jacobian_tau", 1e-2),
                 relax=getattr(args, "newton_relax", 1.0),
                 top_tau=getattr(args, "top_tau", 0.0), top_tol=getattr(args, "top_tol", 20.0),
                 fconv_threshold=args.fconv_threshold)
    log_tau = computation_grid(args.deep_step) if args.deep_step > 0 else _default_grid()
    top = getattr(args, "log_tau_top", -5.0)
    if top > -5.0:
        # a shallower outer boundary for models whose outermost layers have no
        # static solution (radiation pressure above gravity); the model is
        # written on its own grid
        log_tau = log_tau[log_tau >= top - 1e-9]
    start_grid = _start_grid_path(getattr(args, "start_grid", None))
    if start_grid and not args.start:
        from .startgrid import SOLAR_C_MINUS_FE, StartGrid
        cm = (ab.get("C", 8.39) - ab.get("Fe", 7.45)) - SOLAR_C_MINUS_FE
        mh, am = _composition(args, ab)
        from .emulator import Emulator, is_emulator
        if is_emulator(start_grid):
            T, dist = Emulator(start_grid).start_temperature(log_tau, args.teff, args.logg,
                                                             mh, am, cm)
            print(f"start from the emulator {start_grid}", flush=True)
        else:
            T, dist = StartGrid(start_grid).start_temperature(log_tau, args.teff, args.logg,
                                                              mh, am, cm)
            print(f"start interpolated from {start_grid} (nearest model at distance {dist:.2f})",
                  flush=True)
    elif args.start:
        from ..marcs_writer import read_document
        m = read_document(args.start)
        lt0 = np.array([r[0] for r in m.structure])
        teff0 = float(m.header[1].split()[0])
        T = np.interp(log_tau, lt0, np.array([r[3] for r in m.structure])) * args.teff / teff0
    else:
        T = template_temperature(log_tau, args.teff, c_over_o=10 ** (ab.get("C", 8.39) - ab.get("O", 8.66)),
                                     logg=args.logg)
    atm = Atmosphere(s, op, ab, log_tau=log_tau, temperature=T, chemistry=chem)
    skipped = bool(getattr(args, "skip_first_attempt", False) and args.continuation > 0)
    if skipped:
        # retry run: the first attempt is known to fail; go straight to continuation
        failed = RuntimeError("first attempt skipped (--skip-first-attempt)")
    else:
        try:
            atm.iterate(args.iterations, tol_T=args.tolerance,
                        formal_iterations=getattr(args, "formal_iterations", 2),
                        give_up_after=_give_up(args))
            failed = None
        except RuntimeError as err:
            failed = err
    if (failed is not None or not atm.converged) and args.continuation > 0 and not args.start:
        # Continuation in log g: low-gravity cool models started from the
        # template can settle on a spurious hot structure in the upper
        # layers.  Converge the model at log g + step (recursively), then
        # restart from it.
        import copy
        why = f"error: {failed}" if failed is not None else "not converged"
        print(f"{why}; continuing from log g = {args.logg + args.continuation_step:+.2f}", flush=True)
        sub = copy.copy(args)
        sub.logg = args.logg + args.continuation_step
        sub.continuation = args.continuation - 1
        sub.skip_first_attempt = False
        sub.output = None
        base = compute_model(sub)
        if base is not None and base.converged:
            s = Settings(teff=args.teff, logg=args.logg, mass=args.mass if spherical else 1.0,
                         spherical=spherical, vmic=args.vmic, alpha=args.mlt_alpha,
                         limiter=args.limiter, deep_start=args.deep_start,
                         switch_fconv=args.switch_fconv, switch_min_tau=args.switch_min_tau,
                 re_convective=args.re_convective, re_tol=args.re_tol, anderson=args.anderson, geff_min=args.geff_min,
                 geff_min_deep=args.geff_min_deep, geff_split_log_tau=args.geff_split_log_tau,
                 anderson_start_dT=args.anderson_start_dT, anderson_beta=args.anderson_beta,
                 jacobian_reuse_dT=args.jacobian_reuse_dT, jacobian_reuse_max=args.jacobian_reuse_max,
                 kappa_limit=getattr(args, "kappa_limit", 0.3),
                 kappa_limit_min_tau=getattr(args, "kappa_limit_min_tau", 1e-4),
                 re_safeguard=getattr(args, "re_safeguard", True),
                 grad_dilution=getattr(args, "grad_dilution", False),
                 radius_relax=getattr(args, "radius_relax", 0.3),
                 accelerate=getattr(args, "accelerate", False),
                 local_re_tau=getattr(args, "local_re_tau", 0.0),
                 edd_relax=getattr(args, "edd_relax", 1.0),
                 osc_damping=getattr(args, "osc_damping", True),
                 chi_jacobian=getattr(args, "chi_jacobian", True),
                 chi_jacobian_tau=getattr(args, "chi_jacobian_tau", 1e-2),
                 relax=getattr(args, "newton_relax", 1.0),
                 top_tau=getattr(args, "top_tau", 0.0), top_tol=getattr(args, "top_tol", 20.0),
                         fconv_threshold=args.fconv_threshold)
            T = np.interp(log_tau, base.log_tau, base.T)
            retry = Atmosphere(s, op, ab, log_tau=log_tau, temperature=T, chemistry=chem)
            try:
                retry.iterate(args.iterations, tol_T=args.tolerance,
                              formal_iterations=getattr(args, "formal_iterations", 2))
                retry_failed = None
            except RuntimeError as err:
                retry_failed = err
            # Keep whichever attempt ended closer to convergence: a first
            # attempt that stopped just short of the tolerance must not be
            # replaced by a worse continued one.
            if retry_failed is None and (failed is not None or _residual(retry) <= _residual(atm)):
                atm, failed = retry, None
            else:
                print("continued model is no better; keeping the first attempt", flush=True)
                if skipped:
                    failed = retry_failed or RuntimeError(
                        "not converged after log g continuation (first attempt skipped)")
        elif skipped:
            failed = RuntimeError("log g continuation did not converge (first attempt skipped)")
    relax2 = getattr(args, "collapse_relax", 0.1)
    collapsed = failed is not None and "depth scale collapsed" in str(failed)
    if (collapsed and spherical
            and relax2 > 0 and relax2 < getattr(args, "radius_relax", 0.3)):
        # Depth-scale collapses are mostly the r(τ) update overshooting in
        # extended models; retry with stronger under-relaxation (kept off
        # for normal models, where it slows convergence).
        import copy
        import gc
        print(f"spherical model failed ({failed}); retrying with --radius-relax {relax2}", flush=True)
        sub = copy.copy(args)
        sub.radius_relax = relax2
        sub.collapse_relax = 0.0
        sub.plane_parallel_fallback = False
        sub.output = None
        atm = None
        gc.collect()
        try:
            sph = compute_model(sub)
            if sph is not None and sph.converged:
                atm, failed = sph, None
                print(f"converged spherical with --radius-relax {relax2}", flush=True)
        except RuntimeError as err:
            failed = err
            print(f"retry with --radius-relax {relax2} failed: {err}", flush=True)
    geff2 = getattr(args, "geff_retry", 0.05)
    if ((failed is not None or atm is None or not atm.converged) and spherical
            and 0 < geff2 < args.geff_min):
        # The g_rad cap at (1 - geff_min) g lets most radiation-pressure
        # dominated cool giants settle, but a few warm, low-gravity models
        # converge only with the weaker cap (e.g. 5500 K, log g 0, alpha-rich).
        # Retry those with --geff-min GEFF_RETRY; converged models are unchanged.
        import copy
        import gc
        print(f"spherical model failed ({failed or 'not converged'}); "
              f"retrying with --geff-min {geff2}", flush=True)
        sub = copy.copy(args)
        sub.geff_min = geff2
        sub.geff_retry = 0.0
        sub.plane_parallel_fallback = False
        sub.output = None
        prev = atm
        atm = None
        gc.collect()
        try:
            sph = compute_model(sub)
            if sph is not None and sph.converged:
                atm, failed = sph, None
                print(f"converged spherical with --geff-min {geff2}", flush=True)
            else:
                atm = prev
                print(f"retry with --geff-min {geff2} did not converge", flush=True)
        except RuntimeError as err:
            atm = prev
            print(f"retry with --geff-min {geff2} failed: {err}", flush=True)
    if (failed is not None and collapsed and spherical and args.logg <= 0.0
            and getattr(args, "plane_parallel_fallback", False)):
        # Metal- and carbon-rich models at log g <~ -0.3 can have a static
        # plane-parallel solution while the spherical iteration does not
        # settle (the outer layers extend and lose support).
        import copy
        print(f"spherical model failed ({failed or 'not converged'}); "
              "computing it plane-parallel (--plane-parallel-fallback)", flush=True)
        sub = copy.copy(args)
        sub.mass = 0.0
        sub.plane_parallel_fallback = False
        sub.output = None
        atm = None   # release the spherical structure before the second solve
        import gc
        gc.collect()
        try:
            pp = compute_model(sub)
            if pp is not None and pp.converged:
                atm, failed = pp, None
                print("plane-parallel fallback converged; the model is written as plane-parallel",
                      flush=True)
        except RuntimeError as err:
            print(f"plane-parallel fallback failed too: {err}", flush=True)
    if failed is not None:
        raise failed
    if args.output is None:
        return atm
    if (not args.native_grid and getattr(args, "log_tau_top", -5.0) <= -5.0
            and len(log_tau) != len(_default_grid())):
        atm.resample(_default_grid())
    write_marcs(atm, args.output, metallicity=args.metallicity, alpha=args.alpha)
    print(f"wrote {args.output}")
    if atm.converged and getattr(atm, "top_relaxed", False):
        print(f"converged (layers above tau {atm.s.top_tau:g} within {atm.s.top_tol:g} K)", flush=True)
    else:
        print("converged" if atm.converged else "NOT converged", flush=True)
    return atm


def template_temperature(log_tau, teff, c_over_o=None, logg=None):
    """Starting T(τ_R): line-blanketed giant templates scaled with Teff.

    Templates at 3000, 3500 and 4500 K are blended linearly in Teff. Cool,
    molecule-rich upper layers can have a hot and a cool radiative-equilibrium
    solution, so the start must already sit on the cool branch. For C/O > 1
    a carbon-star template is used, whose upper layers are cooler still.
    Warm low-gravity models (T_eff ≳ 4500 K, log g < 1) blend in a 5000 K,
    log g 0 template: their outer layers are cooler relative to T_eff, and a
    start on the warmer 4500 K, log g 2 profile settles on a hot solution.
    """
    from importlib.resources import files
    root = files("giantlayers.data")
    if c_over_o is not None and c_over_o > 1.0:
        cstar = np.loadtxt(root.joinpath("atmos_template_cstar.dat"))
        return teff * np.interp(log_tau, cstar[:, 0], cstar[:, 1])
    knots = [(3000.0, "atmos_template_3000.dat"), (3500.0, "atmos_template_3500.dat"),
             (4500.0, "atmos_template.dat")]
    ratios = [np.interp(log_tau, *np.loadtxt(root.joinpath(f)).T[:2]) for _, f in knots]
    t_knots = [t for t, _ in knots]
    tc = float(np.clip(teff, t_knots[0], t_knots[-1]))
    j = min(int(np.searchsorted(t_knots, tc, side="right")) - 1, len(knots) - 2)
    w = (tc - t_knots[j]) / (t_knots[j + 1] - t_knots[j])
    ratio = (1 - w) * ratios[j] + w * ratios[j + 1]
    if logg is not None:
        wg = float(np.clip(1.0 - logg, 0.0, 1.0) * np.clip((teff - 4500.0) / 500.0, 0.0, 1.0))
        if wg > 0:
            low = np.interp(log_tau, *np.loadtxt(root.joinpath("atmos_template_5000_g0.dat")).T[:2])
            ratio = (1 - wg) * ratio + wg * low
    return teff * ratio


def main(argv=None):
    p = argparse.ArgumentParser(prog="giantlayers-atmos", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def mixture(q):
        q.add_argument("--abundances", help="JSON {element: log eps} or a MARCS .mod (default GS98)")
        q.add_argument("--metallicity", type=float, default=0.0, help="[M/H] scaling")
        q.add_argument("--alpha", type=float, default=0.0, help="[alpha/M] enhancement")
        q.add_argument("--set", action="append", help="override, e.g. C=8.2")
        q.add_argument("--vmic", type=float, default=2.0, help="microturbulence (km/s)")

    t = sub.add_parser("tables", help="build per-species opacity-sampling cross-section tables")
    mixture(t)
    t.add_argument("--synspec", nargs="*", help="Synspec-format line lists (.gz ok)")
    t.add_argument("--kurucz", nargs="*", help="Kurucz molecular .asc lists")
    t.add_argument("--kurucz-replaces", action="store_true",
                   help="Kurucz lists replace Synspec lists of the same molecule")
    t.add_argument("--exomol-xsec", nargs="*", metavar="SPECIES=FILE",
                   help="ExoMol xsec.TauREx.h5 cross-sections, e.g. C2H2=12C2-1H2__aCeTY.R15000_0.3-50mu.xsec.TauREx.h5")
    t.add_argument("--exomol-lines", nargs="*", metavar="SPECIES=STATES,TRANS[,GNS]",
                   help="ExoMol line list (.states, .trans, optional nuclear-spin degeneracy); "
                        "replaces other lists for that species")
    t.add_argument("--only", nargs="*", help="build tables only for these species")
    t.add_argument("--resolution", type=float, default=20000.0)
    t.add_argument("--output", required=True)
    t.set_defaults(func=build_tables)

    m = sub.add_parser("model", help="compute a model atmosphere")
    mixture(m)
    m.add_argument("--teff", type=float, required=True)
    m.add_argument("--logg", type=float, required=True)
    m.add_argument("--mass", type=float, default=1.0, help="M_sun; 0 for plane-parallel")
    m.add_argument("--mlt-alpha", type=float, default=1.5)
    m.add_argument("--tables", required=True, help="directory of line tables")
    m.add_argument("--start", help="MARCS .mod whose T(τ) (scaled by Teff) starts the iteration")
    m.add_argument("--iterations", type=int, default=40)
    m.add_argument("--tolerance", type=float, default=0.5, help="stop when max |ΔT| < this (K)")
    m.add_argument("--deep-step", type=float, default=0.05,
                   help="log τ spacing below log τ = 0.5 during the iteration (0: MARCS grid)")
    m.add_argument("--native-grid", action="store_true",
                   help="write the computation grid instead of resampling onto the MARCS grid")
    m.add_argument("--limiter", default="hybrid", choices=["global", "layer", "hybrid"],
                   help="step limiter for the Newton correction")
    m.add_argument("--deep-start", default="convective", choices=["tau", "convective"],
                   help="where the inward integration of the convection zone starts")
    m.add_argument("--fconv-threshold", type=float, default=0.3,
                   help="convective flux fraction that starts it (with --deep-start convective)")
    m.add_argument("--switch-fconv", type=float, default=2e-2,
                   help="convective flux fraction above which flux equations replace RE")
    m.add_argument("--geff-min", type=float, default=0.5,
                   help="keep the effective gravity g - g_rad at least this fraction of g in "
                   "hydrostatic equilibrium in the outer layers, i.e. cap g_rad at (1 - GEFF_MIN) g "
                   "above log tau_R = GEFF_SPLIT_LOG_TAU (default 0.5; 0.05 = the 0.95 g cap)")
    m.add_argument("--geff-min-deep", type=float, default=0.05,
                   help="the same floor below log tau_R = GEFF_SPLIT_LOG_TAU (default 0.05, a 0.95 g cap; "
                   "set it equal to --geff-min for one cap at every depth, as in 0.2.0)")
    m.add_argument("--geff-split-log-tau", type=float, default=0.0,
                   help="log tau_R where the floor changes from --geff-min to --geff-min-deep "
                   "(linear over 0.5 in log tau; default 0)")
    m.add_argument("--geff-retry", type=float, default=0.05,
                   help="if a spherical model fails with --geff-min, retry it once with this "
                   "weaker g_rad cap at every depth (0 = off; default 0.05, the 0.95 g cap)")
    m.add_argument("--log-tau-top", type=float, default=-5.0,
                   help="outer boundary in log tau_Ross (default -5, the MARCS grid); a shallower "
                   "top drops the outer grid points and writes the model on its own grid")
    m.add_argument("--anderson", type=int, default=0,
                   help="Anderson mixing depth for the radiative-layer Newton iteration, for "
                   "models stuck in a limit cycle (0 = off; try 3-5)")
    m.add_argument("--anderson-start-dT", type=float, default=30.0,
                   help="switch Anderson mixing on once the undamped step is below this (K)")
    m.add_argument("--anderson-beta", type=float, default=1.0,
                   help="Anderson mixing parameter (default 1)")
    m.add_argument("--jacobian-reuse-dT", type=float, default=0.0,
                   help="keep the radiative Jacobian of the last full linearization once the "
                   "undamped step is below this (K); the residuals stay fresh, so the converged "
                   "model is the same, and each reused iteration skips the second opacity "
                   "evaluation and the linearization (0 = off; try 5)")
    m.add_argument("--jacobian-reuse-max", type=int, default=3,
                   help="rebuild the Jacobian after at most this many reused iterations in a row")
    m.add_argument("--re-tol", type=float, default=0.0,
                   help="also require max |RE residual| in the RE rows below this to converge "
                   "(default 0 = off)")
    m.add_argument("--no-re-convective", dest="re_convective", action="store_false",
                   help="leave the convective flux divergence out of the radiative-equilibrium rows")
    m.add_argument("--kappa-limit", type=float, default=0.3,
                   help="opacity-sensitivity step limiter: per layer |dlnT| <= KAPPA_LIMIT / "
                   "|d ln kappa_P / d ln T| (default 0.3; 0 = off)")
    m.add_argument("--kappa-limit-min-tau", type=float, default=1e-4,
                   help="apply --kappa-limit only at Rosseland tau >= this (default 1e-4)")
    m.add_argument("--plane-parallel-fallback", dest="plane_parallel_fallback",
                   action="store_true", default=False,
                   help="recompute a spherical model at log g <= 0 whose depth scale collapses as "
                   "plane-parallel (written as plane-parallel, mass 0); off by default so a grid "
                   "never mixes geometries silently")
    m.add_argument("--no-plane-parallel-fallback", dest="plane_parallel_fallback",
                   action="store_false", help="(default) no plane-parallel fallback")
    m.add_argument("--no-chi-jacobian", dest="chi_jacobian", action="store_false",
                   help="leave out the response of J to the optical-depth steps in the Newton "
                   "Jacobian (by default it is included for tau_R < --chi-jacobian-tau at "
                   "log g <= 1.5)")
    m.add_argument("--chi-jacobian", dest="chi_jacobian", action="store_true")
    m.add_argument("--chi-jacobian-tau", type=float, default=1e-2,
                   help="include the chi-response term only for layers with tau_R below this "
                   "(default 1e-2; 0 = all)")
    m.add_argument("--newton-relax", type=float, default=1.0,
                   help="factor applied to every Newton temperature correction (default 1)")
    m.add_argument("--no-osc-damping", dest="osc_damping", action="store_false",
                   help="turn off the per-layer damping of sign-flipping Newton corrections")
    m.add_argument("--edd-relax", type=float, default=1.0,
                   help="under-relaxation of the Eddington factors and surface factor between "
                   "iterations (1 = none)")
    m.add_argument("--formal-iterations", type=int, default=2,
                   help="formal-solution iterations per radiation step (default 2)")
    m.add_argument("--local-re-tau", type=float, default=0.0,
                   help="above this Rosseland tau, solve each layer's radiative equilibrium locally "
                   "with J and Pg fixed and the full kappa(T), instead of the coupled Newton step "
                   "(0 = off; try 1e-3)")
    m.add_argument("--accelerate", action="store_true",
                   help="Aitken extrapolation of layers whose corrections shrink geometrically "
                   "(for slowly creeping top layers)")
    m.add_argument("--top-tau", type=float, default=0.0,
                   help="relaxed convergence test above this Rosseland tau (0 = off): those layers "
                   "need |dT| < --top-tol only")
    m.add_argument("--top-tol", type=float, default=20.0,
                   help="temperature tolerance (K) for layers above --top-tau (default 20)")
    m.add_argument("--collapse-relax", type=float, default=0.1,
                   help="if a spherical model's depth scale collapses, retry it with this "
                   "--radius-relax before any plane-parallel fallback (0 = off; default 0.1)")
    m.add_argument("--radius-relax", type=float, default=0.3,
                   help="under-relaxation factor of the spherical depth-scale updates (default 0.3)")
    m.add_argument("--grad-dilution", action="store_true",
                   help="spherical hydrostatics hold g_rad/g fixed (g_rad scaled as 1/r^2) while the "
                   "radii move between transfer solutions")
    m.add_argument("--no-re-safeguard", dest="re_safeguard", action="store_false",
                   help="keep the full opacity term in the radiative-equilibrium rows (by default it is "
                   "dropped from a row's diagonal where it cancels or flips the Planck term)")
    m.add_argument("--re-safeguard", dest="re_safeguard", action="store_true",
                   help="drop the opacity term from a radiative-equilibrium row's diagonal where it "
                   "cancels or flips the Planck term (stops top-layer Newton oscillations)")
    m.add_argument("--switch-min-tau", type=float, default=1e-3,
                   help="flux equations are never used above this Rosseland τ")
    m.add_argument("--gpu", action="store_true",
                   help="compute the line/continuum opacities and the radiative transfer on a "
                        "CUDA GPU (needs numba-cuda); results agree with the CPU to roundoff")
    m.add_argument("--table-cache", default=None, metavar="DIR",
                   help="directory for a prepared copy of the line tables: built on first use, "
                        "then memory-mapped (fast start, pages shared by runs on one node); "
                        "default $GIANTLAYERS_TABLE_CACHE, else none")
    m.add_argument("--start-grid", default="auto",
                   help="index (.npz from `startgrid`) of converged models whose interpolated T(τ) "
                   "starts the iteration, or an emulator file from tools/train_emulator.py; "
                   "'auto' (default) uses the packaged emulator, else the packaged index, if "
                   "there is one; 'none' starts from the template")
    m.add_argument("--continuation", type=int, default=2,
                   help="if a model fails, converge it at log g + step first (up to this many levels)")
    m.add_argument("--continuation-step", type=float, default=0.5)
    m.add_argument("--scale-species", action="append", metavar="SPECIES=FACTOR",
                   help="diagnostic: scale one species' line opacity (repeatable)")
    m.add_argument("--skip-first-attempt", action="store_true",
                   help="for retries of known failures: start directly with log g continuation")
    m.add_argument("--give-up-after", type=int, default=None,
                   help="stop after this many iterations if the undamped step stays above 100 K "
                   "(default 15 when continuation is on; 0 never)")
    m.add_argument("--output", required=True)
    m.set_defaults(func=compute_model)

    g = sub.add_parser("startgrid", help="index converged .mod files for --start-grid")
    g.add_argument("models", nargs="+", help=".mod files (MARCS or GiantLayers)")
    g.add_argument("--exclude", help="text file of file names to skip (e.g. hole substitutes)")
    g.add_argument("--output", required=True)
    g.set_defaults(func=lambda a: print(
        "indexed", __import__("giantlayers.atmos.startgrid", fromlist=["x"]).build_index(
            a.models, a.output,
            [l.strip() for l in open(a.exclude)] if a.exclude else ()), "models"))

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
