# Full-atmosphere emulator v0 (2026-12-13): every depth column of the .mod on the 56-point lgTauR grid + log10 R,
# from the same features as the start-guess emulator (source flag: GiantLayers where it exists, MARCS elsewhere).
# Same held-out nodes as emulator v2. Writes OUTDIR/{emulator_full_holdout.npz, emulator_full.npz, report.txt,
# holdout_points.txt}. Validation (a) per-quantity errors vs plain linear grid interpolation,
# (b) EOS / hydrostatic / optical-depth consistency of true, emulated and interpolated held-out models.
# Usage: train_full.py INDEX OUTDIR   (INDEX from build_full_index.py). EPOCHS, WIDTH, DEPTH from the environment
# (defaults 300, 512, 4; the packaged v0 used EPOCHS=600).
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emu_common import *
from giantlayers.atmos.fullemu import forward as fwd, inverse as inv, FullEmulator
import train_emulator as te
INDEX, OUT = sys.argv[1:3]
from giantlayers.atmos.emulator import features
os.makedirs(OUT, exist_ok=True)
EPOCHS = int(os.environ.get("EPOCHS", 300)); WIDTH = int(os.environ.get("WIDTH", 512)); DEPTH = int(os.environ.get("DEPTH", 4))
d, P, src, pp, path = load(INDEX)
LT = d["log_tau"]; COLS = list(d["columns"].astype(str)); nd = len(LT)
D = d["data"]; SC = d["scalars"]; logR = np.log10(SC[:, list(d["scalar_names"].astype(str)).index("Radius")])
teff, logg = P[:, :1], P[:, 1:2]
Yc = {c: fwd(c, D[:, :, j].astype(float), teff, logg).astype(np.float32) for j, c in enumerate(COLS)}
const = [c for c in COLS if np.nanstd(Yc[c]) < 1e-6]
OUTC = [c for c in COLS if c not in const] + ["logR"]
print("columns", len(COLS), "constant (not fitted):", {c: float(Yc[c].flat[0]) for c in const}, flush=True)
Y = np.concatenate([Yc[c] for c in OUTC[:-1]] + [logR[:, None].astype(np.float32)], axis=1)
del Yc
gl_node, m_rand = holdout_masks(P, src); tr = ~gl_node & ~m_rand
def XYW(m): return features(P[m], src[m].astype(float), pp[m]), Y[m], np.where(src[m] == 1, 5.0, 1.0)
def save(emu, name):
    emu.update(log_tau=LT, columns=np.array(COLS), out_cols=np.array(OUTC), const_cols=np.array(const),
               const_vals=np.array([float(fwd(c, D[0, 0, COLS.index(c)], P[0, 0], P[0, 1])) for c in const]),
               gl_mask=gl_mask_rows(P, src), emulator_full=np.array(1))
    Pg = P[src == 1]; emu["gl_box"] = np.array([Pg[:, 0].min(), Pg[:, 0].max(), Pg[:, 1].min(), Pg[:, 1].max()])
    np.savez(OUT + "/" + name, **emu)
print("training %d models, %d outputs, width %d depth %d, %d epochs" % (tr.sum(), Y.shape[1], WIDTH, DEPTH, EPOCHS), flush=True)
save(te.train(*XYW(tr), EPOCHS, 1, width=WIDTH, depth=DEPTH), "emulator_full_holdout.npz")
E = FullEmulator(OUT + "/emulator_full_holdout.npz")
held = np.where(gl_node)[0]
emu = E.raw(P[held], 1.0, 0.0)
lin = neighbours_linear(P, Y, tr & (src == 1), held)
ok = np.isfinite(lin[:, 0])
true = Y[held]
BINS = [(-5, -3), (-3, -1), (-1, 1), (1, 2.01)]
UNIT = {"T": "K", "Depth": "dR/R"}
lines = ["full-atmosphere emulator v0; held-out GiantLayers nodes %s; %d held-out models (%d with linear-interpolation brackets)" % (HOLD, len(held), ok.sum()),
         "training %d models (%d GiantLayers, %d MARCS); outputs %d; constant columns not fitted: %s" % (tr.sum(), (tr & (src == 1)).sum(), (tr & (src == 0)).sum(), Y.shape[1], const),
         "errors |emulated - true| (and plain linear grid interpolation, same points): median / p90 / p99, by lgTauR range",
         "units: T in K; Depth as |d depth|/R; pressures, densities, kappa, RHOX, lgTau5 and partial pressures in dex; Mu absolute; Vconv km/s; Fconv/F absolute"]
R_true = 10 ** true[:, -1]
for j, c in enumerate(OUTC[:-1]):
    sl = slice(j * nd, (j + 1) * nd)
    def err(pred):
        if c == "T": return np.abs(pred - true[:, sl]) * P[held, :1]
        if c == "Depth": return np.abs(pred - true[:, sl]) * 1e12 / 10 ** P[held, 1:2] / R_true[:, None]
        if c == "Vconv": return np.abs(pred - true[:, sl]) * 1.0      # already in units of 1e5 cm/s = km/s
        return np.abs(pred - true[:, sl])
    ee, el = err(emu[:, sl]), err(lin[:, sl])
    parts = []
    for a, b in BINS:
        k = (LT >= a) & (LT < b); x = ee[:, k]; y = el[ok][:, k]
        parts.append("[%g,%g): %s / lin %s" % (a, b, "/".join("%.3g" % np.percentile(x, q) for q in (50, 90, 99)),
                                               "/".join("%.3g" % np.percentile(y, q) for q in (50, 90, 99)) if ok.any() else "n/a"))
    lines.append("  %-9s " % c + "  ".join(parts))
er = np.abs(10 ** emu[:, -1] / R_true - 1); el = np.abs(10 ** lin[ok, -1] / R_true[ok] - 1)
lines.append("  Radius    relative error median %.2e p90 %.2e p99 %.2e / lin %.2e %.2e %.2e" % (*np.percentile(er, (50, 90, 99)), *np.percentile(el, (50, 90, 99))))
# (b) physical consistency on the true, emulated and interpolated held-out models
K_B = 1.380649e-16; AMU = 1.66053907e-24
def phys(Yt, Pp):
    q = {c: inv(c, Yt[:, j * nd:(j + 1) * nd], Pp[:, :1], Pp[:, 1:2]) for j, c in enumerate(OUTC[:-1])}
    R = 10 ** Yt[:, -1:]
    mu = q["Density"] * K_B * q["T"] / (q["Pg"] * AMU); eos = np.abs(q["Mu"] / mu - 1)
    lgp = np.abs(q["lgPgas"] - np.log10(q["Pg"]))
    ptot = q["Pg"] + q["Prad"]; m = q["RHOX"]
    r = R - q["Depth"]; gl = 10 ** Pp[:, 1:2] * (R / r) ** 2
    dp = np.diff(ptot, axis=1) / np.diff(m, axis=1); hyd = np.abs(dp / (0.5 * (gl[:, 1:] + gl[:, :-1])) - 1)
    tau = 10 ** LT[None, :]; dt = np.diff(tau, axis=1) / np.diff(m, axis=1)
    kap = np.sqrt(q["KappaRoss"][:, 1:] * q["KappaRoss"][:, :-1]); opt = np.abs(dt / kap - 1)
    return eos, lgp, hyd, opt
lines.append("(b) consistency, median / p90 over models and depths: EOS |Mu/(rho k T/(Pg m_u)) - 1|; |lgPgas - log Pg| dex;"
             " hydrostatic |dPtot/dRHOX / g_local - 1|; optical depth |dtau/dRHOX / kappa_R - 1|  (Ptot = Pg + Prad; g_local = g (R/(R - depth))^2)")
for lab, Yt, Pp in (("true", true, P[held]), ("emulated", emu, P[held]), ("linear interp.", lin[ok], P[held][ok])):
    v = phys(Yt, Pp)
    lines.append("  %-15s " % lab + "  ".join("%s %.3g / %.3g" % (n, np.nanmedian(x), np.nanpercentile(x, 90)) for n, x in zip(("EOS", "lgPgas", "hydrostatic", "optical-depth"), v)))
with open(OUT + "/holdout_points.txt", "w") as f:
    for i in held: f.write("%d %s " % (i, path[i]) + " ".join("%g" % v for v in P[i]) + "\n")
open(OUT + "/report.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)
save(te.train(*XYW(np.ones(len(P), bool)), EPOCHS, 1, width=WIDTH, depth=DEPTH), "emulator_full.npz")
print("final emulator_full.npz written", flush=True)
