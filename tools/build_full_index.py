# Full-structure training index for emulator v2 / full-atmosphere emulator (2026-12-13).
# For every converged GiantLayers model and every real (non-symlink) MARCS model: parameters, the scalar header
# values needed to write a complete .mod, and EVERY depth-dependent column of the .mod (structure, thermodynamics,
# 32 partial pressures), resampled to the standard 56-point MARCS lgTauR grid where a model's own grid differs.
# Usage: build_full_index.py OUTDIR part <listfile> <k> <nparts>   |   build_full_index.py OUTDIR merge
# <listfile>: one model per line, "path source tag" (source 1 GiantLayers, 0 MARCS); parts go to OUTDIR/parts/.
# Reads .mod text with a number regex (some MARCS rows have fused columns), so it does not need read_document.
import os, re, sys, glob, math, numpy as np
OUT = sys.argv[1]; sys.argv = sys.argv[1:]
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?")
STD = np.array([-5.0, -4.8, -4.6, -4.4, -4.2, -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.9, -2.8, -2.7, -2.6, -2.5, -2.4,
                -2.3, -2.2, -2.1, -2.0, -1.9, -1.8, -1.7, -1.6, -1.5, -1.4, -1.3, -1.2, -1.1, -1.0, -0.9, -0.8, -0.7,
                -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4,
                1.6, 1.8, 2.0])
STRUCT = ["lgTau5", "Depth", "T", "Pe", "Pg", "Prad", "Pturb"]
THERMO = ["KappaRoss", "Density", "Mu", "Vconv", "Fconv/F", "RHOX"]
PP = ["lgPgas", "H I", "H-", "H2", "H2+", "H2O", "OH", "CH", "CO", "CN", "C2", "N2", "O2", "NO", "NH", "TiO", "C2H2",
      "HCN", "C2H", "HS", "SiH", "C3H", "C3", "CS", "SiC", "SiC2", "NS", "SiN", "SiO", "SO", "S2", "SiS", "Other"]
COLS = STRUCT + THERMO + PP
# how each column is resampled in lgTauR (log for positive quantities; partial pressures are already log10)
LOGQ = {"Pe", "Pg", "Prad", "KappaRoss", "Density", "RHOX"}
SCAL = ["Teff", "Flux", "g", "vmicro", "Mass", "FeH", "aFe", "Radius", "Luminosity", "alpha_mlt", "nu", "y", "beta",
        "X", "Y", "Z", "C12C13"]
SOLAR_C_MINUS_FE = 8.39 - 7.45

def parse(path):
    L = open(path).read().splitlines()
    h = L[:11]; f = lambda i, n=1: [float(x) for x in NUM.findall(h[i])[:n]]
    m = re.search(r"12C/13C=\s*([0-9.]+)", h[10])
    sc = f(1) + f(2) + f(3) + f(4) + f(5) + f(6, 2) + f(7) + f(8) + f(9, 4) + f(10, 3) + [float(m.group(1)) if m else np.nan]
    i = [k for k, l in enumerate(L) if l.startswith("Logarithmic chemical number abundances")][0]
    ab = [float(x) for l in L[i + 1:i + 11] for x in NUM.findall(l)][:92]
    nd = int([l for l in L if "Number of depth points" in l][0].split()[0])
    heads = [k for k, l in enumerate(L) if l.split()[:1] == ["k"]]
    assert len(heads) == 5, "expected 5 tables"
    tabs = []
    for k, nc in zip(heads, (8, 7, 11, 11, 11)):
        rows = [NUM.findall(l)[1:] for l in L[k + 1:k + 1 + nd]]
        assert all(len(r) == nc for r in rows), "bad row in table at line %d" % k
        tabs.append(np.array(rows, float))
    lt = tabs[0][:, 0]
    assert np.allclose(tabs[1][:, 0], lt)
    data = np.column_stack([tabs[0][:, 1:], tabs[1][:, 1:], tabs[2], tabs[3], tabs[4]])   # (nd, 46)
    assert data.shape[1] == len(COLS)
    return np.array(sc), np.array(ab), lt, data

def params(sc, ab):
    return [sc[0], math.log10(sc[2]), sc[5], sc[6], (ab[5] - ab[25]) - SOLAR_C_MINUS_FE]

def to_std(lt, data):
    if len(lt) == len(STD) and np.allclose(lt, STD, atol=1e-3):
        return data, 1
    out = np.empty((len(STD), data.shape[1]))
    for j, c in enumerate(COLS):
        y = data[:, j]
        if c in LOGQ:
            out[:, j] = 10 ** np.interp(STD, lt, np.log10(np.maximum(y, 1e-300)))
        else:
            out[:, j] = np.interp(STD, lt, y)
    return out, 0

if sys.argv[1] == "part":
    lst, k, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    items = [l.split() for l in open(lst) if l.strip() and not l.startswith("#")][k::n]   # path source tag
    P, S, A, D, G, PATH, SRC, TAG, bad = [], [], [], [], [], [], [], [], 0
    for path, src, tag in items:
        try:
            sc, ab, lt, data = parse(path)
            if lt[0] > -4.7 or lt[-1] < 1.0 or not np.all(np.isfinite(data)): raise ValueError("grid range or non-finite")
            d, same = to_std(lt, data)
        except Exception as e:
            print("skip", path, e); bad += 1; continue
        P.append(params(sc, ab)); S.append(sc); A.append(ab); D.append(d.astype(np.float32)); G.append(same)
        PATH.append(path); SRC.append(int(src)); TAG.append(tag)
    os.makedirs(OUT + "/parts", exist_ok=True)
    np.savez(OUT + "/parts/%s_%03d.npz" % (os.path.basename(lst).split(".")[0], k), params=np.array(P), scalars=np.array(S),
             abund=np.array(A, np.float32), data=np.array(D, np.float32), native_std=np.array(G, np.int8),
             path=np.array(PATH), source=np.array(SRC, np.int8), tag=np.array(TAG))
    print("part", k, "of", n, ":", len(P), "read,", bad, "skipped,", len(P) - sum(G), "resampled")
elif sys.argv[1] == "merge":
    parts = sorted(glob.glob(OUT + "/parts/*.npz")); d = [np.load(p) for p in parts]
    cat = lambda key: np.concatenate([x[key] for x in d if len(x["params"])])
    np.savez(OUT + "/full_index.npz", params=cat("params"), scalars=cat("scalars"), abund=cat("abund"), data=cat("data"),
             native_std=cat("native_std"), path=cat("path"), source=cat("source"), tag=cat("tag"),
             log_tau=STD, columns=np.array(COLS), scalar_names=np.array(SCAL), log_columns=np.array(sorted(LOGQ)))
    src = cat("source"); g = cat("native_std")
    print("merged %d parts: %d models (%d GiantLayers, %d MARCS); on the standard 56-point grid natively: GL %d/%d, MARCS %d/%d"
          % (len(parts), len(src), (src == 1).sum(), (src == 0).sum(), g[src == 1].sum(), (src == 1).sum(), g[src == 0].sum(), (src == 0).sum()))
