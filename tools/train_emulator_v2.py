# Start-guess emulator v2 (2026-12-13): T(tau_R)/Teff network, same architecture, features and npz format as v1
# (tools/train_emulator.py from giantlayers_e95), trained on MARCS + all converged GiantLayers models (cool core,
# extension pilot/full/retries). Held out: GiantLayers models at the 12 nodes in common.HOLD and 2% of MARCS.
# Writes emulator_holdout.npz, emulator.npz (final, all data) and report.txt. Backward compatible: keeps gl_box
# (outer box of the GiantLayers nodes) and adds gl_mask (Teff, log g min, log g max per Teff node; the footprint).
# Usage: train_emulator_v2.py INDEX OUTDIR V1DIR   (INDEX from build_full_index.py; V1DIR holds v1's emulator.npz and
# emulator_holdout.npz for the comparison). EPOCHS from the environment (default 400).
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emu_common import *
import train_emulator as te
INDEX, OUT, V1 = sys.argv[1:4]
from giantlayers.atmos.emulator import features, Emulator
from giantlayers.atmos.startgrid import StartGrid
os.makedirs(OUT, exist_ok=True)
EPOCHS = int(os.environ.get("EPOCHS", 400))
d, P, src, pp, path = load(INDEX)
STD = d["log_tau"]; Tcol = list(d["columns"].astype(str)).index("T")
R = np.array([np.interp(LOG_TAU71, STD, row) for row in d["data"][:, :, Tcol]]) / P[:, 0:1]
gl_node, m_rand = holdout_masks(P, src)
tr = ~gl_node & ~m_rand
def XYW(m):
    x = features(P[m], src[m].astype(float), pp[m]); w = np.where(src[m] == 1, 5.0, 1.0)
    return x, R[m], w
def save(emu, name):
    emu["log_tau"] = LOG_TAU71
    Pg = P[src == 1]; emu["gl_box"] = np.array([Pg[:, 0].min(), Pg[:, 0].max(), Pg[:, 1].min(), Pg[:, 1].max()])
    emu["gl_mask"] = gl_mask_rows(P, src); np.savez(OUT + "/" + name, **emu)
print("training: %d MARCS + %d GiantLayers; held out %d GiantLayers at %d nodes, %d MARCS" % (
      (tr & (src == 0)).sum(), (tr & (src == 1)).sum(), gl_node.sum(), len(HOLD), m_rand.sum()), flush=True)
save(te.train(*XYW(tr), EPOCHS, 1), "emulator_holdout.npz")
E2 = Emulator(OUT + "/emulator_holdout.npz")
V1H = Emulator(V1 + "/emulator_holdout.npz"); V1F = Emulator(V1 + "/emulator.npz")
held = np.where(gl_node)[0]; t, g = node_of(P)
np.savez_compressed(OUT + "/startgrid_holdout.npz", params=P[tr & (src == 1)], ratios=R[tr & (src == 1)].astype(np.float32),
                    log_tau=LOG_TAU71, names=np.array([os.path.basename(p) for p in path[tr & (src == 1)]]))
S = StartGrid(OUT + "/startgrid_holdout.npz")
lines = ["emulator v2 (start guess), held-out GiantLayers nodes: %s" % HOLD,
         "training: %d MARCS + %d GiantLayers models, %d epochs" % ((tr & (src == 0)).sum(), (tr & (src == 1)).sum(), EPOCHS)]
lin = neighbours_linear(P, R, tr & (src == 1), held)
for lab, nodes, v1 in (("cool-core nodes (v1 hold-out nodes; v1 = v1 trained without them)", V1_NODES, V1H),
                       ("extension nodes (v1 never saw the extension)", EXT_NODES, V1F)):
    h = np.array([i for i in held if (t[i], g[i]) in set(nodes)]); hl = np.isin(held, h)
    lines.append("GiantLayers models at %s:" % lab)
    lines.append("  emulator v2   " + errors_T(E2.ratio(P[h], 1.0, 0.0), R[h], P[h, 0])[0])
    lines.append("  emulator v1   " + errors_T(v1.ratio(P[h], 1.0, 0.0), R[h], P[h, 0])[0])
    pi = np.array([S.start_temperature(LOG_TAU71, *p)[0] / p[0] for p in P[h]])
    lines.append("  IDW start grid" + errors_T(pi, R[h], P[h, 0])[0])
    ok = np.isfinite(lin[hl][:, 0])
    if ok.any(): lines.append("  linear grid   " + errors_T(lin[hl][ok], R[h][ok], P[h][ok, 0])[0] + " (points with brackets)")
    for nd in nodes:
        hn = np.array([i for i in h if (t[i], g[i]) == nd])
        if len(hn): lines.append("    node %s: v2 median RMS %.1f K, v1 %.1f K (n=%d)" % (nd,
            np.median(errors_T(E2.ratio(P[hn], 1.0, 0.0), R[hn], P[hn, 0])[1]),
            np.median(errors_T(v1.ratio(P[hn], 1.0, 0.0), R[hn], P[hn, 0])[1]), len(hn)))
r = np.where(m_rand)[0]
lines += ["Random 2% of MARCS models (evaluated as MARCS):",
          "  emulator v2   " + errors_T(E2.ratio(P[r], 0.0, pp[r]), R[r], P[r, 0])[0],
          "  emulator v1   " + errors_T(V1F.ratio(P[r], 0.0, pp[r]), R[r], P[r, 0])[0] + " (v1 final may have seen some)"]
with open(OUT + "/holdout_points.txt", "w") as f:
    for i in held: f.write("%d %s " % (i, path[i]) + " ".join("%g" % v for v in P[i]) + "\n")
open(OUT + "/report.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)
save(te.train(*XYW(np.ones(len(P), bool)), EPOCHS, 1), "emulator.npz")
print("final emulator.npz written")
