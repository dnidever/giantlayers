# Item 5b: GL/MARCS-structure flux ratio, both through GL 0.2.1's opacity sampling and transfer, R~1000, 3000 A - 2.5 um.
import os, numpy as np
D = os.path.expanduser("~/giantlayers-atmos/runs/paperfill/"); OUT = D + "flux/"; os.makedirs(OUT, exist_ok=True)
edges = np.exp(np.arange(np.log(3000.0), np.log(25000.0), 1 / 1000.0))
BANDS = [("optical 3000-5000", 3000, 5000), ("optical 5000-10000", 5000, 10000), ("J 11000-13500", 11000, 13500),
         ("H 14500-18000", 14500, 18000), ("K 19500-24000", 19500, 24000)]
lines = ["# GL 0.2.1 structure / MARCS structure, both through GL 0.2.1's transfer and opacity sampling. Flux = r_top^2 H_surface",
         "# (the star's emergent flux per unit solid angle at the observer, up to a constant). Bins: R = 1000. Ratio stats over bins.",
         "# model  bolometric ratio | per band: median (min - max)"]
for t, g in [(3500, 1.0), (4000, 1.5), (4500, 2.0), (5000, 2.0)]:
    a = np.load(D + "fx/gl_t%d_g%.1f.npz" % (t, g)); b = np.load(D + "fx/marcs_t%d_g%.1f.npz" % (t, g))
    assert np.allclose(a["lam"], b["lam"]) and np.allclose(a["w"], b["w"])
    lam, w = a["lam"], a["w"]; Fa = a["H"] * a["r_top"] ** 2; Fb = b["H"] * b["r_top"] ** 2
    i = np.digitize(lam, edges) - 1; ok = (i >= 0) & (i < len(edges) - 1)
    sw = np.bincount(i[ok], w[ok], len(edges) - 1); good = sw > 0
    ba = np.bincount(i[ok], (w * Fa)[ok], len(edges) - 1)[good] / sw[good]
    bb = np.bincount(i[ok], (w * Fb)[ok], len(edges) - 1)[good] / sw[good]
    lc = np.sqrt(edges[:-1] * edges[1:])[good]; ratio = ba / bb; npt = np.bincount(i[ok], minlength=len(edges) - 1)[good]
    np.savetxt(OUT + "broadband_t%d_g%.1f.txt" % (t, g), np.stack([lc, ratio, npt], 1), fmt="%.1f %.5f %d",
               header="bin centre (A), flux ratio GL structure / MARCS structure (both through GL 0.2.1 transfer, R=1000 bins), "
                      "opacity-sampling points in bin; %d K log g %.1f solar" % (t, g))
    bol = np.sum(w * Fa) / np.sum(w * Fb)
    s = "%d/%.1f  bol %.4f | " % (t, g, bol)
    for n, lo, hi in BANDS:
        m = (lc >= lo) & (lc <= hi); s += "%s: %.4f (%.4f-%.4f)  " % (n.split()[0] + " " + n.split()[1], np.median(ratio[m]), ratio[m].min(), ratio[m].max())
    lines.append(s)
    lines.append("   r_top GL %.4e cm, MARCS %.4e cm; T at the start: GL %s ... ; MARCS %s ..." % (a["r_top"], b["r_top"], np.round(a["T"][:2]), np.round(b["T"][:2])))
open(OUT + "summary_broadband.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
print("lam range %.0f-%.0f, %d points" % (lam.min(), lam.max(), len(lam)))
