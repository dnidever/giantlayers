"""Train the start-guess emulator (giantlayers.atmos.emulator) on MARCS and GiantLayers models.

Inputs are start-grid indexes built with ``giantlayers.atmos.startgrid.build_index``:

    python tools/train_emulator.py --marcs marcs_index.npz --gl gl_index.npz \\
        --val gl_validation_index.npz --out emu/ [--holdout-nodes 6] [--epochs 400]

What it does:

1. Holds out, for testing, (a) the points of the GiantLayers validation models
   (``--val``) from both training sets, (b) the GiantLayers models at
   ``--holdout-nodes`` interior (Teff, log g) nodes, chosen at random with a
   fixed seed (MARCS models at those nodes stay in training, as they would for
   a new grid), and (c) a random 2% of the MARCS models.
2. Trains the network (needs torch; a GPU is used if there is one).
3. Writes to ``--out``:
   - ``emulator_holdout.npz``: the network trained without the held-out data;
   - ``startgrid_holdout.npz``: the same training GiantLayers models as a
     start-grid index, so the current interpolated start can be compared
     fairly in an iteration test;
   - ``holdout_points.txt``: the held-out GiantLayers models (index row, parameters);
   - ``report.txt``: errors of the emulator and of the interpolated start on
     the held-out sets, and the GiantLayers - MARCS offset predicted by the
     source flag compared with the one measured on the validation models;
   - with ``--final``, also ``emulator.npz`` trained on everything.
"""

import argparse
from pathlib import Path

import numpy as np

from giantlayers.atmos.emulator import features
from giantlayers.atmos.startgrid import StartGrid


def load(path):
    d = np.load(path, allow_pickle=True)
    names = d["names"].astype(str)
    pp = np.array([n.startswith("p") for n in names], dtype=float)
    return d["params"].astype(float), d["ratios"].astype(float), d["log_tau"], names, pp


def key(p):
    return tuple(np.round(p, 3))


def train(x, y, w, epochs, seed, width=256, depth=3, batch=4096, lr=2e-3):
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = y.mean(0), y.std(0) + 1e-6
    X = torch.tensor(x, dtype=torch.float32, device=dev)
    Y = torch.tensor((y - mu) / sd, dtype=torch.float32, device=dev)
    W = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
    layers, n_in = [], x.shape[1]
    for _ in range(depth):
        layers += [torch.nn.Linear(n_in, width), torch.nn.SiLU()]
        n_in = width
    layers.append(torch.nn.Linear(n_in, y.shape[1]))
    net = torch.nn.Sequential(*layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(X) + batch - 1) // batch))
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = (W[b, None] * (net(X[b]) - Y[b])**2).mean()
            loss.backward()
            opt.step()
            sched.step()
        if ep % max(1, epochs // 10) == 0:
            print(f"epoch {ep:5d} loss {loss.item():.3e}", flush=True)
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    out = {"emulator": np.array(1), "n_layers": np.array(len(lin)),
           "y_mean": mu, "y_std": sd}
    for i, m in enumerate(lin):
        out[f"W{i}"] = m.weight.detach().cpu().numpy().T.astype(np.float32)
        out[f"b{i}"] = m.bias.detach().cpu().numpy().astype(np.float32)
    return out


def errors(pred, true, teff, log_tau):
    dT = (pred - true) * teff[:, None]
    lf = (log_tau >= -4) & (log_tau <= 0)
    rms = np.sqrt((dT[:, lf]**2).mean(1))
    mx = np.abs(dT).max(1)
    return (f"N {len(dT):6d}  RMS dT(-4..0) median {np.median(rms):6.1f} p90 {np.percentile(rms, 90):6.1f} K"
            f"  max|dT| median {np.median(mx):6.1f} p99 {np.percentile(mx, 99):6.1f} K")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marcs", required=True)
    ap.add_argument("--gl", required=True)
    ap.add_argument("--val", help="index of the GiantLayers validation models (held out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-nodes", type=int, default=6)
    ap.add_argument("--gl-weight", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="also train on everything")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    Pm, Rm, lt, Nm, PPm = load(a.marcs)
    Pg, Rg, lt_g, Ng, _ = load(a.gl)
    assert np.allclose(lt, lt_g)
    val_keys = set()
    if a.val:
        Pv, Rv, _, Nv, _ = load(a.val)
        val_keys = {key(p) for p in Pv}
    m_val = np.array([key(p) in val_keys for p in Pm])
    g_val = np.array([key(p) in val_keys for p in Pg])

    nodes = sorted(set(zip(Pg[:, 0], Pg[:, 1])))
    t_lo, t_hi = min(n[0] for n in nodes), max(n[0] for n in nodes)
    g_lo, g_hi = min(n[1] for n in nodes), max(n[1] for n in nodes)
    interior = [n for n in nodes if t_lo < n[0] < t_hi and g_lo < n[1] < g_hi]
    pick = {tuple(interior[i]) for i in rng.permutation(len(interior))[:a.holdout_nodes]}
    g_node = np.array([(p[0], p[1]) in pick for p in Pg])
    m_rand = (rng.random(len(Pm)) < 0.02) & ~m_val

    m_tr = ~m_val & ~m_rand
    g_tr = ~g_val & ~g_node

    def stack(mm, gg):
        x = np.vstack([features(Pm[mm], 0.0, PPm[mm]), features(Pg[gg], 1.0, 0.0)])
        y = np.vstack([Rm[mm], Rg[gg]])
        w = np.concatenate([np.ones(mm.sum()), np.full(gg.sum(), a.gl_weight)])
        return x, y, w

    print(f"training: {m_tr.sum()} MARCS + {g_tr.sum()} GiantLayers; held-out nodes {sorted(pick)}")
    emu = train(*stack(m_tr, g_tr), a.epochs, a.seed)
    emu["log_tau"] = lt
    emu["gl_box"] = np.array([Pg[:, 0].min(), Pg[:, 0].max(), Pg[:, 1].min(), Pg[:, 1].max()])
    np.savez(out / "emulator_holdout.npz", **emu)

    from giantlayers.atmos.emulator import Emulator
    E = Emulator(out / "emulator_holdout.npz")
    np.savez_compressed(out / "startgrid_holdout.npz", params=Pg[g_tr],
                        ratios=Rg[g_tr].astype(np.float32), log_tau=lt, names=Ng[g_tr])
    S = StartGrid(out / "startgrid_holdout.npz")

    lines = [f"held-out nodes (Teff, log g): {sorted(pick)}"]
    held = np.where(g_node)[0]
    pe = E.ratio(Pg[held], 1.0, 0.0)
    pi = np.array([S.start_temperature(lt, *p)[0] / p[0] for p in Pg[held]])
    lines += ["GiantLayers models at held-out nodes:",
              "  emulator      " + errors(pe, Rg[held], Pg[held, 0], lt),
              "  interpolated  " + errors(pi, Rg[held], Pg[held, 0], lt)]
    r = np.where(m_rand)[0]
    lines += ["Random 2% of MARCS models (evaluated as MARCS):",
              "  emulator      " + errors(E.ratio(Pm[r], 0.0, PPm[r]), Rm[r], Pm[r, 0], lt)]
    if a.val:
        mk = {key(p): i for i, p in enumerate(Pm)}
        pairs = [(i, mk[key(p)]) for i, p in enumerate(Pv) if key(p) in mk]
        iv = np.array([i for i, _ in pairs]); im = np.array([j for _, j in pairs])
        lines += [f"Validation points with a real MARCS model ({len(pairs)}), GiantLayers truth:",
                  "  emulator      " + errors(E.ratio(Pv[iv], 1.0, 0.0), Rv[iv], Pv[iv, 0], lt)]
        meas = (Rv[iv] - Rm[im]) * Pv[iv, 0, None]
        pred = (E.ratio(Pv[iv], 1.0, 0.0) - E.ratio(Pv[iv], 0.0, 0.0)) * Pv[iv, 0, None]
        lf = (lt >= -4) & (lt <= 0)
        rms_m = np.sqrt((meas[:, lf]**2).mean(1)); rms_p = np.sqrt((pred[:, lf]**2).mean(1))
        rms_r = np.sqrt(((pred - meas)[:, lf]**2).mean(1))
        lines += ["GiantLayers - MARCS offset on the validation points (RMS over -4..0):",
                  f"  measured median {np.median(rms_m):.1f} K; predicted by the source flag median "
                  f"{np.median(rms_p):.1f} K; residual median {np.median(rms_r):.1f} K",
                  f"  mean offset by log tau (measured / predicted, K): " +
                  ", ".join(f"{t:+.0f}: {meas[:, k].mean():+.0f}/{pred[:, k].mean():+.0f}"
                            for k, t in enumerate(lt) if t in (-5, -4, -3, -2, -1, 0, 1))]
    with open(out / "holdout_points.txt", "w") as f:
        for i in held:
            f.write(f"{i} {Ng[i]} " + " ".join(f"{v:g}" for v in Pg[i]) + "\n")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if a.final:
        x, y, w = stack(np.ones(len(Pm), bool), np.ones(len(Pg), bool))
        emu = train(x, y, w, a.epochs, a.seed)
        emu["log_tau"] = lt
        emu["gl_box"] = np.array([Pg[:, 0].min(), Pg[:, 0].max(), Pg[:, 1].min(), Pg[:, 1].max()])
        np.savez(out / "emulator.npz", **emu)


if __name__ == "__main__":
    main()
