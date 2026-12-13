"""Shared helpers for tools/train_emulator_v2.py and tools/train_full.py (start-guess emulator v2 and the
full-atmosphere emulator v0): loading the full-structure index written by tools/build_full_index.py, the held-out
GiantLayers nodes, the footprint outline (gl_mask) and plain linear grid interpolation for comparison."""
import os
import numpy as np
# held-out GiantLayers nodes: the 6 v1 nodes (cool core) + 6 extension nodes spread over 3600-5250 K
V1_NODES = [(2900, 0.0), (3000, 0.0), (3100, 0.0), (3100, 0.5), (3200, 0.0), (3900, 1.0)]
EXT_NODES = [(3600, 2.0), (4000, 2.5), (4250, 1.5), (4500, 2.5), (4750, 2.0), (5250, 2.5)]
HOLD = V1_NODES + EXT_NODES
LOG_TAU71 = np.round(np.arange(-5.0, 2.0001, 0.1), 2)

def load(index):
    d = np.load(index, allow_pickle=False)
    P = d["params"].astype(float)
    path = d["path"].astype(str); src = d["source"].astype(int)
    pp = np.array([os.path.basename(p).startswith("p") for p in path], float) * (src == 0)
    return d, P, src, pp, path

def node_of(P):
    return np.round(P[:, 0]).astype(int), np.round(P[:, 1] * 2) / 2

def holdout_masks(P, src, seed=1):
    t, g = node_of(P)
    gl_node = (src == 1) & np.array([(a, b) in set(HOLD) for a, b in zip(t, g)])
    rng = np.random.default_rng(seed)
    m_rand = (src == 0) & (rng.random(len(P)) < 0.02)
    return gl_node, m_rand

def gl_mask_rows(P, src):
    """Per GiantLayers Teff node: (Teff, log g min, log g max) of the converged GiantLayers models (the footprint)."""
    t, g = node_of(P[src == 1])
    rows = [(T, g[t == T].min(), g[t == T].max()) for T in sorted(set(t))]
    return np.array(rows, float)

def errors_T(pred, true, teff, lt=LOG_TAU71):
    dT = (pred - true) * teff[:, None]
    lf = (lt >= -4) & (lt <= 0)
    rms = np.sqrt((dT[:, lf] ** 2).mean(1)); mx = np.abs(dT).max(1)
    return (f"N {len(dT):6d}  RMS dT(-4..0) median {np.median(rms):6.1f} p90 {np.percentile(rms, 90):6.1f} K"
            f"  max|dT| median {np.median(mx):6.1f} p99 {np.percentile(mx, 99):6.1f} K"), rms

def neighbours_linear(P, Y, train, held, ytrans=None):
    """Plain linear grid interpolation for each held-out model: linear in Teff between the nearest training nodes
    below and above at the same (log g, [M/H], [a/M], [C/M]), and linear in log g likewise; the mean of the two
    where both exist. Returns predictions (NaN where neither bracket exists)."""
    key = {}
    for i in np.where(train)[0]:
        key[tuple(np.round(P[i], 3))] = i
    Ts = np.array(sorted(set(np.round(P[train, 0]).astype(int))))
    Gs = np.array(sorted(set(np.round(P[train, 1] * 2) / 2)))
    out = np.full((len(held),) + Y.shape[1:], np.nan)
    for n, i in enumerate(held):
        p = np.round(P[i], 3); est = []
        for dim, grid in ((0, Ts), (1, Gs)):
            v = p[dim]; lo = grid[grid < v - 1e-6]; hi = grid[grid > v + 1e-6]
            for a in lo[::-1][:2]:
                q = p.copy(); q[dim] = a; ia = key.get(tuple(np.round(q, 3)))
                if ia is not None: break
            else: ia = None
            for b in hi[:2]:
                q = p.copy(); q[dim] = b; ib = key.get(tuple(np.round(q, 3)))
                if ib is not None: break
            else: ib = None
            if ia is not None and ib is not None:
                w = (v - P[ia, dim]) / (P[ib, dim] - P[ia, dim]); est.append((1 - w) * Y[ia] + w * Y[ib])
        if est: out[n] = np.mean(est, axis=0)
    return out
