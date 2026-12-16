"""Figures for the GiantLayers paper, from paper/data/paper-data (paper-v0.2 (giantlayers 0.2.1) validation runs).
Run from the repository root:  python paper/figures/make_figures.py
"""
import csv, glob, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data', 'paper-data-v0.2.1'); O = os.path.dirname(__file__)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'lines.linewidth': 1.2, 'savefig.bbox': 'tight', 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif', 'axes.linewidth': 0.6})
C4 = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']   # Okabe-Ito, colour-blind safe
LT = r'$\log\tau_{\rm Ross}$'
REF = [('t3500_gp1d0', '3500/1.0'), ('t4000_gp1d5', '4000/1.5'), ('t4500_gp2d0', '4500/2.0'), ('t5000_gp2d0', '5000/2.0')]
W1, W2 = 3.4, 7.1
load = lambda f: np.genfromtxt(f, names=True)
def save(fig, name): fig.savefig(f'{O}/{name}.pdf'); plt.close(fig); print(name)
S = list(csv.DictReader(open(f'{D}/summary.csv')))

# 1. residual profiles of the four reference models against MARCS
fig, ax = plt.subplots(3, 1, figsize=(W1, 5.0), sharex=True)
for (k, lab), c in zip(REF, C4):
    p = load(glob.glob(f'{D}/prof_{k}_zp0d00_ap0d00_cp0d00.dat')[0])
    for a, q in zip(ax, ['dT', 'dlogPg', 'dlogPe']): a.plot(p['logtau'], p[q], color=c, label=lab)
for a, yl in zip(ax, [r'$\Delta T$ (K)', r'$\Delta\log P_{\rm g}$', r'$\Delta\log P_{\rm e}$']):
    a.axhline(0, color='0.6', lw=0.5); a.set_ylabel(yl)
ax[2].legend(title=r'$T_{\rm eff}/\log g$', frameon=False, ncol=2, title_fontsize=7, loc='lower right'); ax[-1].set_xlabel(LT); ax[0].set_xlim(-5, 2)
fig.subplots_adjust(hspace=0.06); save(fig, 'fig_profiles')

# 2. RMS dT over -4..0 vs Teff for the 100 validation models
V = [r for r in S if r['set'] == 'validation']
HOLES = {(2800, 0, -2.5), (3000, 0, 0.5), (3000, 0, -2.5), (3600, 0, -2.5), (4500, 0, -2.5), (5000, 0, 0.0), (5000, 0, -2.5), (5500, 0, -2.5)}
V = [r for r in V if not ((float(r['teff']), float(r['logg']), float(r['mh'])) in HOLES and float(r['am']) == 0 and float(r['cm']) == 0)]   # MARCS grid holes (filled with neighbours)
assert len(V) == 92
g = lambda k: np.array([float(r[k]) for r in V])
T, G, M, A, Cc, rms, deep = g('teff'), g('logg'), g('mh'), g('am'), g('cm'), g('rms_dT_m4_0'), g('rms_dT_0_2')
x = T + (G - 1.5) * 25
fig, ax = plt.subplots(figsize=(W1, 2.6))
mk = np.where(Cc != 0, 's', np.where(A != 0, '^', 'o'))
for m, lab in [('o', 'scaled solar'), ('^', r'[$\alpha$/M]$\neq0$'), ('s', r'[C/M]$\neq0$')]:
    s = mk == m
    sc = ax.scatter(x[s], rms[s], c=M[s], marker=m, cmap='viridis', vmin=-2.5, vmax=0.5, s=18, edgecolor='k', lw=0.3, label=lab)
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label('[M/H]')
ax.set_xlabel(r'$T_{\rm eff}$ (K)  (offset by $\log g$)'); ax.set_ylabel(r'RMS $\Delta T$, $-4\leq\log\tau\leq0$ (K)')
ax.set_ylim(0, None); ax.legend(frameon=False, loc='upper right', handletextpad=0.1); save(fig, 'fig_rms')

# 3. convergence histories
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
H = sorted(glob.glob(f'{D}/hist_validation_*.dat')) + sorted(glob.glob(f'{D}/hist_geometry_*.dat'))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(H)))
for f, c in zip(H, cols):
    h = load(f); t = os.path.basename(f).split('_')[3][1:]; lg = os.path.basename(f).split('_')[4][2:].replace('d', '.')
    lab = f'{t}/{lg}' + (r' [$\alpha$/M]=0.25' if 'ap0d25' in f else '')
    ax[0].semilogy(h['iter'], h['max_dT'], 'o-', ms=2.5, color=c, label=lab)
    ax[1].semilogy(h['iter'], h['flux_err'], 'o-', ms=2.5, color=c)
ax[0].axhline(0.5, color='0.5', ls=':', lw=0.8); ax[1].axhline(5e-3, color='0.5', ls=':', lw=0.8)
ax[0].set_ylabel(r'max $|\Delta T|$ applied (K)'); ax[1].set_ylabel('max flux error below split')
for a in ax: a.set_xlabel('iteration')
ax[0].legend(frameon=False, ncol=2, fontsize=6); save(fig, 'fig_convergence')

# 4. ATLAS9 comparison
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.8), sharex=True)
TT = [4000, 4500, 5000, 5500]; ls = {1.0: ':', 2.0: '--', 3.0: '-'}
for t, c in zip(TT, C4):
    for lg in [1.0, 2.0, 3.0]:
        p = load(f'{D}/atlas_{t}_{lg}.dat'); m = p['logtau'] >= -5
        ax[0].plot(p['logtau'][m], p['dT'][m], color=c, ls=ls[lg], lw=1, label=f'{t}' if lg == 3.0 else None)
        ax[1].plot(p['logtau'][m], p['dlogPg'][m], color=c, ls=ls[lg], lw=1, label=f'log g = {lg:.0f}' if t == 4000 else None)
for a in ax: a.axhline(0, color='0.6', lw=0.5)
ax[0].set_ylabel(r'$\Delta T$ (K)'); ax[1].set_ylabel(r'$\Delta\log P_{\rm g}$'); ax[1].set_xlabel(LT); ax[0].set_xlim(-5, 2)
ax[0].legend(frameon=False, title=r'$T_{\rm eff}$', ncol=4, title_fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0))
h, l = ax[1].get_legend_handles_labels(); ax[1].legend([plt.Line2D([], [], color='k', ls=ls[v]) for v in (1., 2., 3.)], [f'log g = {v:.0f}' for v in (1, 2, 3)], frameon=False)
fig.subplots_adjust(hspace=0.06); save(fig, 'fig_atlas9')

# 5. spherical minus plane-parallel
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True)
for (k, lab), c in zip(REF, C4):
    p = load(glob.glob(f'{D}/geom_{k}_*.dat')[0])
    ax[0].plot(p['logtau'], p['dT'], color=c, label=lab); ax[1].plot(p['logtau'], p['dlogPg'], color=c)
for a in ax: a.axhline(0, color='0.6', lw=0.5)
ax[0].set_ylabel(r'$T_{\rm sph}-T_{\rm pp}$ (K)'); ax[1].set_ylabel(r'$\Delta\log P_{\rm g}$ (sph$-$pp)'); ax[1].set_xlabel(LT)
ax[0].legend(frameon=False, ncol=2); ax[0].set_xlim(-5, 2); fig.subplots_adjust(hspace=0.06); save(fig, 'fig_geometry')

# 6. resolution tests
fig, ax = plt.subplots(3, 1, figsize=(W1, 4.4), sharex=True, sharey=True)
for (k, lab), c in zip(REF, C4):
    p = load(glob.glob(f'{D}/res_{k}_*.dat')[0])
    for a, q in zip(ax, ['dT_sub2', 'dT_sub4', 'dT_deep025']): a.plot(p['logtau'], p[q], color=c, label=lab)
for a, t in zip(ax, ['every 2nd wavelength', 'every 4th wavelength', r'deep step 0.025 dex']):
    a.axhline(0, color='0.6', lw=0.5); a.text(0.03, 0.85, t, transform=a.transAxes); a.set_ylabel(r'$\Delta T$ (K)')
ax[0].legend(frameon=False, ncol=2, loc='lower right'); ax[-1].set_xlabel(LT); ax[0].set_xlim(-5, 2)
fig.subplots_adjust(hspace=0.06); save(fig, 'fig_resolution')

# 7. opacity checks: babsma continuum ratio, kappa_R vs MARCS
P = os.path.join(D, '..', 'paper-data', 'opacity')   # opacity checks do not depend on the solver version (paper-v0.1)
b = np.genfromtxt(f'{P}/cont_babsma.dat', names=True, dtype=None, encoding=None)
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5))
mo = [m for m in dict.fromkeys(b['model']) if m.startswith('s4500')][0]; s = b['model'] == mo
for kk, c in zip([0, 20, 40, 50, 55], C4 + ['0.3']):
    q = s & (b['k'] == kk); lt = b['logtau'][q][0]
    ax[0].plot(b['lambda_vac'][q] / 1e4, b['abs_ratio'][q], color=c, lw=0.7, label=f"$\\log\\tau_{{\\rm R}}={lt:+.1f}$")
ax[0].set_xscale('log'); ax[0].set_xlabel(r'$\lambda$ ($\mu$m)'); ax[0].set_ylabel(r'$\kappa_{\rm cont}$ (GL) / $\kappa_{\rm cont}$ (babsma)')
ax[0].axhline(1, color='0.6', lw=0.5); ax[0].legend(frameon=False, ncol=2, loc='upper left'); ax[0].set_ylim(0.96, 1.35); ax[0].set_title('4500/2.0, continuum vs babsma', fontsize=7)
k = np.genfromtxt(f'{P}/kappa_marcs.dat', names=True, dtype=None, encoding=None)
for mo, c in zip(list(dict.fromkeys(k['model'])), C4):
    s = k['model'] == mo; ax[1].plot(k['logtau'][s], k['ratio'][s], color=c, label=mo)
ax[1].axhline(1, color='0.6', lw=0.5); ax[1].set_xlabel(LT + r' (MARCS structure)'); ax[1].set_ylabel(r'$\kappa_{\rm R}$ (GL) / $\kappa_{\rm R}$ (MARCS)')
ax[1].legend(frameon=False); save(fig, 'fig_opacity')

# 8. stellar mass of the grid models that converged only above 1 Msun (grid v1)
G = os.path.join(os.path.dirname(__file__), '..', 'data', 'grid', 'raised_mass_points.txt')
mp = np.loadtxt(G)
fig, ax = plt.subplots(1, 2, figsize=(W1 * 2, 2.4))
ms = sorted(set(mp[:, 5])); cm_ = dict(zip(ms, C4))
for m in ms:
    s = mp[:, 5] == m
    jit = (np.random.default_rng(1).random(s.sum()) - 0.5) * 0.15
    ax[0].scatter(mp[s, 0] + jit * 300, mp[s, 1] + jit, s=10, color=cm_[m], label=f'{m:g} $M_\\odot$', edgecolor='k', lw=0.2)
    ax[1].scatter(mp[s, 2] + jit, mp[s, 4] + jit * 0.7, s=10, color=cm_[m], edgecolor='k', lw=0.2)
ax[0].set_xlabel(r'$T_{\rm eff}$ (K)'); ax[0].set_ylabel(r'$\log g$'); ax[0].legend(frameon=False, fontsize=6, loc='upper left')
ax[1].set_xlabel('[M/H]'); ax[1].set_ylabel('[C/M]')
save(fig, 'fig_mass')
