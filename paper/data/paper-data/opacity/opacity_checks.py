"""Opacity-section checks for the GiantLayers paper (paper-v0.1, tables_zro_toto).

A cont_sampling.dat  Rosseland/Planck means on every s-th sampling point vs the full grid
B kappa_marcs.dat    GL kappa_Ross at MARCS (T, Pg) vs MARCS KappaRoss
C mlt_check.dat      Henyey convective flux and velocity on MARCS's own structure
E kur_cmp.dat        GL kappa_Ross (AG89 mixture) vs Kurucz ATLAS9 kapp00.rosscd (2 km/s column)
read_document rows: structure [lgTauR, lgTau5, depth, T, Pe, Pg, Prad, Pturb],
thermodynamics [lgTauR, KappaRoss, Density, Mu, Vconv, Fconv/F, RHOX].
Layer indices k are 0-based array indices into the 56-layer MARCS models.
Usage: python opacity_checks.py A B C E
"""
import math, re, sys, numpy as np
from giantlayers.marcs_writer import read_document
from giantlayers.lte_chemistry import Thermochemistry
from giantlayers.mixing_length import Enthalpy, henyey_flux
from giantlayers.atmos.opacity import Opacity, planck_lambda

TABLES = '/home/x51j468/giantlayers-atmos/tables_zro_toto'
M = '/home/x51j468/atmos/MARCS_v3_2016/mod_z+0.00/s{}_g{}_m1.0_t02_x3_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00.mod'
OUT = '/home/x51j468/giantlayers-paper-runs/paper-data/opacity'
KUR = OUT + '/kurucz'
SIGMA = 5.670374e-5
chem = Thermochemistry(extend_to=20000.0)

def marcs(teff, logg):
    f = M.format(teff, logg)
    t = open(f).read().splitlines(True); t[12:] = [re.sub(r'(?<=\d)-(?=\d)', ' -', y) for y in t[12:]]
    q = f'{OUT}/_tmp.mod'; open(q, 'w').writelines(t); m = read_document(q)
    hdr = {}
    for l in m.header:
        if 'Radius' in l: hdr['R'] = float(l.split()[0])
        if 'Surface gravity' in l: hdr['g'] = float(l.split()[0])
        if 'Teff' in l: hdr['teff'] = float(l.split()[0])
    return m, np.array(m.structure, float), np.array(m.thermodynamics, float), hdr

def mixture(m):
    return {e: m.abundances[a['atomic_number'] - 1] for e, a in chem.atoms.items()}

def write(name, cols, rows, fmts):
    with open(f'{OUT}/{name}', 'w') as f:
        f.write(' '.join(cols) + '\n')
        for r in rows: f.write(' '.join(fm.format(v) for fm, v in zip(fmts, r)) + '\n')
    print('wrote', name, len(rows), 'rows')

def planck_mean(op, T, absorption):
    out = np.empty(len(T))
    for k, t in enumerate(T):
        b, _ = planck_lambda(op.wavelengths, t)
        out[k] = np.sum(op.weights * b * absorption[k]) / np.sum(op.weights * b)
    return out

_op = {}
def opacity(ab, key):
    if key not in _op: _op.clear(); _op[key] = Opacity(TABLES, ab, chem)
    return _op[key]

def check_A():
    rows = []
    for teff, logg in ((4500, '+2.0'), (3500, '+1.0')):
        m, s, th, _ = marcs(teff, logg); ab = mixture(m); op = opacity(ab, ('marcs', teff, logg))
        K = [10, 30, 40, 48, 55]; T, P = s[K, 3], s[K, 5]
        r = op.evaluate(T, P, gases=None); full = op.rosseland(T, r['absorption'], r['scattering']); fp = planck_mean(op, T, r['absorption'])
        for st in (2, 4, 8):
            for off in (0, st // 2):
                o = op.subset(st) if off == 0 else Opacity(None, ab, chem, lines=op.lines.subset(np.arange(off, len(op.wavelengths), st)))
                q = o.evaluate(T, P, gases=r['gases'])
                ros = o.rosseland(T, q['absorption'], q['scattering']); pl = planck_mean(o, T, q['absorption'])
                for i, k in enumerate(K):
                    rows.append((f'{teff}/{logg[1:]}', k, s[k, 0], T[i], st, off, ros[i] / full[i], pl[i] / fp[i]))
    write('cont_sampling.dat', ['model', 'k', 'logtau', 'T', 'stride', 'offset', 'ratio_ross', 'ratio_planck'], rows,
          ['{}', '{:d}', '{:.3f}', '{:.1f}', '{:d}', '{:d}', '{:.4f}', '{:.4f}'])

def check_B():
    rows = []
    for teff, logg in ((3500, '+1.0'), (4000, '+1.5'), (4500, '+2.0'), (5000, '+2.0'), (3000, '+0.5'), (2800, '+0.5')):
        m, s, th, _ = marcs(teff, logg); ab = mixture(m); op = opacity(ab, ('marcs', teff, logg))
        T, P = s[:, 3], s[:, 5]; r = op.evaluate(T, P); kr = op.rosseland(T, r['absorption'], r['scattering'])
        for k in range(len(T)):
            rows.append((f'{teff}/{logg[1:]}', k, s[k, 0], T[k], math.log10(P[k]), math.log10(kr[k]), math.log10(th[k, 1]), kr[k] / th[k, 1]))
    write('kappa_marcs.dat', ['model', 'k', 'logtau', 'T', 'logPg', 'logkR_gl', 'logkR_marcs', 'ratio'], rows,
          ['{}', '{:d}', '{:.3f}', '{:.1f}', '{:.3f}', '{:.4f}', '{:.4f}', '{:.4f}'])

def check_C():
    rows = []
    for teff, logg in ((3500, '+1.0'), (4000, '+1.5')):
        m, s, th, h = marcs(teff, logg); ab = mixture(m); en = Enthalpy(chem)
        T, Pg, Prad, depth = s[:, 3], s[:, 5], s[:, 6], s[:, 2]; Pt = Pg + Prad; kR = th[:, 1]
        r = h['R'] - depth; g = h['g'] * (h['R'] / r) ** 2
        d = {i: en.derivatives(float(T[i]), float(Pg[i]), ab, include_radiation=True) for i in range(44, 56)}
        for i in range(44, 55):
            j = i + 1; gm = lambda a: math.sqrt(a[i] * a[j])
            nabla = math.log(T[j] / T[i]) / math.log(Pt[j] / Pt[i])
            rho = math.sqrt(d[i][0] * d[j][0]); cp = 0.5 * (d[i][1] + d[j][1]); q = 0.5 * (d[i][2] + d[j][2]); ad = 0.5 * (d[i][3] + d[j][3])
            rm = math.sqrt(r[i] * r[j])
            fc, v = henyey_flux(gm(T), gm(Pt), rho, gm(g), gm(kR), nabla, cp, q, ad)
            F = SIGMA * h['teff'] ** 4 * (h['R'] / rm) ** 2
            rows.append((f'{teff}/{logg[1:]}', i, 0.5 * (s[i, 0] + s[j, 0]), nabla, ad, fc / F,
                         0.5 * (th[i, 5] + th[j, 5]), v / 1e5, 0.5 * (th[i, 4] + th[j, 4]) / 1e5))
    write('mlt_check.dat', ['model', 'k', 'logtau', 'nabla', 'nabla_ad', 'Fc_over_F_gl', 'Fc_over_F_marcs', 'v_gl_kms', 'v_marcs_kms'], rows,
          ['{}', '{:d}', '{:.3f}', '{:.4f}', '{:.4f}', '{:.4f}', '{:.4f}', '{:.3f}', '{:.3f}'])

def check_E():
    # AG89 mixture from Kurucz's own ATLAS9 deck (ABUNDANCE CHANGE: H, He number fractions; others log N/Ntot)
    txt = open(f'{KUR}/a5000.datcd').read(); z = {}
    for l in txt.splitlines():
        if 'ABUNDANCE CHANGE' in l:
            w = l.split('ABUNDANCE CHANGE')[1].split()
            for a, b in zip(w[0::2], w[1::2]): z.setdefault(int(a), float(b))
        if l.startswith('READ DECK'): break
    lh = math.log10(z[1])
    ab = {}
    for e, a in chem.atoms.items():
        Z = a['atomic_number']
        if Z == 1: ab[e] = 12.0
        elif Z == 2: ab[e] = 12 + math.log10(z[2]) - lh
        elif Z in z and z[Z] > -19: ab[e] = 12 + z[Z] - lh
    op = opacity(ab, ('ag89',))
    tab = [l.split() for l in open(f'{KUR}/kapp00.rosscd').read().splitlines()[2:]]
    rows = []
    for l in open(f'{KUR}/kapp00.rosscd').read().splitlines()[2:]:
        if len(l) < 20: continue
        lt, lp = float(l[0:5]), float(l[5:10]); k2 = float(l[24:31])
        if 3.549 <= lt <= 3.951 and 1.999 <= lp <= 5.001:
            rows.append([lt, lp, k2])
    rows = np.array(rows); T, P = 10 ** rows[:, 0], 10 ** rows[:, 1]
    r = op.evaluate(T, P); kr = op.rosseland(T, r['absorption'], r['scattering'])
    out = [(a, b, math.log10(c), k, math.log10(c) - k) for (a, b, k), c in zip(rows, kr)]
    write('kur_cmp.dat', ['logT', 'logP', 'logkR_gl', 'logkR_atlas9', 'dlogkR'], out, ['{:.2f}', '{:.2f}', '{:.4f}', '{:.3f}', '{:.4f}'])
    print('AG89 log eps used: Fe %.2f C %.2f O %.2f He %.2f' % (ab['Fe'], ab['C'], ab['O'], ab['He']))

for c in sys.argv[1:]: globals()['check_' + c]()
