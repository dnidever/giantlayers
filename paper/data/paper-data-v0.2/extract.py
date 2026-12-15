"""Plot-ready data for the GiantLayers paper (pgfplots-friendly .dat files and summary.csv).

Reads the runs in ~/giantlayers-paper-runs (list all_list.txt: SET|NAME|REF|ARGS), their .mod,
.log and .status files, the APOGEE MARCS v3 references and the Castelli-Kurucz ATLAS9 deck.
Differences are GL minus reference at the reference's native log tau_Ross nodes; GL is
interpolated linearly in log tau, with T interpolated linearly and P, rho in log.
Run: PYTHONPATH=~/giantlayers-paper/src python extract.py   (from anywhere)
"""
import csv, os, re, numpy as np

R = os.path.expanduser(os.environ.get('GLP_RUNS', '~/giantlayers-paper-runs')); O = f'{R}/paper-data'; os.makedirs(O, exist_ok=True)
DECK = f'{R}/atlas9/ap00k2odfnew.dat'
CPU = {}
if os.path.exists(f'{O}/nodes.txt'):          # "node cpus features" from sinfo, written by the caller
    for l in open(f'{O}/nodes.txt'):
        w = l.split()
        if len(w) >= 3: CPU[w[0]] = w[2]

def readmod(f):
    """log tau_R, T, log Pe, log Pg, log rho, log kappa_R from a MARCS-format .mod."""
    L = open(f).read().splitlines()
    i = next(j for j, l in enumerate(L) if l.startswith(' k lgTauR  lgTau5'))
    n = int(next(l for l in L if 'Number of depth points' in l).split()[0])
    fix = lambda s: re.sub(r'(?<=\d)-(?=\d)', ' -', s).split()
    s = np.array([fix(l)[:9] for l in L[i + 1:i + 1 + n]], float)
    t = np.array([fix(l)[:4] for l in L[i + 2 + n:i + 2 + 2 * n]], float)
    assert np.allclose(s[:, 1], t[:, 1])
    return dict(lt=s[:, 1], T=s[:, 4], lPe=np.log10(s[:, 5]), lPg=np.log10(s[:, 6]), lrho=np.log10(t[:, 3]), lkR=np.log10(t[:, 2]))

def atlas(T, G):
    L = open(DECK).read().splitlines()
    i = next(j for j, l in enumerate(L) if l.startswith('TEFF') and float(l.split()[1]) == T and abs(float(l.split()[3]) - G) < 1e-3)
    while not L[i].startswith('READ DECK'): i += 1
    n = int(L[i].split()[2]); d = np.array([l.split()[:5] for l in L[i + 1:i + 1 + n]], float)
    rhox, t, p, ab = d[:, 0], d[:, 1], d[:, 2], d[:, 4]
    tau = ab[0] * rhox[0] + np.concatenate([[0.0], np.cumsum(0.5 * (ab[1:] + ab[:-1]) * np.diff(rhox))])
    return dict(lt=np.log10(tau), T=t, lPg=np.log10(p))

def on(a, x, k):
    return np.interp(x, a['lt'], a[k])

def status(f):
    return dict(q.split('=', 1) for q in open(f).read().split()[2:] if '=' in q) if os.path.exists(f) else {}

ITRE = re.compile(r'^it +(\d+) max\|dT\| +([\d.eE+-]+) K.*?flux err ([\d.eE+-]+) \(all ([\d.eE+-]+)\).*?undamped +([\d.eE+-]+) K.*? (\d+)s .*?g_rad/g ([\d.eE+-]+)')
def history(f):
    rows, att, prev = [], 0, -1
    for l in (open(f) if os.path.exists(f) else []):
        m = ITRE.match(l)
        if not m: continue
        it = int(m.group(1))
        if it <= prev: att += 1
        prev = it
        rows.append((att, it, float(m.group(2)), float(m.group(5)), float(m.group(3)), float(m.group(4)), float(m.group(6)), float(m.group(7))))
    return rows

def write(path, cols, rows, fmts):
    with open(path, 'w') as f:
        f.write(' '.join(cols) + '\n')
        for r in rows: f.write(' '.join(fm.format(v) if np.isfinite(v) else 'nan' for fm, v in zip(fmts, r)) + '\n')

def comp(gl, ref, lo, hi):
    x = ref['lt']; m = (x >= lo - 1e-6) & (x <= hi + 1e-6); x = x[m]
    out = dict(lt=x, Tg=on(gl, x, 'T'), Tr=ref['T'][m])
    out['dT'] = out['Tg'] - out['Tr']
    for k in ('lPg', 'lPe', 'lrho'):
        out['d' + k] = on(gl, x, k) - ref[k][m] if k in ref else np.full(len(x), np.nan)
    return out

runs = []
for line in open(f'{R}/all_list.txt'):
    s, n, ref, args = line.rstrip('\n').split('|')
    a = args.split(); g = lambda k: a[a.index(k) + 1]
    zac = re.search(r'_z([+-][\d.]+)_a([+-][\d.]+)_c([+-][\d.]+)', ref)
    mh, am, cm = (float(v) for v in zac.groups()) if zac else (0.0, 0.0, 0.0)
    st = status(f'{R}/{s}/{n}.status'); h = history(f'{R}/{s}/{n}.log')
    r = dict(set=s, name=n, teff=float(g('--teff')), logg=float(g('--logg')), mh=mh, am=am, cm=cm,
             geometry='pp' if '--mass' in a and float(g('--mass')) == 0 else 'sph',
             converged=int(st.get('rc') == '0' and st.get('fin') == 'converged'),
             iterations=st.get('iters', ''), wall_s=st.get('wall', ''),
             s_per_iter_median=np.median([q[6] for q in h]) if h else np.nan,
             threads=st.get('threads', ''), max_grad_over_g=max(q[7] for q in h) if h else np.nan,
             final_flux_err=h[-1][4] if h else np.nan, final_flux_err_all=h[-1][5] if h else np.nan,
             node=st.get('node', ''), rc=st.get('rc', ''), fin=st.get('fin', ''), ref=ref, args=args,
             _mod=f'{R}/{s}/{n}.mod', _hist=h)
    r['_gl'] = readmod(r['_mod']) if st.get('rc') == '0' and os.path.exists(r['_mod']) else None
    r['_ref'] = (atlas(r['teff'], r['logg']) if s == 'atlas9' else readmod(ref)) if r['_gl'] is not None else None
    for k in ('rms_dT_m4_0', 'rms_dT_0_2', 'max_abs_dT_m4_0', 'median_dT_m4_0', 'dT_at_m5',
              'median_dlogPg_m4_0', 'median_dlogPe_m4_0', 'median_dlogrho_m4_0'): r[k] = np.nan
    if r['_gl'] is not None:
        c1, c2 = comp(r['_gl'], r['_ref'], -4, 0), comp(r['_gl'], r['_ref'], 0, 2)
        r.update(rms_dT_m4_0=np.sqrt(np.mean(c1['dT'] ** 2)), rms_dT_0_2=np.sqrt(np.mean(c2['dT'] ** 2)),
                 max_abs_dT_m4_0=np.abs(c1['dT']).max(), median_dT_m4_0=np.median(c1['dT']),
                 median_dlogPg_m4_0=np.median(c1['dlPg']), median_dlogPe_m4_0=np.median(c1['dlPe']),
                 median_dlogrho_m4_0=np.median(c1['dlrho']))
        if r['_ref']['lt'][0] <= -5 + 1e-6 and r['_gl']['lt'][0] <= -5 + 1e-6:
            r['dT_at_m5'] = on(r['_gl'], -5.0, 'T') - on(r['_ref'], -5.0, 'T')
    runs.append(r)

# 1. summary.csv
COLS = ['set', 'name', 'teff', 'logg', 'mh', 'am', 'cm', 'geometry', 'converged', 'iterations', 'wall_s', 's_per_iter_median',
        'threads', 'max_grad_over_g', 'rms_dT_m4_0', 'rms_dT_0_2', 'max_abs_dT_m4_0', 'median_dT_m4_0', 'dT_at_m5',
        'median_dlogPg_m4_0', 'median_dlogPe_m4_0', 'median_dlogrho_m4_0', 'final_flux_err', 'final_flux_err_all', 'rc', 'fin', 'node']
RND = dict(teff='{:.0f}', logg='{:.2f}', mh='{:.2f}', am='{:.2f}', cm='{:.2f}', s_per_iter_median='{:.1f}', max_grad_over_g='{:.3f}',
           rms_dT_m4_0='{:.1f}', rms_dT_0_2='{:.1f}', max_abs_dT_m4_0='{:.1f}', median_dT_m4_0='{:.1f}', dT_at_m5='{:.1f}',
           median_dlogPg_m4_0='{:.3f}', median_dlogPe_m4_0='{:.3f}', median_dlogrho_m4_0='{:.3f}',
           final_flux_err='{:.2e}', final_flux_err_all='{:.2e}')
fmt = lambda k, v: ('nan' if not np.isfinite(v) else RND[k].format(v)) if k in RND and isinstance(v, float) else v
with open(f'{O}/summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(COLS)
    for r in runs: w.writerow([fmt(k, r[k]) for k in COLS])

safe = lambda n: n.replace('+', 'p').replace('-', 'm').replace('.', 'd')   # file-name-safe for LaTeX
short = lambda r: safe(f"t{r['teff']:.0f}_g{r['logg']:+.1f}_z{r['mh']:+.2f}_a{r['am']:+.2f}_c{r['cm']:+.2f}")   # e.g. t3500_gp1d0_zp0d00_ap0d00_cp0d00
P = ['{:.3f}', '{:.1f}', '{:.1f}', '{:.1f}', '{:.3f}', '{:.3f}', '{:.3f}']
# 2. profiles vs MARCS
for r in runs:
    if r['_gl'] is None: continue
    if r['set'] == 'validation' or (r['set'] == 'geometry' and r['geometry'] == 'sph'):
        c = comp(r['_gl'], r['_ref'], -5, 2)
        write(f"{O}/prof_{short(r)}.dat", ['logtau', 'T_gl', 'T_ref', 'dT', 'dlogPg', 'dlogPe', 'dlogrho'],
              zip(c['lt'], c['Tg'], c['Tr'], c['dT'], c['dlPg'], c['dlPe'], c['dlrho']), P)
# 3. ATLAS9
    if r['set'] == 'atlas9':
        c = comp(r['_gl'], r['_ref'], -99, 99)
        write(f"{O}/atlas_{r['teff']:.0f}_{r['logg']:.1f}.dat", ['logtau', 'T_gl', 'T_atlas', 'dT', 'dlogPg'],
              zip(c['lt'], c['Tg'], c['Tr'], c['dT'], c['dlPg']), P)
by = {(r['set'], r['name']): r for r in runs}
base = {r['name'][4:]: r for r in runs if r['set'] == 'geometry' and r['name'].startswith('sph_')}
# 4. geometry pairs, on the GL output grid
for b, sp in base.items():
    pp = by.get(('geometry', 'pp_' + b))
    if sp['_gl'] is None or pp is None or pp['_gl'] is None: continue
    x = sp['_gl']['lt']
    write(f'{O}/geom_{short(sp)}.dat', ['logtau', 'T_sph', 'T_pp', 'dT', 'dlogPg'],
          zip(x, sp['_gl']['T'], on(pp['_gl'], x, 'T'), sp['_gl']['T'] - on(pp['_gl'], x, 'T'), sp['_gl']['lPg'] - on(pp['_gl'], x, 'lPg')), P)
# 5. resolution, each minus the default (spherical geometry) run of the same model
rs = []
for b, sp in base.items():
    v = {k: by.get(('resolution', f'{k}_{b}')) for k in ('deep0.025', 'wsub2', 'wsub4')}
    if sp['_gl'] is None: continue
    x = sp['_gl']['lt']; d = {}
    for k, q in v.items():
        d[k] = on(q['_gl'], x, 'T') - sp['_gl']['T'] if q and q['_gl'] is not None else np.full(len(x), np.nan)
        d[k + 'k'] = on(q['_gl'], 0.0, 'lkR') - on(sp['_gl'], 0.0, 'lkR') if q and q['_gl'] is not None else np.nan
    write(f'{O}/res_{short(sp)}.dat', ['logtau', 'dT_deep025', 'dT_sub2', 'dT_sub4'], zip(x, d['deep0.025'], d['wsub2'], d['wsub4']), P)
    mx = lambda a: np.nanmax(np.abs(a)) if np.isfinite(a).any() else np.nan
    cv = lambda k: v[k]['converged'] if v[k] else 0
    rs.append((short(sp), mx(d['deep0.025']), mx(d['wsub2']), mx(d['wsub4']), d['wsub2k'], d['wsub4k'], sp['converged'], cv('deep0.025'), cv('wsub2'), cv('wsub4')))
write(f'{O}/res_summary.dat', ['name', 'max_abs_dT_deep025', 'max_abs_dT_sub2', 'max_abs_dT_sub4', 'dlogkR_tau1_sub2', 'dlogkR_tau1_sub4',
                               'conv_default', 'conv_deep025', 'conv_sub2', 'conv_sub4'],
      [(0,) + t[1:] for t in rs], ['{}', '{:.1f}', '{:.1f}', '{:.1f}', '{:.4f}', '{:.4f}', '{:d}', '{:d}', '{:d}', '{:d}'])
# write names (strings) into res_summary.dat
L = open(f'{O}/res_summary.dat').read().splitlines()
open(f'{O}/res_summary.dat', 'w').write('\n'.join([L[0]] + [t[0] + l[l.index(' '):] for t, l in zip(rs, L[1:])]) + '\n')
# 6. iteration histories
want = [r for r in runs if (r['set'] == 'geometry' and r['geometry'] == 'sph') or r['set'] == 'carbon']
val = [r for r in runs if r['set'] == 'validation']
for T, G in ((2800, 0.5), (3000, 0.5), (3200, 1.0)):
    want.append(min(val, key=lambda r: (abs(r['teff'] - T) / 100 + abs(r['logg'] - G) / 0.5 + abs(r['mh']) + abs(r['am']) + abs(r['cm']))))
for r in want:
    write(f"{O}/hist_{r['set']}_{r['geometry']}_{short(r)}.dat", ['iter', 'max_dT', 'undamped_dT', 'flux_err', 'flux_err_all', 'seconds', 'g_rad_over_g', 'attempt'],
          [(q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[0]) for q in r['_hist']],
          ['{:d}', '{:.2f}', '{:.2f}', '{:.3e}', '{:.3e}', '{:.0f}', '{:.3f}', '{:d}'])
# 7. timing
with open(f'{O}/timing.dat', 'w') as f:
    f.write('set run threads s_per_iter_median iterations wall_s node cpu\n')
    for r in runs:
        f.write(f"{r['set']} {r['geometry']}_{short(r)} {r['threads'] or 'nan'} {fmt('s_per_iter_median', r['s_per_iter_median'])} "
                f"{r['iterations'] or 'nan'} {r['wall_s'] or 'nan'} {r['node'] or 'nan'} {CPU.get(r['node'], 'nan')}\n")
# console summary
for s in dict.fromkeys(r['set'] for r in runs):
    X = [r for r in runs if r['set'] == s]; c = [r for r in X if r['converged']]
    rm = [r['rms_dT_m4_0'] for r in c if np.isfinite(r['rms_dT_m4_0'])]
    print(f'{s:11s} n={len(X):3d} finished={sum(r["rc"] != "" for r in X):3d} converged={len(c):3d} '
          f'rms(-4..0) median {np.median(rm) if rm else np.nan:.1f} max {max(rm) if rm else np.nan:.1f} K '
          f'core-h {sum(float(r["wall_s"] or 0) * float(r["threads"] or 8) for r in X) / 3600:.1f}')
c = [r for r in val if r['converged']]
for lab, lo, hi in (('<=3300', 0, 3300), ('3400-3700', 3400, 3700), ('3800-4500', 3800, 4500), ('>=4750', 4750, 1e9)):
    q = [r['rms_dT_m4_0'] for r in c if lo <= r['teff'] <= hi]
    print(f'  validation Teff {lab:9s} n={len(q):3d} rms median {np.median(q) if q else np.nan:.1f} max {max(q) if q else np.nan:.1f} K')
if c: print('  validation median dlogPg(-4..0) %.3f  median dT(-4..0) %.1f K' % (np.median([r['median_dlogPg_m4_0'] for r in c]), np.median([r['median_dT_m4_0'] for r in c])))
for r in runs:
    if r['rc'] and not r['converged']:
        h = r['_hist']; print(f"  FAIL {r['set']} {r['name']} rc={r['rc']} fin={r['fin']} iters={r['iterations']} "
                              f"last max_dT={h[-1][2] if h else 'nan'} undamped={h[-1][3] if h else 'nan'} flux_err={h[-1][4] if h else 'nan'}")
