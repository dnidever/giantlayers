"""D. GL continuum vs Turbospectrum babsma (v20.1, MRXF opac file) at MARCS 4500/2.0 and 3500/1.0 solar.
babsma writes absorption X and scattering S per layer as ratios to STNDOP (its 5000 A standard opacity);
X*STNDOP is compared with Continuum.opacity (cm^2/g). babsma wavelengths are air (vacuum above 2000 A
converted with the IAU/Morton formula), so the GL grid is the vacuum equivalent of each babsma point.
GL is evaluated at babsma's own T and Pg for the layer (chem.solve(T, Pg, MARCS abundances)).
Usage: python cont_babsma.py out.dat model1.mod model1.opac [model2.mod model2.opac ...]"""
import re, sys, numpy as np
from giantlayers.lte_chemistry import Thermochemistry
from giantlayers.marcs_writer import read_document
from giantlayers.atmos.continuum import Continuum

def air_to_vac(a):
    a = np.asarray(a, float); s2 = (1e4 / a) ** 2
    n = 1 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s2) + 0.0001599740894897 / (38.92568793293 - s2)
    return np.where(a >= 2000, a * n, a)

def read_opac(f):
    tok = open(f).read().split(); nd = int(tok[1]); nl = int(tok[3]); i = 4
    lam = np.array(tok[i:i + nl], float); i += nl; L = []
    for _ in range(nd):
        h = np.array(tok[i:i + 8], float); i += 8
        xs = np.array(tok[i:i + 2 * nl], float).reshape(nl, 2); i += 2 * nl
        L.append((h, xs[:, 0] * h[7], xs[:, 1] * h[7]))
    return lam, L

chem = Thermochemistry(extend_to=20000.0)
out = open(sys.argv[1], 'w'); out.write('model k logtau lambda_air lambda_vac abs_ratio scat_ratio\n')
for mod, opac in zip(sys.argv[2::2], sys.argv[3::2]):
    t = open(mod).read().splitlines(True); t[12:] = [re.sub(r'(?<=\d)-(?=\d)', ' -', y) for y in t[12:]]
    open('_tmp.mod', 'w').writelines(t); m = read_document('_tmp.mod')
    ab = {e: m.abundances[a['atomic_number'] - 1] for e, a in chem.atoms.items()}
    lam, L = read_opac(opac); vac = air_to_vac(lam); cont = Continuum(vac)
    name = re.search(r's(\d+)_g\+?([\d.]+)', mod).group(0)
    for k in (0, 10, 20, 30, 40, 50, 55):
        h, xa, xs = L[k]; T, Pg = h[2], h[4]
        g = chem.solve(float(T), float(Pg), ab)
        a, s = cont.opacity(T, g.electron_density, g.mass_density, g.number_densities, g.partition_functions)
        ra, rs = a / xa, np.where(xs > 0, s / np.where(xs > 0, xs, 1), np.nan)
        for j in range(len(lam)):
            out.write(f'{name} {k} {np.log10(h[1]):.3f} {lam[j]:.2f} {vac[j]:.2f} {ra[j]:.4f} {rs[j]:.4f}\n')
        sel = (lam > 3000) & (lam < 25000)
        print(f'{name} k={k:2d} logtau {np.log10(h[1]):6.2f} T {T:7.1f}  abs ratio median {np.median(ra[sel]):.3f} '
              f'p5-p95 {np.percentile(ra[sel],5):.3f}-{np.percentile(ra[sel],95):.3f}  scat median {np.nanmedian(rs[sel]):.3f}  '
              f'rho GL/TS {g.mass_density / h[5]:.3f}')
