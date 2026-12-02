"""Total LTE opacity on the opacity-sampling grid: continuum plus lines.

Line cross sections come from per-species tables (see ``linetables``) and
are weighted with the species number densities from the chemical
equilibrium, so the abundance mixture is free.
"""

from pathlib import Path
import math

import numpy as np
from numba import njit, prange

from ..lte_chemistry import Thermochemistry
from .continuum import Continuum

H_PLANCK = 6.62607015e-27
C_LIGHT = 2.99792458e10
K_B = 1.380649e-16
HC_K_ANGSTROM = 1.438776877e8


def planck_lambda(wavelength_angstrom, temperature):
    """B_λ in erg s⁻¹ cm⁻² sr⁻¹ Å⁻¹ and ∂B_λ/∂T."""
    lam = wavelength_angstrom * 1e-8
    x = HC_K_ANGSTROM / (wavelength_angstrom * temperature)
    ex = np.exp(np.minimum(x, 700.0))
    b = 2 * H_PLANCK * C_LIGHT**2 / lam**5 / np.expm1(np.minimum(x, 700.0)) * 1e-8
    db = b * x / temperature * ex / np.expm1(np.minimum(x, 700.0))
    return b, db


@njit(cache=True, parallel=True)
def _line_sum(offsets, idx_offsets, indices, values, n_t, n_p, theta_grid, logp_grid, species_np,
              thetas, logps, weights, n_lambda):
    """κ_line(layer, λ) = Σ_s w_s σ_s(θ, log P) over sparse species tables.

    values for species s occupy values[offsets[s]: offsets[s+1]] arranged as
    (n_t, np_s, nnz_s) flattened; indices hold the λ indices of the nnz points.
    """
    n_layers = thetas.shape[0]
    n_species = species_np.shape[0]
    out = np.zeros((n_layers, n_lambda))
    for layer in prange(n_layers):
        th = thetas[layer]
        lp = logps[layer]
        # temperature bracket (theta_grid ascending)
        it = 0
        while it < n_t - 2 and theta_grid[it + 1] < th:
            it += 1
        ft = (th - theta_grid[it]) / (theta_grid[it + 1] - theta_grid[it])
        ft = min(max(ft, 0.0), 1.0)
        for s in range(n_species):
            w = weights[layer, s]
            if w <= 0.0:
                continue
            npp = species_np[s]
            start = offsets[s]
            nnz = (offsets[s + 1] - start) // (n_t * npp)
            istart = idx_offsets[s]
            if npp == 1:
                ip = 0
                fp = 0.0
            else:
                ip = 0
                while ip < npp - 2 and logp_grid[ip + 1] < lp:
                    ip += 1
                fp = (lp - logp_grid[ip]) / (logp_grid[ip + 1] - logp_grid[ip])
                fp = min(max(fp, 0.0), 1.0)
            b00 = start + (it * npp + ip) * nnz
            b10 = start + ((it + 1) * npp + ip) * nnz
            w00 = (1 - ft) * (1 - fp)
            w10 = ft * (1 - fp)
            if npp > 1:
                b01 = b00 + nnz
                b11 = b10 + nnz
                w01 = (1 - ft) * fp
                w11 = ft * fp
            for j in range(nnz):
                v = w00 * values[b00 + j] + w10 * values[b10 + j]
                if npp > 1:
                    v += w01 * values[b01 + j] + w11 * values[b11 + j]
                if v > -36.0:
                    out[layer, indices[istart + j]] += w * math.exp(2.302585092994046 * v)
    return out


class LineTables:
    """Sparse in-memory store of the per-species line tables."""

    def __init__(self, directory, species=None, floor_margin=0.0):
        directory = Path(directory)
        files = sorted(directory.glob("*.npz"))
        names, offsets, idx_chunks, val_chunks, nps = [], [0], [], [], []
        grid = theta = logp_atom = None
        for path in files:
            name = path.stem
            if species is not None and name not in species:
                continue
            data = np.load(path)
            table = data["log_sigma"].astype(np.float32)  # (nT, nP, nλ)
            if grid is None:
                grid = data["grid"]
                theta = 5040.0 / data["temps"]
            nonzero = np.flatnonzero((table > -37).any(axis=(0, 1)))
            if len(nonzero) == 0:
                continue
            if table.shape[1] > 1:
                logp_atom = data["log_p"]
            names.append(name)
            nps.append(table.shape[1])
            idx_chunks.append(nonzero.astype(np.int64))
            vals = table[:, :, nonzero]
            vals = np.where(vals > -37, vals, -60.0).astype(np.float32)
            val_chunks.append(vals.ravel())
            offsets.append(offsets[-1] + vals.size)
        order = np.argsort(theta)
        if not np.all(order == np.arange(len(theta))):
            # Tables are stored with T increasing (θ decreasing); reverse θ axis.
            pass
        self.names = names
        self.wavelengths = grid
        self.theta_grid_desc = theta  # as stored (θ decreasing with index)
        self.species_np = np.array(nps, dtype=np.int64)
        self.offsets = np.array(offsets, dtype=np.int64)
        self.indices = np.concatenate(idx_chunks)
        self.idx_offsets = np.concatenate([[0], np.cumsum([len(c) for c in idx_chunks])]).astype(np.int64)
        self.values = np.concatenate(val_chunks)
        self.logp_grid = logp_atom if logp_atom is not None else np.array([0.0, 1.0])
        self.n_t = len(theta)
        # The numba kernel expects ascending θ: reverse the temperature axis.
        if theta[0] > theta[-1]:
            self._reverse_t()
            self.theta_grid = theta[::-1].copy()
        else:
            self.theta_grid = theta.copy()

    def _reverse_t(self):
        vals = []
        for s in range(len(self.names)):
            a = self.values[self.offsets[s]:self.offsets[s + 1]]
            npp = self.species_np[s]
            nnz = a.size // (self.n_t * npp)
            vals.append(a.reshape(self.n_t, npp, nnz)[::-1].ravel())
        self.values = np.concatenate(vals).astype(np.float32)

    def subset(self, keep):
        """Copy restricted to the wavelength indices ``keep`` (sorted)."""
        import copy
        keep = np.asarray(keep, dtype=np.int64)
        remap = np.full(len(self.wavelengths), -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        new = copy.copy(self)
        offsets, idx_offsets, idx_chunks, val_chunks = [0], [0], [], []
        for s in range(len(self.names)):
            idx = self.indices[self.idx_offsets[s]:self.idx_offsets[s + 1]]
            npp = self.species_np[s]
            vals = self.values[self.offsets[s]:self.offsets[s + 1]].reshape(self.n_t, npp, len(idx))
            sel = remap[idx] >= 0
            idx_chunks.append(remap[idx[sel]])
            v = vals[:, :, sel].ravel()
            val_chunks.append(v)
            offsets.append(offsets[-1] + v.size)
            idx_offsets.append(idx_offsets[-1] + sel.sum())
        new.indices = np.concatenate(idx_chunks).astype(np.int64)
        new.values = np.concatenate(val_chunks).astype(np.float32)
        new.offsets = np.array(offsets, dtype=np.int64)
        new.idx_offsets = np.array(idx_offsets, dtype=np.int64)
        new.wavelengths = self.wavelengths[keep]
        return new

    def opacity(self, temperatures, log_pressures, weights):
        """Line opacity (n_layers, nλ) for weights n_s/ρ (n_layers, n_species)."""
        return _line_sum(self.offsets, self.idx_offsets, self.indices, self.values, self.n_t, len(self.logp_grid),
                         self.theta_grid, self.logp_grid, self.species_np,
                         5040.0 / np.asarray(temperatures, float), np.asarray(log_pressures, float),
                         np.ascontiguousarray(weights, dtype=float), len(self.wavelengths))


class Opacity:
    """Continuum + line opacity for a given abundance mixture."""

    def __init__(self, tables_dir, abundances, chemistry=None, species=None, lines=None):
        self.chemistry = chemistry or Thermochemistry(extend_to=20000.0)
        self.lines = lines if lines is not None else LineTables(tables_dir, species)
        self.wavelengths = self.lines.wavelengths
        self.continuum = Continuum(self.wavelengths)
        self.abundances = dict(abundances)
        self.weights = np.gradient(self.wavelengths)  # trapezoid in λ

    def subset(self, stride):
        """A cheaper Opacity on every ``stride``-th sampling point (same mixture)."""
        keep = np.arange(0, len(self.wavelengths), stride)
        new = Opacity(None, self.abundances, self.chemistry, lines=self.lines.subset(keep))
        new.line_scale = getattr(self, "line_scale", 1.0)
        new.species_scale = dict(getattr(self, "species_scale", {}))
        return new

    def gas(self, temperature, pressure, initial=None):
        t = min(max(temperature, self.chemistry.temperatures[0]), self.chemistry.temperatures[-1])
        # Warm start from the last solution at nearly the same temperature
        # (the hydrostatic sweeps revisit each layer at slightly different P).
        cache = self.__dict__.setdefault("_gas_cache", {})
        key = round(t / 5.0)
        if initial is None:
            initial = cache.get(key)
        state = self.chemistry.solve(float(t), float(pressure), self.abundances, initial=initial)
        if len(cache) > 4096:
            cache.clear()
        cache[key] = state
        return state

    def evaluate(self, temperatures, pressures, gases=None):
        """Return dict with absorption, scattering (n, nλ) per gram and gas states."""
        temperatures = np.asarray(temperatures, float)
        pressures = np.asarray(pressures, float)
        n = len(temperatures)
        if gases is None:
            gases = [self.gas(t, p) for t, p in zip(temperatures, pressures)]
        nl = len(self.wavelengths)
        absorption = np.empty((n, nl))
        scattering = np.empty((n, nl))
        weights = np.zeros((n, len(self.lines.names)))
        for k, (t, gas) in enumerate(zip(temperatures, gases)):
            a, s = self.continuum.opacity(t, gas.electron_density, gas.mass_density,
                                          gas.number_densities, gas.partition_functions)
            absorption[k] = a
            scattering[k] = s
            nd = gas.number_densities
            for i, name in enumerate(self.lines.names):
                weights[k, i] = nd.get(name, 0.0) / gas.mass_density
        scale = getattr(self, "species_scale", None)
        if scale:   # diagnostic: scale the line opacity of individual species
            for i, name in enumerate(self.lines.names):
                if name in scale:
                    weights[:, i] *= scale[name]
        absorption += getattr(self, "line_scale", 1.0) * self.lines.opacity(
            temperatures, np.log10(pressures), weights)
        return {"absorption": absorption, "scattering": scattering, "gases": gases,
                "density": np.array([g.mass_density for g in gases]),
                "electron_density": np.array([g.electron_density for g in gases])}

    def rosseland(self, temperatures, absorption, scattering):
        """Rosseland mean of absorption + scattering (cm²/g)."""
        out = np.empty(len(temperatures))
        w = self.weights
        for k, t in enumerate(temperatures):
            _, db = planck_lambda(self.wavelengths, t)
            out[k] = np.sum(w * db) / np.sum(w * db / (absorption[k] + scattering[k]))
        return out
