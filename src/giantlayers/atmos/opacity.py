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
from .timing import phase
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



@njit(cache=True)
def _planck_consts(wavelength_angstrom):
    nl = wavelength_angstrom.shape[0]
    c = np.empty(nl)
    x1 = np.empty(nl)
    for m in range(nl):
        lam = wavelength_angstrom[m] * 1e-8
        c[m] = 2 * H_PLANCK * C_LIGHT**2 / (lam * lam * lam * lam * lam) * 1e-8
        x1[m] = HC_K_ANGSTROM / wavelength_angstrom[m]
    return c, x1


@njit(cache=True, parallel=True)
def planck_layers(wavelength_angstrom, temperatures):
    """B_λ and ∂B_λ/∂T (n_layers, nλ) for many temperatures (as planck_lambda)."""
    n = temperatures.shape[0]
    nl = wavelength_angstrom.shape[0]
    c, x1 = _planck_consts(wavelength_angstrom)
    B = np.empty((n, nl))
    dB = np.empty((n, nl))
    for k in prange(n):
        t = temperatures[k]
        it = 1.0 / t
        for m in range(nl):
            x = min(x1[m] * it, 700.0)
            em1 = math.expm1(x)
            b = c[m] / em1
            B[k, m] = b
            dB[k, m] = b * x * it * (em1 + 1.0) / em1
    return B, dB


@njit(cache=True, parallel=True)
def _rosseland(wavelength_angstrom, weights, temperatures, absorption, scattering):
    n = temperatures.shape[0]
    nl = wavelength_angstrom.shape[0]
    c, x1 = _planck_consts(wavelength_angstrom)
    out = np.empty(n)
    for k in prange(n):
        t = temperatures[k]
        it = 1.0 / t
        num = 0.0
        den = 0.0
        for m in range(nl):
            x = min(x1[m] * it, 700.0)
            em1 = math.expm1(x)
            wdb = weights[m] * (c[m] / em1 * x * it * (em1 + 1.0) / em1)
            num += wdb
            den += wdb / (absorption[k, m] + scattering[k, m])
        out[k] = num / den
    return out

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


_LINE_BLOCK = 128   # wavelengths per cache block in _line_sum_blocked


@njit(cache=True, parallel=True)
def _line_sum_blocked(offsets, idx_offsets, indices, values, block_ptr, n_t, n_p, theta_grid,
                      logp_grid, species_np, thetas, logps, weights, n_lambda):
    """Same result as ``_line_sum``, computed block by block in wavelength.

    ``block_ptr[s, b]`` is the first sparse entry of species s at or beyond
    wavelength block b.  Each block is done for all layers before the next,
    so the table rows of a block are read from memory once rather than once
    per layer."""
    n_layers = thetas.shape[0]
    n_species = species_np.shape[0]
    nblock = block_ptr.shape[1] - 1
    out = np.zeros((n_layers, n_lambda))
    its = np.zeros(n_layers, np.int64)
    fts = np.zeros(n_layers)
    ips = np.zeros(n_layers, np.int64)
    fps = np.zeros(n_layers)
    for layer in range(n_layers):
        th = thetas[layer]
        lp = logps[layer]
        it = 0
        while it < n_t - 2 and theta_grid[it + 1] < th:
            it += 1
        ft = (th - theta_grid[it]) / (theta_grid[it + 1] - theta_grid[it])
        its[layer] = it
        fts[layer] = min(max(ft, 0.0), 1.0)
        ip = 0
        while ip < n_p - 2 and logp_grid[ip + 1] < lp:
            ip += 1
        fp = (lp - logp_grid[ip]) / (logp_grid[ip + 1] - logp_grid[ip])
        ips[layer] = ip
        fps[layer] = min(max(fp, 0.0), 1.0)
    for blk in prange(nblock):
        for layer in range(n_layers):
            it = its[layer]
            ft = fts[layer]
            row = out[layer]
            for s in range(n_species):
                w = weights[layer, s]
                if w <= 0.0:
                    continue
                j0 = block_ptr[s, blk]
                j1 = block_ptr[s, blk + 1]
                if j1 <= j0:
                    continue
                npp = species_np[s]
                start = offsets[s]
                nnz = (offsets[s + 1] - start) // (n_t * npp)
                istart = idx_offsets[s]
                if npp == 1:
                    ip = 0
                    fp = 0.0
                else:
                    ip = ips[layer]
                    fp = fps[layer]
                b00 = start + (it * npp + ip) * nnz
                b10 = start + ((it + 1) * npp + ip) * nnz
                w00 = (1 - ft) * (1 - fp)
                w10 = ft * (1 - fp)
                if npp > 1:
                    b01 = b00 + nnz
                    b11 = b10 + nnz
                    w01 = (1 - ft) * fp
                    w11 = ft * fp
                    for j in range(j0, j1):
                        v = w00 * values[b00 + j] + w10 * values[b10 + j]
                        v += w01 * values[b01 + j] + w11 * values[b11 + j]
                        if v > -36.0:
                            row[indices[istart + j]] += w * math.exp(2.302585092994046 * v)
                else:
                    for j in range(j0, j1):
                        v = w00 * values[b00 + j] + w10 * values[b10 + j]
                        if v > -36.0:
                            row[indices[istart + j]] += w * math.exp(2.302585092994046 * v)
    return out


def _block_pointers(indices, idx_offsets, n_lambda, block=_LINE_BLOCK):
    """First sparse entry of each species at or beyond each wavelength block."""
    edges = np.arange(0, n_lambda + block, block)
    edges[-1] = max(edges[-1], n_lambda)
    n_species = len(idx_offsets) - 1
    ptr = np.empty((n_species, len(edges)), dtype=np.int64)
    for s in range(n_species):
        idx = indices[idx_offsets[s]:idx_offsets[s + 1]]
        ptr[s] = np.searchsorted(idx, edges)
    return ptr


class LineTables:
    """Sparse in-memory store of the per-species line tables."""

    _CACHE_FIELDS = ("wavelengths", "theta_grid_desc", "theta_grid", "species_np", "offsets",
                     "indices", "idx_offsets", "values", "logp_grid")
    _CACHE_VERSION = 1

    def __init__(self, directory, species=None, floor_margin=0.0, cache=None):
        directory = Path(directory)
        files = sorted(directory.glob("*.npz"))
        if cache is not None:
            signature = self._signature(files, species)
            if self._load_cache(Path(cache), signature):
                return
        self._build(files, species)
        if cache is not None:
            self._save_cache(Path(cache), signature)

    # ------------------------------------------------------------- cache
    @classmethod
    def _signature(cls, files, species):
        """Identifies the table set: file names, sizes and modification times."""
        stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        return {"version": cls._CACHE_VERSION, "files": stats,
                "species": sorted(species) if species is not None else None}

    def _load_cache(self, cache, signature):
        import json
        meta = cache / "meta.json"
        try:
            info = json.loads(meta.read_text())
        except (OSError, ValueError):
            return False
        if info.get("signature") != json.loads(json.dumps(signature)):
            return False
        try:
            for name in self._CACHE_FIELDS:
                # memory-mapped and read-only: processes on one node share the pages
                setattr(self, name, np.asarray(np.load(cache / f"{name}.npy", mmap_mode="r")))
        except (OSError, ValueError):
            return False
        self.names = list(info["names"])
        self.n_t = int(info["n_t"])
        return True

    def _save_cache(self, cache, signature):
        """Write the prepared arrays (best effort; a failed write only skips the cache)."""
        import json
        import os
        import tempfile
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=cache.name + ".tmp", dir=cache.parent))
            for name in self._CACHE_FIELDS:
                np.save(tmp / f"{name}.npy", np.ascontiguousarray(getattr(self, name)))
            (tmp / "meta.json").write_text(json.dumps({"signature": signature, "names": self.names,
                                                       "n_t": self.n_t}))
            if cache.exists():
                import shutil
                shutil.rmtree(cache, ignore_errors=True)
            os.replace(tmp, cache)
        except OSError:
            pass

    def _build(self, files, species):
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
        new.__dict__.pop("_block_ptr", None)
        new.__dict__.pop("_gpu_state", None)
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
        temperatures = np.atleast_1d(np.asarray(temperatures, float))
        gpu = self.__dict__.get("gpu")
        if gpu is not None and gpu.worth(len(temperatures), len(self.wavelengths)):
            return gpu.lines(self, temperatures, np.atleast_1d(np.asarray(log_pressures, float)),
                             np.ascontiguousarray(weights, dtype=float))
        if len(temperatures) > 1:
            ptr = self.__dict__.get("_block_ptr")
            if ptr is None or ptr.shape[0] != len(self.species_np):
                ptr = self._block_ptr = _block_pointers(self.indices, self.idx_offsets,
                                                        len(self.wavelengths))
            return _line_sum_blocked(self.offsets, self.idx_offsets, self.indices, self.values,
                                     ptr, self.n_t, len(self.logp_grid), self.theta_grid,
                                     self.logp_grid, self.species_np, 5040.0 / temperatures,
                                     np.atleast_1d(np.asarray(log_pressures, float)),
                                     np.ascontiguousarray(weights, dtype=float),
                                     len(self.wavelengths))
        return _line_sum(self.offsets, self.idx_offsets, self.indices, self.values, self.n_t, len(self.logp_grid),
                         self.theta_grid, self.logp_grid, self.species_np,
                         5040.0 / np.asarray(temperatures, float), np.asarray(log_pressures, float),
                         np.ascontiguousarray(weights, dtype=float), len(self.wavelengths))


class Opacity:
    """Continuum + line opacity for a given abundance mixture."""

    def __init__(self, tables_dir, abundances, chemistry=None, species=None, lines=None,
                 table_cache=None):
        self.chemistry = chemistry or Thermochemistry(extend_to=20000.0)
        self.lines = lines if lines is not None else LineTables(tables_dir, species,
                                                                cache=table_cache)
        self.wavelengths = self.lines.wavelengths
        self.continuum = Continuum(self.wavelengths)
        self.abundances = dict(abundances)
        self.weights = np.gradient(self.wavelengths)  # trapezoid in λ

    def use_gpu(self, backend):
        """Evaluate the line and continuum sums with ``backend`` (gpu.Backend), or None for CPU."""
        for obj in (self, self.lines, self.continuum):
            if backend is None:
                obj.__dict__.pop("gpu", None)
            else:
                obj.gpu = backend
        for sub in self.__dict__.get("_subsets", {}).values():
            sub.use_gpu(backend)

    def subset(self, stride):
        """A cheaper Opacity on every ``stride``-th sampling point (same mixture)."""
        # The subset tables are kept: continuation and retry solves with the
        # same Opacity would otherwise rebuild them for every Atmosphere.
        key = (stride, getattr(self, "line_scale", 1.0),
               tuple(sorted(getattr(self, "species_scale", {}).items())))
        cache = self.__dict__.setdefault("_subsets", {})
        new = cache.get(key)
        if new is not None:
            # start the chemistry warm-start cache afresh, as a new subset would
            new.__dict__.pop("_gas_cache", None)
            return new
        keep = np.arange(0, len(self.wavelengths), stride)
        new = Opacity(None, self.abundances, self.chemistry, lines=self.lines.subset(keep))
        new.line_scale = getattr(self, "line_scale", 1.0)
        new.species_scale = dict(getattr(self, "species_scale", {}))
        new.use_gpu(self.__dict__.get("gpu"))
        cache[key] = new
        return new

    def gas(self, temperature, pressure, initial=None):
        t = min(max(temperature, self.chemistry.temperatures[0]), self.chemistry.temperatures[-1])
        # Warm start from the last solution at nearly the same temperature
        # (the hydrostatic sweeps revisit each layer at slightly different P).
        cache = self.__dict__.setdefault("_gas_cache", {})
        key = round(t / 5.0)
        if initial is None:
            initial = cache.get(key)
        with phase("chemistry"):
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
        with phase("continuum"):
            absorption, scattering = self.continuum.opacity_layers(temperatures, gases)
        weights = np.zeros((n, len(self.lines.names)))
        for k, gas in enumerate(gases):
            nd = gas.number_densities
            for i, name in enumerate(self.lines.names):
                weights[k, i] = nd.get(name, 0.0) / gas.mass_density
        scale = getattr(self, "species_scale", None)
        if scale:   # diagnostic: scale the line opacity of individual species
            for i, name in enumerate(self.lines.names):
                if name in scale:
                    weights[:, i] *= scale[name]
        with phase("lines"):
            absorption += getattr(self, "line_scale", 1.0) * self.lines.opacity(
                temperatures, np.log10(pressures), weights)
        return {"absorption": absorption, "scattering": scattering, "gases": gases,
                "density": np.array([g.mass_density for g in gases]),
                "electron_density": np.array([g.electron_density for g in gases])}

    def rosseland(self, temperatures, absorption, scattering):
        """Rosseland mean of absorption + scattering (cm²/g)."""
        return _rosseland(self.wavelengths, self.weights,
                          np.atleast_1d(np.asarray(temperatures, dtype=np.float64)),
                          np.ascontiguousarray(absorption, dtype=np.float64),
                          np.ascontiguousarray(scattering, dtype=np.float64))
