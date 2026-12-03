"""Compiled Newton solver for ``lte_chemistry`` (used when numba is installed).

The mass-action network is flattened into arrays by
``Thermochemistry._flat_terms``; this module repeats exactly the residuals,
Jacobian, damped Newton step and pivoted elimination of the pure-Python
solver in ``lte_chemistry``.
"""

import math

import numpy as np
from numba import njit

OK, STALLED, NOT_CONVERGED, SINGULAR = 0, 1, 2, 3


@njit(cache=True)
def _system(x, sp_c, pw_start, pw_idx, pw_val, et_start, et_k, et_m, pos_k, pos_m, neg_k, neg_m,
            ao_ratio, ao_saha, log_ratios, log_particles, e_index, pops, ao_n, ao_c, res, jac):
    size = x.shape[0]
    ns = sp_c.shape[0]
    for j in range(ns):
        s = sp_c[j]
        for t in range(pw_start[j], pw_start[j + 1]):
            s += x[pw_idx[t]] * pw_val[t]
        pops[j] = math.exp(s)
    atomic_number = 0.0
    net_positive = 0.0
    positive_derivative = 0.0
    nuclei = math.exp(x[size - 1])
    xe = x[e_index]
    for a in range(ao_ratio.shape[0]):
        dens = nuclei * ao_ratio[a]
        odds = math.exp(-abs(ao_saha[a] - xe))
        minority = odds / (1 + odds)
        majority = 1 / (1 + odds)
        if ao_saha[a] > xe:
            ao_n[a] = dens * minority
            ao_c[a] = dens * majority
        else:
            ao_n[a] = dens * majority
            ao_c[a] = dens * minority
        atomic_number += dens
        net_positive += ao_c[a]
        positive_derivative -= dens * minority * majority
    deriv = np.zeros(size)
    nel = log_ratios.shape[0]
    # element conservation rows
    for r in range(nel):
        for i in range(size):
            deriv[i] = 0.0
        amount = 0.0
        for t in range(et_start[r], et_start[r + 1]):
            j = et_k[t]
            contrib = et_m[t] * pops[j]
            amount += contrib
            for u in range(pw_start[j], pw_start[j + 1]):
                deriv[pw_idx[u]] += pw_val[u] * contrib
        res[r] = math.log(amount) - log_ratios[r] - x[size - 1]
        for i in range(size):
            jac[r, i] = deriv[i] / amount
        jac[r, size - 1] = -1.0
    # charge row: log(positive) - log(negative)
    for i in range(size):
        deriv[i] = 0.0
    deriv[e_index] = positive_derivative
    deriv[size - 1] = net_positive
    amount = net_positive
    for t in range(pos_k.shape[0]):
        j = pos_k[t]
        contrib = pos_m[t] * pops[j]
        amount += contrib
        for u in range(pw_start[j], pw_start[j + 1]):
            deriv[pw_idx[u]] += pw_val[u] * contrib
    pos_amount = amount
    pos_row = deriv / pos_amount
    for i in range(size):
        deriv[i] = 0.0
    amount = 0.0
    for t in range(neg_k.shape[0]):
        j = neg_k[t]
        contrib = neg_m[t] * pops[j]
        amount += contrib
        for u in range(pw_start[j], pw_start[j + 1]):
            deriv[pw_idx[u]] += pw_val[u] * contrib
    res[nel] = math.log(pos_amount) - math.log(amount)
    for i in range(size):
        jac[nel, i] = pos_row[i] - deriv[i] / amount
    # particle number row
    for i in range(size):
        deriv[i] = 0.0
    deriv[size - 1] = atomic_number
    amount = atomic_number
    for j in range(ns):
        contrib = pops[j]
        amount += contrib
        for u in range(pw_start[j], pw_start[j + 1]):
            deriv[pw_idx[u]] += pw_val[u] * contrib
    res[nel + 1] = math.log(amount) - log_particles
    for i in range(size):
        jac[nel + 1, i] = deriv[i] / amount


@njit(cache=True)
def _linear_solve(m, rhs):
    size = rhs.shape[0]
    for i in range(size):
        pivot = i
        best = abs(m[i, i])
        for j in range(i + 1, size):
            if abs(m[j, i]) > best:
                best = abs(m[j, i])
                pivot = j
        if pivot != i:
            for k in range(size):
                tmp = m[i, k]
                m[i, k] = m[pivot, k]
                m[pivot, k] = tmp
            tmp = rhs[i]
            rhs[i] = rhs[pivot]
            rhs[pivot] = tmp
        d = m[i, i]
        if abs(d) < 1e-15:
            return False
        for j in range(i + 1, size):
            if m[j, i] == 0:
                continue
            f = m[j, i] / d
            for k in range(i + 1, size):
                m[j, k] -= f * m[i, k]
            rhs[j] -= f * rhs[i]
    for i in range(size - 1, -1, -1):
        s = rhs[i]
        for j in range(i + 1, size):
            s -= m[i, j] * rhs[j]
        rhs[i] = s / m[i, i]
    return True


@njit(cache=True)
def newton(x, tolerance, sp_c, pw_start, pw_idx, pw_val, et_start, et_k, et_m, pos_k, pos_m,
           neg_k, neg_m, ao_ratio, ao_saha, log_ratios, log_particles, e_index):
    """Return (status, x, populations, atomic neutrals, atomic ions, error)."""
    size = x.shape[0]
    ns = sp_c.shape[0]
    na = ao_ratio.shape[0]
    pops = np.empty(ns)
    ao_n = np.empty(na)
    ao_c = np.empty(na)
    res = np.empty(size)
    jac = np.empty((size, size))
    tpops = np.empty(ns)
    tao_n = np.empty(na)
    tao_c = np.empty(na)
    tres = np.empty(size)
    tjac = np.empty((size, size))
    trial = np.empty(size)
    _system(x, sp_c, pw_start, pw_idx, pw_val, et_start, et_k, et_m, pos_k, pos_m, neg_k, neg_m,
            ao_ratio, ao_saha, log_ratios, log_particles, e_index, pops, ao_n, ao_c, res, jac)
    error = 0.0
    for _ in range(60):
        error = 0.0
        for i in range(size):
            error = max(error, abs(res[i]))
        if error < tolerance:
            return OK, x, pops, ao_n, ao_c, error
        step = -res.copy()
        mat = jac.copy()
        if not _linear_solve(mat, step):
            return SINGULAR, x, pops, ao_n, ao_c, error
        biggest = 0.0
        for i in range(size):
            biggest = max(biggest, abs(step[i]))
        scale = min(1.0, 4.0 / biggest)
        accepted = False
        for _ in range(20):
            for i in range(size):
                trial[i] = x[i] + scale * step[i]
            _system(trial, sp_c, pw_start, pw_idx, pw_val, et_start, et_k, et_m, pos_k, pos_m,
                    neg_k, neg_m, ao_ratio, ao_saha, log_ratios, log_particles, e_index,
                    tpops, tao_n, tao_c, tres, tjac)
            terr = 0.0
            for i in range(size):
                terr = max(terr, abs(tres[i]))
            if terr < error:
                x = trial.copy()
                res[:] = tres
                jac[:, :] = tjac
                pops[:] = tpops
                ao_n[:] = tao_n
                ao_c[:] = tao_c
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            return STALLED, x, pops, ao_n, ao_c, error
    return NOT_CONVERGED, x, pops, ao_n, ao_c, error
