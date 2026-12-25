"""Dimension-independent analytic completion and feasible Pareto EHVI.

All physical objectives are minimized.  After normalizing the GP outputs to
maximization margins z=(limits-F)/scales, the specification vector is the zero
hypervolume reference.  A FastNondominatedPartitioning decomposes the
non-dominated outcome space into disjoint cells.  For independent Gaussian
outputs, the expected overlap with each cell factorizes into one-dimensional
clipped expected improvements, so this computes exact *singleton* EHVI under
the fitted independent-GP posterior.  It is not batch qEHVI.
"""
from __future__ import annotations

import numpy as np
import torch
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from scipy.special import erfcx, logsumexp, ndtr

from scipy.special import log_ndtr

def log_expected_exp_completion_hv(mu,sd,limits,scales):
    """Analytic E[exp(-sum violation)] for independent Gaussian predictions.

    E[exp(-D_+)]=Phi(-d/tau)+exp(-d+tau^2/2)*Phi(d/tau-tau).
    True-point ranking is exactly V1 ranking; this is not a new violation objective.
    """
    d=(np.asarray(mu)-limits)/scales;tau=np.asarray(sd)/scales
    if np.any(np.asarray(scales)<=0) or np.any(tau<0):raise ValueError('Positive scales and nonnegative sd required')
    safe=np.maximum(tau,1e-15)
    factors=np.logaddexp(log_ndtr(-d/safe),-d+.5*safe*safe+log_ndtr(d/safe-safe))
    factors=np.where(tau==0,-np.maximum(d,0),np.minimum(factors,0))
    return factors.sum(axis=-1)



def _log_positive_ei(mean, sigma, threshold):
    """Stable log E[(Normal(mean,sigma)-threshold)_+] for broadcast arrays."""
    t = (mean - threshold) / sigma
    result = np.empty_like(t)
    high = t > 8
    low = t < -10
    middle = ~(high | low)
    result[high] = np.log(np.maximum((mean - threshold)[high], np.finfo(float).tiny))
    tail = t[low]
    inv = 1 / (tail * tail)
    result[low] = (
        np.log(sigma[low]) - .5 * tail * tail - .5 * np.log(2 * np.pi)
        - 2 * np.log(-tail) + np.log1p(-3 * inv + 15 * inv * inv)
    )
    center = t[middle]
    factor = np.empty_like(center)
    negative = center < 0
    factor[negative] = 1 + center[negative] * np.sqrt(np.pi / 2) * erfcx(-center[negative] / np.sqrt(2))
    factor[~negative] = np.exp(-.5 * center[~negative] ** 2) / np.sqrt(2 * np.pi) + center[~negative] * ndtr(center[~negative])
    result[middle] = (np.log(sigma[middle]) - .5 * np.maximum(-center, 0) ** 2
                      - .5 * np.log(2 * np.pi) * negative
                      + np.log(np.maximum(factor, np.finfo(float).tiny)))
    return result


def log_expected_completion(mu, sd, limits, scales):
    """Exact log E[exp(-sum(max(F-c,0)/s))] under independent Gaussian GPs."""
    return log_expected_exp_completion_hv(mu, sd, limits, scales)


def log_expected_feasible_hvi(mu, sd, feasible_front, limits, scales):
    """Log of exact one-candidate posterior EHVI with HV reference ``limits``.

    Returned values use normalized margin coordinates, so physical HV equals
    exp(log_score)*prod(scales). Points exactly on a target boundary have zero
    volume in that dimension. The optimizer checks physical feasibility.
    """
    mu = np.asarray(mu, float)
    sd = np.asarray(sd, float)
    limits = np.asarray(limits, float)
    scales = np.asarray(scales, float)
    front = np.asarray(feasible_front, float).reshape(-1, limits.size)
    if mu.ndim != 2 or mu.shape != sd.shape or mu.shape[1] != limits.size:
        raise ValueError("GP mean and standard deviation must be n-by-m")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sd)) or np.any(sd < 0):
        raise ValueError("Nonfinite posterior or negative standard deviation")
    if np.any(scales <= 0) or not np.all(np.isfinite(scales)):
        raise ValueError("Positive finite objective scales are required")
    if np.any(front > limits + 1e-12):
        raise ValueError("Feasible archive includes a strictly violating point")

    # A boundary-equality observation contributes zero volume at reference c.
    contributing = front[np.all(front < limits, axis=1)]
    margins = (limits - contributing) / scales
    tensor_front = torch.as_tensor(margins, dtype=torch.double)
    partition = FastNondominatedPartitioning(
        ref_point=torch.zeros(limits.size, dtype=torch.double), Y=tensor_front
    )
    bounds = partition.get_hypercell_bounds().detach().cpu().numpy()
    lower, upper = bounds
    if np.any(lower < -1e-12) or np.any(upper <= lower):
        raise RuntimeError("Invalid non-dominated hypercell partition")

    mean_margin = (limits - mu) / scales
    sigma_margin = sd / scales
    shape = (len(mu), len(lower), limits.size)
    mean_grid = np.broadcast_to(mean_margin[:, None, :], shape)
    sigma_grid = np.broadcast_to(sigma_margin[:, None, :], shape)
    lower_grid = np.broadcast_to(lower[None, :, :], shape)
    upper_grid = np.broadcast_to(upper[None, :, :], shape)
    safe_sigma = np.maximum(sigma_grid, 1e-14)

    # E[clip((Z-l)_+, u-l)] = EI(Z-l) - EI(Z-u).  Compute its log by a
    # cancellation-safe log difference.  For u=+inf the second EI is zero.
    log_ei_lower = _log_positive_ei(mean_grid, safe_sigma, lower_grid)
    finite_upper = np.isfinite(upper_grid)
    safe_upper = np.where(finite_upper, upper_grid, lower_grid + 1.0)
    log_ei_upper = _log_positive_ei(mean_grid, safe_sigma, safe_upper)
    log_ei_upper = np.where(finite_upper, log_ei_upper, -np.inf)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratio_log = np.minimum(log_ei_upper - log_ei_lower, 0.0)
        log_factors = log_ei_lower + np.log(-np.expm1(ratio_log))
    log_factors = np.where(np.isfinite(log_ei_lower), log_factors, -np.inf)
    deterministic = np.maximum(
        np.minimum(mean_grid - lower_grid, upper_grid - lower_grid), 0.0
    )
    with np.errstate(divide="ignore"):
        log_factors = np.where(sigma_grid == 0, np.log(deterministic), log_factors)
    scores = logsumexp(np.sum(log_factors, axis=-1), axis=1)
    if np.any(np.isnan(scores)) or np.any(np.isposinf(scores)):
        raise RuntimeError("Nonfinite feasible EHVI log scores")
    return scores, {"partition_cells": int(len(lower)),
                    "contributing_feasible_front": int(len(contributing)),
                    "normalization_volume": float(np.prod(scales))}
