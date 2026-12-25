"""SERA for a circularly polarized magnetoelectric dipole."""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

from acquisition import log_expected_completion, log_expected_feasible_hvi
from archive import (LIMITS, SCALES, REFERENCE, CappedArchive, FeasibleArchive, feasible,
                     training_subset, update_pbest, violation)
from geometry import VARIABLE_NAMES, DIM, INIT_LB, INIT_UB, FULL_LB, FULL_UB
from hfss import session, Response, cleanup
from threading import Barrier


def rank(X, F, pool, k):
    """Rank the 24 trials by latent GP posteriors in physical units."""
    keep = training_subset(F)
    width = FULL_UB - FULL_LB
    inputs = torch.tensor((X[keep] - FULL_LB) / width, dtype=torch.double)
    query = torch.tensor((pool - FULL_LB) / width, dtype=torch.double)
    mean = F[keep].mean(0)
    std = np.maximum(F[keep].std(0), 1e-8)
    mu, sd = np.empty((len(pool), 3)), np.empty((len(pool), 3))
    for j in range(3):
        targets = torch.tensor((F[keep, j] - mean[j]) / std[j], dtype=torch.double)
        model = SingleTaskGP(inputs, targets[:, None])
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        model.eval()
        with torch.no_grad():
            posterior = model.posterior(query)
            mu[:, j] = posterior.mean[:, 0].numpy() * std[j] + mean[j]
            sd[:, j] = posterior.variance.sqrt()[:, 0].numpy() * std[j]
    return select(X, F, pool, k, mu, sd)


def select(X, F, pool, k, mu, sd):
    """Use only the information available before the current batch."""
    width = FULL_UB - FULL_LB
    confirmed = F[np.all(F < LIMITS, axis=1)]
    if len(confirmed):
        scores, _ = log_expected_feasible_hvi(mu, sd, confirmed, LIMITS, SCALES)
    else:
        scores = log_expected_completion(mu, sd, LIMITS, SCALES)
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Invalid acquisition scores")
    distance = cdist(pool / width, X / width).min(axis=1)
    return np.lexsort((np.arange(len(pool)), -distance, -scores))[:k]


def ordered_results(evaluate, pool, selected, workers):
    """Evaluate private projects and commit results in selection order."""
    indices = list(selected)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(indices), 8):
            batch = indices[start:start+8]
            jobs = [pool[i].copy() for i in batch]
            results = executor.map(evaluate, jobs)
            yield from zip(batch, results)


def run(evaluate, seed=42, budget=300, record=None, workers=1):
    """Evaluate ordered batches. The callback returns [max S11, max AR, -min gain]."""
    if workers not in range(1, 9):
        raise ValueError("Choose 1 to 8 workers")
    if budget < 24:
        raise ValueError("Initialization requires 24 evaluations")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    lb, ub = INIT_LB.copy(), INIT_UB.copy()
    pos = np.round(lb + qmc.LatinHypercube(d=DIM, seed=seed).random(24) * (ub - lb), 4)
    vel = rng.uniform(-.5 * (ub - lb), .5 * (ub - lb), pos.shape)
    best = pos.copy()
    values = np.empty((24, 3))
    archive = CappedArchive()
    X, F = [], []
    stage = "exp"
    iteration = 0
    while len(X) < budget:
        if iteration == 0:
            pool, selected = pos.copy(), range(24)
        else:
            w = .9 - .5 * min(iteration / max(1, (budget - 24) // 8), 1)
            for i in range(24):
                guide = archive.leader(rng)
                r1, r2 = rng.rand(DIM), rng.rand(DIM)
                v = w * vel[i] + 2*r1*(best[i]-pos[i]) + 2*r2*(guide-pos[i])
                vel[i] = np.clip(v, -.5*(ub-lb), .5*(ub-lb))
                pos[i] += vel[i]
            # Count every crossing before clipping. Only selected trials feed back.
            delta = .08 * (FULL_UB - FULL_LB)
            lb = np.maximum(lb - delta * ((pos < lb).sum(0) > 2.4), FULL_LB)
            ub = np.minimum(ub + delta * ((pos > ub).sum(0) > 2.4), FULL_UB)
            pos = np.clip(pos, lb, ub)
            pool = np.round(pos, 4)
            selected = rank(np.asarray(X), np.asarray(F), pool, min(8, budget-len(X)))
        for i, result in ordered_results(evaluate, pool, selected, workers):
            x = pool[i].copy()
            f = result.objectives if isinstance(result, Response) else np.asarray(result, dtype=float)
            if f.shape != (3,) or not np.isfinite(f).all():
                raise ValueError("Expected three finite objectives")
            X.append(x)
            F.append(f.copy())
            archive.add(x, f)
            if not iteration or update_pbest(f, values[i], stage, rng):
                best[i], values[i] = x, f
            if record:
                extra = (result,) if isinstance(result, Response) else ()
                record(len(X), iteration, stage if iteration else "initial", i, x, f, *extra)
        if stage == "exp" and any(feasible(f) for f in F):
            archive = FeasibleArchive()
            for x, f in zip(X, F):
                archive.add(x, f)
            stage = "feasible_hv"
        iteration += 1
    return np.asarray(X), np.asarray(F)


def feasible_hv(points):
    """Reporting volume of the complete feasible history in physical units."""
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    if not points:
        return 0.0
    hv = Hypervolume(ref_point=-torch.tensor(REFERENCE, dtype=torch.double))
    return hv.compute(-torch.tensor(np.asarray(points), dtype=torch.double))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "solve", "run"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1,
                        help="Concurrent projects for check and run (default: 1, paper: 8)")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("Retries must be nonnegative")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    with session(args.out) as desktop:
        execute(args, desktop)


def execute(args, desktop):
    if args.mode == "check":
        barrier = Barrier(args.workers)
        def verify(i):
            try:
                desktop.solve((INIT_LB+INIT_UB)/2, check=barrier)
            except BaseException:
                barrier.abort()
                raise
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(verify, range(args.workers)))
        print("Shared Desktop check passed")
        return

    def evaluate(x):
        for attempt in range(args.retries+1):
            try:
                return desktop.solve(x)
            except (RuntimeError, ValueError, OSError) as exc:
                print("Attempt failed:", exc, flush=True)
                if attempt == args.retries:
                    raise

    with ((args.out / "evaluations.csv").open("x", newline="") as stream,
          (args.out / "responses.csv").open("x", newline="") as responses):
        curves = csv.writer(responses)
        curves.writerow(["evaluation", "frequency_GHz", "S11_dB", "AR_dB", "gain_dBi"])
        writer = csv.writer(stream)
        header = ["evaluation", "iteration", "stage", "particle", *VARIABLE_NAMES,
                         "max_S11_dB", "max_AR_dB", "min_gain_dBi", "violation", "feasible",
                         "best_violation", "feasible_hv"]
        writer.writerow(header)
        rows = []
        confirmed = []
        best_v, hv = float("inf"), 0.0

        def record(n, iteration, stage, i, x, f, result):
            nonlocal best_v, hv
            best_v = min(best_v, float(violation(f)))
            if feasible(f):
                confirmed.append(f.copy())
                hv = feasible_hv(confirmed)
            curves.writerows([n, *sample] for sample in result.samples)
            responses.flush()
            os.fsync(responses.fileno())
            row = [n, iteration, stage, i, *x, f[0], f[1], -f[2], violation(f),
                             feasible(f), best_v, hv]
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
            if result.scratch is not None:
                cleanup(result.scratch, args.out)
                result.scratch = None
            print(n, stage, f, flush=True)

        if args.mode == "solve":
            x = np.round((INIT_LB+INIT_UB)/2, 4)
            result = desktop.solve(x)
            X, F = x[None, :], result.objectives[None, :]
            record(1, 0, "nominal", 0, x, F[0], result)
        else:
            X, F = run(evaluate, args.seed, args.budget, record, workers=args.workers)

        # Use the full history, independent of the optimizer's archive size.
        with (args.out / "pareto_front.csv").open("x", newline="") as front:
            output = csv.writer(front)
            output.writerow(header)
            valid = F[np.all(F < LIMITS, axis=1)]
            for row, f in zip(rows, F):
                if feasible(f) and not np.any(np.all(valid <= f, axis=1) & np.any(valid < f, axis=1)):
                    output.writerow(row)
        margins = (LIMITS-F)/SCALES
        idx = margins.min(1).argmax() if np.any(margins.min(1)>0) else violation(F).argmin()
        print("Representative:", idx+1, X[idx], F[idx])


if __name__ == "__main__":
    main()
