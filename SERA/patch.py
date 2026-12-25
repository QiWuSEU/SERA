"""SERA: scalar screening for the analytical dual-band patch."""
import argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np
def _s11_lorentz(freq_ghz: float, f0: float, bw: float, depth_db: float) -> float:
    """
    Lorentzian-shaped S11 curve.
      At f = f0:  S11 = depth_db (minimum)
      Far from f0: S11 → 0 dB
    bw: full bandwidth at which |S11| drops by 3 dB from depth_db (GHz)
    depth_db < 0
    """
    if bw <= 0 or depth_db >= 0:
        return 0.0
    u = 2.0 * (freq_ghz - f0) / bw          # normalised distance; |u|=1 at ±bw/2
    depth_lin = 10.0 ** (depth_db / 20.0)   # |Γ| at resonance (0 < depth_lin < 1)
    # |Γ(u)| = 1 − (1 − depth_lin) / (1 + u²)
    gamma = 1.0 - (1.0 - depth_lin) / (1.0 + u * u)
    gamma = float(np.clip(gamma, 1e-6, 1.0))
    return 20.0 * np.log10(gamma)

def antenna_s11(params: np.ndarray, freq_ghz: float) -> float:
    """
    Calibrated dual-band patch antenna S11 (dB).

    Band-1 (nominally 1.8 GHz, tuned by L):
      f0_1 = 1.80 + (L - 43) * (-0.030)   GHz
    Band-2 (nominally 2.4 GHz, tuned by W):
      f0_2 = 2.40 + (W - 31) * (-0.053)   GHz
    """
    W  = float(params[0])
    L  = float(params[1])
    fx = float(params[2])
    fy = float(params[3])

    # ---- Band-1  (L tunes frequency; fy controls matching) ----
    f0_1 = 1.80 + (L - 43.0) * (-0.030)           # GHz; f0(L=43)=1.80, f0(L=25)=2.34
    bw_1 = 0.11 * (1.0 + 0.025 * (W - 25.0)) * \
                  (1.0 + 0.015 * max(fx - 1.0, 0.0))
    bw_1 = max(bw_1, 0.025)
    # Matching depth: best when fy ≈ 5 mm
    feed1  = np.exp(-0.12 * (fy - 5.0) ** 2)
    depth1 = -38.0 * feed1                         # best ≈ -38 dB

    s11_b1 = _s11_lorentz(freq_ghz, f0_1, bw_1, depth1)

    # ---- Band-2  (W tunes frequency; fx controls matching) ----
    f0_2 = 2.40 + (W - 31.0) * (-0.053)           # GHz; f0(W=31)=2.40, f0(W=25)=2.72
    bw_2 = 0.13 * (1.0 + 0.020 * (L - 25.0)) * \
                  (1.0 + 0.012 * max(fy - 1.0, 0.0))
    bw_2 = max(bw_2, 0.025)
    # Matching depth: best when fx ≈ 6 mm
    feed2  = np.exp(-0.15 * (fx - 6.0) ** 2)
    depth2 = -34.0 * feed2                         # best ≈ -34 dB

    s11_b2 = _s11_lorentz(freq_ghz, f0_2, bw_2, depth2)

    # At a given frequency, only the nearby resonance matters physically.
    # Take the minimum (most negative) S11 of the two modes.
    s11_total = min(s11_b1, s11_b2)
    return float(np.clip(s11_total, -50.0, 0.0))

def _load_gp_dependencies():
    # Plot-only workflows do not import or initialize torch/BoTorch.
    global torch, SingleTaskGP, fit_gpytorch_mll, ExactMarginalLogLikelihood
    if "torch" not in globals():
        import torch
        from botorch.models import SingleTaskGP
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        torch.set_num_threads(4)


def _validate_inputs(dim, lb, ub, n_particles, budget, max_stalled):
    if dim < 1 or n_particles < 1 or budget < n_particles:
        raise ValueError("Require dim >= 1 and budget >= n_particles >= 1")
    if int(budget) != budget or int(n_particles) != n_particles:
        raise ValueError("Budget and swarm size must be integers")
    if np.shape(lb) != (dim,) or np.shape(ub) != (dim,):
        raise ValueError("Bounds must have shape (dim,)")
    if not np.all(np.isfinite(lb)) or not np.all(np.isfinite(ub)) or not np.all(np.asarray(lb) < np.asarray(ub)):
        raise ValueError("Bounds must be finite with lb < ub")
    if max_stalled < 1:
        raise ValueError("max_stalled_iterations must be positive")


@dataclass
class RunResult:
    evaluation_index: np.ndarray
    best_history: np.ndarray
    evaluated_fitness: np.ndarray
    evaluated_positions: np.ndarray
    final_best_fitness: float
    best_position: np.ndarray
    final_lb: np.ndarray
    final_ub: np.ndarray
    iterations: int
    gp_failure_count: int


class EvaluationRecorder:
    """The only counting point: one actual func call = one evaluation.

    A non-finite objective or exception aborts the run; it cannot be saved as
    complete. Initialization is logged online, before later samples are known.
    """
    def __init__(self, func, budget):
        self.func, self.budget = func, int(budget)
        self.values, self.positions, self.history = [], [], []
        self.actual_calls = 0

    @property
    def count(self):
        return self.actual_calls

    def __call__(self, x):
        if self.count >= self.budget:
            raise RuntimeError("Objective budget would be exceeded")
        self.actual_calls += 1
        value = float(self.func(x))
        if not np.isfinite(value):
            raise ValueError("Non-finite objective: run is invalid, not a completed trial")
        self.values.append(value)
        self.positions.append(np.array(x, dtype=float, copy=True))
        self.history.append(min(self.history[-1], value) if self.history else value)
        return value

    def finish(self, best_position, lb, ub, iterations, gp_failures, details):
        if self.count != self.budget or len(self.history) != self.budget:
            raise RuntimeError("Incomplete run: never pad missing evaluations")
        history = np.asarray(self.history)
        result = RunResult(np.arange(1, self.count + 1), history,
                           np.asarray(self.values), np.asarray(self.positions),
                           float(history[-1]), np.array(best_position, copy=True),
                           np.array(lb, copy=True), np.array(ub, copy=True),
                           iterations, gp_failures)
        return result if details else history


class StallGuard:
    """Abort a stalled trial without evaluations, resets, padding or fake success."""
    def __init__(self, evaluator, limit):
        self.evaluator, self.limit = evaluator, limit
        self.previous, self.stalled = -1, 0

    def check(self):
        count = self.evaluator.count
        self.stalled = self.stalled + 1 if count == self.previous else 0
        self.previous = count
        if self.stalled >= self.limit:
            raise RuntimeError(f"No real evaluations for {self.limit} iterations; trial incomplete")


HARD_LB = np.array([5., 5., .01, .01])
HARD_UB = np.array([60., 60., 20., 20.])


def sera(func, dim, lb_init, ub_init,
                   n_particles, total_evals,
                   k_pre=3, kappa=2.0,
                   delta_x=1.0, p_ratio=0.1,
                   max_gp_points=200,
                   refit_interval=3,
                   seed=0, *, return_details=False,
                   max_stalled_iterations=10000):
    _load_gp_dependencies()
    _validate_inputs(dim, lb_init, ub_init, n_particles, total_evals, max_stalled_iterations)
    if k_pre < 1 or refit_interval < 1 or max_gp_points < 30:
        raise ValueError("Require k_pre >= 1, refit_interval >= 1, max_gp_points >= 30")
    evaluator = EvaluationRecorder(func, total_evals)
    func = evaluator
    stall = StallGuard(evaluator, max_stalled_iterations)
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    dtype = torch.double

    c1, c2 = 2.0, 2.0
    w_max, w_min = 0.9, 0.4
    C_exp = p_ratio * n_particles

    lb = lb_init.copy().astype(float)
    ub = ub_init.copy().astype(float)

    max_iters = max((total_evals - n_particles) // k_pre, 1)

    # ---- Phase 1: Initialize and truly evaluate all particles ----
    positions = lb + rng.rand(n_particles, dim) * (ub - lb)
    v_max = 0.5 * (ub - lb)
    velocities = rng.uniform(-v_max, v_max, (n_particles, dim))

    fitness = np.array([func(positions[i]) for i in range(n_particles)])

    real_X = [positions[i].copy() for i in range(n_particles)]
    real_Y = [fitness[i] for i in range(n_particles)]

    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()
    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = float(pbest_fit[gbest_idx])

    # ---- Phase 2: Main loop with GP pre-screening ----
    iteration = 0
    gp_fit_failures = 0
    cached_model = None        # cached GP model
    cached_norm_params = None  # (range_lb, scale, y_mean, y_std)

    while evaluator.count < total_evals:
        stall.check()
        iteration += 1
        w = w_max - (w_max - w_min) * min(iteration / max_iters, 1.0)

        # (a) PSO velocity & position update
        r1 = rng.rand(n_particles, dim)
        r2 = rng.rand(n_particles, dim)
        velocities = (w * velocities
                      + c1 * r1 * (pbest_pos - positions)
                      + c2 * r2 * (gbest_pos - positions))
        v_max = 0.5 * (ub - lb)
        velocities = np.clip(velocities, -v_max, v_max)
        positions = positions + velocities

        # Count all crossings before filtering the admissible pool.
        eta_lb = np.sum(positions < lb, axis=0).astype(float)
        eta_ub = np.sum(positions > ub, axis=0).astype(float)
        for d in range(dim):
            if eta_lb[d] > C_exp:
                lb[d] = max(HARD_LB[d], lb[d] - delta_x)
            if eta_ub[d] > C_exp:
                ub[d] = min(HARD_UB[d], ub[d] + delta_x)

        # Invisible boundary: identify in-bounds particles
        valid_mask = (np.all(positions >= lb, axis=1)
                      & np.all(positions <= ub, axis=1)
                      & np.all(2 * positions[:, 2:] <= positions[:, :2], axis=1))

        k = min(k_pre, total_evals - evaluator.count)
        if k <= 0:
            break

        # Check if enough in-bounds particles exist
        n_valid = int(np.sum(valid_mask))
        if n_valid == 0:
            # All particles out-of-bounds; skip this iteration
            # (no budget consumed, PSO dynamics still advance)
            continue
        k = min(k, n_valid)  # never select more than available in-bounds particles

        need_refit = cached_model is None or (iteration - 1) % refit_interval == 0
        if need_refit:
            n_real = len(real_X)
            X_all = np.array(real_X)
            Y_all = np.array(real_Y)

            if n_real > max_gp_points:
                best_idx = np.argsort(Y_all)[:30]
                recent_idx = np.arange(
                    max(0, n_real - (max_gp_points - 30)), n_real)
                keep_idx = np.unique(np.concatenate([best_idx, recent_idx]))
                X_gp_np = X_all[keep_idx]
                Y_gp_np = Y_all[keep_idx]
            else:
                X_gp_np = X_all
                Y_gp_np = Y_all

            range_lb = np.minimum(lb, X_gp_np.min(axis=0))
            range_ub = np.maximum(ub, X_gp_np.max(axis=0))
            scale = range_ub - range_lb
            scale[scale < 1e-8] = 1.0
            X_gp_norm = (X_gp_np - range_lb) / scale

            y_mean = Y_gp_np.mean()
            y_std = Y_gp_np.std()
            if y_std < 1e-8:
                y_std = 1.0
            Y_gp_norm = (Y_gp_np - y_mean) / y_std

            X_gp_t = torch.tensor(X_gp_norm, dtype=dtype)
            Y_gp_t = torch.tensor(Y_gp_norm, dtype=dtype).unsqueeze(-1)

            model = SingleTaskGP(X_gp_t, Y_gp_t)
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)
            model.eval()

            cached_model = model
            cached_norm_params = (range_lb.copy(), scale.copy(),
                                  float(y_mean), float(y_std))
        else:
            model = cached_model
            range_lb, scale, y_mean, y_std = cached_norm_params

        # (d) Predict LCB for all N particles
        pos_norm = (positions - range_lb) / scale
        X_pred = torch.tensor(pos_norm, dtype=dtype)

        with torch.no_grad():
            posterior = model.posterior(X_pred)
            mu = posterior.mean.squeeze(-1).numpy()
            sigma = posterior.variance.sqrt().squeeze(-1).numpy()
            lcb = mu - kappa * sigma

        # Exclude out-of-bounds particles from selection
        lcb[~valid_mask] = 1e18

        # (e) Select top-k (lowest LCB = most promising)
        selected = np.argsort(lcb)[:k]

        # (f) Truly evaluate selected particles, update pbest/gbest
        for idx in selected:
            y_real = func(positions[idx])
            real_X.append(positions[idx].copy())
            real_Y.append(y_real)

            if y_real < pbest_fit[idx]:
                pbest_fit[idx] = y_real
                pbest_pos[idx] = positions[idx].copy()
            if y_real < gbest_fit:
                gbest_fit = y_real
                gbest_pos = positions[idx].copy()


    return evaluator.finish(gbest_pos, lb, ub, iteration, gp_fit_failures, return_details)


def run(seed=42, budget=1000):
    def objective(x):
        if not (np.all(x >= HARD_LB) and np.all(x <= HARD_UB) and np.all(2*x[2:] <= x[:2])):
            raise ValueError("Invalid patch geometry")
        return max(antenna_s11(x, 1.8), antenna_s11(x, 2.4))
    return sera(objective, 4, np.array([20,20,.01,.01]), np.array([30,30,10,10]),
                20, budget, seed=seed, return_details=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("patch.csv"))
    args = parser.parse_args()
    with args.out.open("x") as fp:
        result = run(args.seed, args.budget)
        np.savetxt(fp, np.column_stack((result.evaluation_index, result.evaluated_positions,
                   result.evaluated_fitness, result.best_history)), delimiter=",", comments="",
                   header="evaluation,W,L,fx,fy,objective_dB,best_dB")
    print("Best objective (dB):", result.final_best_fitness, "design:", result.best_position)
