"""SERA leader and personal-best policies."""
import numpy as np

LIMITS = np.array([-10.0, 3.0, -5.5])
REFERENCE = np.array([0.0, 15.0, 0.0])
SCALES = REFERENCE - LIMITS

def violation(f):
    return np.sum(np.maximum(np.asarray(f) - LIMITS, 0) / SCALES, axis=-1)

def feasible(f):
    return bool(np.all(np.asarray(f) < LIMITS))

def capped(f):
    return np.maximum(np.asarray(f), LIMITS)

def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))

def crowding(F):
    (n, m) = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    out = np.zeros(n)
    for j in range(m):
        order = np.argsort(F[:, j])
        span = F[order[-1], j] - F[order[0], j]
        if span < 1e-12:
            continue
        out[order[0]] = out[order[-1]] = np.inf
        out[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return out

class CappedArchive:

    def __init__(self):
        self.pos = []
        self.raw = []

    def add(self, x, f):
        score = capped(f)
        if any((dominates(capped(o), score) for o in self.raw)):
            return
        if any((np.array_equal(np.asarray(x), p) and np.array_equal(f, o) for (p, o) in zip(self.pos, self.raw))):
            return
        keep = [i for (i, o) in enumerate(self.raw) if not dominates(score, capped(o))]
        self.pos = [self.pos[i] for i in keep] + [np.asarray(x).copy()]
        self.raw = [self.raw[i] for i in keep] + [np.asarray(f).copy()]
        if len(self.raw) > 200:
            cd = crowding(capped(self.raw))
            finite = np.flatnonzero(np.isfinite(cd))
            i = int(finite[np.argmin(cd[finite])]) if len(finite) else len(cd) - 1
            del self.pos[i]
            del self.raw[i]

    def leader(self, rng):
        if not self.pos:
            raise RuntimeError('No successful evaluated leader')
        if len(self.pos) == 1:
            return self.pos[0].copy()
        cd = crowding(capped(self.raw))
        (a, b) = rng.choice(len(self.pos), 2, replace=False)
        return self.pos[a if cd[a] >= cd[b] else b].copy()

def training_subset(F, maximum=150):
    n = len(F)
    if n <= maximum:
        return np.arange(n)
    order = list(np.argsort(violation(F))[:40])
    for j in range(3):
        order.extend(np.argsort(F[:, j])[:10])
    order.extend(range(n - 1, -1, -1))
    keep = list(dict.fromkeys(map(int, order)))[:maximum]
    return np.array(sorted(keep))

class RawArchive(CappedArchive):

    def add(self, x, f):
        f = np.asarray(f, float)
        if any((dominates(o, f) for o in self.raw)):
            return
        if any((np.array_equal(np.asarray(x), p) and np.array_equal(f, o) for (p, o) in zip(self.pos, self.raw))):
            return
        keep = [i for (i, o) in enumerate(self.raw) if not dominates(f, o)]
        self.pos = [self.pos[i] for i in keep] + [np.asarray(x).copy()]
        self.raw = [self.raw[i] for i in keep] + [f.copy()]
        if len(self.raw) > 200:
            cd = crowding(np.asarray(self.raw))
            finite = np.flatnonzero(np.isfinite(cd))
            i = int(finite[np.argmin(cd[finite])]) if len(finite) else len(cd) - 1
            del self.pos[i]
            del self.raw[i]

    def leader(self, rng):
        if not self.pos:
            raise RuntimeError('No evaluated raw Pareto leader')
        if len(self.pos) == 1:
            return self.pos[0].copy()
        cd = crowding(np.asarray(self.raw))
        (a, b) = rng.choice(len(self.pos), 2, replace=False)
        return self.pos[a if cd[a] >= cd[b] else b].copy()

class FeasibleArchive(RawArchive):
    """Only genuinely feasible observations may guide stage-two particles."""

    def add(self, x, f):
        if feasible(f):
            super().add(x, f)

def update_pbest(new, old, stage, rng):
    """Preserve the verified capped stage; feasible-first raw Pareto thereafter."""
    if stage == 'exp':
        (new_score, old_score) = (capped(new), capped(old))
    elif feasible(new) and (not feasible(old)):
        return True
    elif feasible(old) and (not feasible(new)):
        return False
    elif feasible(new):
        (new_score, old_score) = (new, old)
    else:
        (new_score, old_score) = (capped(new), capped(old))
    return dominates(new_score, old_score) or (not dominates(old_score, new_score) and rng.rand() < 0.5)
