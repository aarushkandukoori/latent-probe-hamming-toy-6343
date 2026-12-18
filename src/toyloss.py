"""Toy pseudo-Boolean loss on {-1,+1}^n. Toy illustration on synthetic data.

A binary-weight linear classifier with logistic loss. Pure standard library
(no numpy) so it runs on any Python 3. All randomness uses fixed seeds.
All design choices here are the toy's own.
"""
import math
import random
from itertools import combinations


def softplus(t):
    """Numerically stable log(1 + exp(t))."""
    if t > 0:
        return t + math.log1p(math.exp(-t))
    return math.log1p(math.exp(t))


def mean_loss(margins):
    """Logistic loss averaged over samples, given margins y * <x, b> / sqrt(n)."""
    return sum(softplus(-m) for m in margins) / len(margins)


class ToyProblem:
    """Synthetic data labeled by a hidden binary teacher, with 10 percent label noise."""

    def __init__(self, n_bits, n_samples, seed, noise=0.10):
        rng = random.Random(seed)
        teacher = [rng.choice((-1, 1)) for _ in range(n_bits)]
        scale = 1.0 / math.sqrt(n_bits)
        rows = []
        for _ in range(n_samples):
            x = [rng.gauss(0.0, 1.0) for _ in range(n_bits)]
            y = 1 if sum(a * t for a, t in zip(x, teacher)) >= 0 else -1
            if rng.random() < noise:
                y = -y
            rows.append([y * a * scale for a in x])
        self.n = n_bits
        # cols[i][s] = y_s * x_si / sqrt(n), stored by column for fast bit flips
        self.cols = [list(c) for c in zip(*rows)]

    def margins(self, b):
        """Per-sample margins for a sign vector (or any real vector) b."""
        out = [0.0] * len(self.cols[0])
        for col, bi in zip(self.cols, b):
            for s, z in enumerate(col):
                out[s] += z * bi
        return out

    def loss(self, b):
        return mean_loss(self.margins(b))

    def grad(self, b):
        """Gradient of the real-valued relaxation at b.

        This is what a straight-through estimator hands to the latent weights.
        """
        m = self.margins(b)
        # d/dm log(1 + exp(-m)) = -1 / (1 + exp(m))
        w = [-1.0 / (1.0 + math.exp(min(mi, 50.0))) for mi in m]
        return [sum(wi * z for wi, z in zip(w, col)) / len(m) for col in self.cols]


class Point:
    """Cached quantities at a fixed binary vector b, so bit-flip loss changes are cheap."""

    def __init__(self, prob, b):
        self.b = list(b)
        self.n = prob.n
        self.m = prob.margins(b)
        self.base = mean_loss(self.m)
        # flipping bit i changes margin s by -2 * C[i][s]
        self.C = [[z * bi for z in col] for col, bi in zip(prob.cols, b)]

    def increase(self, idx):
        """Exact loss change when the bits in idx are flipped together."""
        if not idx:
            return 0.0
        shift = [sum(v) for v in zip(*(self.C[i] for i in idx))]
        return mean_loss([m - 2.0 * s for m, s in zip(self.m, shift)]) - self.base


def local_search(prob, seed):
    """Best-improvement single bit-flip descent to a 1-flip local minimum."""
    rng = random.Random(seed)
    b = [rng.choice((-1, 1)) for _ in range(prob.n)]
    for _ in range(10 * prob.n):
        pt = Point(prob, b)
        incs = [pt.increase([i]) for i in range(prob.n)]
        i_best = min(range(prob.n), key=lambda i: incs[i])
        if incs[i_best] >= -1e-12:
            break
        b[i_best] = -b[i_best]
    return b


def exact_sharpness(pt, k_max):
    """Exact worst-case loss increase over the Hamming ball of radius k, k = 0..k_max.

    Brute force over every set of at most k_max flips. Feasible only because the
    toy is tiny. Returns (best, single) where best[k] is the ball maximum and
    single[i] is the loss change from flipping bit i alone.
    """
    single = [pt.increase([i]) for i in range(pt.n)]
    best = [0.0, max(0.0, max(single))]
    for k in range(2, k_max + 1):
        top = max(pt.increase(list(c)) for c in combinations(range(pt.n), k))
        best.append(max(top, best[-1]))
    return best, single


def latent_probe(pt, g, mags, alpha, rho):
    """One continuous l2 ascent step on latent weights, read back through sign().

    Latent weights are w_i = alpha * mags_i * b_i. The step is rho * g / ||g||.
    Bit i flips when w_i + step_i changes sign. Returns (flipped bits, loss change).
    """
    gn = math.sqrt(sum(x * x for x in g)) or 1.0
    flipped = [i for i, (bi, gi, mi) in enumerate(zip(pt.b, g, mags))
               if alpha * mi + rho * gi / gn * bi < 0.0]
    return flipped, pt.increase(flipped)
