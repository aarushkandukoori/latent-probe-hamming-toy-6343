"""Entry point. Toy illustration on synthetic data.

Question asked by this toy: when sharpness is probed with a continuous l2 step
on latent weights (binary weights are sign(w)), how many bits does the step
actually flip, and how much of the exact worst-case k-bit loss increase does
it find?

Setup (every number here is this toy's own choice):
  * A binary-weight linear classifier b in {-1,+1}^n with logistic loss on
    synthetic Gaussian data. b is a 1-flip local minimum from plain local search.
  * Latent weights w = alpha * m * b, with random magnitudes m and a scale alpha.
  * One l2 ascent step of radius RHO on w along the straight-through gradient,
    then sign(). We record bits flipped and the loss increase found.
  * Reference: exact worst-case loss increase over every set of at most K_MAX
    bit flips, by brute-force enumeration.

Inspired by Tran, Navigating the Boolean Hypercube: Sharpness-Aware Minimization
Directly in Discrete Loss Landscapes (arXiv:2611.36343). This is a small
diagnostic of the problem setting, not a reproduction of that paper.

The computation uses only the Python standard library.
Run from the repo root:  python3 src/run_demo.py
"""
import json
import os
import random
import time

from toyloss import ToyProblem, Point, local_search, exact_sharpness, latent_probe
from figure import make_figure

N_BITS = 24
N_SAMPLES = 200
N_DATA = 8          # independent synthetic datasets
N_MAGS = 25         # random latent magnitude draws per dataset
RHO = 0.05          # l2 radius of the latent step
K_MAX = 3           # largest Hamming radius checked exactly
ALPHAS = [10 ** (e / 4.0) for e in range(-12, 5)]  # 0.001 to 10, 17 points


def mean(v):
    """Plain mean, NaN for an empty list."""
    return sum(v) / len(v) if v else float("nan")


def main():
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    na = len(ALPHAS)
    flips = [[] for _ in range(na)]
    incs = [[] for _ in range(na)]
    ratios = [[] for _ in range(na)]
    overlaps = [[] for _ in range(na)]
    chance = []
    sharp = [[] for _ in range(K_MAX + 1)]

    for ds in range(N_DATA):
        prob = ToyProblem(N_BITS, N_SAMPLES, seed=100 + ds)
        b = local_search(prob, seed=200 + ds)
        pt = Point(prob, b)
        best, single = exact_sharpness(pt, K_MAX)
        for k in range(K_MAX + 1):
            sharp[k].append(best[k])
        g = prob.grad(b)
        costly = sorted(range(N_BITS), key=lambda i: -single[i])
        for ms in range(N_MAGS):
            rng = random.Random(10000 + 100 * ds + ms)
            mags = [abs(rng.gauss(0.0, 1.0)) for _ in range(N_BITS)]
            for a, alpha in enumerate(ALPHAS):
                flipped, inc = latent_probe(pt, g, mags, alpha, RHO)
                d = len(flipped)
                flips[a].append(d)
                incs[a].append(inc)
                if d >= 1:
                    # share of flipped bits that are among the d costliest single flips
                    overlaps[a].append(len(set(costly[:d]) & set(flipped)) / d)
                    chance.append(d / N_BITS)
                if 1 <= d <= K_MAX and best[d] > 1e-12:
                    ratios[a].append(inc / best[d])

    mean_flips = [mean(v) for v in flips]
    mean_incs = [mean(v) for v in incs]
    sharp_mean = [mean(v) for v in sharp]
    fig_path = os.path.join(out_dir, "figure.png")
    renderer = make_figure(fig_path, ALPHAS, mean_flips, mean_incs, sharp_mean, RHO)

    pooled_ratio = [r for v in ratios for r in v]
    pooled_overlap = [o for v in overlaps for o in v]
    flipping = [a for a, f in zip(ALPHAS, mean_flips) if f >= 0.5]
    results = {
        "n_bits": N_BITS,
        "n_samples": N_SAMPLES,
        "rho": RHO,
        "n_probes": N_DATA * N_MAGS * na,
        "exact_k1": round(sharp_mean[1], 5),
        "exact_k3": round(sharp_mean[K_MAX], 5),
        "flips_min_alpha": round(mean_flips[0], 3),
        "flips_max_alpha": round(mean_flips[-1], 3),
        "last_alpha_flip": float("%.4g" % max(flipping)) if flipping else "none",
        "ratio_d1to3": round(mean(pooled_ratio), 4) if pooled_ratio else "n/a",
        "top_overlap": round(mean(pooled_overlap), 4) if pooled_overlap else "n/a",
        "renderer": renderer,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Toy illustration on synthetic data (binary linear classifier, %d bits)." % N_BITS)
    print("Exact worst-case loss increase, mean over %d datasets:" % N_DATA)
    for k in range(1, K_MAX + 1):
        print("  k = %d bits: %.4f" % (k, sharp_mean[k]))
    print("l2 latent step, radius %.3g. Means over %d probes per alpha:" % (RHO, N_DATA * N_MAGS))
    print("  %9s %8s %10s %12s %12s" % ("alpha", "flips", "loss_inc", "ratio(d<=3)", "top_overlap"))
    for a, alpha in enumerate(ALPHAS):
        r = "%.3f" % mean(ratios[a]) if ratios[a] else "-"
        o = "%.3f" % mean(overlaps[a]) if overlaps[a] else "-"
        print("  %9.4g %8.2f %10.4f %12s %12s" % (alpha, mean_flips[a], mean_incs[a], r, o))
    print("Pooled ratio of found to exact worst increase (1 to 3 flips): %s" % results["ratio_d1to3"])
    print("Pooled top-cost overlap: %s (chance level about %.3f)" % (results["top_overlap"], mean(chance)))
    print("Figure renderer: %s" % renderer)
    print("Wrote results/results.json and results/figure.png in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
