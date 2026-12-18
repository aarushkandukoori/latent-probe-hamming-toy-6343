"""Figure for the toy demo (synthetic data).

Uses matplotlib with the Agg backend when it can be imported. If it cannot,
falls back to a small standard-library PNG writer so the demo still runs.
"""


def make_figure(path, alphas, flips, incs, sharp, rho):
    """Draw the two panels and return the name of the renderer used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        import pngfallback
        pngfallback.draw(path, alphas, flips, incs, sharp, rho)
        return "stdlib-png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)

    ax1.semilogx(alphas, flips, "k-o", ms=4, label="l2 latent step")
    ax1.set_xlabel("latent weight scale alpha (log)")
    ax1.set_ylabel("bits flipped by the l2 step (mean)")
    ax1.set_title("(a) Hamming distance reached", fontsize=10)
    ax1.grid(True, color="0.85")
    ax1.legend(fontsize=8, loc="best")

    ax2.semilogx(alphas, incs, "k-o", ms=4, label="l2 latent step")
    styles = ["--", "-.", ":"]
    for k in range(1, len(sharp)):
        ax2.axhline(sharp[k], color="0.35", ls=styles[(k - 1) % 3],
                    label="exact worst %d-bit" % k)
    ax2.set_xlabel("latent weight scale alpha (log)")
    ax2.set_ylabel("loss increase (mean)")
    ax2.set_title("(b) Loss increase found", fontsize=10)
    ax2.grid(True, color="0.85")
    ax2.legend(fontsize=8, loc="best")

    fig.suptitle("Toy binary classifier, synthetic data (l2 radius rho = %g)" % rho,
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"
