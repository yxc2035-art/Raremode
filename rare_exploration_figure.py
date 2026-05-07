import matplotlib
import matplotlib.patches as patches
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from normalized_two_stage_hybrid import Regime, make_target
from uniform_sampling_diagnostics import build_weighted_reference
import jax.random as jr


def add_sigma_ellipse(ax, mean, cov, k_sigma, color, label=None, linewidth=2.0, linestyle="-"):
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width = 2.0 * k_sigma * np.sqrt(vals[0])
    height = 2.0 * k_sigma * np.sqrt(vals[1])
    ellipse = patches.Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        linestyle=linestyle,
        label=label,
    )
    ax.add_patch(ellipse)


def main():
    summary = np.genfromtxt("uniform_sampling_diagnostics_summary.csv", delimiter=",", names=True)

    target = make_target(Regime(rare_weight=1e-4, mean2=5.4, cov_scale=1.2))
    reference = build_weighted_reference(jr.PRNGKey(0), target, n_ref=1024, box_half_width=12.0)
    points = np.asarray(reference.points)
    rare_mean = np.asarray(target.means[1])
    rare_cov = np.asarray(target.covs[1])
    rare_inv_cov = np.asarray(target.inv_covs[1])
    diff = points - rare_mean[None, :]
    maha = np.einsum("nd,de,ne->n", diff, rare_inv_cov, diff)
    rare_2sigma_mask = maha <= 4.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax0, ax1 = axes

    ax0.scatter(points[:, 0], points[:, 1], s=12, alpha=0.22, color="#7f8c8d", label="Uniform points")
    ax0.scatter(
        points[rare_2sigma_mask, 0],
        points[rare_2sigma_mask, 1],
        s=24,
        alpha=0.9,
        color="#d95f02",
        label="Hits in rare 2sigma region",
    )
    ax0.scatter(np.asarray(target.means[:, 0]), np.asarray(target.means[:, 1]), marker="x", s=120, color="black", label="Mode means")
    add_sigma_ellipse(ax0, rare_mean, rare_cov, 1, color="#7570b3", label="Rare 1sigma")
    add_sigma_ellipse(ax0, rare_mean, rare_cov, 2, color="#d95f02", label="Rare 2sigma", linestyle="--")
    ax0.set_xlim(-12, 12)
    ax0.set_ylim(-12, 12)
    ax0.set_title("Uniform proposal draw\nbox=12, n_ref=1024, seed=0")
    ax0.set_xlabel("x1")
    ax0.set_ylabel("x2")
    ax0.grid(alpha=0.2)
    ax0.legend(loc="upper left", fontsize=9)

    colors = {8.0: "#1b9e77", 12.0: "#d95f02"}
    for box in (8.0, 12.0):
        mask = np.isclose(summary["box_half_width"], box)
        subset = np.sort(summary[mask], order="n_ref")
        ax1.plot(
            subset["n_ref"],
            subset["mean_rare_hits_1sigma"],
            marker="o",
            linewidth=2,
            color=colors[box],
            label=f"Rare 1sigma hits, box={int(box)}",
        )
        ax1.plot(
            subset["n_ref"],
            subset["mean_rare_hits_2sigma"],
            marker="s",
            linewidth=2,
            linestyle="--",
            color=colors[box],
            label=f"Rare 2sigma hits, box={int(box)}",
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([256, 1024, 4096])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlabel("Number of uniform points")
    ax1.set_ylabel("Mean number of hits near rare mode")
    ax1.set_title("How often uniform sampling explores the rare mode")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=9, loc="upper left")

    fig.suptitle("Rare-mode exploration under a uniform box proposal", fontsize=14)
    fig.tight_layout()
    fig.savefig("rare_exploration_figure.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved: rare_exploration_figure.png")


if __name__ == "__main__":
    main()
