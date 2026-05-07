import csv
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from extreme_rare_mode_comparison import RealNVP, estimate_mode_mass
from normalized_two_stage_hybrid import (
    Regime,
    make_target,
    train_kl,
    train_sinkhorn,
    train_normalized_two_stage,
)


@dataclass
class Geometry:
    name: str
    rare_weight: float
    mean2: float = 5.4
    cov_scale: float = 1.2


def target_nll(flow, params, target, key, n_samples=6000):
    x, _ = target.sample(key, n_samples)
    return float(-jnp.mean(flow.log_prob(params, x)))


def run_method(flow, init_params, target, method, seed):
    train_key = jr.PRNGKey(seed)
    eval_key = jr.PRNGKey(seed + 1000)
    nll_key = jr.PRNGKey(seed + 2000)

    if method == "kl":
        params, _ = train_kl(flow, init_params, target, train_key)
    elif method == "sinkhorn":
        params, _ = train_sinkhorn(flow, init_params, target, train_key)
    elif method == "hybrid":
        params, _ = train_normalized_two_stage(flow, init_params, target, train_key)
    else:
        raise ValueError(method)

    samples, _ = flow.sample(params, eval_key, 12000)
    masses = estimate_mode_mass(samples, target)
    rare_mass = float(masses[1])
    true_mass = float(np.asarray(target.weights)[1])
    rare_abs_error = abs(rare_mass - true_mass)
    nll = target_nll(flow, params, target, nll_key)
    return {
        "rare_mass": rare_mass,
        "rare_abs_error": rare_abs_error,
        "target_nll": nll,
    }


def summarize(rows, methods):
    summary = []
    by_group = {}
    for row in rows:
        by_group.setdefault((row["geometry"], row["method"]), []).append(row)

    for geometry in sorted({row["geometry"] for row in rows}):
        for method in methods:
            group = by_group[(geometry, method)]
            rare_errors = np.array([r["rare_abs_error"] for r in group], dtype=float)
            rare_masses = np.array([r["rare_mass"] for r in group], dtype=float)
            nlls = np.array([r["target_nll"] for r in group], dtype=float)
            summary.append(
                {
                    "geometry": geometry,
                    "method": method,
                    "mean_rare_mass": float(rare_masses.mean()),
                    "std_rare_mass": float(rare_masses.std()),
                    "mean_rare_abs_error": float(rare_errors.mean()),
                    "std_rare_abs_error": float(rare_errors.std()),
                    "mean_target_nll": float(nlls.mean()),
                    "std_target_nll": float(nlls.std()),
                }
            )
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run():
    geometries = [
        Geometry(name="rw_1e-3", rare_weight=1e-3),
        Geometry(name="rw_1e-4", rare_weight=1e-4),
        Geometry(name="rw_5e-5", rare_weight=5e-5),
    ]
    methods = ["kl", "sinkhorn", "hybrid"]
    seeds = [0, 1, 2, 3, 4]
    rows = []

    for geometry in geometries:
        regime = Regime(
            rare_weight=geometry.rare_weight,
            mean2=geometry.mean2,
            cov_scale=geometry.cov_scale,
        )
        target = make_target(regime)
        for seed in seeds:
            init_key = jr.PRNGKey(10_000 + seed)
            flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
            init_params = flow.init(init_key, jr.normal(init_key, (8, 2)))
            for method in methods:
                metrics = run_method(flow, init_params, target, method, seed + 100 * methods.index(method))
                row = {
                    "geometry": geometry.name,
                    "rare_weight": geometry.rare_weight,
                    "mean2": geometry.mean2,
                    "cov_scale": geometry.cov_scale,
                    "seed": seed,
                    "method": method,
                    **metrics,
                }
                rows.append(row)
                print(
                    f"{geometry.name:8s} seed={seed} method={method:8s} "
                    f"rare_mass={metrics['rare_mass']:.6g} "
                    f"abs_err={metrics['rare_abs_error']:.6g} "
                    f"nll={metrics['target_nll']:.4f}"
                )

    summary = summarize(rows, methods)
    write_csv("rare_event_eval_runs.csv", rows)
    write_csv("rare_event_eval_summary.csv", summary)

    print("\nSummary")
    for row in summary:
        print(
            f"{row['geometry']:8s} {row['method']:8s} "
            f"mass={row['mean_rare_mass']:.6g}±{row['std_rare_mass']:.2g} "
            f"abs_err={row['mean_rare_abs_error']:.6g}±{row['std_rare_abs_error']:.2g} "
            f"nll={row['mean_target_nll']:.4f}±{row['std_target_nll']:.3g}"
        )


if __name__ == "__main__":
    run()
