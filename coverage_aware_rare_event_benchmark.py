import csv
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extreme_rare_mode_comparison import RealNVP, estimate_mode_mass, forward_kl_loss, sinkhorn_divergence
from normalized_two_stage_hybrid import Regime, make_target, train_kl, train_normalized_two_stage, train_sinkhorn


@dataclass
class Geometry:
    name: str
    rare_weight: float
    mean2: float = 5.4
    cov_scale: float = 1.2


def ess_ratio(flow, params, target, key, n=1024):
    x, log_q = flow.sample(params, key, n)
    log_p = target.log_prob(x)
    log_w = log_p - log_q
    log_w = log_w - jax.scipy.special.logsumexp(log_w)
    w = jnp.exp(log_w)
    ess = 1.0 / jnp.sum(w**2)
    return float(ess / n)


def stratified_target_batch(target, key, batch_size, coverage_points_per_mode):
    """Guaranteed per-mode coverage during Sinkhorn-heavy warmup."""
    n_cover = target.K * coverage_points_per_mode
    n_random = batch_size - n_cover
    key_random, key_cover = jr.split(key)

    y_random, labels_random = target.sample(key_random, n_random)

    labels_cover = jnp.repeat(jnp.arange(target.K), coverage_points_per_mode)
    eps = jr.normal(key_cover, shape=(n_cover, target.D))
    y_cover = target.means[labels_cover] + jnp.einsum("nij,nj->ni", target.chols[labels_cover], eps)

    y = jnp.concatenate([y_random, y_cover], axis=0)
    labels = jnp.concatenate([labels_random, labels_cover], axis=0)

    counts = jnp.bincount(labels, length=target.K)
    point_weights = target.weights[labels] / counts[labels]
    log_b = jnp.log(point_weights)
    return y, log_b, labels


def target_nll(flow, params, target, key, n_samples=6000):
    x, _ = target.sample(key, n_samples)
    return float(-jnp.mean(flow.log_prob(params, x)))


def train_ess_gated_normalized_hybrid(
    flow,
    init_params,
    target,
    key,
    total_steps=300,
    batch_size=384,
    lr=6e-4,
    eps=0.5,
    alpha_stage1=0.8,
    alpha_stage2=0.1,
    ema_decay=0.95,
    ess_threshold=0.25,
    min_warmup=100,
    check_every=10,
    coverage_points_per_mode=48,
    n_iter=60,
):
    max_coverage_points = max(1, batch_size // target.K)
    coverage_points_per_mode = min(coverage_points_per_mode, max_coverage_points)

    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)

    losses = []
    raw_kls = []
    raw_sinks = []
    alphas = []
    rare_target_counts = []
    ess_steps = []
    ess_values = []
    ema_kl = None
    ema_sink = None
    switched = False
    switch_step = total_steps

    @jax.jit
    def warmup_step(params, state, model_key, target_key, scale_kl, scale_sink):
        y, log_b, labels = stratified_target_batch(target, target_key, batch_size, coverage_points_per_mode)

        def loss_fn(p):
            x, log_q_old = flow.sample(p, model_key, batch_size)
            log_p = target.log_prob(x)
            kl_term = forward_kl_loss(p, flow, x, log_q_old, log_p)
            sink_term = sinkhorn_divergence(x, y, log_u, log_b, eps=eps, n_iter=n_iter)
            norm_kl = kl_term / scale_kl
            norm_sink = sink_term / scale_sink
            loss = (1.0 - alpha_stage1) * norm_kl + alpha_stage1 * norm_sink
            return loss, (kl_term, sink_term, labels)

        (loss, (kl_term, sink_term, labels)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss, kl_term, sink_term, labels

    @jax.jit
    def refine_step(params, state, model_key, target_key, scale_kl, scale_sink):
        y, labels = target.sample(target_key, batch_size)

        def loss_fn(p):
            x, log_q_old = flow.sample(p, model_key, batch_size)
            log_p = target.log_prob(x)
            kl_term = forward_kl_loss(p, flow, x, log_q_old, log_p)
            sink_term = sinkhorn_divergence(x, y, log_u, log_u, eps=eps, n_iter=n_iter)
            norm_kl = kl_term / scale_kl
            norm_sink = sink_term / scale_sink
            loss = (1.0 - alpha_stage2) * norm_kl + alpha_stage2 * norm_sink
            return loss, (kl_term, sink_term, labels)

        (loss, (kl_term, sink_term, labels)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss, kl_term, sink_term, labels

    for step in range(total_steps):
        if step % check_every == 0:
            key, ke = jr.split(key)
            ess = ess_ratio(flow, params, target, ke)
            ess_steps.append(step)
            ess_values.append(ess)
            if (not switched) and step >= min_warmup and ess >= ess_threshold:
                switched = True
                switch_step = step

        scale_kl = 1.0 if ema_kl is None else max(ema_kl, 1e-6)
        scale_sink = 1.0 if ema_sink is None else max(ema_sink, 1e-6)
        key, km, kt = jr.split(key, 3)
        if switched:
            params, state, loss, raw_kl, raw_sink, labels = refine_step(params, state, km, kt, scale_kl, scale_sink)
            alpha = alpha_stage2
        else:
            params, state, loss, raw_kl, raw_sink, labels = warmup_step(params, state, km, kt, scale_kl, scale_sink)
            alpha = alpha_stage1

        raw_kl = float(raw_kl)
        raw_sink = float(raw_sink)
        ema_kl = raw_kl if ema_kl is None else ema_decay * ema_kl + (1.0 - ema_decay) * raw_kl
        ema_sink = raw_sink if ema_sink is None else ema_decay * ema_sink + (1.0 - ema_decay) * raw_sink

        losses.append(float(loss))
        raw_kls.append(raw_kl)
        raw_sinks.append(raw_sink)
        alphas.append(alpha)
        rare_target_counts.append(int(np.asarray(jnp.sum(labels == 1))))

    diagnostics = {
        "losses": np.asarray(losses),
        "raw_kls": np.asarray(raw_kls),
        "raw_sinks": np.asarray(raw_sinks),
        "alphas": np.asarray(alphas),
        "ess_steps": np.asarray(ess_steps),
        "ess_values": np.asarray(ess_values),
        "switch_step": int(switch_step),
        "rare_target_counts": np.asarray(rare_target_counts),
        "ess_threshold": float(ess_threshold),
        "min_warmup": int(min_warmup),
        "coverage_points_per_mode": int(coverage_points_per_mode),
    }
    return params, diagnostics


def run_method(flow, init_params, target, method, seed):
    train_key = jr.PRNGKey(seed)
    eval_key = jr.PRNGKey(seed + 1000)
    nll_key = jr.PRNGKey(seed + 2000)

    if method == "kl":
        params, diag = train_kl(flow, init_params, target, train_key)
        diagnostics = {"losses": np.asarray(diag), "switch_step": np.nan}
    elif method == "sinkhorn":
        params, diag = train_sinkhorn(flow, init_params, target, train_key, batch_size=384, n_steps=300, eps=0.5)
        diagnostics = {"losses": np.asarray(diag), "switch_step": np.nan}
    elif method == "hybrid":
        params, diagnostics = train_normalized_two_stage(
            flow,
            init_params,
            target,
            train_key,
            stage1_steps=120,
            stage2_steps=130,
            batch_size=384,
            lr=6e-4,
            eps=0.45,
            alpha_stage1=0.8,
            alpha_stage2=0.1,
            ema_decay=0.95,
            n_iter=60,
        )
        diagnostics["switch_step"] = np.nan
    elif method == "ess_hybrid":
        params, diagnostics = train_ess_gated_normalized_hybrid(
            flow,
            init_params,
            target,
            train_key,
            total_steps=300,
            batch_size=384,
            lr=6e-4,
            eps=0.5,
            alpha_stage1=0.8,
            alpha_stage2=0.1,
            ema_decay=0.95,
            ess_threshold=0.25,
            min_warmup=100,
            check_every=10,
            coverage_points_per_mode=48,
            n_iter=60,
        )
    else:
        raise ValueError(method)

    samples, _ = flow.sample(params, eval_key, 12000)
    masses = estimate_mode_mass(samples, target)
    rare_mass = float(masses[1])
    true_mass = float(np.asarray(target.weights)[1])
    rare_abs_error = abs(rare_mass - true_mass)
    nll = target_nll(flow, params, target, nll_key)
    return {
        "params": params,
        "samples": np.asarray(samples),
        "rare_mass": rare_mass,
        "rare_abs_error": rare_abs_error,
        "target_nll": nll,
        "diagnostics": diagnostics,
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
            switch_steps = np.array([r["switch_step"] for r in group], dtype=float)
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
                    "mean_switch_step": float(np.nanmean(switch_steps)) if np.any(~np.isnan(switch_steps)) else np.nan,
                }
            )
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(target, seed0_artifacts, summary_rows, out_path):
    xlim = (-4, 12)
    ylim = (-4, 12)
    xx, yy = np.meshgrid(np.linspace(*xlim, 250), np.linspace(*ylim, 250))
    grid = jnp.array(np.stack([xx.ravel(), yy.ravel()], axis=-1), dtype=jnp.float32)
    dens = np.exp(np.asarray(target.log_prob(grid))).reshape(xx.shape)

    method_order = ["KL", "Sinkhorn", "Hybrid", "ESS-gated normalized hybrid"]
    colors = {
        "KL": "#d95f02",
        "Sinkhorn": "#1b9e77",
        "Hybrid": "#7570b3",
        "ESS-gated normalized hybrid": "#e7298a",
    }

    fig, axes = plt.subplots(3, 4, figsize=(20, 13))

    for col, method in enumerate(method_order):
        art = seed0_artifacts[method]
        ax = axes[0, col]
        ax.contourf(xx, yy, dens, levels=18, cmap="Greens", alpha=0.25)
        ax.scatter(art["samples"][:, 0], art["samples"][:, 1], s=7, alpha=0.35, color=colors[method])
        ax.scatter(np.asarray(target.means[:, 0]), np.asarray(target.means[:, 1]), marker="x", s=140, color="black")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"{method}\nrare mass={art['rare_mass']:.6g}")

    for col, method in enumerate(method_order):
        art = seed0_artifacts[method]
        ax = axes[1, col]
        diag = art["diagnostics"]
        ax.plot(diag["losses"], color=colors[method], linewidth=1.8, label="total loss")
        if "raw_kls" in diag:
            ax.plot(diag["raw_kls"], color="#66a61e", linewidth=1.0, alpha=0.8, label="raw KL")
            ax.plot(diag["raw_sinks"], color="#a6761d", linewidth=1.0, alpha=0.8, label="raw Sinkhorn")
        ax.grid(alpha=0.25)
        ax.set_title(f"{method} training")
        ax.set_xlabel("Step")
        ax.legend(fontsize=8)

    summary_by_method = {row["method"]: row for row in summary_rows}
    ax = axes[2, 0]
    means = [summary_by_method[method]["mean_rare_mass"] for method in method_order]
    stds = [summary_by_method[method]["std_rare_mass"] for method in method_order]
    ax.bar(range(len(method_order)), means, yerr=stds, color=[colors[m] for m in method_order], alpha=0.8)
    ax.axhline(float(np.asarray(target.weights)[1]), color="black", linestyle="--", linewidth=1.2, label="true rare mass")
    ax.set_xticks(range(len(method_order)))
    ax.set_xticklabels(["KL", "Sink", "Hybrid", "ESS-hybrid"], rotation=20)
    ax.set_title("Rare-mass summary across seeds")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    diag = seed0_artifacts["ESS-gated normalized hybrid"]["diagnostics"]
    ax = axes[2, 1]
    ax.plot(diag["ess_steps"], diag["ess_values"], color=colors["ESS-gated normalized hybrid"], linewidth=2)
    ax.axhline(diag["ess_threshold"], color="black", linestyle="--", linewidth=1.2, label="ESS threshold")
    ax.axvline(diag["switch_step"], color="#666666", linestyle=":", linewidth=1.2, label="switch")
    ax.set_title("ESS ratio over time (seed 0)")
    ax.set_xlabel("Step")
    ax.set_ylabel("ESS / n")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2, 2]
    ax.plot(diag["raw_kls"], color="#66a61e", linewidth=1.5, label="raw KL")
    ax.plot(diag["raw_sinks"], color="#a6761d", linewidth=1.5, label="raw Sinkhorn")
    ax.axvline(diag["switch_step"], color="#666666", linestyle=":", linewidth=1.2, label="switch")
    ax.set_title("ESS-gated hybrid raw losses")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2, 3]
    ax.plot(diag["rare_target_counts"], color=colors["ESS-gated normalized hybrid"], linewidth=1.5)
    ax.axvline(diag["switch_step"], color="#666666", linestyle=":", linewidth=1.2, label="switch")
    ax.set_title("Rare target points per batch")
    ax.set_xlabel("Step")
    ax.set_ylabel("count(label == rare)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(
        "Target-sampled rare-event benchmark: coverage-aware Sinkhorn warmup vs no-coverage failure mode",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run():
    geometry = Geometry(name="rw_1e-4", rare_weight=1e-4)
    methods = [
        ("kl", "KL"),
        ("sinkhorn", "Sinkhorn"),
        ("hybrid", "Hybrid"),
        ("ess_hybrid", "ESS-gated normalized hybrid"),
    ]
    seeds = [0, 1, 2, 3, 4]
    rows = []
    seed0_artifacts = {}

    regime = Regime(
        rare_weight=geometry.rare_weight,
        mean2=geometry.mean2,
        cov_scale=geometry.cov_scale,
    )
    target = make_target(regime)

    print("Main benchmark uses real target-side batches for Sinkhorn-based methods.")
    print("The self-resampled pseudo-target setup remains an ablation in fair_kl_vs_hybrid.py.\n")

    for seed in seeds:
        init_key = jr.PRNGKey(10_000 + seed)
        flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
        init_params = flow.init(init_key, jr.normal(init_key, (8, 2)))
        for method_key, method_label in methods:
            metrics = run_method(flow, init_params, target, method_key, seed + 100 * methods.index((method_key, method_label)))
            row = {
                "geometry": geometry.name,
                "rare_weight": geometry.rare_weight,
                "mean2": geometry.mean2,
                "cov_scale": geometry.cov_scale,
                "seed": seed,
                "method": method_label,
                "rare_mass": metrics["rare_mass"],
                "rare_abs_error": metrics["rare_abs_error"],
                "target_nll": metrics["target_nll"],
                "switch_step": metrics["diagnostics"].get("switch_step", np.nan),
            }
            rows.append(row)
            print(
                f"{geometry.name:8s} seed={seed} method={method_label:26s} "
                f"rare_mass={metrics['rare_mass']:.6g} "
                f"abs_err={metrics['rare_abs_error']:.6g} "
                f"nll={metrics['target_nll']:.4f} "
                f"switch={row['switch_step']}"
            )
            if seed == 0:
                seed0_artifacts[method_label] = {
                    "samples": metrics["samples"],
                    "rare_mass": metrics["rare_mass"],
                    "diagnostics": metrics["diagnostics"],
                }

    summary = summarize(rows, [label for _, label in methods])
    write_csv("coverage_aware_eval_runs.csv", rows)
    write_csv("coverage_aware_eval_summary.csv", summary)
    make_plot(target, seed0_artifacts, summary, "coverage_aware_benchmark.png")

    print("\nSummary")
    for row in summary:
        switch_text = "n/a" if np.isnan(row["mean_switch_step"]) else f"{row['mean_switch_step']:.1f}"
        print(
            f"{row['geometry']:8s} {row['method']:26s} "
            f"mass={row['mean_rare_mass']:.6g}±{row['std_rare_mass']:.2g} "
            f"abs_err={row['mean_rare_abs_error']:.6g}±{row['std_rare_abs_error']:.2g} "
            f"nll={row['mean_target_nll']:.4f}±{row['std_target_nll']:.3g} "
            f"switch={switch_text}"
        )

    hybrid_row = next(row for row in summary if row["method"] == "Hybrid")
    ess_row = next(row for row in summary if row["method"] == "ESS-gated normalized hybrid")
    if ess_row["mean_rare_abs_error"] < hybrid_row["mean_rare_abs_error"]:
        print("\nResult: ESS-gated normalized hybrid beats the normalized hybrid baseline on mean rare abs error.")
    else:
        print("\nResult: ESS-gated normalized hybrid does not beat the normalized hybrid baseline on mean rare abs error.")

    print(
        "Interpretation: without target-side coverage, self-resampled pseudo-targets recycle the NF support and miss the distant rare mode. "
        "The target-sampled coverage-aware method makes that failure mode explicit and preserves rare-mode signal in the warmup, "
        "but under the current 1e-4 benchmark settings it is not yet stronger than the existing normalized hybrid baseline."
    )
    print("saved: coverage_aware_eval_runs.csv")
    print("saved: coverage_aware_eval_summary.csv")
    print("saved: coverage_aware_benchmark.png")


if __name__ == "__main__":
    run()
