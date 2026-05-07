"""Self-resampled pseudo-target ablation.

This script keeps the no-target-sampling setup explicit as an ablation:
Sinkhorn and hybrid recycle NF samples into pseudo-target clouds, so they
cannot reliably discover a distant rare mode without external coverage.
The target-sampled main benchmark lives in coverage_aware_rare_event_benchmark.py.
"""

import math
from dataclasses import dataclass
from typing import Any, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Params = Any

BATCH_SIZE = 384
N_STEPS = 300
LR = 6e-4
GRAD_CLIP = 10.0
EPS = 0.45
N_ITER = 60
ALPHA = 0.5
RARE_THRESHOLD = 1e-5
N_EVAL = 12_000


@dataclass
class GaussianMixture:
    means: jnp.ndarray
    covs: jnp.ndarray
    weights: jnp.ndarray

    def __post_init__(self):
        self.K, self.D = self.means.shape
        self.chols = jnp.linalg.cholesky(self.covs)
        self.inv_covs = jnp.linalg.inv(self.covs)
        self.log_dets = jnp.linalg.slogdet(self.covs)[1]
        self.log_norm = -0.5 * (self.D * jnp.log(2.0 * jnp.pi) + self.log_dets)

    def log_prob(self, x: jnp.ndarray) -> jnp.ndarray:
        x = jnp.atleast_2d(x)
        diff = x[:, None, :] - self.means[None, :, :]
        maha = jnp.einsum("nkd,kde,nke->nk", diff, self.inv_covs, diff)
        comp = self.log_norm[None, :] - 0.5 * maha
        out = jax.scipy.special.logsumexp(comp + jnp.log(self.weights)[None, :], axis=1)
        return out if x.shape[0] > 1 else out[0]

    def sample(self, key: jnp.ndarray, n: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        key_idx, key_eps = jr.split(key)
        idx = jr.choice(key_idx, self.K, shape=(n,), p=self.weights)
        eps = jr.normal(key_eps, shape=(n, self.D))
        x = self.means[idx] + jnp.einsum("nij,nj->ni", self.chols[idx], eps)
        return x, idx


class AffineBlock(nn.Module):
    hidden_dim: int
    split_dim: int
    total_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray, reverse: bool = False):
        x1, x2 = x[..., : self.split_dim], x[..., self.split_dim :]
        h = nn.tanh(nn.Dense(self.hidden_dim)(x1))
        h = nn.tanh(nn.Dense(self.hidden_dim)(h))
        log_scale = 0.8 * jnp.tanh(nn.Dense(self.total_dim - self.split_dim)(h))
        shift = nn.Dense(self.total_dim - self.split_dim)(h)
        if reverse:
            y2 = (x2 - shift) * jnp.exp(-log_scale)
            log_det = -jnp.sum(log_scale, axis=-1)
        else:
            y2 = x2 * jnp.exp(log_scale) + shift
            log_det = jnp.sum(log_scale, axis=-1)
        return jnp.concatenate([x1, y2], axis=-1), log_det


class RealNVP(nn.Module):
    dim: int
    n_layers: int = 6
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, z: jnp.ndarray, reverse: bool = False):
        split_dim = self.dim // 2
        x = z
        total_log_det = jnp.zeros(z.shape[:-1])
        layer_ids = range(self.n_layers)
        if reverse:
            layer_ids = reversed(list(layer_ids))
        for layer_id in layer_ids:
            if layer_id % 2 == 1:
                x = jnp.flip(x, axis=-1)
            x, ld = AffineBlock(self.hidden_dim, split_dim, self.dim, name=f"block_{layer_id}")(x, reverse=reverse)
            if layer_id % 2 == 1:
                x = jnp.flip(x, axis=-1)
            total_log_det = total_log_det + ld
        return x, total_log_det

    def sample(self, params: Params, key: jnp.ndarray, n: int):
        z = jr.normal(key, shape=(n, self.dim))
        x, log_det = self.apply(params, z, reverse=False)
        log_pz = -0.5 * (self.dim * jnp.log(2.0 * jnp.pi) + jnp.sum(z**2, axis=-1))
        return x, log_pz - log_det

    def log_prob(self, params: Params, x: jnp.ndarray):
        z, log_det_inv = self.apply(params, x, reverse=True)
        log_pz = -0.5 * (self.dim * jnp.log(2.0 * jnp.pi) + jnp.sum(z**2, axis=-1))
        return log_pz + log_det_inv


def cost_matrix_sq(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    a2 = jnp.sum(a**2, axis=-1)[:, None]
    b2 = jnp.sum(b**2, axis=-1)[None, :]
    return a2 + b2 - 2.0 * (a @ b.T)


def sinkhorn_iterations(cost: jnp.ndarray, log_a: jnp.ndarray, log_b: jnp.ndarray, eps: float, n_iter: int):
    f = jnp.zeros(cost.shape[0])
    g = jnp.zeros(cost.shape[1])
    def body(carry, _):
        f, g = carry
        g = eps * log_b - eps * jax.scipy.special.logsumexp((f[:, None] - cost) / eps, axis=0)
        f = eps * log_a - eps * jax.scipy.special.logsumexp((g[None, :] - cost) / eps, axis=1)
        return (f, g), None
    (f, g), _ = jax.lax.scan(body, (f, g), xs=None, length=n_iter)
    return f, g


def sinkhorn_divergence(x: jnp.ndarray, y: jnp.ndarray, log_a: jnp.ndarray, log_b: jnp.ndarray, eps: float = 0.25, n_iter: int = 60):
    def entropic(log_a, log_b, cost):
        f, g = sinkhorn_iterations(cost, log_a, log_b, eps, n_iter)
        return jnp.dot(jnp.exp(log_a), f) + jnp.dot(jnp.exp(log_b), g)
    c_xy = cost_matrix_sq(x, y)
    c_xx = cost_matrix_sq(x, x)
    y_sg = jax.lax.stop_gradient(y)
    c_yy = cost_matrix_sq(y_sg, y_sg)
    return 2 * entropic(log_a, log_b, c_xy) - entropic(log_a, log_a, c_xx) - entropic(log_b, log_b, c_yy)


def forward_kl_loss(params, flow, x_batch, log_q_old, log_p):
    log_q_new = flow.log_prob(params, x_batch)
    log_w = log_p - log_q_old
    log_w = log_w - jax.scipy.special.logsumexp(log_w)
    w = jnp.exp(log_w)
    return -jnp.sum(w * log_q_new)


def estimate_mode_mass(samples: jnp.ndarray, target: GaussianMixture):
    diff = samples[:, None, :] - target.means[None, :, :]
    maha = jnp.einsum("nkd,kde,nke->nk", diff, target.inv_covs, diff)
    labels = np.asarray(jnp.argmin(maha, axis=1))
    counts = np.bincount(labels, minlength=target.K)
    return counts / counts.sum()


def make_target():
    return GaussianMixture(
        means=jnp.array([[0.0, 0.0], [5.4, 5.4]], dtype=jnp.float32),
        covs=jnp.array(
            [
                [[1.2, 0.0], [0.0, 1.2]],
                [[1.2, 0.0], [0.0, 1.2]],
            ],
            dtype=jnp.float32,
        ),
        weights=jnp.array([1.0 - 1e-4, 1e-4], dtype=jnp.float32),
    )


def make_optimizer():
    return optax.chain(
        optax.clip_by_global_norm(GRAD_CLIP),
        optax.adam(LR),
    )


def normalized_importance_weights(log_p, log_q):
    log_w = log_p - log_q
    log_w = log_w - jax.scipy.special.logsumexp(log_w)
    w = jnp.exp(log_w)
    probs = w + 1e-8
    probs = probs / jnp.sum(probs)
    return w, probs


def train_kl_only(flow, init_params, target, key, n_steps=N_STEPS, batch_size=BATCH_SIZE):
    opt = make_optimizer()
    params = init_params
    state = opt.init(params)
    losses = []

    @jax.jit
    def step(params, state, key):
        x, log_q = flow.sample(params, key, batch_size)
        log_p = target.log_prob(x)

        def loss_fn(p):
            return forward_kl_loss(p, flow, x, log_q, log_p)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss

    for _ in range(n_steps):
        key, step_key = jr.split(key)
        params, state, loss = step(params, state, step_key)
        losses.append(float(loss))

    return params, {"losses": np.asarray(losses)}


def train_sinkhorn_only(flow, init_params, target, key, n_steps=N_STEPS, batch_size=BATCH_SIZE):
    opt = make_optimizer()
    params = init_params
    state = opt.init(params)
    losses = []
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)

    @jax.jit
    def step(params, state, key):
        key_nf, key_resample, key_fresh = jr.split(key, 3)
        x, log_q = flow.sample(params, key_nf, batch_size)
        log_p = target.log_prob(x)
        _, probs = normalized_importance_weights(log_p, log_q)
        indices = jr.choice(key_resample, batch_size, shape=(batch_size,), p=probs)
        y_target = jax.lax.stop_gradient(x[indices])

        def loss_fn(p):
            x_fresh, _ = flow.sample(p, key_fresh, batch_size)
            return sinkhorn_divergence(x_fresh, y_target, log_u, log_u, eps=EPS, n_iter=N_ITER)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss

    for _ in range(n_steps):
        key, step_key = jr.split(key)
        params, state, loss = step(params, state, step_key)
        losses.append(float(loss))

    return params, {"losses": np.asarray(losses)}


def train_hybrid(flow, init_params, target, key, n_steps=N_STEPS, batch_size=BATCH_SIZE, alpha=ALPHA):
    opt = make_optimizer()
    params = init_params
    state = opt.init(params)
    losses = []
    raw_kls = []
    raw_sinks = []
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)

    @jax.jit
    def step(params, state, key):
        key_nf, key_resample, key_fresh = jr.split(key, 3)
        x, log_q = flow.sample(params, key_nf, batch_size)
        log_p = target.log_prob(x)
        _, probs = normalized_importance_weights(log_p, log_q)
        indices = jr.choice(key_resample, batch_size, shape=(batch_size,), p=probs)
        y_target = jax.lax.stop_gradient(x[indices])

        def loss_fn(p):
            kl_term = forward_kl_loss(p, flow, x, log_q, log_p)
            x_fresh, _ = flow.sample(p, key_fresh, batch_size)
            sink_term = sinkhorn_divergence(x_fresh, y_target, log_u, log_u, eps=EPS, n_iter=N_ITER)
            loss = (1.0 - alpha) * kl_term + alpha * sink_term
            return loss, (kl_term, sink_term)

        (loss, (kl_term, sink_term)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss, kl_term, sink_term

    for _ in range(n_steps):
        key, step_key = jr.split(key)
        params, state, loss, kl_term, sink_term = step(params, state, step_key)
        losses.append(float(loss))
        raw_kls.append(float(kl_term))
        raw_sinks.append(float(sink_term))

    return params, {
        "losses": np.asarray(losses),
        "raw_kls": np.asarray(raw_kls),
        "raw_sinks": np.asarray(raw_sinks),
    }


def summarize(results):
    methods = ["KL only", "Sinkhorn only", "KL + Sinkhorn"]
    print("Method              | Rare mode found (>1e-5) | Mean rare mass | Std rare mass")
    print("-------------------------------------------------------------------------------")
    for method in methods:
        masses = np.asarray(results[method]["rare_masses"], dtype=float)
        found = int(np.sum(masses > RARE_THRESHOLD))
        print(f"{method:19s} | {found:2d} / 20                 | {masses.mean():.6g}      | {masses.std():.6g}")


def print_hybrid_diagnostics(results):
    raw_kls = np.asarray(results["KL + Sinkhorn"]["seed0_diag"]["raw_kls"], dtype=float)
    raw_sinks = np.asarray(results["KL + Sinkhorn"]["seed0_diag"]["raw_sinks"], dtype=float)
    print("\nHybrid diagnostics (seed 0)")
    print(f"  raw KL:       start={raw_kls[0]:.6g} end={raw_kls[-1]:.6g} mean={raw_kls.mean():.6g}")
    print(f"  raw Sinkhorn: start={raw_sinks[0]:.6g} end={raw_sinks[-1]:.6g} mean={raw_sinks.mean():.6g}")


def make_results_plot(target, seed0_artifacts, out_path):
    xlim = (-4, 12)
    ylim = (-4, 12)
    xx, yy = np.meshgrid(np.linspace(*xlim, 250), np.linspace(*ylim, 250))
    grid = jnp.array(np.stack([xx.ravel(), yy.ravel()], axis=-1), dtype=jnp.float32)
    dens = np.exp(np.asarray(target.log_prob(grid))).reshape(xx.shape)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    method_order = ["KL only", "Sinkhorn only", "KL + Sinkhorn"]
    colors = {
        "KL only": "#d95f02",
        "Sinkhorn only": "#1b9e77",
        "KL + Sinkhorn": "#7570b3",
    }

    for col, method in enumerate(method_order):
        art = seed0_artifacts[method]
        ax = axes[0, col]
        ax.contourf(xx, yy, dens, levels=18, cmap="Greens", alpha=0.25)
        samples = art["samples"]
        ax.scatter(samples[:, 0], samples[:, 1], s=7, alpha=0.35, color=colors[method])
        ax.scatter(np.asarray(target.means[:, 0]), np.asarray(target.means[:, 1]), marker="x", s=140, color="black")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"{method}\nrare mass={art['rare_mass']:.6g}")

    for col, method in enumerate(method_order):
        art = seed0_artifacts[method]
        ax = axes[1, col]
        ax.plot(art["diag"]["losses"], color=colors[method], linewidth=1.8, label="total loss")
        if method == "KL + Sinkhorn":
            ax.plot(art["diag"]["raw_kls"], color="#e7298a", linewidth=1.0, alpha=0.75, label="raw KL")
            ax.plot(art["diag"]["raw_sinks"], color="#66a61e", linewidth=1.0, alpha=0.75, label="raw Sinkhorn")
        ax.set_title(f"{method} loss")
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Fair KL vs Hybrid comparison without target sampling", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_experiment():
    target = make_target()
    results = {
        "KL only": {"rare_masses": [], "seed0_diag": None},
        "Sinkhorn only": {"rare_masses": [], "seed0_diag": None},
        "KL + Sinkhorn": {"rare_masses": [], "seed0_diag": None},
    }
    seed0_artifacts = {}

    for seed in range(20):
        master_key = jr.PRNGKey(seed)
        init_key, kl_key, sink_key, hybrid_key, kl_eval_key, sink_eval_key, hybrid_eval_key = jr.split(master_key, 7)

        flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
        init_params = flow.init(init_key, jr.normal(init_key, (8, 2)))

        params_kl, diag_kl = train_kl_only(flow, init_params, target, kl_key)
        params_sink, diag_sink = train_sinkhorn_only(flow, init_params, target, sink_key)
        params_hybrid, diag_hybrid = train_hybrid(flow, init_params, target, hybrid_key)

        methods = [
            ("KL only", params_kl, diag_kl, kl_eval_key),
            ("Sinkhorn only", params_sink, diag_sink, sink_eval_key),
            ("KL + Sinkhorn", params_hybrid, diag_hybrid, hybrid_eval_key),
        ]

        for method_name, params, diag, eval_key in methods:
            samples, _ = flow.sample(params, eval_key, N_EVAL)
            rare_mass = float(estimate_mode_mass(samples, target)[1])
            results[method_name]["rare_masses"].append(rare_mass)
            if seed == 0:
                seed0_artifacts[method_name] = {
                    "samples": np.asarray(samples),
                    "rare_mass": rare_mass,
                    "diag": diag,
                }
                results[method_name]["seed0_diag"] = diag

        print(
            f"seed={seed:02d} "
            f"KL={results['KL only']['rare_masses'][-1]:.6g} "
            f"Sinkhorn={results['Sinkhorn only']['rare_masses'][-1]:.6g} "
            f"Hybrid={results['KL + Sinkhorn']['rare_masses'][-1]:.6g}",
            flush=True,
        )

    summarize(results)
    print_hybrid_diagnostics(results)
    out_path = "fair_kl_vs_hybrid_results.png"
    make_results_plot(target, seed0_artifacts, out_path)
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    run_experiment()
