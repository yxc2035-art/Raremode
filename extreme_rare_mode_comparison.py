import argparse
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


def train_forward_kl(flow, init_params, target, key, n_steps=700, batch_size=192, lr=2e-3):
    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    losses = []
    @jax.jit
    def step(params, state, key):
        x, log_q_old = flow.sample(params, key, batch_size)
        log_p = target.log_prob(x)
        loss, grads = jax.value_and_grad(lambda p: forward_kl_loss(p, flow, x, log_q_old, log_p))(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss
    for _ in range(n_steps):
        key, k = jr.split(key)
        params, state, loss = step(params, state, k)
        losses.append(float(loss))
    return params, np.asarray(losses)


def train_sinkhorn(flow, init_params, target, key, n_steps=1400, batch_size=320, lr=1.0e-3, eps=0.25):
    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    losses = []
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)
    @jax.jit
    def step(params, state, model_key, target_key):
        y, _ = target.sample(target_key, batch_size)
        def loss_fn(p):
            x, _ = flow.sample(p, model_key, batch_size)
            return sinkhorn_divergence(x, y, log_u, log_u, eps=eps, n_iter=60)
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss
    for _ in range(n_steps):
        key, km, kt = jr.split(key, 3)
        params, state, loss = step(params, state, km, kt)
        losses.append(float(loss))
    return params, np.asarray(losses)


def estimate_mode_mass(samples: jnp.ndarray, target: GaussianMixture):
    diff = samples[:, None, :] - target.means[None, :, :]
    maha = jnp.einsum("nkd,kde,nke->nk", diff, target.inv_covs, diff)
    labels = np.asarray(jnp.argmin(maha, axis=1))
    counts = np.bincount(labels, minlength=target.K)
    return counts / counts.sum()


def make_plot(target, kl_samples, sink_samples, kl_losses, sink_losses, kl_mass, sink_mass, out_path):
    xlim = (-4, 12)
    ylim = (-4, 12)
    xx, yy = np.meshgrid(np.linspace(*xlim, 250), np.linspace(*ylim, 250))
    grid = jnp.array(np.stack([xx.ravel(), yy.ravel()], axis=-1), dtype=jnp.float32)
    dens = np.exp(np.asarray(target.log_prob(grid))).reshape(xx.shape)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))
    ax1, ax2, ax3 = axes
    ax1.plot(kl_losses, color="#d95f02", label="KL")
    ax1.plot(sink_losses, color="#1b9e77", label="Sinkhorn")
    ax1.set_title("Training loss")
    ax1.legend()
    ax1.grid(alpha=0.25)
    ax2.contourf(xx, yy, dens, levels=18, cmap="Greens", alpha=0.25)
    ax2.scatter(kl_samples[:,0], kl_samples[:,1], s=7, alpha=0.35, color="#d95f02")
    ax2.scatter(np.asarray(target.means[:,0]), np.asarray(target.means[:,1]), marker="x", s=140, color="black")
    ax2.set_title(f"Forward KL collapses\nrare mass={kl_mass[1]:.4f}")
    ax3.contourf(xx, yy, dens, levels=18, cmap="Greens", alpha=0.25)
    ax3.scatter(sink_samples[:,0], sink_samples[:,1], s=7, alpha=0.35, color="#1b9e77")
    ax3.scatter(np.asarray(target.means[:,0]), np.asarray(target.means[:,1]), marker="x", s=140, color="black")
    ax3.set_title(f"Sinkhorn recovers rare mode\nrare mass={sink_mass[1]:.4f}")
    for ax in [ax2, ax3]:
        ax.set_xlim(xlim); ax.set_ylim(ylim)
    rare_weight = float(np.asarray(target.weights)[1])
    fig.suptitle(f"Extreme rare-mode benchmark: target rare mass = {rare_weight:.1e}", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run(seed=0, rare_weight=1e-2, out_path=None):
    target = GaussianMixture(
        means=jnp.array([[0.0, 0.0], [7.0, 7.0]], dtype=jnp.float32),
        covs=jnp.array([[[0.7, 0.0], [0.0, 0.7]], [[0.7, 0.0], [0.0, 0.7]]], dtype=jnp.float32),
        weights=jnp.array([1.0 - rare_weight, rare_weight], dtype=jnp.float32),
    )
    key = jr.PRNGKey(seed)
    key, ki, kk, ks, ke1, ke2 = jr.split(key, 6)
    flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
    dummy = jr.normal(ki, (8, 2))
    init_params = flow.init(ki, dummy)
    params_kl, kl_losses = train_forward_kl(flow, init_params, target, kk)
    params_sink, sink_losses = train_sinkhorn(flow, init_params, target, ks)
    kl_samples, _ = flow.sample(params_kl, ke1, 4000)
    sink_samples, _ = flow.sample(params_sink, ke2, 4000)
    kl_mass = estimate_mode_mass(kl_samples, target)
    sink_mass = estimate_mode_mass(sink_samples, target)
    if out_path is None:
        suffix = f"{rare_weight:.0e}".replace("-", "m").replace("+", "")
        out_path = f"extreme_rare_mode_comparison_rare_{suffix}.png"
    make_plot(target, np.asarray(kl_samples), np.asarray(sink_samples), kl_losses, sink_losses, kl_mass, sink_mass, out_path)
    print("target mass:", np.round(np.asarray(target.weights), 4))
    print("KL mass    :", np.round(kl_mass, 4))
    print("Sink mass  :", np.round(sink_mass, 4))
    print("saved      :", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rare-weight", type=float, default=1e-2)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run(seed=args.seed, rare_weight=args.rare_weight, out_path=args.out)
