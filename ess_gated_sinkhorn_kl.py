import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from normalized_two_stage_hybrid import Regime, make_target, train_kl, train_normalized_two_stage, train_sinkhorn
from extreme_rare_mode_comparison import RealNVP, estimate_mode_mass, forward_kl_loss, sinkhorn_divergence


def ess_ratio(flow, params, target, key, n=1024):
    x, log_q = flow.sample(params, key, n)
    log_p = target.log_prob(x)
    log_w = log_p - log_q
    log_w = log_w - jax.scipy.special.logsumexp(log_w)
    w = jnp.exp(log_w)
    ess = 1.0 / jnp.sum(w**2)
    return float(ess / n)


def stratified_target_batch(target, key, batch_size, coverage_points_per_mode):
    """Build a target batch with guaranteed local coverage around every mode."""
    n_cover = target.K * coverage_points_per_mode
    n_random = batch_size - n_cover
    key_random, key_cover = jr.split(key)

    y_random, labels_random = target.sample(key_random, n_random)

    labels_cover = jnp.repeat(jnp.arange(target.K), coverage_points_per_mode)
    eps = jr.normal(key_cover, shape=(n_cover, target.D))
    y_cover = target.means[labels_cover] + jnp.einsum(
        "nij,nj->ni", target.chols[labels_cover], eps
    )

    y = jnp.concatenate([y_random, y_cover], axis=0)
    labels = jnp.concatenate([labels_random, labels_cover], axis=0)

    counts = jnp.bincount(labels, length=target.K)
    point_weights = target.weights[labels] / counts[labels]
    return y, jnp.log(point_weights)


def train_ess_gated(
    flow,
    init_params,
    target,
    key,
    total_steps=360,
    batch_size=384,
    lr=7e-4,
    eps=0.55,
    ess_threshold=0.25,
    min_warmup=80,
    check_every=10,
    coverage_points_per_mode=48,
):
    max_coverage_points = max(1, batch_size // target.K)
    coverage_points_per_mode = min(coverage_points_per_mode, max_coverage_points)

    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)
    switched = False
    switch_step = total_steps

    @jax.jit
    def sink_step(params, state, km, kt):
        y, log_b = stratified_target_batch(
            target, kt, batch_size, coverage_points_per_mode
        )

        def loss_fn(p):
            x, _ = flow.sample(p, km, batch_size)
            return sinkhorn_divergence(x, y, log_u, log_b, eps=eps, n_iter=60)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state

    @jax.jit
    def kl_step(params, state, k):
        x, log_q_old = flow.sample(params, k, batch_size)
        log_p = target.log_prob(x)
        loss, grads = jax.value_and_grad(lambda p: forward_kl_loss(p, flow, x, log_q_old, log_p))(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state

    for step in range(total_steps):
        if (not switched) and step >= min_warmup and step % check_every == 0:
            key, ke = jr.split(key)
            if ess_ratio(flow, params, target, ke) >= ess_threshold:
                switched = True
                switch_step = step
        if switched:
            key, k = jr.split(key)
            params, state = kl_step(params, state, k)
        else:
            key, km, kt = jr.split(key, 3)
            params, state = sink_step(params, state, km, kt)

    return params, switch_step


def run(seed=0, eval_samples=100_000):
    regime = Regime(rare_weight=1e-4, mean2=5.4, cov_scale=1.2)
    target = make_target(regime)
    flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)

    init_key = jr.PRNGKey(seed + 100)
    init_params = flow.init(init_key, jr.normal(init_key, (8, 2)))

    params_kl, _ = train_kl(flow, init_params, target, jr.PRNGKey(seed + 200))
    params_sink, _ = train_sinkhorn(flow, init_params, target, jr.PRNGKey(seed + 201))
    params_hybrid, _ = train_normalized_two_stage(flow, init_params, target, jr.PRNGKey(seed + 202))
    params_ess, switch_step = train_ess_gated(flow, init_params, target, jr.PRNGKey(seed + 203))

    target_mass = float(np.asarray(target.weights)[1])
    for name, params, eval_seed in [
        ("KL", params_kl, seed + 300),
        ("Sinkhorn", params_sink, seed + 301),
        ("Hybrid", params_hybrid, seed + 302),
        ("ESS-gated", params_ess, seed + 303),
    ]:
        samples, _ = flow.sample(params, jr.PRNGKey(eval_seed), eval_samples)
        rare_mass = float(estimate_mode_mass(samples, target)[1])
        print(f"{name:10s} rare_mass={rare_mass:.6g} abs_err={abs(rare_mass - target_mass):.6g}")
    print("switch_step =", switch_step)
    print("eval_samples =", eval_samples)


if __name__ == "__main__":
    run()
