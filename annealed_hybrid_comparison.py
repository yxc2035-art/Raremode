import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from extreme_rare_mode_comparison import (
    GaussianMixture,
    RealNVP,
    estimate_mode_mass,
    forward_kl_loss,
    sinkhorn_divergence,
)


@dataclass
class Regime:
    rare_weight: float
    mean2: float
    cov_scale: float = 1.2


def make_target(regime: Regime) -> GaussianMixture:
    return GaussianMixture(
        means=jnp.array([[0.0, 0.0], [regime.mean2, regime.mean2]], dtype=jnp.float32),
        covs=jnp.array(
            [
                [[regime.cov_scale, 0.0], [0.0, regime.cov_scale]],
                [[regime.cov_scale, 0.0], [0.0, regime.cov_scale]],
            ],
            dtype=jnp.float32,
        ),
        weights=jnp.array([1.0 - regime.rare_weight, regime.rare_weight], dtype=jnp.float32),
    )


def train_kl(flow, init_params, target, key, n_steps=250, batch_size=384, lr=2e-3):
    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)

    @jax.jit
    def step(params, state, key):
        x, log_q_old = flow.sample(params, key, batch_size)
        log_p = target.log_prob(x)
        loss, grads = jax.value_and_grad(lambda p: forward_kl_loss(p, flow, x, log_q_old, log_p))(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state

    for _ in range(n_steps):
        key, k = jr.split(key)
        params, state = step(params, state, k)
    return params


def train_sinkhorn(flow, init_params, target, key, n_steps=600, batch_size=512, lr=6e-4, eps=0.7, n_iter=60):
    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)

    @jax.jit
    def step(params, state, model_key, target_key):
        y, _ = target.sample(target_key, batch_size)

        def loss_fn(p):
            x, _ = flow.sample(p, model_key, batch_size)
            return sinkhorn_divergence(x, y, log_u, log_u, eps=eps, n_iter=n_iter)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state

    for _ in range(n_steps):
        key, km, kt = jr.split(key, 3)
        params, state = step(params, state, km, kt)
    return params


def train_normalized_two_stage(
    flow,
    init_params,
    target,
    key,
    stage1_steps=120,
    stage2_steps=130,
    batch_size=384,
    lr=6e-4,
    eps=0.45,
    alpha_stage1=0.8,
    alpha_stage2=0.1,
    ema_decay=0.95,
    n_iter=60,
):
    opt = optax.adam(lr)
    params = init_params
    state = opt.init(params)
    log_u = jnp.full((batch_size,), -math.log(batch_size), dtype=jnp.float32)
    ema_kl = None
    ema_sink = None

    @jax.jit
    def step(params, state, model_key, target_key, alpha, scale_kl, scale_sink):
        y, _ = target.sample(target_key, batch_size)

        def loss_fn(p):
            x, log_q_old = flow.sample(p, model_key, batch_size)
            log_p = target.log_prob(x)
            kl_term = forward_kl_loss(p, flow, x, log_q_old, log_p)
            sink_term = sinkhorn_divergence(x, y, log_u, log_u, eps=eps, n_iter=n_iter)
            norm_kl = kl_term / scale_kl
            norm_sink = sink_term / scale_sink
            loss = (1.0 - alpha) * norm_kl + alpha * norm_sink
            return loss, (kl_term, sink_term)

        (loss, (kl_term, sink_term)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, kl_term, sink_term

    total_steps = stage1_steps + stage2_steps
    for step_idx in range(total_steps):
        alpha = alpha_stage1 if step_idx < stage1_steps else alpha_stage2
        scale_kl = 1.0 if ema_kl is None else max(ema_kl, 1e-6)
        scale_sink = 1.0 if ema_sink is None else max(ema_sink, 1e-6)
        key, km, kt = jr.split(key, 3)
        params, state, raw_kl, raw_sink = step(params, state, km, kt, alpha, scale_kl, scale_sink)
        raw_kl = float(raw_kl)
        raw_sink = float(raw_sink)
        ema_kl = raw_kl if ema_kl is None else ema_decay * ema_kl + (1.0 - ema_decay) * raw_kl
        ema_sink = raw_sink if ema_sink is None else ema_decay * ema_sink + (1.0 - ema_decay) * raw_sink
    return params


def train_annealed_hybrid(flow, init_params, regimes, key):
    params = init_params
    for stage_idx, regime in enumerate(regimes):
        target = make_target(regime)
        key, stage_key = jr.split(key)
        if stage_idx < len(regimes) - 1:
            params = train_normalized_two_stage(
                flow,
                params,
                target,
                stage_key,
                stage1_steps=80,
                stage2_steps=60,
                batch_size=384,
                lr=6e-4,
                eps=0.45,
                alpha_stage1=0.8,
                alpha_stage2=0.2,
            )
        else:
            params = train_normalized_two_stage(
                flow,
                params,
                target,
                stage_key,
                stage1_steps=100,
                stage2_steps=120,
                batch_size=384,
                lr=6e-4,
                eps=0.45,
                alpha_stage1=0.7,
                alpha_stage2=0.1,
            )
    return params


def run(seed=0):
    final_regime = Regime(rare_weight=1e-4, mean2=5.4, cov_scale=1.2)
    anneal_path = [
        Regime(rare_weight=5e-3, mean2=4.6, cov_scale=1.2),
        Regime(rare_weight=1e-3, mean2=5.0, cov_scale=1.2),
        final_regime,
    ]
    final_target = make_target(final_regime)

    ki = jr.PRNGKey(seed + 101)
    kk = jr.PRNGKey(seed + 201)
    ks = jr.PRNGKey(seed + 202)
    kh = jr.PRNGKey(seed + 203)
    ka = jr.PRNGKey(seed + 204)
    ek = jr.PRNGKey(seed + 301)
    es = jr.PRNGKey(seed + 302)
    eh = jr.PRNGKey(seed + 303)
    ea = jr.PRNGKey(seed + 304)
    flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
    init_params = flow.init(ki, jr.normal(ki, (8, 2)))

    params_kl = train_kl(flow, init_params, final_target, kk)
    params_sink = train_sinkhorn(flow, init_params, final_target, ks)
    params_hybrid = train_normalized_two_stage(flow, init_params, final_target, kh)
    params_annealed = train_annealed_hybrid(flow, init_params, anneal_path, ka)

    eval_n = 12000
    kl_samples, _ = flow.sample(params_kl, ek, eval_n)
    sink_samples, _ = flow.sample(params_sink, es, eval_n)
    hybrid_samples, _ = flow.sample(params_hybrid, eh, eval_n)
    annealed_samples, _ = flow.sample(params_annealed, ea, eval_n)

    target_mass = float(np.asarray(final_target.weights)[1])
    methods = {
        "KL alone": estimate_mode_mass(kl_samples, final_target),
        "Sinkhorn alone": estimate_mode_mass(sink_samples, final_target),
        "Hybrid": estimate_mode_mass(hybrid_samples, final_target),
        "Hybrid+annealing": estimate_mode_mass(annealed_samples, final_target),
    }

    print("Final target:", np.asarray(final_target.weights))
    for name, mass in methods.items():
        rare_mass = float(mass[1])
        print(f"{name:17s}: {mass}  rare_abs_error={abs(rare_mass - target_mass):.6g}")


if __name__ == "__main__":
    run()
