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
    rare_weight: float = 1e-4
    mean2: float = 5.4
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


def train_sinkhorn(flow, init_params, target, key, n_steps=600, batch_size=512, lr=6e-4, eps=0.7, n_iter=60):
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
            return sinkhorn_divergence(x, y, log_u, log_u, eps=eps, n_iter=n_iter)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss

    for _ in range(n_steps):
        key, km, kt = jr.split(key, 3)
        params, state, loss = step(params, state, km, kt)
        losses.append(float(loss))
    return params, np.asarray(losses)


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
    losses = []
    alphas = []
    raw_kls = []
    raw_sinks = []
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
        return params, state, loss, kl_term, sink_term

    total_steps = stage1_steps + stage2_steps
    for step_idx in range(total_steps):
        alpha = alpha_stage1 if step_idx < stage1_steps else alpha_stage2
        scale_kl = 1.0 if ema_kl is None else max(ema_kl, 1e-6)
        scale_sink = 1.0 if ema_sink is None else max(ema_sink, 1e-6)
        key, km, kt = jr.split(key, 3)
        params, state, loss, raw_kl, raw_sink = step(params, state, km, kt, alpha, scale_kl, scale_sink)
        raw_kl = float(raw_kl)
        raw_sink = float(raw_sink)
        ema_kl = raw_kl if ema_kl is None else ema_decay * ema_kl + (1.0 - ema_decay) * raw_kl
        ema_sink = raw_sink if ema_sink is None else ema_decay * ema_sink + (1.0 - ema_decay) * raw_sink
        losses.append(float(loss))
        alphas.append(alpha)
        raw_kls.append(raw_kl)
        raw_sinks.append(raw_sink)

    diagnostics = {
        "losses": np.asarray(losses),
        "alphas": np.asarray(alphas),
        "raw_kls": np.asarray(raw_kls),
        "raw_sinks": np.asarray(raw_sinks),
    }
    return params, diagnostics


def run(seed=0):
    regime = Regime()
    target = make_target(regime)
    key = jr.PRNGKey(seed)
    key, ki, kk, ks, kh, ek, es, eh = jr.split(key, 8)
    flow = RealNVP(dim=2, n_layers=6, hidden_dim=64)
    init_params = flow.init(ki, jr.normal(ki, (8, 2)))

    params_kl, kl_losses = train_kl(flow, init_params, target, kk)
    params_sink, sink_losses = train_sinkhorn(flow, init_params, target, ks)
    params_hybrid, hybrid_diag = train_normalized_two_stage(flow, init_params, target, kh)

    eval_n = 12000
    kl_samples, _ = flow.sample(params_kl, ek, eval_n)
    sink_samples, _ = flow.sample(params_sink, es, eval_n)
    hybrid_samples, _ = flow.sample(params_hybrid, eh, eval_n)

    kl_mass = estimate_mode_mass(kl_samples, target)
    sink_mass = estimate_mode_mass(sink_samples, target)
    hybrid_mass = estimate_mode_mass(hybrid_samples, target)

    print("Normalized two-stage hybrid regime")
    print("  rare_weight =", regime.rare_weight)
    print("  mean2       =", [regime.mean2, regime.mean2])
    print("  cov_scale   =", regime.cov_scale)
    print("Masses:")
    print("  Target  :", np.asarray(target.weights))
    print("  KL      :", kl_mass)
    print("  Sinkhorn:", sink_mass)
    print("  Hybrid  :", hybrid_mass)
    print("Budget:")
    print("  KL      : 250 x 384")
    print("  Sinkhorn: 600 x 512")
    print("  Hybrid  : 250 x 384")
    print("Stability proxies:")
    print("  Sinkhorn loss std      :", float(sink_losses.std()))
    print("  Sinkhorn last100 std   :", float(sink_losses[-100:].std()))
    print("  Hybrid norm loss std   :", float(hybrid_diag['losses'].std()))
    print("  Hybrid last100 std     :", float(hybrid_diag['losses'][-100:].std()))
    print("  Hybrid raw KL std      :", float(hybrid_diag['raw_kls'].std()))
    print("  Hybrid raw Sink std    :", float(hybrid_diag['raw_sinks'].std()))


if __name__ == "__main__":
    run()
