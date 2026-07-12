"""Full Example-2 power optimization through pure-soft nucleation."""
import argparse
import json
import os
import pickle
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import numpy as onp
import optax

from src.legacy.ex2_design import init_mlp, mlp_power
from src.legacy.pf_sim.ex2_forward import DT, N_STEPS, P_ground_truth, build_ex2_forward
from src.legacy.pf_sim.soft_nucleation import (
    DEFAULT_SOFT_NUCLEATION_CONFIG,
    make_soft_nucleation_forward,
    make_soft_nucleation_noise,
)


DEFAULT_OUT_DIR = "data/local_results/ex2_soft_nucleation_opt_full_300"


def _save_checkpoint(out_dir, iteration, params, opt_state, power, power_gt, losses, mismatch):
    numpy_dir = os.path.join(out_dir, "numpy")
    os.makedirs(numpy_dir, exist_ok=True)
    onp.save(os.path.join(numpy_dir, "power_latest.npy"), onp.asarray(power))
    onp.save(os.path.join(numpy_dir, "power_ground_truth.npy"), onp.asarray(power_gt))
    onp.save(os.path.join(numpy_dir, "loss_history.npy"), onp.asarray(losses, dtype=onp.float64))
    onp.save(os.path.join(numpy_dir, "mismatch_history.npy"), onp.asarray(mismatch, dtype=onp.float64))
    with open(os.path.join(numpy_dir, "optimizer_latest.pkl"), "wb") as stream:
        pickle.dump(
            {
                "iteration": int(iteration),
                "params": jax.device_get(params),
                "opt_state": jax.device_get(opt_state),
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def _render(out_dir, t_grid, power, power_gt, losses, mismatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = os.path.join(out_dir, "figures")
    os.makedirs(figure_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(power_gt), "k--", lw=2, label="ground truth")
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(power), "C1-", lw=2, label="optimized")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("power (W)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, "ex2_soft_nucleation_power.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].plot(onp.arange(len(losses)), losses)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].grid(alpha=0.3)
    if mismatch:
        mismatch_array = onp.asarray(mismatch)
        axes[1].plot(mismatch_array[:, 0], mismatch_array[:, 1], "o-")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("whole-domain mismatch (%)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, "ex2_soft_nucleation_convergence.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(n_iters=300, out_dir=DEFAULT_OUT_DIR, seed=0):
    for folder in ("logs", "numpy", "reports", "figures"):
        os.makedirs(os.path.join(out_dir, folder), exist_ok=True)

    forward = build_ex2_forward(scale="full", n_steps=N_STEPS, chunk=50)
    noise = make_soft_nucleation_noise(
        seed,
        forward.y0,
        forward.num_oris,
        DEFAULT_SOFT_NUCLEATION_CONFIG,
    )
    simulate = make_soft_nucleation_forward(
        forward.y0,
        forward.get_T_step,
        forward.rhs_with_T,
        N_STEPS,
        forward.dt,
        forward.nc_args,
        forward.num_oris,
        forward.grid_shape,
        noise,
        chunk=50,
        config=DEFAULT_SOFT_NUCLEATION_CONFIG,
    )
    t_grid = np.arange(N_STEPS + 1, dtype=np.float32) * DT
    power_gt = P_ground_truth(t_grid)
    print(
        f"full pure-soft-nucleation optimization: cells={forward.y0.shape[0]} "
        f"grid={forward.grid_shape} orientations={forward.num_oris} steps={N_STEPS} "
        f"iterations={n_iters} seed={seed}",
        flush=True,
    )

    target_start = time.time()
    eta_target = simulate(power_gt)
    target_ids = np.argmax(eta_target, axis=1)
    target_ids.block_until_ready()
    target_onehot = jax.nn.one_hot(target_ids, forward.num_oris, dtype=forward.y0.dtype)
    del eta_target
    onp.save(os.path.join(out_dir, "numpy", "target_orientation_ids.npy"), onp.asarray(target_ids))
    print(f"target forward seconds={time.time() - target_start:.3f}", flush=True)

    def loss_fn(params):
        power = mlp_power(params, t_grid)
        eta = simulate(power)
        return optax.softmax_cross_entropy(eta * 1e5, target_onehot).mean()

    def mismatch_fn(params):
        eta = simulate(mlp_power(params, t_grid))
        return np.mean((np.argmax(eta, axis=1) != target_ids).astype(np.float32)) * 100.0

    params = init_mlp(jax.random.PRNGKey(0))
    warmup = max(1, min(50, n_iters // 4))
    schedule = optax.warmup_cosine_decay_schedule(3e-3, 1e-2, warmup, n_iters, 5e-4)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(params)
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    mismatch_jit = jax.jit(mismatch_fn)
    losses = []
    mismatch_history = []
    start = time.time()

    for iteration in range(n_iters):
        loss, gradient = value_and_grad(params)
        updates, opt_state = optimizer.update(gradient, opt_state, params)
        params = optax.apply_updates(params, updates)
        loss_value = float(loss)
        losses.append(loss_value)
        if iteration % 20 == 0 or iteration == n_iters - 1:
            mismatch = float(mismatch_jit(params))
            mismatch_history.append((iteration, mismatch))
            power = mlp_power(params, t_grid)
            _save_checkpoint(
                out_dir,
                iteration,
                params,
                opt_state,
                power,
                power_gt,
                losses,
                mismatch_history,
            )
            print(
                f"iteration={iteration:04d} loss={loss_value:.9e} mismatch={mismatch:.6f}% "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )
        else:
            print(
                f"iteration={iteration:04d} loss={loss_value:.9e} elapsed={time.time() - start:.1f}s",
                flush=True,
            )

    power = mlp_power(params, t_grid)
    power.block_until_ready()
    elapsed = time.time() - start
    _save_checkpoint(
        out_dir,
        n_iters - 1,
        params,
        opt_state,
        power,
        power_gt,
        losses,
        mismatch_history,
    )
    _render(out_dir, t_grid, power, power_gt, losses, mismatch_history)
    report = {
        "model": "full ex2 pure-soft nucleation optimization",
        "grid_shape": list(forward.grid_shape),
        "num_orientations": int(forward.num_oris),
        "n_steps": N_STEPS,
        "iterations": int(n_iters),
        "seed": int(seed),
        "soft_nucleation_config": DEFAULT_SOFT_NUCLEATION_CONFIG._asdict(),
        "loss": "softmax_cross_entropy(eta * 1e5, target_onehot)",
        "final_loss": float(losses[-1]),
        "final_mismatch_percent": float(mismatch_history[-1][1]),
        "elapsed_seconds": float(elapsed),
    }
    report_path = os.path.join(out_dir, "reports", "ex2_soft_nucleation_opt_report.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"optimization complete; report={report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ns = parser.parse_args()
    run(ns.iters, ns.out_dir, ns.seed)


if __name__ == "__main__":
    main()
