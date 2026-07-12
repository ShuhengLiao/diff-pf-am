"""Optimize the full Ex2 power schedule through Yang2021 nucleation."""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp
import optax

from src.legacy.ex2_design import init_mlp, mlp_power
from src.legacy.pf_sim import ex2_forward as ex2
from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_repro import (
    DEFAULT_CONFIG,
    _build_ex2,
    make_yang2021_forward,
)


def _save_checkpoint(out_dir, iteration, params, opt_state, power, power_gt,
                     losses, mismatch):
    numpy_dir = out_dir / "numpy"
    onp.save(numpy_dir / "power_latest.npy", onp.asarray(power))
    onp.save(numpy_dir / "power_ground_truth.npy", onp.asarray(power_gt))
    onp.save(numpy_dir / "loss_history.npy", onp.asarray(losses, dtype=onp.float64))
    onp.save(
        numpy_dir / "mismatch_history.npy",
        onp.asarray(mismatch, dtype=onp.float64),
    )
    with (numpy_dir / "optimizer_latest.pkl").open("wb") as stream:
        pickle.dump(
            {
                "iteration": int(iteration),
                "params": jax.device_get(params),
                "opt_state": jax.device_get(opt_state),
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def _render(out_dir, mode, t_grid, power, power_gt, losses, mismatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = out_dir / "figures"
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(power_gt), "k--", lw=2,
            label="ground truth")
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(power), "C1-", lw=2,
            label="optimized")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("power (W)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / f"yang2021_ex2_{mode}_power.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].plot(onp.arange(len(losses)), losses)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].grid(alpha=0.3)
    mismatch_array = onp.asarray(mismatch)
    axes[1].plot(mismatch_array[:, 0], mismatch_array[:, 1], "o-")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("whole-domain mismatch (%)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figure_dir / f"yang2021_ex2_{mode}_convergence.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def run(mode, n_iters, out_dir, seed, rate_scale, scale="full", n_steps=None):
    if mode not in ("paper_diff", "paper_soft"):
        raise ValueError("mode must be 'paper_diff' or 'paper_soft'")
    for folder in ("logs", "numpy", "reports", "figures"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    n_steps = ex2.N_STEPS if n_steps is None else int(n_steps)
    _, _, y0, get_T_step, rhs_with_T, nc_args, grid_shape = _build_ex2(
        scale, n_steps
    )
    config = DEFAULT_CONFIG._replace(rate_scale=rate_scale)
    simulate = make_yang2021_forward(
        y0,
        get_T_step,
        rhs_with_T,
        n_steps,
        ex2.DT,
        nc_args,
        y0.shape[1],
        grid_shape,
        mode=mode,
        config=config,
        seed=seed,
    )
    t_grid = np.arange(n_steps + 1, dtype=np.float32) * ex2.DT
    power_gt = ex2.P_ground_truth(t_grid)
    print(
        f"Yang2021 Ex2 optimization mode={mode} cells={y0.shape[0]} "
        f"grid={grid_shape} orientations={y0.shape[1]} steps={n_steps} "
        f"iterations={n_iters} seed={seed} rate_scale={rate_scale}",
        flush=True,
    )

    target_start = time.time()
    eta_target = simulate(power_gt)
    target_ids = np.argmax(eta_target, axis=1)
    target_ids.block_until_ready()
    target_onehot = jax.nn.one_hot(target_ids, y0.shape[1], dtype=y0.dtype)
    del eta_target
    onp.save(out_dir / "numpy" / "target_orientation_ids.npy", onp.asarray(target_ids))
    print(f"target forward seconds={time.time() - target_start:.3f}", flush=True)

    def loss_fn(params):
        eta = simulate(mlp_power(params, t_grid))
        return optax.softmax_cross_entropy(eta * 1e5, target_onehot).mean()

    def mismatch_fn(params):
        eta = simulate(mlp_power(params, t_grid))
        return np.mean((np.argmax(eta, axis=1) != target_ids).astype(np.float32)) * 100.0

    params = init_mlp(jax.random.PRNGKey(0))
    if n_iters == 1:
        schedule = 1e-2
    else:
        warmup = min(max(1, n_iters // 4), 50, n_iters - 1)
        schedule = optax.warmup_cosine_decay_schedule(
            3e-3, 1e-2, warmup, n_iters, 5e-4
        )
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
                out_dir, iteration, params, opt_state, power, power_gt,
                losses, mismatch_history,
            )
            print(
                f"iteration={iteration:04d} loss={loss_value:.9e} "
                f"mismatch={mismatch:.6f}% elapsed={time.time() - start:.1f}s",
                flush=True,
            )
        else:
            print(
                f"iteration={iteration:04d} loss={loss_value:.9e} "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )

    power = mlp_power(params, t_grid)
    power.block_until_ready()
    elapsed = time.time() - start
    _save_checkpoint(
        out_dir, n_iters - 1, params, opt_state, power, power_gt,
        losses, mismatch_history,
    )
    _render(out_dir, mode, t_grid, power, power_gt, losses, mismatch_history)
    report = {
        "model": "Yang2021 full Ex2 power optimization",
        "mode": mode,
        "grid_shape": list(grid_shape),
        "num_orientations": int(y0.shape[1]),
        "scale": scale,
        "n_steps": n_steps,
        "iterations": int(n_iters),
        "seed": int(seed),
        "config": config._asdict(),
        "loss": "softmax_cross_entropy(eta * 1e5, target_onehot)",
        "final_loss": float(losses[-1]),
        "final_mismatch_percent": float(mismatch_history[-1][1]),
        "elapsed_seconds": float(elapsed),
    }
    report_path = out_dir / "reports" / f"yang2021_ex2_{mode}_opt_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"optimization complete; report={report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paper_diff", "paper_soft"))
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate-scale", type=float, default=0.001)
    parser.add_argument("--scale", choices=tuple(ex2.SCALES), default="full")
    parser.add_argument("--n-steps", type=int, default=ex2.N_STEPS)
    parser.add_argument("--out-dir", type=Path, required=True)
    ns = parser.parse_args()
    if ns.iters < 1 or ns.n_steps < 1:
        parser.error("--iters and --n-steps must be positive")
    run(
        ns.mode, ns.iters, ns.out_dir, ns.seed, ns.rate_scale,
        ns.scale, ns.n_steps,
    )


if __name__ == "__main__":
    main()
