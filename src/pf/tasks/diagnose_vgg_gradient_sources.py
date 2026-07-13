"""Ablate recurrent backward paths in the full VGG calibration gradient."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as onp

from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import initial_q, make_objective
from src.pf.nucleation.straight_through import apply_nucleation_st
from src.pf.solver import initialize_state
from src.pf.state import PFState


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_gradient_sources")
VARIANTS = (
    "allen_cahn_backward",
    "detach_soft_state",
    "detach_soft_hazard",
    "detach_soft_activation",
    "detach_soft_melted",
    "detach_soft_nucleus",
    "detach_eta",
    "detach_eta_and_soft_state",
)
SOFT_FIELD_BY_VARIANT = {
    "detach_soft_hazard": "hazard",
    "detach_soft_activation": "activation_prev",
    "detach_soft_melted": "melted_occupancy",
    "detach_soft_nucleus": "nucleus_occupancy",
}


def _stop_gradient_tree(values):
    return jax.tree_util.tree_map(jax.lax.stop_gradient, values)


def make_variant_simulator(temperature_at_step, n_steps, config, chunk, variant):
    rhs = make_allen_cahn_rhs(config)

    def simulate(initial_eta, process_inputs, parameters, rng_key):
        state = initialize_state(
            initial_eta, temperature_at_step(0, process_inputs), rng_key, config
        )

        def step_fn(carry, step_id):
            eta_input = carry.eta
            soft_input = carry.soft
            if variant in ("detach_eta", "detach_eta_and_soft_state"):
                eta_input = jax.lax.stop_gradient(eta_input)
            if variant in ("detach_soft_state", "detach_eta_and_soft_state"):
                soft_input = _stop_gradient_tree(soft_input)
            elif variant in SOFT_FIELD_BY_VARIANT:
                field = SOFT_FIELD_BY_VARIANT[variant]
                soft_input = soft_input._replace(
                    **{field: jax.lax.stop_gradient(getattr(soft_input, field))}
                )
            state_input = PFState(
                eta=eta_input,
                temperature_prev=carry.temperature_prev,
                rng_key=carry.rng_key,
                hard=carry.hard,
                soft=soft_input,
            )
            eta_ac = allen_cahn_step(
                state_input.eta,
                state_input.temperature_prev,
                parameters,
                config,
                rhs=rhs,
            )
            temperature_next = temperature_at_step(step_id + 1, process_inputs)
            eta_st, hard_state, soft_state, _ = apply_nucleation_st(
                state_input,
                eta_ac,
                temperature_next,
                parameters,
                config,
                step_id + 1,
            )
            if variant == "allen_cahn_backward":
                eta_next = eta_ac + jax.lax.stop_gradient(eta_st - eta_ac)
            else:
                eta_next = eta_st
            return PFState(
                eta=eta_next,
                temperature_prev=temperature_next.reshape((-1,)),
                rng_key=carry.rng_key,
                hard=hard_state,
                soft=soft_state,
            )

        return remat_scan(step_fn, state, n_steps, chunk)

    return simulate


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    report_path = namespace.out_dir / "reports" / f"{namespace.variant}.json"
    if report_path.exists() and not namespace.overwrite:
        raise SystemExit(f"{report_path} already exists; pass --overwrite to replace it")

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    problem["simulate"] = make_variant_simulator(
        problem["temperature_at_step"],
        namespace.n_steps,
        problem["config"],
        namespace.chunk,
        namespace.variant,
    )
    functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )

    start = time.time()
    (loss, aux), gradient = value_and_grad(initial_q())
    jax.block_until_ready((loss, aux, gradient))
    gradient_host = onp.asarray(gradient, dtype=onp.float64)
    report = {
        "variant": namespace.variant,
        "n_steps": namespace.n_steps,
        "chunk": namespace.chunk,
        "loss": float(loss),
        "gradient_q": gradient_host.tolist(),
        "gradient_q_norm": float(onp.linalg.norm(gradient_host)),
        "gradient_q_max_abs": float(onp.max(onp.abs(gradient_host))),
        "gradient_all_finite": bool(onp.all(onp.isfinite(gradient_host))),
        "soft_boundary_density": float(aux["soft_boundary_density"]),
        "hard_nucleus_fraction": float(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": float(aux["soft_nucleus_fraction"]),
        "melted_fraction": float(aux["melted_fraction"]),
        "elapsed_seconds": time.time() - start,
        "devices": [str(device) for device in jax.devices()],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-beta", type=float, default=50.0)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
