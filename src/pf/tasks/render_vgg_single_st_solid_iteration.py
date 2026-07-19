"""Render one saved single-ST solid-mask calibration iteration."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp

from src.pf.calibration import vgg_bridge
from src.pf.calibration.vgg_rate_objective import make_interval_objective
from src.pf.tasks.calibrate_vgg_soft_boundary import _scalar_diagnostics
from src.pf.tasks.vgg_single_st_solid_rate_common import _save_boundary_figure


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--start-iteration", type=int, default=200)
    parser.add_argument("--end-iteration", type=int, default=300)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vgg-device", default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--bbox", type=int, nargs=4, default=(0, 151, 22, 179))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _select_index(history, iteration, start_iteration, end_iteration):
    iterations = history["iteration"].astype(onp.int64)
    if iteration is not None:
        matches = onp.flatnonzero(iterations == iteration)
        if len(matches) != 1:
            raise ValueError(f"iteration {iteration} is not unique in saved history")
        return int(matches[0])
    selected = onp.flatnonzero(
        (iterations >= start_iteration) & (iterations <= end_iteration)
    )
    if not len(selected):
        raise ValueError(
            f"no saved iterations in [{start_iteration}, {end_iteration}]"
        )
    return int(selected[onp.argmin(history["total_loss"][selected])])


def main():
    args = _parse_args()
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    history_path = args.result_dir / "numpy" / "parameter_history.npz"
    with onp.load(history_path) as saved:
        history = {name: saved[name] for name in saved.files}
    index = _select_index(
        history,
        args.iteration,
        args.start_iteration,
        args.end_iteration,
    )
    iteration = int(history["iteration"][index])
    q = np.asarray(
        [
            onp.log(history["m_g_scale"][index]),
            onp.log(history["kappa_g_scale"][index]),
            history["rate_relative"][index],
        ],
        dtype=np.float32,
    )

    figures_dir = args.result_dir / "figures"
    numpy_dir = args.result_dir / "numpy"
    reports_dir = args.result_dir / "reports"
    figure_path = figures_dir / f"boundary_comparison_best_i{iteration}.png"
    state_path = numpy_dir / f"best_state_summary_i{iteration}.npz"
    report_path = reports_dir / f"best_state_summary_i{iteration}.json"
    outputs = (figure_path, state_path, report_path)
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")

    vgg_bridge.configure(
        device=args.vgg_device,
        bbox=tuple(args.bbox),
        image_size=args.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(args.n_steps, args.chunk)
    functions = make_interval_objective(
        problem,
        vgg_bridge,
        target,
        rate_penalty_weight=float(history["rate_penalty_weight"][index]),
        seed=args.seed,
        boundary_beta=float(history["boundary_beta"][index]),
    )
    diagnostics_fn = jax.jit(functions["diagnostics"])
    diagnostics = diagnostics_fn(q, jax.random.PRNGKey(args.seed))
    jax.block_until_ready(diagnostics)

    figures_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    _save_boundary_figure(
        figure_path,
        target,
        diagnostics,
        problem,
        f"best iter {iteration}",
    )
    onp.savez(
        state_path,
        selection_iteration=onp.asarray(iteration),
        selection_total_loss=onp.asarray(history["total_loss"][index]),
        boundary_beta=onp.asarray(history["boundary_beta"][index]),
        q=onp.asarray(q),
        agi_a=onp.asarray(diagnostics["agi_a"]),
        agi_b=onp.asarray(diagnostics["agi_b"]),
        soft_boundary=onp.asarray(diagnostics["soft_boundary"]),
        hard_boundary=onp.asarray(diagnostics["hard_boundary"]),
        soft_roi=onp.asarray(diagnostics["soft_roi"]),
        hard_roi=onp.asarray(diagnostics["hard_roi"]),
        experimental_roi=onp.asarray(target["real_roi_np"]),
        orientation_ids=onp.asarray(diagnostics["orientation_ids"]),
    )
    report = {
        "selection": (
            f"minimum total_loss in [{args.start_iteration}, {args.end_iteration}]"
            if args.iteration is None
            else "explicit iteration"
        ),
        "iteration": iteration,
        "total_loss": float(history["total_loss"][index]),
        "objective_vgg_loss": float(history["objective_vgg_loss"][index]),
        "rate_penalty_loss": float(history["rate_penalty_loss"][index]),
        "m_g": float(history["m_g"][index]),
        "kappa_g": float(history["kappa_g"][index]),
        "rate_scale": float(history["rate_scale"][index]),
        "m_g_scale": float(history["m_g_scale"][index]),
        "kappa_g_scale": float(history["kappa_g_scale"][index]),
        "rate_scale_scale": float(history["rate_scale_scale"][index]),
        "rate_relative": float(history["rate_relative"][index]),
        "boundary_beta": float(history["boundary_beta"][index]),
        "diagnostics": _scalar_diagnostics(diagnostics),
        "outputs": {
            "figure": str(figure_path),
            "state": str(state_path),
        },
    }
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
