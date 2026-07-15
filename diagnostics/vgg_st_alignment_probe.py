"""Compare straight-through gradients with finite changes of hard/soft VGG losses."""

import argparse
import json
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import make_objective


DEFAULT_LOG = Path(
    "data/local_results/pf/vgg_image_st_comparison_20260715/"
    "image_st/logs/calibration.log"
)
DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_st_alignment_probe")
BASE_SCALES = np.asarray([1.0, 1.0, 3.0e-3], dtype=np.float64)
ROW_PATTERN = re.compile(
    r"iteration=(\d+) loss=([0-9.eE+-]+) m=([0-9.eE+-]+) "
    r"k=([0-9.eE+-]+) rate=([0-9.eE+-]+) grad_norm=([0-9.eE+-]+)"
)


def _q_from_log(path):
    matches = [
        match
        for match in (ROW_PATTERN.search(line) for line in path.read_text().splitlines())
        if match is not None
    ]
    if not matches:
        raise ValueError(f"no calibration rows found in {path}")
    iteration, loss, m_scale, kappa_scale, rate, gradient_norm = (
        float(value) for value in matches[-1].groups()
    )
    scales = np.asarray([m_scale, kappa_scale, rate], dtype=np.float64) / BASE_SCALES
    return {
        "iteration": int(iteration),
        "logged_loss": loss,
        "logged_gradient_norm": gradient_norm,
        "scales": scales,
        "q": np.log(scales),
    }


def save_alignment_figure(path, report, calibration_log):
    matches = [
        match
        for match in (
            ROW_PATTERN.search(line) for line in calibration_log.read_text().splitlines()
        )
        if match is not None
    ]
    history = np.asarray(
        [[float(value) for value in match.groups()] for match in matches],
        dtype=np.float64,
    )
    iteration = history[:, 0]
    loss = history[:, 1]
    window = min(21, len(loss))
    moving_loss = np.convolve(loss, np.ones(window) / window, mode="valid")
    moving_iteration = iteration[window - 1 :]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(iteration, loss, color="0.75", linewidth=0.8, label="hard loss")
    axes[0, 0].plot(moving_iteration, moving_loss, color="C0", linewidth=2, label=f"{window}-step mean")
    best = int(np.argmin(loss))
    axes[0, 0].scatter(iteration[best], loss[best], color="C2", label=f"best {int(iteration[best])}")
    axes[0, 0].set_title("Running image-ST hard loss")
    axes[0, 0].set_ylabel("VGG loss")
    axes[0, 0].legend(fontsize=8)

    parameter_scales = history[:, 2:5].copy()
    parameter_scales[:, 2] /= 3.0e-3
    for index, label in enumerate(("m_g", "kappa_g", "rate_scale")):
        axes[0, 1].plot(iteration, parameter_scales[:, index], label=label)
    axes[0, 1].set_title("Parameters move while hard loss stays flat")
    axes[0, 1].set_ylabel("relative scale")
    axes[0, 1].legend(fontsize=8)

    gradients = report["gradients_q"]
    labels = ("m_g", "kappa_g", "rate")
    x = np.arange(3)
    width = 0.19
    for offset, (key, label) in enumerate(
        (
            ("finite_difference_hard", "hard finite difference"),
            ("image_st", "image-ST gradient"),
            ("finite_difference_soft", "soft finite difference"),
            ("soft_st", "soft-ST gradient"),
        )
    ):
        axes[1, 0].bar(
            x + (offset - 1.5) * width,
            gradients[key],
            width,
            label=label,
        )
    axes[1, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_title("ST versus finite-change directions")
    axes[1, 0].set_ylabel("d loss / d log-scale")
    axes[1, 0].legend(fontsize=7)

    alignment = report["alignment"]
    cosine_labels = ("image-ST vs hard FD", "soft-ST vs soft FD", "soft FD vs hard FD")
    cosine_values = (
        alignment["image_st_vs_finite_difference_hard_cosine"],
        alignment["soft_st_vs_finite_difference_soft_cosine"],
        alignment["finite_difference_soft_vs_hard_cosine"],
    )
    axes[1, 1].bar(
        cosine_labels,
        cosine_values,
        color=["C2" if value >= 0.0 else "C3" for value in cosine_values],
    )
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 1].set_ylim(-1.0, 1.0)
    axes[1, 1].tick_params(axis="x", rotation=15)
    axes[1, 1].set_title("Directional cosine at the probed point")

    for axis in axes.flat:
        axis.set_xlabel("iteration" if axis in axes[0] else "")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else None


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    source = _q_from_log(namespace.calibration_log)
    q_host = source["q"]
    q = jnp.asarray(q_host, dtype=jnp.float32)
    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    soft_functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
        image_st=False,
    )
    image_st_functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
        image_st=True,
    )

    def loss_pair(q_value):
        state = soft_functions["state_from_q"](q_value)
        soft_boundary = soft_functions["soft_boundary_from_eta"](state.eta)
        hard_boundary = soft_functions["hard_boundary_from_eta"](state.eta)
        return jnp.stack(
            (
                vgg_bridge.jax_forward_loss_only(soft_boundary),
                vgg_bridge.jax_forward_loss_only(hard_boundary),
            )
        )

    pair_fn = jax.jit(loss_pair)
    soft_value_and_grad = jax.jit(
        jax.value_and_grad(soft_functions["objective_with_aux"], has_aux=True)
    )
    image_st_value_and_grad = jax.jit(
        jax.value_and_grad(image_st_functions["objective_with_aux"], has_aux=True)
    )
    start = time.time()
    pair_base = np.asarray(pair_fn(q), dtype=np.float64)
    finite_difference = np.empty((2, 3), dtype=np.float64)
    samples = []
    for index, name in enumerate(("m_g", "kappa_g", "rate_scale")):
        offset = np.zeros((3,), dtype=np.float32)
        offset[index] = namespace.delta
        minus = np.asarray(pair_fn(q - jnp.asarray(offset)), dtype=np.float64)
        plus = np.asarray(pair_fn(q + jnp.asarray(offset)), dtype=np.float64)
        finite_difference[:, index] = (plus - minus) / (2.0 * namespace.delta)
        samples.append(
            {
                "parameter": name,
                "q_minus": (q_host - offset).tolist(),
                "q_plus": (q_host + offset).tolist(),
                "soft_loss_minus": float(minus[0]),
                "soft_loss_plus": float(plus[0]),
                "hard_loss_minus": float(minus[1]),
                "hard_loss_plus": float(plus[1]),
            }
        )

    (soft_loss, soft_aux), soft_gradient = soft_value_and_grad(q)
    (image_st_loss, image_st_aux), image_st_gradient = image_st_value_and_grad(q)
    jax.block_until_ready(
        (soft_loss, soft_aux, soft_gradient, image_st_loss, image_st_aux, image_st_gradient)
    )
    soft_gradient = np.asarray(soft_gradient, dtype=np.float64)
    image_st_gradient = np.asarray(image_st_gradient, dtype=np.float64)
    soft_fd = finite_difference[0]
    hard_fd = finite_difference[1]
    report = {
        "source": {
            "calibration_log": str(namespace.calibration_log),
            **{
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in source.items()
            },
        },
        "config": {
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "boundary_beta": namespace.boundary_beta,
            "finite_difference_delta_q": namespace.delta,
            "vgg_device": namespace.vgg_device,
            "devices": [str(device) for device in jax.devices()],
        },
        "base_losses": {
            "soft": float(pair_base[0]),
            "hard": float(pair_base[1]),
            "image_st": float(image_st_loss),
        },
        "state_alignment": {
            "soft_boundary_density": float(image_st_aux["soft_boundary_density"]),
            "hard_boundary_density": float(image_st_aux["objective_boundary_density"]),
            "hard_nucleus_fraction": float(image_st_aux["hard_nucleus_fraction"]),
            "soft_nucleus_fraction": float(image_st_aux["soft_nucleus_fraction"]),
            "melted_fraction": float(image_st_aux["melted_fraction"]),
        },
        "gradients_q": {
            "soft_st": soft_gradient.tolist(),
            "image_st": image_st_gradient.tolist(),
            "finite_difference_soft": soft_fd.tolist(),
            "finite_difference_hard": hard_fd.tolist(),
        },
        "alignment": {
            "soft_st_vs_finite_difference_soft_cosine": _cosine(soft_gradient, soft_fd),
            "image_st_vs_finite_difference_hard_cosine": _cosine(image_st_gradient, hard_fd),
            "soft_st_vs_image_st_cosine": _cosine(soft_gradient, image_st_gradient),
            "finite_difference_soft_vs_hard_cosine": _cosine(soft_fd, hard_fd),
            "image_st_vs_hard_fd_sign_agreement": float(
                np.mean(np.sign(image_st_gradient) == np.sign(hard_fd))
            ),
            "soft_st_vs_soft_fd_sign_agreement": float(
                np.mean(np.sign(soft_gradient) == np.sign(soft_fd))
            ),
        },
        "samples": samples,
        "elapsed_seconds": time.time() - start,
    }
    report_path = namespace.out_dir / "reports/alignment_probe.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    figure_path = namespace.out_dir / "figures/alignment_probe.png"
    save_alignment_figure(figure_path, report, namespace.calibration_log)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)
    print(f"saved {figure_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--delta", type=float, default=2.0e-2)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-beta", type=float, default=50.0)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
