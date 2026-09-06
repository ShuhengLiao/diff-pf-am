"""Fixed differentiable DISTS targets and shared, read-only gradient diagnostics."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_structure_texture as offline
from src.pf.tasks.stochastic_gradient import diagnose_bspline_loss_geometry_first_step_2um as geometry
from src.pf.vgg_design.dists_region_loss import VisualLoss

GROUPS = {"A": 1, "B": 2, "C": 3}
KINDS = ("A", "B", "C", "T", "S")
PAIRS = (("A", "B"), ("A", "C"), ("B", "C"), ("T", "S"),
         ("A", "T"), ("A", "S"), ("B", "T"), ("B", "S"), ("C", "T"), ("C", "S"))
GPU_UUIDS = {0: "GPU-REDACTED-0",
             1: "GPU-REDACTED-1"}
RUN_NAMES = {"A": "01_compute_A_historical", "B": "02_compute_B_structure2", "C": "03_compute_C_structure3"}
SCORE_ATOL = 1e-6
IMAGE_ATOL, IMAGE_RTOL = 1e-8, 1e-6
Q_ATOL, Q_RTOL = 1e-6, 1e-4
SCIENTIFIC_COMMIT = "2218f8147a1372d9c99bc94188a7bcc6c1e7a704"
io = offline.io


def tensor_contributions(torch, alpha, beta, texture, structure):
    """Keep the entire boundary-to-scalar graph; only frozen weights are constants."""
    wa, wb = offline.normalized_weights(torch, alpha, beta, 1)
    t, s = 0, 0
    for a, b, st, ss in zip(torch.split(wa, offline.CHANNELS, 1),
                             torch.split(wb, offline.CHANNELS, 1), texture, structure):
        t = t + (a * (1 - st)).sum(1, keepdim=True)
        s = s + (b * (1 - ss)).sum(1, keepdim=True)
    t, s = t.squeeze(), s.squeeze()
    r_s = beta.sum() / (alpha.sum() + beta.sum())
    values = {"raw_T": t, "raw_S": s}
    for group, multiplier in GROUPS.items():
        z = 1 + (multiplier - 1) * r_s
        values[f"texture_{group}"] = t / z
        values[f"structure_{group}"] = multiplier * s / z
        values[f"total_{group}"] = (t + multiplier * s) / z
    return values


class DifferentiableDISTS(VisualLoss):
    """An immutable objective selection around a frozen, already-loaded model."""
    def __init__(self, loaded, multiplier, threads):
        if multiplier not in (1, 2, 3):
            raise ValueError("DISTS multiplier must be 1, 2 or 3")
        self._multiplier = multiplier
        self.torch, self.model = loaded.torch, loaded.model
        self.kind, self.target_boundary = "dists", loaded.target_boundary
        self.scales = None
        self.group = next(g for g, m in GROUPS.items() if m == multiplier)
        self.names = ("raw_T", "raw_S") + tuple(f"{k}_{g}" for g in GROUPS for k in ("texture", "structure", "total"))
        self.metadata = {**loaded.metadata, "structure_multiplier": multiplier,
                         "formula": "(T + m*S)/(1 + (m-1)*r_S)", "raw_components": "official A weighted contributions"}
        self.torch.set_num_threads(threads)
        if self.torch.get_num_threads() != threads:
            raise RuntimeError("Torch computation thread count changed")
        self.loss = self.make_jax_loss()

    @property
    def multiplier(self):
        return self._multiplier

    def tensors(self, boundary):
        x = self.prepare(boundary)
        features = self.model.forward_once(x)
        ts, ss = offline.feature_statistics(self.torch, features, self.model.fixed_features)
        values = tensor_contributions(self.torch, self.model.alpha, self.model.beta, ts, ss)
        return values, x, features

    def evaluate_torch(self, boundary):
        values, _, _ = self.tensors(boundary)
        return values[f"total_{self.group}"], values


def load_visual(target_boundary, output, multiplier, threads):
    loaded = offline.load_visual(target_boundary, output)
    return DifferentiableDISTS(loaded, multiplier, threads)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new_arrays(path, arrays):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    geometry.save_arrays(path, arrays)


def error_check(actual, reference, *, atol, rtol, shape, require_fp32=True):
    """Reference-relative elementwise closure, never a norm/cosine surrogate."""
    a, b = np.asarray(actual), np.asarray(reference)
    report = {"atol": atol, "rtol": rtol, "reference_relative": True,
              "passed": False, "shape_valid": a.shape == b.shape == shape,
              "dtype_valid": not require_fp32 or (a.dtype == b.dtype == np.float32)}
    if not report["shape_valid"] or not report["dtype_valid"]:
        return report
    report["finite"] = bool(np.isfinite(a).all() and np.isfinite(b).all())
    if not report["finite"]:
        return report
    errors = np.abs(a.astype(np.float64) - b.astype(np.float64))
    bounds = atol + rtol * np.abs(b.astype(np.float64))
    ratios = errors / bounds
    largest = int(errors.argmax())
    report.update(passed=bool(np.all(ratios <= 1)), E_max=float(ratios.max()),
                  max_absolute_error=float(errors.flat[largest]),
                  max_absolute_error_index=[int(i) for i in np.unravel_index(largest, shape)],
                  max_absolute_error_component=largest + 1,
                  failed_components=(np.flatnonzero(ratios.ravel() > 1) + 1).tolist())
    if shape == (12,):
        report.update(absolute_errors=errors.tolist(), allowed_errors=bounds.tolist(),
                      normalized_errors=ratios.tolist(), component_passed=(ratios <= 1).tolist())
    return report


def q_check(synthesized, reference):
    return error_check(synthesized, reference, atol=Q_ATOL, rtol=Q_RTOL, shape=(12,))


def synthesize(t, s, r_s):
    t, s, r_s = np.asarray(t), np.asarray(s), np.asarray(r_s, np.float32)
    if t.dtype != np.float32 or s.dtype != np.float32 or t.shape != s.shape:
        raise ValueError("component gradients must have matching FP32 shapes")
    return {"T": t, "S": s,
            **{g: np.asarray((t + np.float32(m) * s) / (np.float32(1) + np.float32(m - 1) * r_s), np.float32)
               for g, m in GROUPS.items()}}


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / denominator, -1, 1)) if denominator else None


def normalized_step(gradient, basis):
    g = np.asarray(gradient, np.float64)
    norm = np.linalg.norm(g)
    if not norm:
        return None, None
    dq = np.asarray(-1e-3 * g / norm, np.float32)
    dp = np.asarray(700 * (np.asarray(basis, np.float32) @ dq), np.float32)
    return dq, dp


def gradient_diagnostics(images, gradients, q0, q_fit, basis, power0, power_fit):
    rows, components, saved = [], [], {}
    for space, vectors in (("image", images), ("q", gradients)):
        for kind in KINDS:
            rows.append({"space": space, "metric": "L2_norm", "kind": kind,
                         "value": float(np.linalg.norm(vectors[kind].astype(np.float64)))})
        for left, right in PAIRS:
            rows.append({"space": space, "metric": "cosine", "kind": f"{left}-{right}",
                         "value": cosine(vectors[left], vectors[right])})
        t, s = (vectors[k].astype(np.float64) for k in ("T", "S"))
        denominator = np.linalg.norm(t) + np.linalg.norm(s)
        rows.append({"space": space, "metric": "original_TS_cancellation_R", "kind": "T-S",
                     "value": float(np.linalg.norm(t + s) / denominator) if denominator else None})
    for kind in KINDS:
        g = gradients[kind]
        dq, dp = normalized_step(g, basis)
        defined = dq is not None
        saved[f"direction_defined_{kind}"] = np.asarray(defined)
        # Undefined arrays are empty, never an invented zero direction.
        saved[f"normalized_delta_q_{kind}"] = np.empty(0, np.float32) if dq is None else dq
        saved[f"normalized_delta_P_W_{kind}"] = np.empty(0, np.float32) if dp is None else dp
        for i, value in enumerate(g):
            components.append({"kind": kind, "component": i + 1, "gradient_q": float(value),
                               "sign": int(np.sign(value)), "normalized_delta_q": None if dq is None else float(dq[i])})
        if defined:
            for component in ("T", "S"):
                rows.append({"space": "q", "metric": "normalized_step_directional_derivative", "kind": kind,
                             "component": component, "value": float(gradients[component].astype(np.float64) @ dq.astype(np.float64))})
        if kind in GROUPS:
            for space, step, fit_direction in (("q", dq, np.asarray(q_fit, np.float64) - q0),
                                                ("power", dp, np.asarray(power_fit, np.float64) - power0)):
                rows.extend(({"space": space, "metric": "fit_direction_dot", "kind": kind,
                              "value": float(step.astype(np.float64) @ fit_direction) if defined else None},
                             {"space": space, "metric": "fit_direction_cosine", "kind": kind,
                              "value": cosine(step, fit_direction) if defined else None}))
    return rows, components, saved


def add_actual_step(rows, components, group, step, gradients, q0, q_fit, power0, power_fit):
    dq, dp = step["delta_q"], step["delta_P_W"]
    for row in components:
        if row["kind"] == group:
            i = row["component"] - 1
            row.update(actual_delta_q=float(dq[i]), adam_raw_update=float(step["adam_updates_q"][i]),
                       adam_raw_next_q=float(step["raw_next_q"][i]), projected_q=float(step["next_q"][i]),
                       actual_gradient_q=float(step["gradient_q"][i]))
    for component in ("T", "S"):
        rows.append({"space": "q", "metric": "actual_Adam_directional_derivative", "kind": group,
                     "component": component, "value": float(gradients[component].astype(np.float64) @ dq.astype(np.float64))})
    for space, delta, target in (("q", dq, q_fit - q0), ("power", dp, power_fit - power0)):
        rows.extend(({"space": space, "metric": "actual_Adam_fit_dot", "kind": group,
                      "value": float(delta.astype(np.float64) @ target.astype(np.float64))},
                     {"space": space, "metric": "actual_Adam_fit_cosine", "kind": group, "value": cosine(delta, target)},
                     {"space": space, "metric": "actual_Adam_delta_L2", "kind": group,
                      "value": float(np.linalg.norm(delta.astype(np.float64)))}))


def load_inputs(args):
    """No u45 dependency; A, fit and Target are read-only explicit sources."""
    root, historical = Path(args.ab_root), Path(args.a_run)
    cfg = read_json(root / "runs/01_gpu0_rectangular/reports/run_config.json")
    a_cfg = read_json(historical / "reports/run_config.json")
    a_summary = read_json(historical / "reports/summary.json")
    if cfg["source_commit"] != SCIENTIFIC_COMMIT or a_cfg["scientific_source_commit"] != SCIENTIFIC_COMMIT:
        raise RuntimeError("scientific source commit changed")
    for key in ("physics", "controller", "target", "candidate", "source_metadata", "baseline", "normalizers"):
        if a_cfg[key] != cfg[key]:
            raise RuntimeError(f"historical A and frozen contract differ: {key}")
    if a_cfg["loss"]["formula"] != "DISTS" or a_cfg["loss"]["boundary_beta"] != 10 or a_cfg["loss"]["fixed_bbox"] != [0, 50, 4, 253]:
        raise RuntimeError("historical DISTS observation changed")
    if a_cfg["optimizer"] != {**cfg["optimizer"], "updates": 10, "learning_rate_q": .01}:
        raise RuntimeError("historical Adam settings changed")
    counts = a_summary["counts"]
    if counts["value_gradient_completed"] != 10 or counts["terminal_forward_completed"] != 1:
        raise RuntimeError("historical A did not complete its physical evaluations")
    if not a_summary["complete"] and not read_json(historical / "reports/archive_recovery.json")["complete"]:
        raise RuntimeError("historical A archive recovery is incomplete")
    u0 = geometry.read_arrays(historical / "numpy/u00.npz")
    if not np.array_equal(u0["q"], np.full(12, 190 / 700, np.float32)):
        raise RuntimeError("historical FP32 q0 changed")
    fit = geometry.read_arrays(args.fit_archive)
    target_boundary = geometry.read_arrays(args.target_boundary)["boundary"]
    for image in (u0["boundary"], fit["boundary"], target_boundary):
        if image.shape != (101, 499) or image.dtype != np.float32 or not np.isfinite(image).all():
            raise RuntimeError("frozen boundary contract changed")
    return cfg, a_cfg, u0, fit, target_boundary


def build_experiment(args, cfg, visual_loss, compile_gradient):
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
    ns = SimpleNamespace(initial_tesr=cfg["candidate"]["path"], target_archive=cfg["target"]["path"],
                         baseline_archive=cfg["baseline"]["path"], normalizer_archive=cfg["normalizers"]["path"],
                         source_commit=SCIENTIFIC_COMMIT, roi_mode="rectangular", startup_only=False)
    experiment = normalized._build_experiment(ns, compile_gradient=compile_gradient,
                                               visual_loss=visual_loss, retain_eta=True)
    rebuilt = normalized.base._jsonable(normalized._configuration(ns, experiment))
    for key, value in rebuilt.items():
        if key not in ("CUDA_VISIBLE_DEVICES", "device") and value != cfg[key]:
            raise RuntimeError(f"frozen physical configuration changed: {key}")
    _, _, _, fit, _ = load_inputs(args)
    if not np.array_equal(experiment["basis_host"], fit["basis_matrix"]):
        raise RuntimeError("fit and runner B-spline bases differ")
    if not np.array_equal(np.asarray(experiment["initial_coefficients"]), np.full(12, 190 / 700, np.float32)):
        raise RuntimeError("rebuilt q0 changed")
    return experiment, rebuilt


def require_gpu(index):
    import jax
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUIDS[index]:
        raise RuntimeError("physical GPU binding changed")
    if jax.config.jax_enable_x64 or len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("exactly one global-FP32 GPU is required")
    # A GPU-only backend list fails at the first host DISTS callback, after PF.
    if not jax.devices("cpu"):
        raise RuntimeError("CPU backend required for DISTS callbacks before any PF evaluation")


def peer_decision(peer):
    """A failed peer releases a passing branch; absence means still pending."""
    peer = Path(peer)
    check = peer / "reports/u0_check.json"
    if check.exists():
        value = read_json(check)
        if value.get("status") in ("passed", "failed"):
            return value["status"]
    failure = peer / "reports/failure.json"
    exit_path = peer / "logs/compute_exit_code.txt"
    if failure.exists() or exit_path.exists():
        return "failed"
    return "pending"


def wait_for_peer(peer):
    while peer_decision(peer) == "pending":
        time.sleep(1)
    return peer_decision(peer)


def adam_step(q, gradient, optimizer_state, optimizer, basis):
    import jax
    import jax.numpy as jnp
    import optax
    raw, next_state = optimizer.update(gradient, optimizer_state, q)
    raw_next = optax.apply_updates(q, raw)
    projected = jnp.clip(raw_next, 0, 1)
    old, new = optimizer_state[0], next_state[0]
    values = {"gradient_q": gradient, "adam_updates_q": raw, "raw_next_q": raw_next, "next_q": projected,
              "delta_q": projected - q, "delta_P_W": 700 * (basis @ projected) - 700 * (basis @ q),
              "next_power_W": 700 * (basis @ projected), "projection_correction_q": projected - raw_next,
              "adam_mu_before": old.mu, "adam_nu_before": old.nu, "adam_count_before": old.count,
              "adam_mu": new.mu, "adam_nu": new.nu, "adam_count": new.count}
    values = {k: np.asarray(jax.device_get(v)) for k, v in values.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise RuntimeError("nonfinite Adam update or moments")
    return projected, next_state, values


def execute_ten_steps(evaluate, advance, q):
    """A value/gradient result is consumed exactly once, including the u0 gate."""
    for update in range(11):
        result = evaluate(update, q, update < 10)
        if update < 10:
            q = advance(update, q, result)
    return q


def execute_components(evaluate):
    return {component: evaluate(component) for component in ("T", "S")}


@contextmanager
def memory_monitor(output, gpu_uuid=None, budget_gib=64):
    samples, stop = [], threading.Event()
    def sample():
        while not stop.is_set():
            try:
                row = {"time_unix": time.time(), **offline.memory_record(budget_gib)}
                if gpu_uuid:
                    value = subprocess.check_output(["nvidia-smi", f"--id={gpu_uuid}", "--query-gpu=memory.used",
                                                     "--format=csv,noheader,nounits"], text=True, timeout=10)
                    row["gpu_memory_MiB"] = float(value.strip())
                samples.append(row)
            except Exception as error:
                samples.append({"time_unix": time.time(), "error": str(error)})
            stop.wait(1)
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=12)
        io.write_csv(Path(output) / "reports/memory.csv", samples)
