"""Frozen DISTS A/B/C diagnostics on retained boundaries; no production mutation."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import analyze_bspline_vgg_robustness_2um as io

CHANNELS = (3, 64, 128, 256, 512, 512)
LAYERS = ("rgb", "relu1_2", "relu2_2", "relu3_3", "relu4_3", "relu5_3")
POINTS = tuple((front, 700 - front) for front in range(350, 701, 50))
TOLERANCE = 1e-6
EXPECTED_LOSSES = {"u0": 0.24352961778640747, "u45": 0.21056097745895386,
                   "fit": 0.1575770378112793}
SCHEMA_NAME = "dists_fixed_sum_forward"
SCHEMA_VERSION = 1
HEALTH = ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")
RUN_NAMES = ("01_compute_dists_state_decomposition", "02_compute_fixedsum_forward")


class ScoreContractError(RuntimeError):
    """An error in the shared frozen scoring contract stops both experiments."""


def require_score(condition, message):
    if not condition:
        raise ScoreContractError(message)


def normalized_weights(torch, alpha, beta, multiplier):
    if multiplier not in (1, 2, 3):
        raise ValueError("only fixed A=1, B=2 and C=3 are allowed")
    for weight in (alpha, beta):
        require_score(weight.dtype == torch.float32 and bool(torch.isfinite(weight).all())
                      and bool((weight >= 0).all()), "invalid DISTS weights")
    total = alpha.sum() + multiplier * beta.sum()
    require_score(float(total) > 0, "zero DISTS weight sum")
    wa, wb = alpha / total, (multiplier * beta) / total
    require_score(abs(float(wa.sum() + wb.sum()) - 1) <= TOLERANCE,
                  "DISTS joint weights do not normalize")
    return wa, wb


def feature_statistics(torch, candidate, target):
    if len(candidate) != len(CHANNELS) or len(target) != len(CHANNELS):
        raise ScoreContractError("unexpected feature layer count")
    texture, structure = [], []
    for channels, x, y in zip(CHANNELS, candidate, target):
        require_score(x.shape == y.shape and x.shape[:2] == (1, channels)
                      and x.dtype == y.dtype == torch.float32, "feature shape/dtype changed")
        mx, my = x.mean([2, 3], keepdim=True), y.mean([2, 3], keepdim=True)
        vx = ((x - mx) ** 2).mean([2, 3], keepdim=True)
        vy = ((y - my) ** 2).mean([2, 3], keepdim=True)
        cov = (x * y).mean([2, 3], keepdim=True) - mx * my
        texture.append((2 * mx * my + 1e-6) / (mx ** 2 + my ** 2 + 1e-6))
        structure.append((2 * cov + 1e-6) / (vx + vy + 1e-6))
    return texture, structure


def contributions(torch, alpha, beta, texture, structure, multiplier):
    wa, wb = normalized_weights(torch, alpha, beta, multiplier)
    a_layers, b_layers = torch.split(wa, CHANNELS, 1), torch.split(wb, CHANNELS, 1)
    tc = [a * (1 - sim) for a, sim in zip(a_layers, texture)]
    sc = [b * (1 - sim) for b, sim in zip(b_layers, structure)]
    # Preserve official layer order and channel-wise FP32 sums.
    t, s = 0, 0
    for a, b in zip(tc, sc):
        t = t + a.sum(1, keepdim=True)
        s = s + b.sum(1, keepdim=True)
    result = {"texture": float(t.squeeze()), "structure": float(s.squeeze()),
              "total": float((t + s).squeeze()), "texture_weight": float(wa.sum()),
              "structure_weight": float(wb.sum())}
    for kind in ("texture", "structure"):
        mass = result[f"{kind}_weight"]
        result[f"{kind}_mean_error"] = result[kind] / mass if mass else None
    require_score(all(np.isfinite(v) for v in result.values() if v is not None),
                  "nonfinite DISTS decomposition")
    return result, tc, sc


def load_visual(target_boundary, output):
    """Resolve existing weights before constructing a model; never download."""
    import torch
    from torchvision.models import VGG16_Weights
    from src.pf.vgg_design.dists_region_loss import VisualLoss

    torch.set_num_threads(4)
    existing_hub = Path(torch.hub.get_dir())
    name = VGG16_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[-1]
    backbone = existing_hub / "checkpoints" / name
    dist = importlib.metadata.distribution("dists-pytorch")
    weights = [Path(sys.prefix) / "weights.pt"]
    weights += [Path(dist.locate_file(f)) for f in dist.files if Path(str(f)).name == "weights.pt"]
    require_score(backbone.is_file() and os.access(backbone, os.R_OK), "VGG16 cache is missing")
    require_score(any(p.is_file() and os.access(p, os.R_OK) for p in weights), "DISTS weights missing")
    hub = Path(output) / "cache/torch/hub"
    (hub / "checkpoints").mkdir(parents=True, exist_ok=True)
    link = hub / "checkpoints" / name
    if link.exists():
        require_score(link.resolve() == backbone.resolve(), "private model cache conflict")
    else:
        link.symlink_to(backbone.resolve())
    torch.hub.set_dir(str(hub))
    os.environ["TORCH_HOME"] = str(hub.parent)
    visual = VisualLoss("dists", target_boundary[None])
    require_score(tuple(visual.model.chns) == CHANNELS, "official channels changed")
    require_score(all(not p.requires_grad for p in visual.model.parameters()), "model is not frozen")
    return visual


def weight_rows(visual):
    torch, model = visual.torch, visual.model
    weights = {name: normalized_weights(torch, model.alpha, model.beta, multiplier)
               for name, multiplier in (("A", 1), ("B", 2), ("C", 3))}
    raw_a, raw_b = model.alpha.detach().numpy().ravel(), model.beta.detach().numpy().ravel()
    arrays = {name: [v.detach().numpy().ravel() for v in pair] for name, pair in weights.items()}
    rows, index = [], 0
    for layer, channels in zip(LAYERS, CHANNELS):
        for channel in range(channels):
            rows.append({"layer": layer, "channel": channel, "alpha": float(raw_a[index]),
                         "beta": float(raw_b[index]),
                         **{f"{kind}_{group}": float(arrays[group][i][index])
                            for group in ("A", "B", "C") for i, kind in enumerate(("alpha", "beta"))}})
            index += 1
    return rows


def score_boundary(visual, boundary, *, state_name, recorded=None):
    """One candidate extraction, three decompositions, and official reductions."""
    from DISTS_pytorch import DISTS

    image = np.asarray(boundary)
    require_score(image.shape == (101, 499) and image.dtype == np.float32
                  and np.isfinite(image).all(), "invalid retained scoring boundary")
    torch, model = visual.torch, visual.model
    started = time.perf_counter()
    with torch.no_grad():
        x = visual.prepare(torch.tensor(image[None]))
        y = model.fixed_target
        features = model.forward_once(x)
        target_features = model.fixed_features
        texture, structure = feature_statistics(torch, features, target_features)
        # DISTS.forward consumes only these attributes. This adapter does not
        # alter the model, weights, or feature extractor, and runs official code.
        adapter = SimpleNamespace(alpha=model.alpha, beta=model.beta, chns=model.chns,
                                  forward_once=lambda tensor: features if tensor is x else target_features)
        official = float(DISTS.forward(adapter, x, y, require_grad=True, batch_average=True))
        row = {"state": state_name, "official_A": official}
        per_channel = []
        vectors = {}
        for group, multiplier in (("A", 1), ("B", 2), ("C", 3)):
            values, tc, sc = contributions(torch, model.alpha, model.beta, texture, structure, multiplier)
            row.update({f"{key}_{group}": value for key, value in values.items()})
            vectors[group] = (tc, sc)
        adapter_b = SimpleNamespace(alpha=model.alpha, beta=2 * model.beta, chns=model.chns,
                                    forward_once=adapter.forward_once)
        official_b = float(DISTS.forward(adapter_b, x, y, require_grad=True, batch_average=True))
        row["official_B"] = official_b
        row["decomposition_error_B"] = row["total_B"] - official_b
        require_score(abs(row["decomposition_error_B"]) <= TOLERANCE, "B decomposition does not close")
        adapter_c = SimpleNamespace(alpha=model.alpha, beta=3 * model.beta, chns=model.chns,
                                    forward_once=adapter.forward_once)
        row["official_C"] = float(DISTS.forward(adapter_c, x, y, require_grad=True, batch_average=True))
        row["decomposition_error_C"] = row["total_C"] - row["official_C"]
        require_score(abs(row["decomposition_error_C"]) <= TOLERANCE, "C decomposition does not close")
        row["decomposition_error_A"] = row["total_A"] - official
        require_score(abs(row["decomposition_error_A"]) <= TOLERANCE, "A decomposition does not close")
        if recorded is not None:
            row.update(recorded_A=float(recorded), rescore_error_A=official - float(recorded))
            require_score(abs(row["rescore_error_A"]) <= TOLERANCE, "retained DISTS score changed")
        for k, (layer, channels) in enumerate(zip(LAYERS, CHANNELS)):
            for channel in range(channels):
                per_channel.append({"state": state_name, "layer": layer, "channel": channel,
                                    "texture_similarity": float(texture[k][0, channel, 0, 0]),
                                    "structure_similarity": float(structure[k][0, channel, 0, 0]),
                                    **{f"{kind}_{group}": float(vectors[group][i][k][0, channel, 0, 0])
                                       for group in ("A", "B", "C") for i, kind in enumerate(("texture", "structure"))}})
    row["score_seconds"] = time.perf_counter() - started
    return row, per_channel


def load_references(comparison_root, target_boundary_path, target_archive):
    from src.pf.tasks.stochastic_gradient import evaluate_bspline_hard_target_reachability_2um as reach

    root = Path(comparison_root)
    run = root / "02_compute_dists_fresh_lr01"
    cfg = json.loads((run / "reports/run_config.json").read_text())
    require_score(cfg["loss"]["boundary_beta"] == 10 and cfg["loss"]["fixed_bbox"] == [0, 50, 4, 253]
                  and cfg["loss"]["formula"] == "DISTS", "frozen observation changed")
    target = reach.load_hard_target(target_archive, expected_sha256=cfg["target"]["sha256"])
    target["boundary"] = io.arrays(target_boundary_path)["boundary"]
    target["power_W"] = target["P_active"]
    shape, index = tuple(target["shape_zyx"]), int(target["xz_index"])
    target["eta_xz"] = target["eta"].reshape((*shape, -1))[:, index]
    target["maximum_temperature_xz"] = target["maximum_temperature"].reshape(shape)[:, index]
    states = {"u0": io.arrays(run / "numpy/u00.npz"), "u45": io.arrays(run / "numpy/u45.npz"),
              "fit": io.arrays(root / "fit_reference/fit_xz.npz")}
    for name, state in states.items():
        require_score(tuple(state["shape_zyx"]) == shape and int(state["xz_index"]) == index,
                      f"reference geometry changed: {name}")
        require_score(state["boundary"].shape == (101, 499) and state["boundary"].dtype == np.float32,
                      f"reference boundary changed: {name}")
    paths = {"u0": str(run / "numpy/u00.npz"), "u45": str(run / "numpy/u45.npz"),
             "fit": str(root / "fit_reference/fit_xz.npz"), "target": str(target_archive),
             "target_boundary": str(target_boundary_path)}
    return cfg, target, states, paths


def common_metrics(state, target, fit):
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import melt_soft_mask, soft_dice_loss
    from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import xz_melt_metrics

    temperature = state["maximum_temperature_xz"]
    liquidus = float(target["liquidus_temperature"])
    melted = temperature >= liquidus
    result = xz_melt_metrics(temperature, (2., 2., 2.), liquidus)
    bbox = (slice(0, 50), slice(4, 253))
    candidate_soft = melt_soft_mask(jnp.asarray(temperature), tau_K=2.)[bbox]
    for suffix, ref in (("", target), ("_to_fit", fit)):
        ref_melt = ref["maximum_temperature_xz"] >= liquidus
        union = np.count_nonzero(melted | ref_melt)
        result[f"melt_iou{suffix}"] = float(np.count_nonzero(melted & ref_melt) / union) if union else 1.
        result[f"boundary_mse{suffix}"] = float(np.mean((state["boundary"].astype(np.float64) - ref["boundary"]) ** 2))
        ref_soft = melt_soft_mask(jnp.asarray(ref["maximum_temperature_xz"]), tau_K=2.)[bbox]
        result[f"geometry_dice_loss{suffix}"] = float(soft_dice_loss(candidate_soft, ref_soft, epsilon=1e-8))
        result[f"power_rms{suffix or '_to_target'}_W"] = float(np.sqrt(np.mean((state["power_W"].astype(np.float64) - ref["power_W"]) ** 2)))
    return result


def tolerant_ranks(values):
    """Ascending average ranks; each tie group spans at most the fixed tolerance."""
    values = np.asarray(values, np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] - values[order[start]] <= TOLERANCE:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2
        start = end
    return ranks


def signed(value):
    return 0 if abs(value) <= TOLERANCE else (1 if value > 0 else -1)


def interval_comparisons(rows):
    intervals = []
    for left, right in zip(rows[:-1], rows[1:]):
        row = {"from_point": left["point"], "to_point": right["point"],
               "front_from_W": left["front_W"], "front_to_W": right["front_W"]}
        for key in ("total_A", "total_B", "melt_iou", "boundary_mse", "geometry_dice_loss",
                    "melt_x_extent_um", "melt_depth_um"):
            row[f"delta_{key}"] = float(right[key] - left[key])
        for group in ("A", "B"):
            ds = signed(row[f"delta_total_{group}"])
            row[f"score_down_iou_down_{group}"] = ds < 0 and signed(row["delta_melt_iou"]) < 0
            row[f"opposite_iou_{group}"] = ds * signed(row["delta_melt_iou"]) > 0
            for metric in ("boundary_mse", "geometry_dice_loss"):
                row[f"opposite_{metric}_{group}"] = ds * signed(row[f"delta_{metric}"]) < 0
        intervals.append(row)
    return intervals


def rank_summary(rows):
    metrics = ("total_A", "total_B", "melt_iou", "boundary_mse", "geometry_dice_loss")
    ranks = {k: tolerant_ranks([r[k] for r in rows]) for k in metrics}
    rank_rows = [{"point": row["point"], **{f"rank_{k}": float(len(rows) + 1 - ranks[k][i] if k == "melt_iou" else ranks[k][i]) for k in metrics}}
                 for i, row in enumerate(rows)]
    correlation = {}
    for group in ("A", "B"):
        score_rank = len(rows) + 1 - ranks[f"total_{group}"]
        iou_rank = ranks["melt_iou"]
        correlation[group] = (float(np.corrcoef(score_rank, iou_rank)[0, 1])
                              if np.std(score_rank) > 0 and np.std(iou_rank) > 0 else None)
    return rank_rows, correlation


def power_schedule(front, back):
    if (front, back) not in POINTS:
        raise ValueError("power point is outside the frozen eight-point set")
    return np.concatenate((np.full(67, front, np.float32), np.full(67, back, np.float32)))


def validate_point_state(state, expected_shape=(50, 100, 260)):
    if str(state["schema_name"]) != SCHEMA_NAME or int(state["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("invalid fixed-point schema")
    if str(state["state_role"]) != "fixed_power_candidate":
        raise ValueError("invalid fixed-point role")
    shape = tuple(int(x) for x in state["shape_zyx"])
    if shape != tuple(expected_shape):
        raise ValueError("invalid fixed-point grid")
    n = int(np.prod(shape))
    expected = {"eta": ((n, 20), np.float32), "maximum_temperature": ((n,), np.float32),
                "boundary": ((101, 499), np.float32), "power_W": ((134,), np.float32),
                "shape_zyx": ((3,), np.int32), "spacing_mm": ((3,), np.float64),
                "xz_index": ((), np.int32), "colors": ((20, 3), np.float32),
                "schema_version": ((), np.int32), "finite": ((), np.bool_),
                "liquidus_temperature": ((), np.float64), "fired": ((4155,), np.bool_),
                "blocked": ((4155,), np.bool_), "maximum_opportunities": ((), np.int32)}
    for k, (dims, dtype) in expected.items():
        value = state[k]
        if value.shape != dims or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"invalid fixed-point field {k}: {value.shape}/{value.dtype}")
    if not 0 <= int(state["xz_index"]) < shape[1]:
        raise ValueError("invalid center XZ index")
    for key in ("label", "source_commit", "input_sources_json", "target_archive", "liquidus_temperature",
                "fired", "blocked", "maximum_opportunities", *HEALTH[1:]):
        if key not in state:
            raise ValueError(f"missing fixed-point field {key}")
    for key in HEALTH[1:]:
        if state[key].shape != () or state[key].dtype != np.int32 or int(state[key]) != 0:
            raise ValueError(f"invalid health field {key}")
    for key in ("schema_name", "state_role", "label", "source_commit", "input_sources_json", "target_archive"):
        if state[key].shape != () or state[key].dtype.kind != "U" or not str(state[key]):
            raise ValueError(f"invalid string field {key}")
    json.loads(str(state["input_sources_json"]))
    if not bool(state["finite"]):
        raise ValueError("nonfinite fixed-point state")
    if not any(np.array_equal(state["power_W"], power_schedule(*p)) for p in POINTS):
        raise ValueError("saved power is not one of the eight schedules")


def save_point_state(path, state, expected_shape=(50, 100, 260)):
    from src.pf.tasks.stochastic_gradient.diagnose_bspline_loss_geometry_first_step_2um import save_arrays

    validate_point_state(state, expected_shape)
    if Path(path).exists():
        raise FileExistsError(path)
    save_arrays(path, state)  # Existing writer checks every field/value/dtype after reading back.
    return load_point_state(path, expected_shape)


def load_point_state(path, expected_shape=(50, 100, 260)):
    state = io.arrays(path)
    validate_point_state(state, expected_shape)
    return state


def prepare_output(output):
    output = Path(output)
    if output.exists() and any(p.is_file() and p.relative_to(output).parts[0] not in ("logs", "cache")
                               for p in output.rglob("*")):
        raise FileExistsError(output)
    (output / "reports").mkdir(parents=True, exist_ok=True)
    return output


def memory_record(budget_gib):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    if rss_bytes > budget_gib * 1024 ** 3:
        raise RuntimeError(f"host RSS budget exceeded: {rss_bytes} bytes")
    return {"host_peak_rss_GiB": rss_bytes / 1024 ** 3}


def check_shared_failure(output):
    for name in RUN_NAMES:
        path = Path(output).parent / name / "reports/failure.json"
        if path.exists():
            failure = json.loads(path.read_text())
            if failure["category"] == "shared_scoring":
                raise ScoreContractError(f"shared scoring failure in {name}: {failure['error']}")


def record_failure(output, summary, error):
    summary.update(complete=False, status="STOP", error=f"{type(error).__name__}: {error}")
    io.write_json(Path(output) / "reports/summary.json", summary)
    io.write_json(Path(output) / "reports/failure.json",
                  {"category": "shared_scoring" if isinstance(error, ScoreContractError) else "independent",
                   "error": summary["error"], "time_unix": time.time()})
