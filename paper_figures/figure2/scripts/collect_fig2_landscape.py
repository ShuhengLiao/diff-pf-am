"""Sample the u0-anchored PCA slice of the frozen Sandwich TAO objective.

Run --prepare-only locally; run --resume with the prepared data on compute.
No optimizer, q clipping, or physics modifications are involved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

STEM = "fig2_landscape_"
WD0 = 18.0574951171875
EPSILON = .003
SAMPLE_COUNT = 441


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive["schema_version"]) == 1
        return {key: archive[key].copy() for key in archive.files}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def read_trajectory(directory):
    with (directory / "models.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["model_update"]))
    updates = np.array([int(row["model_update"]) for row in rows], np.int32)
    np.testing.assert_array_equal(updates, np.arange(101))
    q = np.array([[float(row[f"q_{i:03d}"]) for i in range(100)]
                  for row in rows], np.float32)
    assert q.shape == (101, 100) and np.isfinite(q).all()
    assert np.all((q >= 0) & (q <= 1))
    initial = read_npz(directory / "checkpoints/initial.npz")
    np.testing.assert_array_equal(q[0], initial["q"])
    np.testing.assert_array_equal(q[0], np.full(100, .1875, np.float32))
    assert initial["q"].dtype == initial["gradient"].dtype == np.float32
    assert float(initial["raw_wd"]) == WD0
    loss = np.array([float(row["normalized_wd"]) for row in rows], np.float32)
    raw = np.array([float(row["raw_wd"]) for row in rows], np.float32)
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert config["task"] == "sandwich" and config["controller"]["dof"] == 100
    assert config["loss"]["formula"] == "WD_full/WD0_full"
    assert config["loss"]["WD0_full"] == WD0
    assert summary["model_updates"] == 100 and summary["best_update"] == int(loss.argmin())
    np.testing.assert_allclose(loss, raw / WD0, rtol=1e-6, atol=1e-7)
    return dict(q=q, updates=updates, loss=loss, raw_wd=raw,
                historical_u0_gradient=initial["gradient"],
                best_index=np.int32(loss.argmin()), config_json=np.asarray(json.dumps(config)),
                source_directory=np.asarray(str(directory)))


def geometry(trajectory):
    from scipy.spatial import ConvexHull, Delaunay, HalfspaceIntersection
    from scipy.stats import qmc

    q = trajectory["q"].astype(np.float64)
    mean = q.mean(axis=0)
    _, singular, vt = np.linalg.svd(q - mean, full_matrices=False)
    basis = vt[:2].T.copy()
    for i in range(2):
        if basis[np.argmax(np.abs(basis[:, i])), i] < 0:
            basis[:, i] *= -1
    q_ref = q[0].copy()
    projected = (q - q_ref) @ basis
    a = np.vstack((basis, -basis))
    bound = np.r_[1 - q_ref, q_ref]
    vertices = HalfspaceIntersection(np.c_[a, -bound], np.zeros(2)).intersections
    vertices = vertices[ConvexHull(vertices).vertices]
    assert len(vertices) == 14

    # A fan about u0 covers this convex polygon exactly. Sobol coordinates
    # select a triangle by area and a uniform point within that triangle.
    following = np.roll(vertices, -1, axis=0)
    areas = (vertices[:, 0] * following[:, 1] - vertices[:, 1] * following[:, 0]) / 2
    assert np.all(areas > 0)
    uniform = qmc.Sobol(d=3, scramble=True, seed=0).random_base2(14)
    triangle = np.searchsorted(np.cumsum(areas) / areas.sum(), uniform[:, 0])
    radius = np.sqrt(uniform[:, 1])
    candidates = (radius[:, None] * (1 - uniform[:, 2, None]) * vertices[triangle]
                  + radius[:, None] * uniform[:, 2, None] * following[triangle])
    candidate_q = q_ref + candidates @ basis.T
    legal = np.all((candidate_q >= 0) & (candidate_q <= 1), axis=1)
    candidates = candidates[legal]
    selected = [np.zeros(2), *vertices]
    distance = np.min(np.sum((candidates[:, None] - np.array(selected)) ** 2, axis=2), axis=1)
    while len(selected) < SAMPLE_COUNT:
        index = int(distance.argmax())
        selected.append(candidates[index].copy())
        distance = np.minimum(distance, np.sum((candidates - candidates[index]) ** 2, axis=1))
    xy = np.array(selected, np.float64)
    samples_q64 = q_ref + xy @ basis.T
    samples_q = samples_q64.astype(np.float32)
    triangles = Delaunay(xy).simplices.astype(np.int32)
    feasible = np.all(projected @ a.T <= bound + 1e-12, axis=1)
    trajectory.update(schema_version=np.int32(1), q_ref=q_ref, mean=mean, basis=basis,
        singular_values=singular, explained_variance=singular[:2]**2 / np.sum(singular**2),
        projected_xy=projected, projected_feasible=feasible,
        residual_norm=np.linalg.norm(q - (q_ref + projected @ basis.T), axis=1),
        plane_definition=np.asarray("q_u0 + a*PC1 + b*PC2; PCA fitted about trajectory mean"))
    region = dict(schema_version=np.int32(1), a=a, bound=bound, vertices=vertices,
        area=np.float64(areas.sum()), sample_xy=xy, sample_q=samples_q, triangles=triangles,
        sample_kind=np.array(["u0"] + ["vertex"] * len(vertices)
                             + ["interior"] * (SAMPLE_COUNT - len(vertices) - 1)),
        candidate_count=np.int32(16384), seed=np.int32(0),
        q_rounding_max_abs=np.float64(np.max(np.abs(samples_q - samples_q64))))
    validate_geometry(trajectory, region)
    return trajectory, region


def validate_geometry(trajectory, region):
    basis, q_ref = trajectory["basis"], trajectory["q_ref"]
    xy, q32 = region["sample_xy"], region["sample_q"]
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(trajectory["projected_xy"][0], [0., 0.])
    q64 = q_ref + xy @ basis.T
    assert xy.shape == (441, 2) and q32.shape == (441, 100) and q32.dtype == np.float32
    assert np.isfinite(q64).all() and np.all((q64 >= 0) & (q64 <= 1))
    assert np.all((q32 >= 0) & (q32 <= 1))
    np.testing.assert_array_equal(q64.astype(np.float32), q32)
    np.testing.assert_array_equal(q32[0], trajectory["q"][0])
    assert len(np.unique(xy, axis=0)) == len(xy)
    assert len(np.unique(q32, axis=0)) == len(q32)
    tri = xy[region["triangles"]]
    assert np.all(tri.mean(axis=1) @ region["a"].T <= region["bound"] + 1e-12)
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.sum(np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0])) / 2
    np.testing.assert_allclose(area, region["area"], rtol=1e-12, atol=1e-12)


def prepare(args):
    paths = {key: args.output_dir / (STEM + name) for key, name in (
        ("trajectory", "trajectory.npz"), ("region", "feasible_region.npz"),
        ("samples", "samples.csv"), ("directions", "u0_directions.json"))}
    source = read_trajectory(args.trajectory_dir)
    if args.resume:
        trajectory, region = read_npz(paths["trajectory"]), read_npz(paths["region"])
        for key in ("q", "updates", "loss", "raw_wd", "historical_u0_gradient"):
            np.testing.assert_array_equal(source[key], trajectory[key])
        validate_geometry(trajectory, region)
        metadata = json.loads(paths["directions"].read_text())
        assert metadata["epsilon"] == EPSILON and metadata["schema_version"] == 1
        for key in ("trajectory", "region"):
            assert metadata["data_sha256"][key] == digest(paths[key])
        with paths["samples"].open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == SAMPLE_COUNT
        for i, row in enumerate(rows):
            assert int(row["sample_id"]) == i and row["valid"] == "True"
            assert row["status"] in ("pending", "running", "success", "failed")
            if row["status"] == "running":
                raise RuntimeError("Uncertain in-flight evaluation; inspect the log before resuming")
            np.testing.assert_array_equal([float(row["a"]), float(row["b"])], region["sample_xy"][i])
            if row["status"] == "success":
                assert np.isfinite([float(row["loss"]), float(row["raw_wd"])]).all()
    else:
        assert not any(path.exists() for path in paths.values()), "Existing results require --resume"
        trajectory, region = geometry(source)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_npz(paths["trajectory"], **trajectory)
        save_npz(paths["region"], **region)
        rows = [dict(sample_id=i, a=float(x), b=float(y), projected_x=float(x), projected_y=float(y),
                     valid=True, loss="", raw_wd="", status="pending", seconds="", error="")
                for i, (x, y) in enumerate(region["sample_xy"])]
        metadata = dict(schema_version=1, task="sandwich", complete=False, phase="prepared",
            epsilon=EPSILON, epsilon_rule="fixed before evaluations; no step-size sweep",
            sample_count=SAMPLE_COUNT, data_sha256={key: digest(paths[key]) for key in ("trajectory", "region")},
            arrow_definition="negative gradient; equal displayed length; magnitude stored separately",
            arrow_length=float(.12 * np.ptp(region["vertices"], axis=0).min()),
            forward_calls=0, gradient_calls=0, fd_evaluations=[])
        write_csv(paths["samples"], rows)
        write_json(paths["directions"], metadata)
    return paths, trajectory, region, rows, metadata


def load_production(args, trajectory, metadata):
    production = (args.frozen / "production").resolve()
    sys.path.insert(0, str(production))
    os.chdir(production)
    import jax
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == "gpu"
    run = importlib.import_module("src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um")
    assert Path(run.__file__).resolve().is_relative_to(production)
    spec = importlib.util.spec_from_file_location("landscape_observation", args.observation_module)
    observation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observation)
    config = json.loads((args.frozen / "output/reports/config.json").read_text())
    original = json.loads(str(trajectory["config_json"]))
    assert config["physics"] == original["physics"] == run.reference.PHYSICS
    assert config["controller"] == original["controller"]
    assert config["loss"] == original["loss"]
    assert config["loss"]["WD0_full"] == WD0
    target_path = args.frozen / "sandwich_target_full_domain_0_520.npz"
    target = run.mirror.read(target_path)
    observation.validate_target(target)
    args.input_dir = args.frozen / "inputs"
    files = dict(observation=args.observation_module, target=target_path,
        run=Path(run.__file__), reference=Path(run.reference.__file__),
        controller=Path(run.mirror.__file__), wd=Path(run.wd.__file__),
        input_config=args.input_dir / "forward/reports/run_config.json",
        initial_raster=args.input_dir / "seed2_raster.tesr")
    for key, module in (("solver", "src.pf.gaussian_nucleation.hard_v2.backward_solver"),
                        ("integrator", "src.pf.gaussian_nucleation.compact_sphere.integrator")):
        files[key] = Path(importlib.import_module(module).__file__)
    provenance = dict(production_commit=config["production_commit"],
        experiment_commit=original["experiment_commit"], physics=config["physics"],
        loss=config["loss"], controller=config["controller"],
        files={key: dict(path=str(path.resolve()), sha256=digest(path)) for key, path in files.items()},
        environment={key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "JAX_ENABLE_X64", "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR", "OMP_NUM_THREADS")},
        jax_version=jax.__version__, numpy_version=np.__version__,
        gpu=subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
            "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], text=True).strip())
    if "production" in metadata:
        assert provenance == metadata["production"], "Frozen provenance or runtime changed"
    metadata["production"] = provenance
    # Freeze before any callback so no extra normalization file is generated.
    visual = observation.make_visual(run, target, args.output_dir / "unused_normalization.json")
    visual.freeze_scales(dict(wd0=WD0, density0=1.))
    visual.freeze_count = 1
    started = time.monotonic()
    exp = observation.build_experiment(run, args, target, visual)
    assert exp["shape"] == (50, 100, 260)
    assert exp["controls"]["basis_matrix"].shape == (134, 100)
    print(json.dumps(dict(event="compiled", seconds=time.monotonic()-started)), flush=True)
    return run, exp, visual


def evaluate(run, exp, visual, q, gradient=False):
    import jax
    import jax.numpy as jnp
    assert q.dtype == np.float32 and q.shape == (100,)
    assert np.all((q >= 0) & (q <= 1)) and np.isfinite(q).all()
    started = time.monotonic()
    result = jax.block_until_ready(exp["gradient_compiled" if gradient else "forward_compiled"](jnp.asarray(q)))
    seconds = time.monotonic() - started
    (loss, aux), grad = result if gradient else (result, None)
    assert aux["boundary_full"].shape == (101, 521) and visual.freeze_count == 1
    health = jax.device_get({key: aux[key] for key in run.reference.HEALTH})
    state = dict(loss=float(loss), raw_wd=float(aux["wd_raw"]), seconds=seconds,
        health={key: np.asarray(value).tolist() for key, value in health.items()},
        fired=np.asarray(jax.device_get(aux["fired"])).tolist(),
        blocked=np.asarray(jax.device_get(aux["blocked"])).tolist())
    failed = [key for key, value in health.items()
              if not (bool(value) if key == "finite" else np.all(value == 0))]
    if failed or not np.isfinite([state["loss"], state["raw_wd"]]).all():
        raise FloatingPointError(json.dumps(dict(health=state["health"], failed_checks=failed)))
    if gradient:
        grad = np.asarray(jax.device_get(grad))
        if grad.dtype != np.float32 or grad.shape != (100,) or not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite or malformed gradient")
        state["gradient_100d"] = grad.tolist()
    return state


def comparison(ad, fd):
    ad, fd = np.asarray(ad), np.asarray(fd)
    an, fn = float(np.linalg.norm(ad)), float(np.linalg.norm(fd))
    if an == 0 or fn == 0:
        return dict(ad_norm=an, fd_norm=fn, angle_degrees=None, cosine_similarity=None,
                    status="zero_vector; direction undefined")
    cosine = float((ad @ fd) / (an * fn))
    return dict(ad_norm=an, fd_norm=fn, cosine_similarity=cosine,
        angle_degrees=float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))),
        relative_vector_error=float(np.linalg.norm(ad-fd) / max(an, fn)), status="measured")


def collect(args, paths, trajectory, region, rows, metadata):
    if metadata["complete"]:
        print("Already complete; no evaluations repeated", flush=True)
        return
    run, exp, visual = load_production(args, trajectory, metadata)
    metadata["phase"] = "landscape"
    write_json(paths["directions"], metadata)
    for i, row in enumerate(rows):
        if row["status"] in ("success", "failed"):
            continue
        row["status"] = "running"
        write_csv(paths["samples"], rows)
        metadata["forward_calls"] += 1
        write_json(paths["directions"], metadata)
        print(json.dumps(dict(event="sample_started", sample_id=i)), flush=True)
        try:
            state = evaluate(run, exp, visual, region["sample_q"][i])
        except FloatingPointError as error:
            row.update(status="failed", error=str(error))
            write_csv(paths["samples"], rows)
            if i == 0:
                raise
            print(json.dumps(dict(event="sample_failed", sample_id=i, error=str(error))), flush=True)
            continue
        row.update(status="success", loss=state["loss"], raw_wd=state["raw_wd"], seconds=state["seconds"])
        if i == 0:
            np.testing.assert_allclose(state["loss"], 1., rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(state["raw_wd"], WD0, rtol=1e-6, atol=1e-6)
            metadata["u0_forward"] = state
            write_json(paths["directions"], metadata)
        write_csv(paths["samples"], rows)
        print(json.dumps(dict(event="sample_complete", sample_id=i,
            loss=state["loss"], seconds=state["seconds"])), flush=True)

    q0, basis = trajectory["q"][0], trajectory["basis"]
    metadata["phase"] = "directions"
    if "ad" not in metadata:
        if metadata["gradient_calls"]:
            raise RuntimeError("Uncertain prior backward; do not repeat automatically")
        metadata["gradient_calls"] += 1
        write_json(paths["directions"], metadata)
        state = evaluate(run, exp, visual, q0, gradient=True)
        base = metadata["u0_forward"]
        np.testing.assert_allclose(state["loss"], base["loss"], rtol=1e-5, atol=1e-6)
        for key in ("fired", "blocked"):
            np.testing.assert_array_equal(state[key], base[key])
        grad = np.array(state["gradient_100d"])
        projected = grad @ basis
        state.update(projected_gradient=projected.tolist(), descent=(-projected).tolist(),
            historical_max_abs_difference=float(np.max(np.abs(grad-trajectory["historical_u0_gradient"]))))
        metadata["ad"] = state
        write_json(paths["directions"], metadata)
        print(json.dumps(dict(event="ad_complete", projected_gradient=projected.tolist(),
                             seconds=state["seconds"])), flush=True)
    for axis in range(2):
        for sign in (-1, 1):
            previous = [r for r in metadata["fd_evaluations"] if r["axis"] == axis and r["sign"] == sign]
            if previous:
                if previous[0]["status"] == "running":
                    raise RuntimeError("Uncertain prior FD; do not repeat automatically")
                continue
            q64 = q0.astype(np.float64) + sign * EPSILON * basis[:, axis]
            q = q64.astype(np.float32)
            assert np.all((q64 >= 0) & (q64 <= 1)) and np.all((q >= 0) & (q <= 1))
            record = dict(axis=axis, sign=sign, q=q.tolist(), status="running")
            metadata["fd_evaluations"].append(record)
            metadata["forward_calls"] += 1
            write_json(paths["directions"], metadata)
            try:
                state = evaluate(run, exp, visual, q)
            except FloatingPointError as error:
                record.update(status="failed", error=str(error))
            else:
                record.update(state, status="success",
                    rounding_max_abs=float(np.max(np.abs(q-q64))),
                    event_changes={key: int(np.count_nonzero(np.asarray(state[key]) != metadata["u0_forward"][key]))
                                   for key in ("fired", "blocked")})
            write_json(paths["directions"], metadata)
            print(json.dumps(dict(event="fd_complete", axis=axis, sign=sign, status=record["status"])), flush=True)
    if all(r["status"] == "success" for r in metadata["fd_evaluations"]):
        losses = {(r["axis"], r["sign"]): r["loss"] for r in metadata["fd_evaluations"]}
        fd = np.array([(losses[i, 1] - losses[i, -1]) / (2 * EPSILON) for i in range(2)])
        metadata["fd"] = dict(projected_gradient=fd.tolist(), descent=(-fd).tolist())
        metadata["comparison"] = comparison(metadata["ad"]["projected_gradient"], fd)
    metadata.update(complete=True, phase="complete", successful_samples=sum(r["status"] == "success" for r in rows),
                    failed_sample_ids=[int(r["sample_id"]) for r in rows if r["status"] == "failed"])
    write_json(paths["directions"], metadata)
    print(json.dumps({k: metadata[k] for k in ("phase", "successful_samples", "failed_sample_ids", "forward_calls", "gradient_calls")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--observation-module", type=Path)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for key in ("trajectory_dir", "output_dir", "frozen", "observation_module"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if not args.prepare_only and (args.frozen is None or args.observation_module is None):
        parser.error("Production evaluation requires --frozen and --observation-module")
    prepared = prepare(args)
    print(json.dumps(dict(event="geometry_verified", samples=SAMPLE_COUNT,
        vertices=len(prepared[2]["vertices"]), variance=prepared[1]["explained_variance"].tolist())), flush=True)
    if not args.prepare_only:
        collect(args, *prepared)


if __name__ == "__main__":
    main()
