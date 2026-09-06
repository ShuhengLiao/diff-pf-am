"""CPU closure followed by exactly two common-u0 component PF pullbacks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_abc_gradient_common as common


def cpu_diagnostic(args, output, summary):
    import jax
    import jax.numpy as jnp
    from DISTS_pytorch import DISTS

    if jax.devices()[0].platform != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU diagnostic must hide GPUs")
    cfg, a_cfg, u0, fit, target = common.load_inputs(args)
    visual = common.load_visual(target, output, 1, 4)
    if {k: visual.metadata[k] for k in a_cfg["visual_loss"]} != a_cfg["visual_loss"]:
        raise RuntimeError("loaded DISTS model differs from historical A")
    torch, model = visual.torch, visual.model
    x = torch.tensor(u0["boundary"][None], dtype=torch.float32, requires_grad=True)
    values, prepared, features = visual.tensors(x)
    t = torch.autograd.grad(values["raw_T"], x, retain_graph=True)[0].detach().numpy()[0]
    s = torch.autograd.grad(values["raw_S"], x, retain_graph=True)[0].detach().numpy()[0]
    r_s = np.asarray((model.beta.sum() / (model.alpha.sum() + model.beta.sum())).detach(), np.float32)
    images = common.synthesize(t, s, r_s)
    offline_scores, _ = common.offline.score_boundary(visual, u0["boundary"], state_name="u0",
                                                     recorded=float(u0["total_loss"]))
    checks = {"score_atol": common.SCORE_ATOL, "image_atol": common.IMAGE_ATOL,
              "image_rtol": common.IMAGE_RTOL, "groups": {}}
    for group, multiplier in common.GROUPS.items():
        adapter = SimpleNamespace(alpha=model.alpha, beta=multiplier * model.beta, chns=model.chns,
                                  forward_once=lambda image: features if image is prepared else model.fixed_features)
        official = DISTS.forward(adapter, prepared, model.fixed_target, require_grad=True, batch_average=True)
        direct = torch.autograd.grad(official, x, retain_graph=True)[0].detach().numpy()[0]
        image_check = common.error_check(images[group], direct, atol=common.IMAGE_ATOL,
                                         rtol=common.IMAGE_RTOL, shape=(101, 499))
        selected = common.DifferentiableDISTS(visual, multiplier, 4)
        (bridge_value, _), bridge_gradient = jax.jit(jax.value_and_grad(selected.loss, has_aux=True))(jnp.asarray(u0["boundary"][None]))
        bridge_check = common.error_check(np.asarray(bridge_gradient)[0], direct, atol=common.IMAGE_ATOL,
                                          rtol=common.IMAGE_RTOL, shape=(101, 499))
        self_score = float(selected.evaluate(target[None])["total"])
        tensor_score = float(values[f"total_{group}"].detach())
        errors = {"tensor_vs_official": abs(tensor_score - float(official.detach())),
                  "tensor_vs_offline": abs(tensor_score - offline_scores[f"total_{group}"]),
                  "bridge_vs_tensor": abs(float(bridge_value) - tensor_score),
                  "target_self": abs(self_score)}
        passed = all(v <= common.SCORE_ATOL for v in errors.values()) and image_check["passed"] and bridge_check["passed"]
        checks["groups"][group] = {"passed": passed, "score_errors": errors, "image_direct_vs_synthesized": image_check,
                                   "bridge_vs_official_image_gradient": bridge_check}
    checks["passed"] = all(check["passed"] for check in checks["groups"].values())
    summary.update(cpu_checks=checks, r_S=float(r_s), scores=offline_scores,
                   physical_component_evaluations=0, pf_forward_calls=0, pf_reverse_calls=0,
                   visual_loss=visual.metadata, reference_A_config=a_cfg,
                   input_paths={"a_run": str(args.a_run), "fit_archive": str(args.fit_archive),
                                "target_boundary": str(args.target_boundary), "ab_root": str(args.ab_root)})
    common.io.write_json(output / "reports/gradient_checks.json", checks)
    common.io.write_json(output / "reports/summary.json", summary)
    common.io.write_csv(output / "reports/weights.csv", common.offline.weight_rows(visual))
    if not checks["passed"]:
        raise RuntimeError("CPU score/image-gradient closure failed")
    with np.load(Path(args.a_run) / "numpy/morphology_forward_states.npz", allow_pickle=False) as old:
        basis = old["basis"]
        if not np.array_equal(basis, fit["basis_matrix"]):
            raise RuntimeError("historical A and fit bases differ")
        if 1 not in old["candidate_updates"]:
            raise RuntimeError("historical A u1 actual morphology is missing")
    arrays = {"schema_name": np.asarray("dists_abc_u0_image_gradients"), "schema_version": np.asarray(1, np.int32),
              "q0": u0["q"], "q_fit": fit["coefficients_W"] / 700.,
              "basis": basis.astype(np.float32), "basis_source": np.asarray("historical A basis, cast exactly as PF runner to FP32"),
              "power0_W": u0["power_W"], "power_fit_W": fit["power_W"], "boundary": u0["boundary"],
              "r_S": r_s, "alpha": model.alpha.detach().numpy(), "beta": model.beta.detach().numpy(),
              "source_commit": np.asarray(args.source_commit),
              **{f"image_gradient_{k}": v for k, v in images.items()}}
    for group, multiplier in common.GROUPS.items():
        a, b = common.offline.normalized_weights(torch, model.alpha, model.beta, multiplier)
        arrays[f"normalized_alpha_{group}"], arrays[f"normalized_beta_{group}"] = a.detach().numpy(), b.detach().numpy()
        arrays[f"image_gradient_source_{group}"] = np.asarray("synthesized from original A-weighted T/S; checked against official direct autograd")
    arrays["image_gradient_source_T"] = np.asarray("direct torch autograd of original A-weighted texture contribution")
    arrays["image_gradient_source_S"] = np.asarray("direct torch autograd of original A-weighted structure contribution")
    common.write_new_arrays(output / "numpy/u0_image_gradients.npz", arrays)
    summary.update(complete=True, status="complete")
    common.io.write_json(output / "reports/summary.json", summary)
    print("CPU A/B/C scores, official image gradients and JAX bridge passed", flush=True)


def gpu_diagnostic(args, output, summary):
    import jax
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    common.require_gpu(0)
    cpu = Path(args.cpu_dir)
    cpu_summary = common.read_json(cpu / "reports/summary.json")
    if not cpu_summary["complete"] or not cpu_summary["cpu_checks"]["passed"]:
        raise RuntimeError("CPU checks have not passed")
    images = common.geometry.read_arrays(cpu / "numpy/u0_image_gradients.npz")
    if str(images["source_commit"]) != args.source_commit:
        raise RuntimeError("CPU and GPU diagnostic code differs")
    cfg, _, u0, _, _ = common.load_inputs(args)
    # Construction compiles a primal but performs no physical evaluation.
    experiment, rebuilt = common.build_experiment(args, cfg, lambda image: (jnp.sum(image), {}), False)
    if not np.array_equal(np.asarray(experiment["basis_device"]), images["basis"]):
        raise RuntimeError("component and historical basis differ")
    physics = cfg["physics"]
    forward = make_hard_v2_backward_forward(
        experiment["problem"], n_steps=physics["n_steps"], capacity=physics["capacity"],
        backward_kind=physics["backward_kind"], q_occ_max=physics["q_occ_max"],
        remat_chunk_steps=physics["remat_chunk_steps"], remat_mode=physics["remat_mode"],
        remat_inner_steps=physics["remat_inner_steps"], remat_chunks_per_block=physics["remat_chunks_per_block"],
        pf_integrator="custom_vjp", fixed_pf_parameters=experiment["parameters"])
    shape, index = experiment["shape"], int(experiment["problem"]["xz_index"])
    roi = jnp.zeros((50, 260), jnp.float32).at[:, 4:253].set(1)
    basis = experiment["basis_device"]

    def objective(q, cotangent):
        power = 700 * (basis @ q)
        result = forward(power, experiment["parameters"])
        boundary = roi_soft_boundary(result["eta"].reshape((*shape, 20))[:, index], roi, (0, 50, 4, 253), beta=10.)
        auxiliary = {"boundary": boundary, "power_W": power, "fired": result["state"].fired,
                     "blocked": result["blocked"], "maximum_opportunities": result["maximum_opportunities"],
                     **{k: result[k] for k in common.offline.HEALTH}}
        return jnp.vdot(boundary, cotangent), auxiliary

    q0 = jnp.asarray(images["q0"])
    began = time.perf_counter()
    compiled = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q0, jnp.asarray(images["image_gradient_T"])).compile()
    summary.update(configuration=rebuilt, compile_seconds=time.perf_counter() - began,
                   builder_compile_times=experiment["timing"], status="components",
                   component_attempts=0, component_completed=0)
    common.io.write_json(output / "reports/summary.json", summary)

    def evaluate(component):
        summary.update(active_component=component, component_attempts=summary["component_attempts"] + 1)
        common.io.write_json(output / "reports/summary.json", summary)
        began = time.perf_counter()
        ((pairing, aux), gradient) = compiled(q0, jnp.asarray(images[f"image_gradient_{component}"]))
        jax.block_until_ready((pairing, aux, gradient))
        aux, gradient = jax.device_get(aux), np.asarray(gradient)
        summary["component_completed"] += 1
        state = {**aux, "gradient_q": gradient, "pairing": np.asarray(pairing),
                 "component": np.asarray(component), "q": images["q0"], "source_commit": np.asarray(args.source_commit)}
        common.write_new_arrays(output / f"numpy/component_{component}.npz", state)
        health = {k: bool(aux[k]) if k == "finite" else int(aux[k]) for k in common.offline.HEALTH}
        parity = {"boundary": float(np.max(np.abs(aux["boundary"] - u0["boundary"]))) <= common.SCORE_ATOL,
                  "power": bool(np.allclose(aux["power_W"], u0["power_W"], rtol=0, atol=1e-4)),
                  "fired": np.array_equal(aux["fired"], u0["fired"]), "blocked": np.array_equal(aux["blocked"], u0["blocked"])}
        report = {"runtime_seconds": time.perf_counter() - began, "health": health, "parity": parity,
                  "maximum_opportunities": int(aux["maximum_opportunities"]), **common.offline.memory_record(64)}
        summary.setdefault("components", {})[component] = report
        common.io.write_json(output / "reports/summary.json", summary)
        if not all(parity.values()) or not health["finite"] or any(health[k] for k in common.offline.HEALTH[1:]) or gradient.shape != (12,) or gradient.dtype != np.float32 or not np.isfinite(gradient).all():
            raise RuntimeError(f"component {component} failed parity, physical health or gradient contract")
        print(f"Component {component} completed in {report['runtime_seconds']:.1f}s", flush=True)
        return gradient

    parts = common.execute_components(evaluate)
    gradients = common.synthesize(parts["T"], parts["S"], images["r_S"])
    historical = common.geometry.read_arrays(Path(args.a_run) / "numpy/update_00.npz")
    check = common.q_check(gradients["A"], historical["gradient_q"])
    check["reference"] = str(Path(args.a_run) / "numpy/update_00.npz") + "::gradient_q"
    image_gradients = {k: images[f"image_gradient_{k}"] for k in common.KINDS}
    metrics, components, directions = common.gradient_diagnostics(image_gradients, gradients, images["q0"], images["q_fit"],
                                                                  images["basis"], images["power0_W"], images["power_fit_W"])
    common.add_actual_step(metrics, components, "A", historical, gradients, images["q0"], images["q_fit"], images["power0_W"], images["power_fit_W"])
    values = {**images, **directions, "schema_name": np.asarray("dists_abc_u0_gradients"),
              **{f"q_gradient_{k}": v for k, v in gradients.items()},
              **{f"historical_A_first_step_{k}": v for k, v in historical.items()}}
    for kind in common.KINDS:
        values[f"q_gradient_source_{kind}"] = np.asarray("full PF pullback of original weighted component" if kind in ("T", "S") else "linear synthesis from T/S component PF pullbacks")
    common.write_new_arrays(output / "numpy/u0_gradients.npz", values)
    common.io.write_csv(output / "reports/gradient_components.csv", components)
    common.io.write_csv(output / "reports/gradient_metrics.csv", metrics)
    common.io.write_json(output / "reports/gradient_checks.json", {"A_q": check, "passed": check["passed"]})
    summary.update(A_q_check=check, r_S=float(images["r_S"]), counts={"component_forward_reverse": summary["component_completed"], "pure_pf_forward": 0})
    if not check["passed"]:
        raise RuntimeError("synthesized A-q gradient does not close against historical A-u0")
    summary.update(complete=True, status="complete")
    common.io.write_json(output / "reports/summary.json", summary)
    print(f"Historical A closure passed: E_max={check['E_max']:.6g}; exactly two component pullbacks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("cpu", "gpu"), required=True)
    for name in ("ab-root", "a-run", "fit-archive", "target-boundary", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    output = common.offline.prepare_output(args.output_dir)
    summary = {"complete": False, "status": "building", "phase": args.phase, "source_commit": args.source_commit}
    try:
        with common.memory_monitor(output, common.GPU_UUIDS[0] if args.phase == "gpu" else None, 64 if args.phase == "gpu" else 8):
            (cpu_diagnostic if args.phase == "cpu" else gpu_diagnostic)(args, output, summary)
    except Exception as error:
        common.offline.record_failure(output, summary, error)
        raise


if __name__ == "__main__":
    main()
