"""Five retained pure-forward states for the seed-1 600/200 W WD reference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("JAX_ENABLE_X64", "0")

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear

from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import _build_basis
from src.pf.tasks.stochastic_gradient import run_bspline_dists_region_vgg_10step_2um as shared

base = shared.base
BBOX = (0, 50, 4, 253)
BACK = (249, 499)
SHAPE = (50, 100, 260)
ROLES = ("target", "initial", "fit_200", "direct_200", "direct_100")
LABELS = ("Target", "Initial-400/400", "Fit-600/200", "Direct-600/200", "Direct-600/100")
SEEDS = (1, 2, 2, 2, 2)
SOURCES = ("piecewise_600_200", "constant_q_400_700", "bounded_12d_fit", "piecewise_600_200", "piecewise_600_100")
HEALTH = ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")
PHYSICS = dict(n_steps=14167, capacity=16, q_occ_max=0.1, fixed_velocity_mm_per_s=700.0,
               mean_undercooling_K=8.0, std_undercooling_K=4.0, remat_mode="three_level",
               remat_chunk_steps=320, remat_inner_steps=32, remat_chunks_per_block=64,
               pf_integrator="custom_vjp", backward_kind="time_only", precision="global_fp32")
FIELDS = ("state", "seed", "power_source", "raw_WD", "normalized_WD", "raw_density",
          "normalized_density", "total", "back_WD", "back_density", "boundary_MSE",
          "melt_IoU", "Dice", "front_mean_power_W", "back_mean_power_W")


def event(name, **values):
    print(json.dumps(dict(event=name, **values), allow_nan=False), flush=True)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def power_errors(power, target):
    error = np.asarray(power, np.float64) - np.asarray(target, np.float64)
    return dict(rms_W=float(np.sqrt(np.mean(error**2))), mae_W=float(np.mean(np.abs(error))),
                max_abs_W=float(np.max(np.abs(error))), min_W=float(np.min(power)),
                max_W=float(np.max(power)), front_mean_W=float(np.mean(power[:67])),
                back_mean_W=float(np.mean(power[67:])))


def controls():
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        normalized_time_grid, high_low_target_power,
    )

    tau, knots, matrix, greville = _build_basis()
    active = normalized_time_grid(134, midpoint=True)
    visual = normalized_time_grid(257, midpoint=False)
    target = np.asarray(high_low_target_power(jnp.asarray(active), 600., 200.), np.float32)
    direct100 = np.asarray(high_low_target_power(jnp.asarray(active), 600., 100.), np.float32)
    fit = lsq_linear(matrix, target.astype(np.float64), bounds=(0., 700.), method="bvls", tol=1e-12)
    if not fit.success:
        raise RuntimeError(f"STOP: bounded power fit failed: {fit.message}")
    q64 = fit.x / 700.
    qfit = q64.astype(np.float32)
    qinitial = np.full(12, 400. / 700., np.float32)
    mapping = jax.jit(lambda q: jnp.float32(700.) * (jnp.asarray(matrix, jnp.float32) @ q))
    fitted = np.asarray(mapping(jnp.asarray(qfit)))
    initial = np.asarray(mapping(jnp.asarray(qinitial)))
    np.testing.assert_allclose(initial, 400., rtol=0, atol=1e-4)
    if not np.all((qfit >= 0) & (qfit <= 1)):
        raise RuntimeError("STOP: fitted q outside [0,1]")
    visual_matrix = BSpline.design_matrix(visual, knots, 3, extrapolate=False).toarray()
    target_visual = np.asarray(high_low_target_power(jnp.asarray(visual), 600., 200.), np.float32)
    direct100_visual = np.asarray(high_low_target_power(jnp.asarray(visual), 600., 100.), np.float32)
    small = dict(q_fit=qfit, q_fit_float64=q64, q_initial=qinitial, basis_matrix=matrix,
                 basis_tau=tau, knots=knots, greville=greville, tau_active=active, tau_visual=visual,
                 target_power_W=target, fitted_power_W=fitted, initial_power_W=initial,
                 direct100_power_W=direct100, fitted_power_float64_W=matrix @ fit.x,
                 target_visual_W=target_visual, fitted_visual_W=(700.*visual_matrix @ q64).astype(np.float32),
                 initial_visual_W=np.full(257, 400., np.float32), direct100_visual_W=direct100_visual)
    errors = dict(solver="scipy.optimize.lsq_linear", method="bvls", tolerance=1e-12,
                  coefficient_bounds_W=[0., 700.], solver_success=True,
                  float64=power_errors(small["fitted_power_float64_W"], target),
                  actual_fp32=power_errors(fitted, target),
                  interpretation="controller-space power fit; no morphology optimality claim")
    return small, errors


def validate_state(state):
    if int(state["schema_version"]) != 1 or str(state["state_role"]) not in ROLES:
        raise RuntimeError("STOP: invalid state schema/role")
    if tuple(state["shape_zyx"]) != SHAPE or int(state["xz_index"]) != 50:
        raise RuntimeError("STOP: invalid spatial shape/index")
    np.testing.assert_allclose(state["spacing_mm"], [.002]*3, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(state["fixed_observation_bbox"], BBOX)
    expected = {"eta": ((int(np.prod(SHAPE)), len(state["colors"])), np.float32),
                "maximum_temperature": ((int(np.prod(SHAPE)),), np.float32),
                "boundary": ((101, 499), np.float32), "P_active": ((134,), np.float32),
                "P_visual": ((257,), np.float32)}
    for key, (shape, dtype) in expected.items():
        a = state[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise RuntimeError(f"STOP: invalid archive {key}: {a.shape}/{a.dtype}")
    if not bool(state["finite"]) or any(int(state[k]) for k in HEALTH[1:]):
        raise RuntimeError("STOP: invalid PF state")


def save_state(path, state):
    if path.exists():
        raise FileExistsError(path)
    validate_state(state)
    base._atomic_savez(path, **state)


def build_forward(problem):
    """Use the WD runner's primal, without differentiating the callable."""
    import jax
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward

    problem = dict(problem)
    if tuple(problem["shape_zyx"]) != SHAPE:
        raise RuntimeError("STOP: problem shape changed")
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"], 134, kernel=problem.get("thermal_kernel", "dense"),
        shape_zyx=SHAPE, fixed_velocity_mm_per_s=700.)
    parameters = problem["parameters"]._replace(mean_undercooling_K=8., std_undercooling_K=4.)
    primal = make_hard_v2_backward_forward(
        problem, n_steps=14167, capacity=16, q_occ_max=.1, backward_kind="time_only",
        remat_mode="three_level", remat_chunk_steps=320, remat_inner_steps=32,
        remat_chunks_per_block=64, pf_integrator="custom_vjp", fixed_pf_parameters=parameters)
    forward = jax.jit(lambda power: primal(power, parameters))
    maximum = jax.jit(lambda power: shared.streaming_temperature_maximum(
        problem["temperature_for_process"], power, 14167))
    return problem, forward, maximum


def run_forward(args):
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems

    if args.output_dir.exists():
        raise FileExistsError(f"refusing existing output: {args.output_dir}")
    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("STOP: physical GPU 0 and FP32 required")
    gpu = __import__("subprocess").check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
    if len(gpu) != 1 or "RTX 5090" not in gpu[0]:
        raise RuntimeError(f"STOP: expected a single RTX 5090: {gpu}")
    old = args.old_wd_root
    reference = json.loads((old / "output/reports/run_config.json").read_text())
    for key in ("n_steps", "capacity", "q_occ_max", "fixed_velocity_mm_per_s", "remat_mode", "remat_inner_steps", "remat_chunks_per_block", "precision"):
        if reference["physics"][key] != PHYSICS[key]:
            raise RuntimeError(f"STOP: WD physical setting mismatch: {key}")
    if reference["loss"]["fixed_bbox"] != list(BBOX) or reference["loss"]["boundary_beta"] != 10. or not reference["loss"]["vertical_flip"]:
        raise RuntimeError("STOP: WD observation mismatch")
    for key, value in dict(log2_sigma=4, num_scales=3, num_levels=5, threads=4, density_sizes_px=[5,15,31]).items():
        if reference["visual_loss"][key] != value:
            raise RuntimeError(f"STOP: WD setting mismatch: {key}")
    output = args.output_dir
    (output / "reports").mkdir(parents=True)
    (output / "numpy").mkdir()
    (output / "controls").mkdir()
    control, errors = controls()
    base._atomic_savez(output / "controls/power_fit.npz", **control)
    base._atomic_json(output / "reports/fit_error.json", errors)
    base._atomic_json(output / "controls/fitted_q.json", dict(q=control["q_fit"].tolist(), q_float64=control["q_fit_float64"].tolist()))
    candidate, target, provenance = build_different_init_problems(old / "inputs/seed2_raster.tesr")
    with np.load(old / "inputs/target.npz", allow_pickle=False) as old_target:
        colors = old_target["colors"]
    cfg = dict(source_commit=args.source_commit, base_wd_commit="bb199563dcc6fd274a9a01f1f32fd4e4701f388a",
               old_wd_root=str(old), source_metadata=provenance, physics=PHYSICS,
               physical_gpu=gpu[0], roi=list(BBOX), boundary_beta=10., boundary_shape=[101,499],
               vertical_flip=True, dtype="float32", loss_settings={k:v for k,v in reference["visual_loss"].items() if k != "scales"},
               target_archive=str(output / "numpy/target.npz"), initial_q=control["q_initial"].tolist(),
               forward_path="WD runner primal only; no differentiation; full Tmax via original streaming thermal",
               direct100_source="fresh forward; no verified archive with matching primal provenance found",
               pf_forward_budget=5, gradient_calls=0, backward_calls=0, optimizer_updates=0)
    base._atomic_json(output / "reports/run_config.json", cfg)
    powers = [control[k] for k in ("target_power_W", "initial_power_W", "fitted_power_W", "target_power_W", "direct100_power_W")]
    visuals = [control[k] for k in ("target_visual_W", "initial_visual_W", "fitted_visual_W", "target_visual_W", "direct100_visual_W")]
    qs = [np.empty(0,np.float32), control["q_initial"], control["q_fit"], np.empty(0,np.float32), np.empty(0,np.float32)]
    status = dict(complete=False, phase="forward", completed_states=[], pf_forward_calls=0,
                  backward_calls=0, gradient_calls=0, optimizer_updates=0, source_commit=args.source_commit)
    for i, role in enumerate(ROLES):
        status["active_state"] = role
        base._atomic_json(output / "reports/summary.json", status)
        if i in (0,1):
            problem, forward, maximum = build_forward(target if i == 0 else candidate)
        event("forward_started", state=role, seed=SEEDS[i])
        status["pf_forward_calls"] += 1
        base._atomic_json(output / "reports/summary.json", status)
        start = time.perf_counter()
        result = jax.device_get(forward(jnp.asarray(powers[i])))
        seconds = time.perf_counter() - start
        health = {k: np.asarray(result[k]) for k in HEALTH}
        if not bool(health["finite"]) or any(int(health[k]) for k in HEALTH[1:]):
            base._atomic_savez(output / f"numpy/failed_{role}.npz", eta=result["eta"], P_active=powers[i], **health)
            raise RuntimeError(f"STOP: invalid PF result in {role}")
        event("forward_complete", state=role, seconds=seconds)
        # Persist actual eta before the independent thermal-only archival pass.
        retained = output / f"numpy/{role}_eta_retained.npz"
        base._atomic_savez(retained, eta=np.asarray(result["eta"]), P_active=powers[i], state_role=np.asarray(role), source_commit=np.asarray(args.source_commit))
        start = time.perf_counter()
        tmax = np.asarray(maximum(jnp.asarray(powers[i]))).reshape(-1)
        thermal_seconds = time.perf_counter() - start
        eta = np.asarray(result["eta"])
        boundary = shared.boundary_from_xz(eta.reshape((*SHAPE, -1))[:, 50], BBOX, 10.)
        state = dict(schema_version=np.asarray(1,np.int32), state_role=np.asarray(role), label=np.asarray(LABELS[i]),
                     seed=np.asarray(SEEDS[i],np.int32), target_seed=np.asarray(1,np.int32), q=qs[i],
                     eta=eta, maximum_temperature=tmax, colors=colors, boundary=boundary,
                     tau_active=control["tau_active"], tau_visual=control["tau_visual"],
                     P_active=powers[i], P_visual=visuals[i], power_source=np.asarray(SOURCES[i]),
                     fixed_velocity_mm_per_s=np.asarray(700.,np.float32),
                     shape_zyx=np.asarray(SHAPE,np.int32), spacing_mm=np.asarray(problem["config"].spacing,np.float64),
                     xz_index=np.asarray(50,np.int32), liquidus_temperature=np.asarray(problem["config"].nucleation.liquidus_temperature,np.float64),
                     fixed_observation_bbox=np.asarray(BBOX,np.int32), boundary_beta=np.asarray(10.,np.float32),
                     source_commit=np.asarray(args.source_commit), fired=np.asarray(result["state"].fired), blocked=np.asarray(result["blocked"]),
                     forward_seconds=np.asarray(seconds), thermal_seconds=np.asarray(thermal_seconds), **health)
        save_state(output / f"numpy/{role}.npz", state)
        status["completed_states"].append(role)
        base._atomic_json(output / "reports/summary.json", status)
        event("state_archived", state=role, forward_seconds=seconds, thermal_seconds=thermal_seconds,
              fired=int(np.count_nonzero(state["fired"])), blocked=int(np.count_nonzero(state["blocked"])))
        del state, result, eta, tmax
    status.update(phase="forward_complete", active_state=None)
    base._atomic_json(output / "reports/summary.json", status)


def morphology_fields(state):
    from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields
    view = dict(state, eta=state["eta"][None], maximum_temperature=state["maximum_temperature"][None])
    return _morphology_fields(view, 0)


def back_region(boundary):
    return boundary[..., BACK[0]:BACK[1]]


def official_scalar(visual, left, right):
    """Unmodified official WD, reusing the same frozen backbone and weights."""
    import torch
    from src.pf.vgg_design._wasserstein_distortion_official import VGG16WassersteinDistortion
    model = VGG16WassersteinDistortion.__new__(VGG16WassersteinDistortion)
    torch.nn.Module.__init__(model)
    model.grayscale = True
    model.normalize_center_to_zero = False
    model.feature_backbone = visual.model
    model.wasserstein_distortion_feature = visual.feature_wd
    return model(torch.flip(left[:,None],(2,)), torch.flip(right[:,None],(2,)),
                 torch.full((1,1,*left.shape[-2:]),4.,dtype=torch.float32), num_scales=3)


def back_terms(visual, left, right):
    import torch
    left, right = back_region(left), back_region(right)
    wd = official_scalar(visual, left, right)
    density = torch.stack([(a-b).square().mean() for a,b in zip(
        visual.density_maps(left), visual.density_maps(right), strict=True)]).mean()
    return float(wd), float(density)


def independent_metrics(state, target):
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import melt_soft_mask, soft_dice_loss
    temp = state["maximum_temperature"].reshape(SHAPE)[:,50]
    ref = target["maximum_temperature"].reshape(SHAPE)[:,50]
    liquidus = float(target["liquidus_temperature"])
    a, b = temp >= liquidus, ref >= liquidus
    union = np.count_nonzero(a|b)
    z0,z1,x0,x1 = BBOX
    soft_a = melt_soft_mask(jnp.asarray(temp), tau_K=2.)[z0:z1,x0:x1]
    soft_b = melt_soft_mask(jnp.asarray(ref), tau_K=2.)[z0:z1,x0:x1]
    return dict(boundary_MSE=float(np.mean((state["boundary"].astype(np.float64)-target["boundary"])**2)),
                melt_IoU=float(np.count_nonzero(a&b)/union) if union else 1.,
                Dice=float(soft_dice_loss(soft_a,soft_b,epsilon=1e-8)))


def comparison(rows, left, right):
    a, b = rows[ROLES.index(left)], rows[ROLES.index(right)]
    keys = FIELDS[3:14]
    return {k:dict(left=a[k],right=b[k],delta=a[k]-b[k],
                   percent_change=100*(a[k]-b[k])/b[k] if b[k] != 0 else None) for k in keys}


def collect(args):
    import torch
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
    output = args.output_dir
    status = json.loads((output / "reports/summary.json").read_text())
    if status["completed_states"] != list(ROLES) or status["phase"] != "forward_complete":
        raise RuntimeError("STOP: five retained states required")
    target = arrays(output / "numpy/target.npz")
    initial = arrays(output / "numpy/initial.npz")
    validate_state(target)
    validate_state(initial)
    visual = LocalWassersteinDensity(target["boundary"][None])
    ref = torch.tensor(target["boundary"][None])
    with torch.no_grad():
        u0 = torch.tensor(initial["boundary"][None])
        wd0, density0, _ = visual.raw_terms(u0)
        visual.freeze_scales(dict(wd0=float(wd0),density0=float(density0)))
        official = official_scalar(visual,u0,ref)
        torch.testing.assert_close(wd0,official,rtol=1e-6,atol=1e-7)
        checks = dict(official_scalar_passed=True, official_WD=float(official), cached_WD=float(wd0))
        rows = []
        for role in ROLES:
            state = target if role == "target" else arrays(output / f"numpy/{role}.npz")
            validate_state(state)
            if str(state["state_role"]) != role or str(state["source_commit"]) != args.source_commit:
                raise RuntimeError("STOP: state role/commit mismatch")
            tensor = torch.tensor(state["boundary"][None])
            value, parts = visual.evaluate_torch(tensor)
            back_wd, back_density = back_terms(visual,tensor,ref)
            power = state["P_active"].astype(np.float64)
            row = dict(state=role,seed=int(state["seed"]),power_source=str(state["power_source"]),
                       raw_WD=float(parts["wd_raw"]),normalized_WD=float(parts["wd_normalized"]),
                       raw_density=float(parts["density_raw"]),normalized_density=float(parts["density_normalized"]),
                       total=float(value),back_WD=back_wd,back_density=back_density,
                       **independent_metrics(state,target), front_mean_power_W=float(power[:67].mean()),
                       back_mean_power_W=float(power[67:].mean()))
            if not all(np.isfinite(row[k]) for k in FIELDS[3:]):
                raise RuntimeError(f"STOP: nonfinite score for {role}")
            rows.append(row)
            event("scored", **row)
    for key in ("raw_WD","raw_density","total","back_WD","back_density"):
        if abs(rows[0][key]) > 1e-6:
            raise RuntimeError(f"STOP: Target/self {key} not zero")
    np.testing.assert_allclose([rows[1]["normalized_WD"],rows[1]["normalized_density"],rows[1]["total"]],[1,1,2],rtol=0,atol=1e-6)
    base._atomic_csv(output / "reports/scores.csv",rows,FIELDS)
    cfg = json.loads((output / "reports/run_config.json").read_text())
    cfg.update(normalization=visual.scales,normalization_source="this actual Initial-400/400 versus this Target-600/200",
               metric_definitions=dict(full_boundary=[101,499],back_columns=[249,499],back_extent_um=[257,506],
                                       back_method="crop first; unmodified official WD and zero-padded density",
                                       melt_IoU="full center XZ, Tmax >= liquidus",Dice="soft melt Dice LOSS in fixed ROI, tau_K=2, epsilon=1e-8"))
    base._atomic_json(output / "reports/run_config.json",cfg)
    pairs = {f"{a}_vs_{b}":comparison(rows,a,b) for a,b in [("fit_200","initial"),("direct_200","direct_100"),("fit_200","direct_200"),("direct_200","initial")]}
    base._atomic_json(output / "reports/comparisons.json",pairs)
    render(output,rows)
    status.update(complete=True,phase="collected",normalization=visual.scales,checks=checks,
                  scientific_decision="pending joint numerical and morphology review",new_pf_calls_in_collection=0)
    base._atomic_json(output / "reports/summary.json",status)
    event("complete",pf_forward_calls=status["pf_forward_calls"],gradient_calls=0)


def render(output,rows):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style,save_figure
    figure_style()
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1,5,figsize=(20,2.8))
    for ax,role,label in zip(axes,ROLES,LABELS,strict=True):
        state = arrays(output / f"numpy/{role}.npz")
        fields = morphology_fields(state)
        base._atomic_savez(output / f"numpy/{role}_ipf.npz",
                           schema_version=np.asarray(1,np.int32), state_role=np.asarray(role),
                           dominant_xz=np.argmax(state["eta"].reshape((*SHAPE,-1))[:,50],axis=-1).astype(np.int32),
                           morphology_ipf_xz=fields["orientation_rgb"], morphology_boundary_rgba=fields["boundary_rgba"],
                           shape_zyx=state["shape_zyx"], spacing_mm=state["spacing_mm"],
                           xz_index=state["xz_index"], source_commit=state["source_commit"])
        for key in ("orientation_rgb","boundary_rgba"):
            ax.imshow(fields[key],origin="lower",interpolation="nearest",extent=(0,520,0,100),aspect="equal")
        ax.set(xlim=(0,520),ylim=(0,100),xlabel=r"$x$ (µm)",xticks=(0,250,500),yticks=(0,50,100))
        ax.set_title(label,fontsize=10,pad=7)
    axes[0].set_ylabel(r"$z$ (µm)")
    save_figure(fig,axes,figures / "morphology.png")
    control = arrays(output / "controls/power_fit.npz")
    fig,ax = plt.subplots(figsize=(6.5,3.8))
    for key,label,color in [("target_power_W","Target 600/200","#333333"),("initial_power_W","Initial 400/400","#999999"),("direct100_power_W","Direct 600/100","#CC6677")]:
        p = control[key]
        ax.step(np.arange(135)/134,np.r_[p,p[-1]],where="post",label=label,color=color,lw=1.7)
    ax.plot(control["basis_tau"],control["fitted_power_W"],label="Fit 600/200",color="#0072B2",lw=1.8)
    ax.set(xlabel="Normalized time",ylabel="Power (W)",xlim=(0,1),ylim=(0,700))
    ax.legend(frameon=False,fontsize=9)
    save_figure(fig,[ax],figures / "power.png")
    fig,axes = plt.subplots(1,4,figsize=(13,3.6))
    colors = ["#999999","#0072B2","#009E73","#CC6677"]
    for ax,key,label in zip(axes,("normalized_WD","normalized_density","total","back_WD"),("Normalized WD","Normalized density","Total","Back WD"),strict=True):
        ax.bar(np.arange(4),[r[key] for r in rows[1:]],color=colors,width=.65)
        ax.set_xticks(np.arange(4),["Initial","Fit-200","Direct-200","Direct-100"],rotation=30,ha="right")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    save_figure(fig,axes,figures / "scores.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("forward","collect"),required=True)
    parser.add_argument("--old-wd-root",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--source-commit",required=True)
    args = parser.parse_args()
    try:
        (run_forward if args.stage == "forward" else collect)(args)
    except Exception as exc:
        if (args.output_dir / "reports").is_dir():
            base._atomic_json(args.output_dir / "reports/failure.json",dict(stage=args.stage,error=repr(exc),source_commit=args.source_commit))
        raise


if __name__ == "__main__":
    main()
