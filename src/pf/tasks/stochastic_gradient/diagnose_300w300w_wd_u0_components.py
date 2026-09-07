"""Retained-boundary WD decomposition and at most four frozen-u0 PF VJPs.

Independent diagnostic: never starts optimization or writes production inputs.
CPU, q-space, and local plotting are separate invocations of this new script.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np


LAYERS = ("relu1_2", "relu2_2", "relu3_3", "relu4_3", "relu5_3")
MAIN = ("WD", "density", "shallow", "middle", "deep", "mean", "std", "total")
SOURCE_COMMIT = "134579e95a45c7235b6c53c3a3d35a7e7f80124e"


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event(event_name, **values):
    print(json.dumps(dict(event=event_name, **values), allow_nan=False), flush=True)


def read_inputs(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    config = json.loads(str(data["config_json"]))
    if config["source_commit"] != SOURCE_COMMIT:
        raise ValueError("wrong formal source commit")
    for name in ("u0", "target", "fit"):
        a = data[name]
        if a.shape != (101, 499) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"invalid {name} boundary")
    np.testing.assert_array_equal(data["q0"], np.full(12, 300 / 700, np.float32))
    np.testing.assert_array_equal(data["bbox"], (0, 50, 4, 253))
    np.testing.assert_allclose(data["spacing_mm"], [.002] * 3, rtol=0, atol=1e-12)
    return data, config


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else None


def closure(actual, expected, tolerance):
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    error = actual - expected
    denominator = float(np.linalg.norm(expected))
    relative = float(np.linalg.norm(error)) / denominator if denominator else None
    return dict(relative_l2=relative, max_abs=float(np.max(np.abs(error))),
                passed=bool(relative <= tolerance) if relative is not None else bool(np.all(error == 0)))


def component_tensors(visual, x):
    """Keep each official weighted distance differentiable; only split addition."""
    torch = visual.torch
    features = visual.model(visual.prepare(x), num_scales=3)
    groups, leaves = {}, []

    def add(name, tensor):
        groups[name] = groups[name] + tensor if name in groups else tensor

    for index, (f, target, stats, weights) in enumerate(zip(
            features, visual.target_features, visual.target_stats, visual.weights, strict=True)):
        scale = "raw" if index == 0 else f"S{(index-1)//5}"
        layer = "raw" if index == 0 else LAYERS[(index-1) % 5]
        feature_name = "raw" if index == 0 else f"{scale}/{layer}"
        means, variances = visual.feature_wd.multi_level_stats(f)
        target_means, target_vars = stats
        parts = [(0, "direct", (weights[0] * (f-target).square()).mean())]
        for k in range(5):
            std = torch.sqrt(torch.clamp(variances[k], min=1e-8))
            target_std = torch.sqrt(torch.clamp(target_vars[k], min=1e-8))
            parts.extend(((k+1, "mean", (weights[k+1] * (means[k]-target_means[k]).square()).mean()),
                          (k+1, "std", (weights[k+1] * (std-target_std).square()).mean())))
        for k, kind, raw in parts:
            tensor = raw / visual.scales["wd0"]
            leaves.append(dict(scale=scale, layer=layer, k=k, statistic=kind,
                               raw=float(raw.detach()), normalized=float(tensor.detach())))
            add("WD", tensor)
            add(kind, tensor)
            add(feature_name, tensor)
            if index:
                add(scale, tensor)
                add(layer, tensor)
                add("shallow" if layer in LAYERS[:2] else "middle" if layer == LAYERS[2] else "deep", tensor)
    for size, candidate, target in zip((5, 15, 31), visual.density_maps(x), visual.target_density, strict=True):
        raw = (candidate-target).square().mean()
        tensor = raw / (3 * visual.scales["density0"])
        groups[f"density_{size}"] = tensor
        add("density", tensor)
        leaves.append(dict(scale="density", layer="boundary", k=size, statistic="density",
                           raw=float(raw.detach()), normalized=float(tensor.detach())))
    groups["total"] = groups["WD"] + groups["density"]
    return groups, leaves


def cpu_diagnostic(data, config, output):
    import torch
    import torchvision
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity

    visual = LocalWassersteinDensity(data["target"][None], config["normalization"])
    for key, expected in config["visual_loss"].items():
        if visual.metadata[key] != expected:
            raise ValueError(f"changed visual setting: {key}")
    scores = []
    for name in ("u0", "target", "fit"):
        score = visual.evaluate(data[name][None])
        scores.append(dict(state=name, **{k: float(v) for k, v in score.items()}))
    write_csv(output / "reports/state_scores.csv", scores)
    for key, value in (("total", 2.), ("wd_normalized", 1.), ("density_normalized", 1.)):
        np.testing.assert_allclose(scores[0][key], value, rtol=1e-4, atol=1e-6)
    for key in ("wd_raw", "density_raw"):
        if "u0_" + key in data:
            np.testing.assert_allclose(scores[0][key], float(data["u0_"+key]), rtol=1e-4, atol=1e-6)
    baseline = visual.evaluate(data["u0"][None], need_grad=True)
    x = torch.tensor(data["u0"][None], requires_grad=True)
    groups, leaves = component_tensors(visual, x)
    write_csv(output / "reports/leaf_contributions.csv", leaves)
    gradients, scalars = {}, {}
    for name, tensor in groups.items():
        gradients[name] = torch.autograd.grad(tensor, x, retain_graph=True)[0].detach().numpy()[0]
        scalars[name] = float(tensor.detach())
        event("image_component", name=name, scalar=scalars[name], norm=float(np.linalg.norm(gradients[name])))
    np.savez_compressed(output / "numpy/image_gradients.npz", **gradients)
    checks = dict(production_total=closure(gradients["total"], baseline["gradient"][0], 1e-4))
    decompositions = {
        "total": ("WD", "density"),
        "WD_scales": ("raw", "S0", "S1", "S2"),
        "WD_layers": ("raw", *LAYERS),
        "WD_depth": ("raw", "shallow", "middle", "deep"),
        "WD_statistics": ("mean", "std", "direct"),
        "density": ("density_5", "density_15", "density_31"),
    }
    for name, children in decompositions.items():
        parent = "WD" if name.startswith("WD_") else name
        np.testing.assert_allclose(sum(scalars[c] for c in children), scalars[parent], rtol=1e-4, atol=1e-6)
        checks[name] = closure(sum(gradients[c] for c in children), gradients[parent], 1e-4)
    np.testing.assert_allclose(scalars["WD"], scores[0]["wd_normalized"], rtol=1e-4, atol=1e-6)
    delta = data["fit"].astype(np.float64) - data["u0"]
    rows = []
    for name, g in gradients.items():
        dot = float(np.vdot(g.astype(np.float64), delta))
        rows.append(dict(component=name, scalar=scalars[name], gradient_l2=float(np.linalg.norm(g.astype(np.float64))),
                         descent_fit_cosine=cosine(-g, delta), descent_fit_dot=-dot, gradient_dot_fit=dot,
                         gradient_total_cosine=cosine(g, gradients["total"])))
    write_csv(output / "reports/image_components.csv", rows)
    write_csv(output / "reports/image_pairwise_cosines.csv", [dict(left=a, right=b, cosine=cosine(ga, gb))
              for a, ga in gradients.items() for b, gb in gradients.items()])
    report = dict(complete=True, passed=all(c["passed"] for c in checks.values()), checks=checks,
                  torch_version=torch.__version__, torchvision_version=torchvision.__version__,
                  source_config=config, source_paths=json.loads(str(data["source_paths_json"])),
                  boundary_extent_xz_um=[8,506,0,100], boundary_sampling_xz_um=[1,1],
                  pf_forward_calls=0, pf_backward_calls=0,
                  shallow_deep_cosine=cosine(gradients["shallow"], gradients["deep"]),
                  note="Fit-200 is a local reference direction, not an optimum; aggregates overlap.")
    write_json(output / "reports/cpu_report.json", report)
    if not report["passed"]:
        raise RuntimeError("image-gradient closure failed")
    event("cpu_complete", scores=scores, checks=checks)


def read_q_resume(output, historical):
    """Resume completed cotangents, never a PF state or an unvalidated gradient."""
    report = json.loads((output / "reports/q_report.json").read_text())
    with np.load(output / "numpy/q_gradients.npz", allow_pickle=False) as a:
        gradients = {k:a[k] for k in a.files}
    np.testing.assert_array_equal(gradients["historical_total"], historical)
    for name,g in gradients.items():
        if g.shape != (12,) or g.dtype != np.float32 or not np.isfinite(g).all():
            raise ValueError(f"invalid retained q gradient {name}")
        if name != "historical_total" and not report["checks"].get(name+"_boundary", {}).get("passed"):
            raise ValueError(f"cannot resume unvalidated q gradient {name}")
    if len(gradients)-1 != report["pf_backward_calls"]:
        raise ValueError("saved gradient and PF-call counts disagree")
    return report, gradients


def q_diagnostic(data, config, output, seed2_tesr, resume=False):
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as reference
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("requires formal global FP32 and GPU")
    cpu = json.loads((output / "reports/cpu_report.json").read_text())
    if not cpu["passed"]:
        raise RuntimeError("CPU checks must pass first")
    with np.load(output / "numpy/image_gradients.npz", allow_pickle=False) as a:
        images = {name: a[name] for name in ("WD", "density", "shallow", "deep")}
    candidate, _, provenance = build_different_init_problems(seed2_tesr)
    for name in ("crn", "initial", "target"):
        actual = reference.base._jsonable({k: v for k,v in provenance[name].items() if k != "path"})
        expected = {k:v for k,v in config["source_metadata"][name].items() if k != "path"}
        if actual != expected:
            raise RuntimeError(f"frozen {name} provenance mismatch")
    if config["physics"] != reference.PHYSICS:
        raise RuntimeError("formal physics mismatch")
    _, primal, _ = reference.build_forward(candidate)
    matrix = jnp.asarray(data["basis_matrix"], jnp.float32)
    roi = jnp.zeros(reference.SHAPE[::2], jnp.float32).at[0:50,4:253].set(1.)

    def objective(q, cotangent):
        result = primal(jnp.float32(700) * (matrix @ q))
        eta_xz = result["eta"].reshape((*reference.SHAPE,-1))[:,50]
        boundary = roi_soft_boundary(eta_xz, roi, reference.BBOX, beta=10.)
        value = jnp.vdot(boundary, jax.lax.stop_gradient(cotangent))
        return value, dict(boundary=boundary, fired=result["state"].fired,
                           blocked=result["blocked"], **{k:result[k] for k in reference.HEALTH})

    q0 = jnp.asarray(data["q0"], jnp.float32)
    start = time.monotonic()
    event("compiling_q_vjp", shape=[int(v) for v in data["shape_zyx"]], remat=reference.PHYSICS)
    compiled = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q0, jnp.asarray(images["WD"])).compile()
    report = dict(complete=False, attempted_pf_value_gradient_calls=0, pf_forward_calls=0,
                  pf_backward_calls=0, compile_seconds=time.monotonic()-start, rows=[],
                  jax_version=jax.__version__, device=str(jax.devices()[0]), checks={},
                  allocator={k:os.environ.get(k) for k in ("JAX_ENABLE_X64", "CUDA_VISIBLE_DEVICES",
                             "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR")})
    path = output / "reports/q_report.json"
    gradients = {"historical_total": data["historical_gradient_q"]}
    if resume:
        previous, gradients = read_q_resume(output, data["historical_gradient_q"])
        report.update({k:previous[k] for k in ("rows", "checks", "attempted_pf_value_gradient_calls",
                                             "pf_forward_calls", "pf_backward_calls")})
        report["previous_compile_seconds"] = previous["compile_seconds"]
        report["resumed_components"] = [k for k in gradients if k != "historical_total"]
    write_json(path, report)
    planned = ["WD", "density"]
    position = 0
    while position < len(planned):
        name = planned[position]
        if name not in gradients:
            report["attempted_pf_value_gradient_calls"] += 1
            write_json(path, report)
            start = time.monotonic()
            (_, aux), g = compiled(q0, jnp.asarray(images[name], jnp.float32))
            g, aux = jax.device_get((g, aux))
            report["pf_forward_calls"] += 1
            report["pf_backward_calls"] += 1
            gradients[name] = np.asarray(g)
            np.savez_compressed(output / "numpy/q_gradients.npz", **gradients)
            error = closure(aux["boundary"], data["u0"], 1e-5)
            error["passed"] = error["passed"] and bool(aux["finite"]) and not any(int(aux[k]) for k in reference.HEALTH[1:])
            report["checks"][name+"_boundary"] = error
            write_json(path, report)
            if not error["passed"]:
                raise RuntimeError("u0 PF replay mismatch or invalid physics state")
            if g.shape != (12,) or g.dtype != np.float32 or not np.isfinite(g).all():
                raise RuntimeError("invalid q gradient")
            delta_power = -700. * data["basis_matrix"].astype(np.float64) @ g.astype(np.float64)
            row = dict(component=name, gradient_l2=float(np.linalg.norm(g.astype(np.float64))),
                       descent_fit_cosine=cosine(-g, data["q_fit"]-data["q0"]),
                       cosine_historical_total=cosine(g,data["historical_gradient_q"]),
                       front_delta_W=float(delta_power[:67].mean()), back_delta_W=float(delta_power[67:].mean()),
                       runtime_seconds=time.monotonic()-start, gradient_q=g.tolist())
            report["rows"].append(row)
            event("q_component", **row)
        if name == "density":
            check = closure(gradients["WD"]+gradients["density"], gradients["historical_total"], 1e-3)
            report["checks"]["sum_vs_historical"] = check
            if not check["passed"]:
                write_json(path, report)
                raise RuntimeError("WD+density q gradient does not close to historical total")
            wd_power = -700. * data["basis_matrix"].astype(np.float64) @ gradients["WD"].astype(np.float64)
            depth_cosine = cpu["shallow_deep_cosine"]
            if not (wd_power[:67].mean() > 0 and wd_power[67:].mean() < 0) or (depth_cosine is not None and depth_cosine < 0):
                planned.extend(("shallow", "deep"))
        write_json(path, report)
        position += 1
    report["complete"] = True
    write_json(path, report)
    write_q_summary(data, output, gradients)
    event("q_complete", pf_backward_calls=report["pf_backward_calls"], checks=report["checks"])


def write_q_summary(data, output, gradients):
    """Include the exact middle+raw residual without another PF backward."""
    gradients = dict(gradients)
    if "shallow" in gradients and "deep" in gradients:
        gradients["middle_plus_raw"] = gradients["WD"] - gradients["shallow"] - gradients["deep"]
    write_csv(output / "reports/q_pairwise_cosines.csv", [dict(left=a,right=b,cosine=cosine(ga,gb))
              for a,ga in gradients.items() for b,gb in gradients.items()])
    rows = []
    for name,g in gradients.items():
        power = -700. * data["basis_matrix"].astype(np.float64) @ g.astype(np.float64)
        rows.append(dict(component=name, source="WD - shallow - deep; no extra PF call" if name == "middle_plus_raw" else
                         "retained formal gradient" if name == "historical_total" else "PF VJP",
                         gradient_l2=float(np.linalg.norm(g.astype(np.float64))),
                         descent_fit_cosine=cosine(-g,data["q_fit"]-data["q0"]),
                         front_delta_W=float(power[:67].mean()),back_delta_W=float(power[67:].mean()),
                         **{f"gq_{i+1:02d}":float(v) for i,v in enumerate(g)}))
    write_csv(output / "reports/q_components.csv", rows)


def plot_results(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style

    q_report = output / "reports/q_report.json"
    if q_report.exists() and json.loads(q_report.read_text())["complete"]:
        with np.load(output / "numpy/q_gradients.npz", allow_pickle=False) as a:
            write_q_summary(data, output, {k:a[k] for k in a.files})

    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "mathtext.fontset":"custom", "mathtext.rm":"Arial", "mathtext.it":"Arial:italic",
                         "mathtext.bf":"Arial:bold", "mathtext.fallback":"stix", "pdf.fonttype":42,
                         "svg.fonttype":"none", "font.size":10, "axes.grid":False,
                         "figure.facecolor":"white", "axes.facecolor":"white"})
    with (output / "reports/image_components.csv").open() as stream:
        metrics = {r["component"]:r for r in csv.DictReader(stream)}
    with np.load(output / "numpy/image_gradients.npz", allow_pickle=False) as a:
        gradients = {k:a[k] for k in a.files}
    labels = ("WD","Density","Shallow","Middle","Deep","Mean","Std","Total")
    colors = ("#0072B2","#D55E00","#009E73","#56B4E9","#CC79A7","#7A5195","#E69F00","#333333")
    for field, name, ylabel in (("scalar","01_loss_contribution","Normalized loss"),
                                ("gradient_l2","02_gradient_norm","Image-gradient L2 norm"),
                                ("descent_fit_cosine","03_fit_direction","Cosine with Fit-200 change")):
        fig, ax = plt.subplots(figsize=(8,3.6))
        values = [float(metrics[n][field]) if metrics[n][field] else np.nan for n in MAIN]
        bars = ax.bar(labels, values, color=colors, width=.65)
        ax.axhline(0,color="#333333",lw=.7)
        ax.set_ylabel(ylabel)
        if field == "descent_fit_cosine":
            ax.set_ylim(-1,1)
        else:
            ax.margins(y=.20)
        ax.bar_label(bars, labels=[f"{v:.3g}" for v in values], padding=3, fontsize=9)
        fig.subplots_adjust(left=.13,right=.98,top=.92,bottom=.25)
        fig.text(.13,.04,"Aggregates overlap: totals, VGG depth groups, and mean/std are different decompositions.",fontsize=8)
        apply_relative_frame_style(ax)
        fig.savefig(output / f"figures/{name}.png",dpi=200)
        plt.close(fig)
    matrix = np.array([[cosine(gradients[a],gradients[b]) for b in MAIN] for a in MAIN],dtype=float)
    fig,ax = plt.subplots(figsize=(6.5,5.7))
    im = ax.imshow(matrix,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set(xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels)
    plt.setp(ax.get_xticklabels(),rotation=45,ha="right",rotation_mode="anchor")
    for i in range(8):
        for j in range(8):
            v=matrix[i,j]
            ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "N/A",ha="center",va="center",fontsize=8,
                    color="white" if abs(v)>.65 else "black")
    fig.colorbar(im,ax=ax,label="Gradient cosine",fraction=.046,pad=.04)
    fig.subplots_adjust(left=.16,right=.86,bottom=.20,top=.97)
    apply_relative_frame_style(ax)
    fig.savefig(output / "figures/04_gradient_cosines.png",dpi=200)
    plt.close(fig)
    names=("WD","density","shallow","deep","total")
    limit=max(float(np.max(np.abs(gradients[n]))) for n in names)
    delta=data["fit"]-data["u0"]
    fig,axes=plt.subplots(6,1,figsize=(10,11.8))
    fig.subplots_adjust(left=.09,right=.81,bottom=.08,top=.97,hspace=.40)
    for i,ax in enumerate(axes):
        image=-gradients[names[i]] if i<5 else delta
        vmax=limit if i<5 else float(np.max(np.abs(delta)))
        im=ax.imshow(image,origin="lower",extent=(7.5,506.5,-.5,100.5),aspect="equal",cmap="RdBu_r",vmin=-vmax,vmax=vmax)
        ax.set(yticks=[0,100],ylabel="$z$ (µm)",xlim=(8,506),ylim=(0,100))
        ax.text(0,1.06,"$-g_I$: "+names[i] if i<5 else "Fit-200 − u0 (separate scale)",transform=ax.transAxes,fontsize=10)
        if i==4: gradient_image=im
        if i<5: ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("$x$ (µm)")
    fig.colorbar(gradient_image,cax=fig.add_axes((.85,.30,.018,.62)),label="Boundary descent ($-g_I$)")
    fig.colorbar(im,cax=fig.add_axes((.85,.08,.018,.10)),label="Δ boundary")
    apply_relative_frame_style(axes)
    fig.savefig(output / "figures/05_gradient_spatial_maps.png",dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--stage",choices=("cpu","q","plot"),required=True)
    parser.add_argument("--seed2-tesr",type=Path)
    parser.add_argument("--resume-q",action="store_true",help="reuse already validated component gradients")
    args=parser.parse_args()
    if args.stage=="q" and args.seed2_tesr is None:
        parser.error("q stage requires --seed2-tesr")
    for name in ("reports","numpy","figures","logs"):
        (args.output_dir/name).mkdir(parents=True,exist_ok=True)
    data,config=read_inputs(args.inputs)
    try:
        if args.stage=="cpu": cpu_diagnostic(data,config,args.output_dir)
        elif args.stage=="q": q_diagnostic(data,config,args.output_dir,args.seed2_tesr,args.resume_q)
        else: plot_results(data,args.output_dir)
    except Exception as exc:
        write_json(args.output_dir/f"reports/{args.stage}_error.json",dict(error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__=="__main__":
    main()
