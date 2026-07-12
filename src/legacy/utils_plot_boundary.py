"""Binary boundary panel plotter for Example 1 calibration comparisons."""
import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.image
import jax.numpy as np
import numpy as onp
import scipy.ndimage as ndi
from PIL import Image

from src.reference_code.vgg_st import phase_field_model as G
from src.reference_code.vgg_st import soft_boundary as SB


ROW_SPECS = {
    "init": {
        "label": "Initial guess",
        "params_path": None,
        "fallback_paths": (),
        "params": (1.0, 1.0),
    },
    "multi_agi": {
        "label": "Multi-AGI",
        "params_path": "data/numpy/grain_multi_agi_params.npy",
        "fallback_paths": (
            "data/local_results/grain_agi_compare_20260709-131220/numpy/grain_multi_agi_params.npy",
        ),
    },
    "original_agi": {
        "label": "Original AGI",
        "params_path": "data/numpy/grain_original_agi_params.npy",
        "fallback_paths": (
            "data/local_results/grain_agi_compare_20260709-131220/numpy/grain_original_agi_params.npy",
        ),
    },
    "sam": {
        "label": "SAM opt",
        "params_path": "data/numpy/sam_multi_style_gpu0_200_params.npy",
        "fallback_paths": (
            "data/local_results/sam_multi_style_gpu0_200/numpy/sam_multi_style_gpu0_200_params.npy",
        ),
    },
    "vgg": {
        "label": "VGG opt",
        "params_path": "data/numpy/vgg_opt_gpu0_200_params.npy",
        "fallback_paths": (
            "data/local_results/vgg_opt_gpu0_200/numpy/vgg_opt_gpu0_200_params.npy",
        ),
    },
    "vgg_st": {
        "label": "VGG-ST opt",
        "params_path": "data/numpy/vgg_st_opt_200_params.npy",
        "fallback_paths": (),
    },
}
# Temporarily omit multi_agi from the default panel; keep ROW_SPECS above so
# older caches/reports remain readable and it can be restored without changing
# parameter source metadata.
DEFAULT_METHODS = ("init", "original_agi", "sam", "vgg", "vgg_st")
EXPERIMENTAL_LABEL = "Experimental"
COL_LABELS = ["#0 (calibration)", "#1", "#2", "#3", "#4"]


def ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def parse_int_list(text, valid):
    if text == "all":
        return list(valid)
    values = [int(x) for x in text.split(",") if x.strip()]
    unknown = sorted(set(values) - set(valid))
    if unknown:
        raise ValueError(f"unknown case id(s): {unknown}")
    return values


def parse_methods(text):
    if text == "all":
        return list(DEFAULT_METHODS)
    values = [x.strip() for x in text.split(",") if x.strip()]
    unknown = sorted(set(values) - set(ROW_SPECS))
    if unknown:
        raise ValueError(f"unknown method(s): {unknown}; valid={sorted(ROW_SPECS)}")
    return values


def load_last_params(spec):
    if spec.get("params") is not None:
        return onp.asarray(spec["params"], dtype=onp.float32), "literal"
    candidates = (spec["params_path"], *spec.get("fallback_paths", ()))
    for path in candidates:
        if path and os.path.exists(path):
            params = onp.load(path)
            return onp.asarray(params[-1], dtype=onp.float32), path
    raise FileNotFoundError(f"no params file found among {candidates}")


def exp_real_mask(exp, shape=G.REAL_SHAPE):
    exp = onp.asarray(exp) > 0.5
    if exp[0].sum() < exp[-1].sum():
        exp = exp[::-1]
    big = ndi.zoom(exp.astype(float), G.SIM_TO_REAL_SIZE / exp.shape[0], order=0) > 0.5
    return big[:shape[0], :shape[1]]


def case_mask_and_flip(case_id, bbox=G.DEFAULT_BBOX):
    exp = onp.load(f"{G.DATA}/exp{case_id}.npy")
    mask_full = exp_real_mask(exp)
    r0, r1, c0, c1 = tuple(bbox)
    mask_roi = mask_full[r0:r1, c0:c1].astype(onp.float32)
    flip_surface_up = bool(onp.asarray(exp)[0].sum() < onp.asarray(exp)[-1].sum())
    return mask_roi, flip_surface_up


def align_boundary(boundary, bbox, mask_roi, flip_surface_up, method="nearest"):
    b = boundary
    if flip_surface_up:
        b = np.flip(b, axis=0)
    b = jax.image.resize(b, (G.SIM_TO_REAL_SIZE, G.SIM_TO_REAL_SIZE), method=method, antialias=False)
    b = b[:G.REAL_SHAPE[0], :G.REAL_SHAPE[1]]
    r0, r1, c0, c1 = tuple(bbox)
    return b[r0:r1, c0:c1] * np.asarray(mask_roi, dtype=np.float32)


def ebsd_binary_boundary(case_id):
    if case_id == 0:
        return onp.load("data/ambench/grain/gb.npy").astype(onp.float32)

    img = onp.asarray(Image.open(f"data/ambench/EBSD/{case_id}.tif").convert("RGB"), dtype=onp.float32)
    mean = img.mean(axis=-1)
    sat = img.max(axis=-1) - img.min(axis=-1)
    dark_low_sat = (mean < 125.0) & (sat < 55.0)
    very_dark = mean < 70.0
    boundary = (dark_low_sat | very_dark).astype(onp.float32)
    im = Image.fromarray((boundary * 255).astype(onp.uint8), mode="L")
    im = im.resize((G.REAL_SHAPE[1], G.REAL_SHAPE[0]), resample=Image.Resampling.BOX)
    down = onp.asarray(im, dtype=onp.float32) / 255.0
    return (down > 0.04).astype(onp.float32)


def experimental_panel(case_id, bbox, mask_roi):
    boundary = ebsd_binary_boundary(case_id)
    r0, r1, c0, c1 = tuple(bbox)
    return (boundary[r0:r1, c0:c1] * mask_roi).astype(onp.float32)


def simulate_case_boundaries(case_id, methods, method_params, n_steps, chunk, bbox, centroids, y0):
    P, V = G.CASES[case_id]
    get_T = G.make_get_T(centroids, P, V)
    simulate = jax.jit(G.make_simulate(G.make_rhs(get_T), y0, n_steps, chunk))
    mask_roi, flip_surface_up = case_mask_and_flip(case_id, bbox)

    @jax.jit
    def boundary_from_eta(eta):
        return SB.hard_boundary_from_eta(
            eta,
            x_slice=G.Nx // 2,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )

    def aligned_from_eta(eta):
        b = boundary_from_eta(eta)
        return onp.asarray(align_boundary(b, bbox, mask_roi, flip_surface_up, "nearest"), dtype=onp.float32)

    panels = {}
    for key in methods:
        params = method_params[key]
        ode_params = np.asarray([params[0], params[1], *G.THERMAL], dtype=np.float32)
        eta = simulate(ode_params)
        panels[key] = aligned_from_eta(eta)
        eta.block_until_ready()
    return panels, experimental_panel(case_id, bbox, mask_roi)


def write_cache(ns):
    cases = parse_int_list(ns.cases, sorted(G.CASES))
    methods = parse_methods(ns.methods)
    if ns.n_steps % ns.chunk != 0:
        raise SystemExit(f"--n-steps {ns.n_steps} must be divisible by --chunk {ns.chunk}")

    method_params = {}
    row_reports = {}
    for key in methods:
        params, source = load_last_params(ROW_SPECS[key])
        method_params[key] = params
        row_reports[key] = {
            "label": ROW_SPECS[key]["label"],
            "m_g_scale": float(params[0]),
            "kappa_g_scale": float(params[1]),
            "source": source,
        }

    row_keys = []
    row_labels = []
    for key in methods:
        if key == "init":
            row_keys.append("init")
            row_labels.append(ROW_SPECS[key]["label"])
            break
    row_keys.append("experimental")
    row_labels.append(EXPERIMENTAL_LABEL)
    for key in methods:
        if key != "init":
            row_keys.append(key)
            row_labels.append(ROW_SPECS[key]["label"])

    h = ns.bbox[1] - ns.bbox[0]
    w = ns.bbox[3] - ns.bbox[2]
    panels = onp.zeros((len(row_keys), len(cases), h, w), dtype=onp.float32)

    start = time.time()
    _, centroids, y0, _ = G.build()
    for col, case_id in enumerate(cases):
        print(f"cache case #{case_id}: methods={methods}", flush=True)
        sim_panels, exp_panel = simulate_case_boundaries(
            case_id, methods, method_params, ns.n_steps, ns.chunk, tuple(ns.bbox), centroids, y0
        )
        for row, key in enumerate(row_keys):
            panels[row, col] = exp_panel if key == "experimental" else sim_panels[key]

    ensure_parent(ns.out)
    onp.savez_compressed(
        ns.out,
        panels=panels,
        row_keys=onp.asarray(row_keys),
        row_labels=onp.asarray(row_labels),
        case_ids=onp.asarray(cases, dtype=onp.int32),
        col_labels=onp.asarray([COL_LABELS[i] for i in cases]),
        bbox=onp.asarray(ns.bbox, dtype=onp.int32),
    )

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "elapsed_seconds": float(time.time() - start),
        "n_steps": int(ns.n_steps),
        "chunk": int(ns.chunk),
        "cases": cases,
        "methods": methods,
        "panels_shape": list(panels.shape),
        "panel_min": float(onp.nanmin(panels)),
        "panel_max": float(onp.nanmax(panels)),
        "finite": bool(onp.isfinite(panels).all()),
        "bbox": list(ns.bbox),
        "rows": row_reports,
        "experimental_sources": {
            "case0": "data/ambench/grain/gb.npy",
            "case1_to_4": "auto-thresholded dark/low-saturation boundaries from data/ambench/EBSD/{i}.tif",
        },
        "notes": [
            "Panels are binary grain-boundary maps multiplied by each case's melt-pool mask.",
            "Experimental case #1-#4 boundaries are approximate automatic EBSD extractions.",
        ],
    }
    ensure_parent(ns.report)
    with open(ns.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"saved {ns.out}")
    print(f"saved {ns.report}")


def plot_cache(ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = onp.load(ns.cache, allow_pickle=False)
    panels = z["panels"]
    row_labels = [str(x) for x in z["row_labels"]]
    row_keys = [str(x) for x in z["row_keys"]]
    col_labels = [str(x) for x in z["col_labels"]]
    n_rows, n_cols = panels.shape[:2]

    report_path = ns.report
    if report_path is None:
        root = os.path.dirname(os.path.dirname(ns.cache))
        candidate = os.path.join(root, "reports", "panel_cache_report.json")
        report_path = candidate if os.path.exists(candidate) else None
    report = {}
    if report_path is not None:
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

    hidden_rows = {"multi_agi"}
    order = ["experimental"]
    order += [key for key in row_keys if key != "experimental" and key not in hidden_rows]
    row_index = {key: i for i, key in enumerate(row_keys)}
    ordered_indices = [row_index[key] for key in order if key in row_index]
    panels = panels[ordered_indices]
    row_keys = [row_keys[i] for i in ordered_indices]
    row_labels = [row_labels[i] for i in ordered_indices]
    n_rows, n_cols = panels.shape[:2]

    pretty_row_labels = []
    for key, label in zip(row_keys, row_labels):
        info = report.get("rows", {}).get(key)
        if info is None:
            pretty_row_labels.append(label)
        else:
            pretty_row_labels.append(
                f"{label}\n"
                rf"$m_g={info['m_g_scale']:.3g},\ \kappa_g={info['kappa_g_scale']:.3g}$"
            )

    fig_w = 2.45 * n_cols + 2.6
    fig_h = 2.25 * n_rows + 0.4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.965, bottom=0.04, wspace=0.05, hspace=0.08)

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(
                panels[r, c],
                origin="upper",
                cmap="gray_r",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_labels[c], fontsize=18)
        axes[r, 0].set_ylabel(
            pretty_row_labels[r],
            fontsize=15,
            rotation=0,
            ha="right",
            va="center",
            multialignment="center",
            labelpad=44,
        )

    axsb = axes[-1, -1]
    h, w = panels.shape[-2:]
    x0 = max(5, w - 105)
    x1 = w - 5
    y = h - 10
    axsb.plot([x0, x1], [y, y], "k-", lw=3)
    axsb.text((x0 + x1) / 2, y - 5, "100 um", ha="center", va="bottom", fontsize=14, color="k")

    ensure_parent(ns.out)
    fig.savefig(ns.out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {ns.out}")


def main():
    parser = argparse.ArgumentParser(description="Create Example 1 binary boundary panel caches and figures.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cache = sub.add_parser("cache", help="Run phase-field forwards and save a panel cache.")
    p_cache.add_argument("--out", required=True)
    p_cache.add_argument("--report", required=True)
    p_cache.add_argument("--cases", default="all", help="Comma-separated case ids or 'all'.")
    p_cache.add_argument("--methods", default="all", help="Comma-separated method keys or 'all'.")
    p_cache.add_argument("--n-steps", type=int, default=7500)
    p_cache.add_argument("--chunk", type=int, default=75)
    p_cache.add_argument("--bbox", type=int, nargs=4, default=G.DEFAULT_BBOX)

    p_plot = sub.add_parser("plot", help="Plot a saved panel cache.")
    p_plot.add_argument("--cache", required=True)
    p_plot.add_argument("--out", required=True)
    p_plot.add_argument("--report", default=None, help="Optional panel cache report JSON for row parameters.")

    ns = parser.parse_args()
    if ns.command == "cache":
        write_cache(ns)
    elif ns.command == "plot":
        plot_cache(ns)


if __name__ == "__main__":
    main()
