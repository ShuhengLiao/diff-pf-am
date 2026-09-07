"""Plot only evaluated feasible grid cells; never bridge invalid regions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def valid_cells(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def cell_height(data, i, j, xy):
    """Bilinear height used only to attach the projected path to a valid cell."""
    a, b, z = data["alpha_grid"], data["beta_grid"], data["loss_grid"]
    u = (xy[..., 0] - a[i]) / (a[i+1] - a[i])
    v = (xy[..., 1] - b[j]) / (b[j+1] - b[j])
    return ((1-u)*(1-v)*z[j, i] + u*(1-v)*z[j, i+1]
            + u*v*z[j+1, i+1] + (1-u)*v*z[j+1, i])


def point_height(data, xy):
    a, b = data["alpha_grid"], data["beta_grid"]
    if not (a[0] <= xy[0] <= a[-1] and b[0] <= xy[1] <= b[-1]):
        return np.nan
    i = min(int(np.searchsorted(a, xy[0], side="right") - 1), len(a)-2)
    j = min(int(np.searchsorted(b, xy[1], side="right") - 1), len(b)-2)
    if not valid_cells(data["valid_mask"] & data["completed_mask"])[j, i]:
        return np.nan
    return float(cell_height(data, i, j, np.asarray(xy)))


def surface_path(data):
    """Split at every grid crossing; keep a segment only in a four-valid-corner cell."""
    xy = np.column_stack((data["trajectory_alpha"], data["trajectory_beta"]))
    cells = valid_cells(data["valid_mask"] & data["completed_mask"])
    a, b = data["alpha_grid"], data["beta_grid"]
    segments = []
    for start, stop in zip(xy[:-1], xy[1:]):
        delta = stop - start
        crossings = [0., 1.]
        for axis, grid in enumerate((a, b)):
            if delta[axis] != 0:
                t = (grid-start[axis])/delta[axis]
                crossings.extend(t[(t > 0) & (t < 1)])
        knots = np.unique(crossings)
        for left, right in zip(knots[:-1], knots[1:]):
            center = start + (left+right)/2 * delta
            if not (a[0] <= center[0] < a[-1] and b[0] <= center[1] < b[-1]):
                continue
            i, j = np.searchsorted(a, center[0], side="right")-1, np.searchsorted(b, center[1], side="right")-1
            if not cells[j, i]:
                continue
            points = start + np.linspace(left, right, 5)[:, None]*delta
            segments.append(np.column_stack((points, cell_height(data, i, j, points))))
    return segments


def feasible_polygon(data):
    """Intersect the plot rectangle with the 24 linear q-bound half-planes."""
    a, b = data["alpha_grid"], data["beta_grid"]
    polygon = np.asarray([[a[0], b[0]], [a[-1], b[0]], [a[-1], b[-1]], [a[0], b[-1]]])
    for q, x, y in zip(data["q_ref"], data["pc1"], data["pc2"]):
        for offset, normal in ((q, np.array([x, y])), (1-q, np.array([-x, -y]))):
            kept = []
            for p, r in zip(polygon, np.roll(polygon, -1, axis=0)):
                fp, fr = offset + p@normal, offset + r@normal
                if fp >= 0:
                    kept.append(p)
                if (fp >= 0) != (fr >= 0):
                    kept.append(p + fp/(fp-fr)*(r-p))
            polygon = np.asarray(kept)
            if not len(polygon):
                return np.empty((0, 2))
    return polygon


def plot(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors, font_manager, patheffects
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    from figures.icces_figs.plot_style import apply_relative_frame_style

    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    valid, done, loss = data["valid_mask"], data["completed_mask"], data["loss_grid"]
    if not done[valid].all() or np.any(done & ~valid) or not np.isnan(loss[~valid]).all() or not np.isfinite(loss[valid]).all():
        raise ValueError("Plot requires a completed feasible landscape with NaN outside")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Arial", "Helvetica", "DejaVu Sans") if f in fonts), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 12, "text.color": "#202124",
        "axes.labelcolor": "#202124", "xtick.color": "#202124", "ytick.color": "#202124",
        "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold", "mathtext.fallback": "stix", "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.grid": False, "savefig.facecolor": "white"})
    a, b = np.meshgrid(data["alpha_grid"], data["beta_grid"], indexing="xy")
    xy = np.column_stack((data["trajectory_alpha"], data["trajectory_beta"]))
    roles = [(0, "Start", "o", "#00B7C2"), (int(data["best_update"]), "Best", "*", "#FFD447"),
             (len(xy)-1, "Final", "s", "#F05A71")]
    norm = colors.Normalize(vmin=float(np.nanmin(loss)), vmax=float(np.nanmax(loss)))
    cmap = plt.get_cmap("viridis")
    title = "True hard-forward loss landscape\n12D B-spline → PCA plane"
    trajectory_handle = Line2D([], [], color="#CC3B2E", linewidth=2.2, label="Projected optimization trajectory")
    output.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9.4, 7.6))
    ax = fig.add_axes([0.025, 0.15, 0.82, 0.72], projection="3d", computed_zorder=False)
    ax.view_init(elev=30, azim=-125)
    ax.set_proj_type("persp")
    ax.set_box_aspect((1.3, 1., .85))
    polygons, cell_values = [], []
    for j, i in np.argwhere(valid_cells(valid)):
        vertices = [(j, i), (j, i+1), (j+1, i+1), (j+1, i)]
        polygons.append([(a[y, x], b[y, x], loss[y, x]) for y, x in vertices])
        cell_values.append(np.mean([loss[y, x] for y, x in vertices]))
    surface = Poly3DCollection(polygons, facecolors=cmap(norm(cell_values)),
                               edgecolors=(.1, .15, .2, .3), linewidths=.35, zorder=1)
    ax.add_collection3d(surface)
    segments = surface_path(data)
    ax.add_collection3d(Line3DCollection(segments, colors="white", linewidths=4.2, zorder=4))
    ax.add_collection3d(Line3DCollection(segments, colors="#CC3B2E", linewidths=2.2, zorder=5))
    handles = [trajectory_handle]
    floor = norm.vmin - .08 * max(norm.vmax-norm.vmin, 1e-6)
    for index, label, marker, color in roles:
        z = point_height(data, xy[index])
        missing = not np.isfinite(z)
        # A missing height is explicitly displayed as a hollow base-plane projection.
        ax.scatter(*xy[index], floor if missing else z, marker=marker,
                   s=175 if marker == "*" else 85, c="white" if missing else color,
                   edgecolors=color if missing else "#202124", linewidths=1.7, depthshade=False, zorder=6)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=12 if marker == "*" else 8,
                             markerfacecolor="white" if missing else color, markeredgecolor=color if missing else "#202124",
                             label=f"{label} (base projection; no surface height)" if missing else label))
    ax.set(xlim=(a.min(), a.max()), ylim=(b.min(), b.max()), zlim=(floor, norm.vmax),
           xlabel="PC1 coordinate", ylabel="PC2 coordinate", zlabel="Loss")
    ax.xaxis.labelpad = ax.yaxis.labelpad = 10
    ax.zaxis.labelpad = 8
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis.line.set_color("#202124")
        axis.line.set_linewidth(1.4)
    ax.grid(False)
    ax.tick_params(direction="in", labelsize=10, pad=1)
    fig.suptitle(title, y=.975, fontsize=16)
    cax = fig.add_axes([.88, .31, .026, .43])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Loss")
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(1.3)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), frameon=False, ncol=2, fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"loss_landscape_3d.{suffix}", dpi=600)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    fig.subplots_adjust(left=.14, right=.83, bottom=.2, top=.84)
    masked = np.ma.array(loss, mask=~valid)
    # corner_mask=False drops the entire quad whenever any of its vertices is invalid.
    filled = ax.contourf(a, b, masked, levels=np.linspace(norm.vmin, norm.vmax, 25),
                         cmap=cmap, norm=norm, corner_mask=False)
    ax.contour(a, b, masked, levels=np.linspace(norm.vmin, norm.vmax, 10),
               colors="white", linewidths=.55, alpha=.65, corner_mask=False)
    line, = ax.plot(*xy.T, color="#CC3B2E", linewidth=2, zorder=5)
    line.set_path_effects([patheffects.Stroke(linewidth=3.7, foreground="white"), patheffects.Normal()])
    handles = [trajectory_handle]
    for index, label, marker, color in roles:
        ax.scatter(*xy[index], marker=marker, s=195 if marker == "*" else 90,
                   c=color, edgecolors="#202124", linewidths=1.2, zorder=6)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=12 if marker == "*" else 8,
                             markerfacecolor=color, markeredgecolor="#202124", label=label))
    polygon = feasible_polygon(data)
    if len(polygon):
        ax.plot(*np.vstack((polygon, polygon[0])).T, color="#222222", linewidth=1.15, linestyle="--", zorder=4)
        handles.append(Line2D([], [], color="#222222", linewidth=1.15, linestyle="--", label="Feasible q boundary"))
    ax.set(xlabel="PC1 coordinate", ylabel="PC2 coordinate", xlim=(a.min(), a.max()), ylim=(b.min(), b.max()))
    fig.suptitle(title, y=.97, fontsize=15)
    cax = fig.add_axes([.87, .2, .027, .64])
    cb = fig.colorbar(filled, cax=cax)
    cb.set_label("Loss")
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(1.3)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=3, frameon=False, fontsize=10)
    apply_relative_frame_style(ax)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"loss_landscape_contour.{suffix}", dpi=600)
    plt.close(fig)
    print(f"Rendered {int(valid.sum())} valid points, {int((~valid).sum())} invalid points; "
          f"{int(valid_cells(valid).sum())} complete surface cells; no invalid-region filling.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landscape", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(args.landscape, args.output_dir)


if __name__ == "__main__":
    main()
