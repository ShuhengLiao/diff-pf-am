"""Shared size-aware styling for ICCES Matplotlib figures."""


BOLD_FRAME_FRACTION = 0.011
TICK_WIDTH_TO_FRAME = 0.70
TICK_LENGTH_TO_FRAME = 2.60


def apply_relative_frame_style(
    axes,
    *,
    frame_fraction=BOLD_FRAME_FRACTION,
    tick_width_to_frame=TICK_WIDTH_TO_FRAME,
    tick_length_to_frame=TICK_LENGTH_TO_FRAME,
):
    """Scale full frames and inward ticks to each Axes' physical short side."""
    if hasattr(axes, "spines"):
        axes = (axes,)
    else:
        axes = tuple(axes)
    if not axes:
        return
    if frame_fraction <= 0.0:
        raise ValueError("frame_fraction must be positive")
    if tick_width_to_frame <= 0.0 or tick_length_to_frame <= 0.0:
        raise ValueError("tick scale factors must be positive")

    for figure in {axis.figure for axis in axes}:
        figure.canvas.draw()

    for axis in axes:
        bounds = axis.get_window_extent()
        short_side_points = min(bounds.width, bounds.height) * 72.0 / axis.figure.dpi
        frame_width = frame_fraction * short_side_points
        tick_width = tick_width_to_frame * frame_width
        tick_length = tick_length_to_frame * frame_width

        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(frame_width)
            spine.set_color("#202124")
        axis.tick_params(
            axis="both",
            which="major",
            direction="in",
            width=tick_width,
            length=tick_length,
            color="#202124",
            top=False,
            right=False,
        )
