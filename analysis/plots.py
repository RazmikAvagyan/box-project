"""
plots.py - plotting functions only (no GGS, no FakeLab, no physics).

Each function takes plain numbers/arrays, draws ONE plot, saves it as a PNG
(dpi=150), closes the figure and returns the saved path. The focus figures
(camera images side by side) are the only figures with more than one axes.

Camera images: the simulation has M camera points; to show them as an image
the M values are reshaped to (h, w) with h * w == M (8 x 8 for M = 64).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # files only, no windows; also works without a display
import matplotlib.pyplot as plt
import numpy as np

from config import PLOTS, TARGET_C, THERMOSTAT

FIGSIZE = (10, 5)       # inches, the same for every figure
GRID_ALPHA = 0.3
CMAP = "inferno"
LIMIT_C = THERMOSTAT["limit_C"]
plt.rcParams["font.size"] = 12


def to_image(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Reshape M camera values (M,) to an image of shape (h, w), with h * w == M."""
    return np.reshape(values, shape)


def _save(fig: plt.Figure, path: str | Path, dpi: int = 150) -> Path:
    """Save fig as PNG at path (creating the folder), close it, and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _y_range(ax: plt.Axes, *arrays: np.ndarray, center: float | None = None,
             min_span: float | None = None, margin: float = 0.2) -> tuple[float, float]:
    """Set y-limits from the 1st..99th percentile of all arrays together, plus margin * span.

    min_span: the range is never smaller than this (tiny noise does not look huge).
    center: make the range symmetric around this value.
    Returns the (low, high) limits that were set.
    """
    values = np.concatenate([np.ravel(a) for a in arrays])
    lo, hi = np.percentile(values, [1, 99])
    if center is not None:
        half = max(hi - center, center - lo)
        lo, hi = center - half, center + half
    if min_span is not None and hi - lo < min_span:
        mid = (lo + hi) / 2 if center is None else center
        lo, hi = mid - min_span / 2, mid + min_span / 2
    pad = margin * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    return lo - pad, hi + pad


def _stats(values: np.ndarray, fmt: str = ".3f", unit: str = "") -> str:
    """Short 'min / max / mean' text for a legend or title."""
    return (f"min {values.min():{fmt}}{unit}, max {values.max():{fmt}}{unit}, "
            f"mean {values.mean():{fmt}}{unit}")


def _new_plot(title: str, xlabel: str, ylabel: str) -> tuple[plt.Figure, plt.Axes]:
    """One figure with one axes in the common style."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=GRID_ALPHA)
    return fig, ax


def _show_image(ax: plt.Axes, image: np.ndarray, vmin: float, vmax: float):
    """Draw one camera image (h, w) without axis ticks; returns the image handle for a colorbar."""
    im = ax.imshow(image, cmap=CMAP, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def plot_ggs_convergence(history: list[float], path: str | Path, title_note: str = "") -> Path:
    """Mean fit error per GGS iteration (len = number of iterations), linear y axis."""
    fig, ax = _new_plot("Learning the sample map (GGS): error per iteration" + title_note, "iteration",
                        "fit error (lower is better)")
    ax.plot(np.arange(1, len(history) + 1), history,
            label=f"start {history[0]:.3f}, end {history[-1]:.3f}")
    lo, hi = _y_range(ax, np.asarray(history))
    # The first iterations lie above the 99th percentile; keep the start value visible.
    ax.set_ylim(lo, max(hi, 1.05 * history[0]))
    ax.legend(loc="best")
    return _save(fig, path)


def plot_focus(
    I_random: np.ndarray,
    I_focus: np.ndarray,
    shape: tuple[int, int],
    target: int,
    path: str | Path,
    title: str = "",
) -> Path:
    """Camera images (M,) for a random pattern and a focus pattern, side by side.

    Each image has its own colour bar, so the speckle structure is visible too;
    the titles give mean and max to compare the brightness. The target pixel
    (index into M) is circled on the focus image.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    if title:
        fig.suptitle(title)
    for ax, I, name in [(axes[0], I_random, "Random SLM pattern: speckle"),
                          (axes[1], I_focus, "Focusing SLM pattern: bright spot")]:
        im = _show_image(ax, to_image(I, shape), 0.0, I.max())
        ax.set_title(f"{name}\nmean {I.mean():.0f}, max {I.max():.0f}")
        fig.colorbar(im, ax=ax, label="intensity (a.u.)", fraction=0.046, pad=0.04)
    row, col = divmod(target, shape[1])   # row-major reshape: index = row * w + col
    axes[1].plot(col, row, "o", markersize=14, markerfacecolor="none", markeredgecolor="cyan")
    return _save(fig, path)


def plot_focus_grid(
    images: dict[str, tuple[np.ndarray, np.ndarray]],
    etas: dict[str, tuple[float, float]],
    shape: tuple[int, int],
    target: int,
    path: str | Path,
    title: str = "Focus spot at start and end",
    col_titles: tuple[str, str] = ("start", "end"),
) -> Path:
    """Grid of focus photos: one row per case (label -> (I_start, I_end), each (M,)), two columns.

    One colour scale for all images (plus one colour bar), so a fading spot is visible.
    etas maps label -> (eta_start, eta_end), shown in each image title. The target is circled.
    """
    n_rows = len(images)
    fig, axes = plt.subplots(n_rows, 2, figsize=(FIGSIZE[0], 4.5 * n_rows), squeeze=False)
    vmax = max(I.max() for pair in images.values() for I in pair)
    row, col = divmod(target, shape[1])   # row-major reshape: index = row * w + col
    for (label, pair), row_axes in zip(images.items(), axes):
        for ax, I, eta, col_title in zip(row_axes, pair, etas[label], col_titles):
            im = _show_image(ax, to_image(I, shape), 0.0, vmax)
            ax.plot(col, row, "o", markersize=14, markerfacecolor="none", markeredgecolor="cyan")
            ax.set_title(f"{col_title}: η = {eta:.1f}")
        row_axes[0].set_ylabel(label)   # row title
    fig.colorbar(im, ax=axes, label="intensity (a.u.)")
    fig.suptitle(title)
    return _save(fig, path)


def plot_enhancement(eta: np.ndarray, eta_theory: float, N: int, path: str | Path, title_note: str = "") -> Path:
    """Enhancement eta (M,) per camera point, with the theory level eta_theory for N SLM squares.

    Bars start at 0 (fixed range), so the bar heights compare honestly.
    """
    fig, ax = _new_plot("Focus brightness at each camera point" + title_note, "camera point index",
                        "enhancement η (spot / background)")
    ax.bar(np.arange(len(eta)), eta, label=f"measured η ({_stats(eta, '.1f')})")
    ax.axhline(eta_theory, linestyle="--", color="black", label=f"theory for N = {N}: {eta_theory:.1f}")
    # Head room so the legend sits above the bars instead of on them.
    ax.set_ylim(0, 1.45 * max(eta.max(), eta_theory))
    ax.legend(loc="upper center", ncol=2, fontsize=10)
    return _save(fig, path)


def plot_correlation_panels(
    t: np.ndarray,
    panels: dict[str, dict[str, np.ndarray]],
    path: str | Path,
    title: str,
    colors: dict[str, str] | None = None,
    styles: dict[str, str] | None = None,
) -> Path:
    """Correlation curves against time t (T,) in minutes, one panel per entry of panels (panel title -> label ->
    r (T,)), side by side on the same 0 to 1 axis, with one shared legend below (colour and line style per label)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), FIGSIZE[1]), sharey=True, squeeze=False)
    axes = axes[0]
    fig.suptitle(title, y=1.02)
    for ax, (panel, curves) in zip(axes, panels.items()):
        for label, r in curves.items():
            ax.plot(t, r, marker="o", markersize=3, color=(colors or {}).get(label),
                    linestyle=(styles or {}).get(label, "-"), label=label)
        ax.set_title(f"{panel} (scale 0 to 1)", fontsize=12)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("time (min)")
        ax.grid(alpha=GRID_ALPHA)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("prediction correlation r (1 = perfect)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=10)
    return _save(fig, path)


def plot_box_deviation(
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    path: str | Path,
    title: str,
    colors: dict[str, str] | None = None,
) -> Path:
    """Deviation (T_true - target) in °C over time (s) for several runs on one panel with a scale that shows every
    line in full, with the +-0.03 °C limit; curves maps legend label -> (t_s, T_true, target) (n,)."""
    fig, ax = _new_plot(title, "time (s)", "distance from target (°C)")
    ax.axhline(0.0, linewidth=0.8, color="black")
    devs = []
    for label, (t_s, T_true, target) in curves.items():
        devs.append(T_true - target)
        ax.plot(t_s, devs[-1], linewidth=1.8, color=(colors or {}).get(label), label=label)
    ax.axhline(LIMIT_C, linestyle="--", linewidth=1.0, color="gray", label=f"limit ±{LIMIT_C:g} °C")
    ax.axhline(-LIMIT_C, linestyle="--", linewidth=1.0, color="gray")
    lo, hi = min(d.min() for d in devs), max(d.max() for d in devs)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0, max(c[0][-1] for c in curves.values()))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=10)
    return _save(fig, path)


def plot_kalman_error(
    t_s: np.ndarray,
    T_true: np.ndarray,
    T_raw: np.ndarray,
    T_filtered: np.ndarray,
    path: str | Path,
    title_note: str = "",
) -> Path:
    """Error (measured - true) in °C of the raw readings and of the Kalman estimate (all (n_steps,)) over t_s (s).

    Linear y axis of +-4 raw stds (at least +-0.05 °C); raw readings beyond it (sensor spikes) are drawn as
    triangles on the edge and counted in the legend. Raw: grey dots (every 5th reading); Kalman: blue line.
    """
    raw_err, kal_err = T_raw - T_true, T_filtered - T_true
    std_raw, std_kal = np.std(raw_err), np.std(kal_err)
    fig, ax = _new_plot("How far off is each measurement? Raw sensor vs Kalman filter" + title_note + "\n"
                        f"raw error std {std_raw:.4f} °C, Kalman error std {std_kal:.4f} °C "
                        f"({std_raw / std_kal:.1f} times smaller)",
                        "time (s)", "error = measured - true (°C)")
    lim = max(0.05, 4 * std_raw)
    inside = np.abs(raw_err) <= lim
    ax.scatter(t_s[::5][inside[::5]], raw_err[::5][inside[::5]], s=6, alpha=0.4, color="gray", label="raw sensor - true")
    spikes = np.flatnonzero(~inside)
    if spikes.size:
        ax.plot(t_s[spikes], np.sign(raw_err[spikes]) * 0.97 * lim, "^", color="tab:red", markersize=7, linestyle="none",
                label=f"{spikes.size} spikes beyond ±{lim:.2g} °C (on the edge)")
    ax.plot(t_s, kal_err, linewidth=1.5, color="tab:blue", label="Kalman filtered - true")
    ax.axhline(0.0, linewidth=1.0, color="black", label="perfect (no error)")
    ax.set_ylim(-lim, lim)
    ax.set_xlim(0, t_s[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=10)
    return _save(fig, path)


def _event_lines(ax: plt.Axes, events: list[tuple[float, str]], key_y: float, top: bool = False) -> None:
    """Grey vertical lines at the event times (s, x axis in minutes), numbered 1, 2, ... at the bottom
    (or at the top if top=True), and one key line 'number label, ...' in grey at axes height key_y, or lower
    if the legend reaches below that, so the legend never covers the key line (savefig's tight box adds the space)."""
    legend = ax.get_legend()
    if legend is not None:
        ax.figure.canvas.draw()
        box = legend.get_window_extent().transformed(ax.transAxes.inverted())
        key_y = min(key_y, box.y0 - 0.03)
    for number, (t_event, _) in enumerate(events, start=1):
        ax.axvline(t_event / 60.0, linewidth=1.0, color="gray")
        # A small number at the bottom or top of each line (y in axes coordinates).
        ax.text(t_event / 60.0, 0.98 if top else 0.02, f"{number} ", va="top" if top else "bottom", ha="right",
                fontsize=10, color="gray", transform=ax.get_xaxis_transform())
    key = ", ".join(f"{number} {label}" for number, (_, label) in enumerate(events, start=1))
    ax.text(0.5, key_y, key, ha="center", va="top", fontsize=10, color="gray", transform=ax.transAxes)


def message_label_places(messages: list[tuple[float, str]], widths: dict[str, float]) -> list[tuple[str, float, int, float, float]]:
    """Where the scenario plot writes each message label: (topic, triangle minute, row, start minute, end minute).
    widths: the measured width of each label (min on the time axis), padded by scenario_label_pad_min here.
    Row 0 (the triangles' row): right of the triangle, then left, scenario_label_gap_min away; lower rows (each
    scenario_label_step_C lower): starting exactly at the triangle. The first free place is used, touching no triangle
    (half width 0.5 min) and no earlier label."""
    gap = PLOTS["scenario_label_gap_min"]
    ordered = sorted(messages)
    rows = {0: [(m / 60.0 - 0.5, m / 60.0 + 0.5) for m, _ in ordered]}       # occupied minutes per row
    places = []
    for t_msg, topic in ordered:
        minutes, width = t_msg / 60.0, widths[topic] + PLOTS["scenario_label_pad_min"]
        for row in range(len(ordered) + 1):
            taken = rows.setdefault(row, [])
            options = ([(minutes + gap, minutes + gap + width), (minutes - gap - width, minutes - gap)] if row == 0
                       else [(minutes, minutes + width)])
            free = next(((a, b) for a, b in options if a >= 0 and all(b < lo or a > hi for lo, hi in taken)), None)
            if free:
                taken.append(free)
                places.append((topic, minutes, row, *free))
                break
    return places


def plot_scenario(
    t_s: np.ndarray,
    T_true: np.ndarray | None,
    T_kalman: np.ndarray,
    target: np.ndarray,
    T_room: np.ndarray,
    events: list[tuple[float, str]],
    path: str | Path,
    y_range: tuple[float, float],
    title: str,
    broken: tuple[float, float] | None = None,
    messages: list[tuple[float, str]] | None = None,
    places_out: list | None = None,
) -> Path:
    """Absolute temperatures (n,) in °C over t_s (n,) in s on one panel with the fixed range y_range: box (true and
    Kalman, dashed; no true line when T_true is None or all nan, as on the real lab), target and room; the cooler
    failure broken (start_s, end_s) shaded; numbered event lines.
    messages: optional (t_s, topic), each a small black triangle at PLOTS scenario_message_y_C with its label placed by
    message_label_places, with each label's width measured on the drawn figure (a lower label starts at its triangle
    and is joined to it by a thin grey line). places_out: optional list that receives the label places. Time in min."""
    fig, ax = _new_plot(title, "time (min)", "temperature (°C)")
    t = t_s / 60.0
    if T_true is not None and not np.all(np.isnan(np.asarray(T_true, dtype=float))):
        ax.plot(t, T_true, linewidth=1.5, color="black", label="box, true temperature")
    ax.plot(t, T_kalman, linewidth=1.2, linestyle="--", color="tab:blue", label="box, Kalman estimate (dashed)")
    ax.plot(t, target, linewidth=1.2, linestyle="-.", color="green", label="target")
    ax.plot(t, T_room, linewidth=2.0, linestyle=":", color="tab:orange", label="room")
    if broken is not None:
        ax.axvspan(broken[0] / 60.0, broken[1] / 60.0, color="red", alpha=0.12, label="cooler broken")
    y, step = PLOTS["scenario_message_y_C"], PLOTS["scenario_label_step_C"]
    ax.set_ylim(*y_range)
    ax.set_xlim(0, t[-1])
    # Each label's real width: draw it once, measure it with the renderer, convert to minutes on the time axis.
    renderer = fig.canvas.get_renderer()
    widths = {}
    for topic in {topic for _, topic in messages or []}:
        probe = ax.text(0, y, topic, fontsize=8, va="center", ha="left")
        box = probe.get_window_extent(renderer)
        (x0, _), (x1, _) = ax.transData.inverted().transform([(box.x0, box.y0), (box.x1, box.y0)])
        widths[topic] = float(x1 - x0)
        probe.remove()
    for k, (t_msg, _) in enumerate(sorted(messages or [])):
        ax.plot(t_msg / 60.0, y, "v", markersize=7, color="black", linestyle="none",
                label="Temperature agent message" if k == 0 else None)
    places = message_label_places(messages or [], widths)
    if places_out is not None:
        places_out.extend(places)
    for topic, minutes, row, start, end in places:
        label_y = y - row * step
        if row > 0:
            # A lower label starts at its own triangle; a thin line joins them.
            ax.plot([minutes, minutes], [y - 0.07, label_y + 0.08], linewidth=0.8, color="gray")
        ax.text(start, label_y, topic, fontsize=8, va="center", ha="left")
    ax.set_ylim(*y_range)
    ax.set_xlim(0, t[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    _event_lines(ax, events, key_y=-0.32)
    return _save(fig, path)


def plot_cooler_power(
    t_s: np.ndarray,
    power_pct: np.ndarray,
    real_pct: np.ndarray,
    events: list[tuple[float, str]],
    broken: tuple[float, float],
    path: str | Path,
    title_note: str = "",
) -> Path:
    """Cooler power over time t_s (n,) in seconds (axis in minutes), in % of full power (n,):
    power_pct = what the PID asks for (dark blue dashed line, on top), real_pct = what the cooler really gives
    (thick orange line). Both are smoothed with a centered 60 s moving average first, so the plot is easy to read.

    broken: (start_s, end_s) when the cooler gives nothing, shaded light red.
    events: numbered grey vertical lines with a key line below the legend, as in plot_scenario.
    """
    fig, ax = _new_plot("Cooler power: asked by the PID vs. really given (0 % while the cooler is broken)" + title_note,
                        "time (min)", "cooler power (% of full power)")
    # Centered moving average over 60 s, one point per sample; near the ends only the samples that exist count.
    n = int(round(60.0 / (t_s[1] - t_s[0])))
    window = np.ones(n)
    count = np.convolve(np.ones_like(power_pct), window, mode="same")
    asked, real = [np.convolve(x, window, mode="same") / count for x in (power_pct, real_pct)]
    t = t_s / 60.0
    ax.axvspan(broken[0] / 60.0, broken[1] / 60.0, color="red", alpha=0.15, label="cooler broken")
    ax.plot(t, real, linewidth=3.0, color="tab:orange", label="real cooling (what the cooler gives)")
    ax.plot(t, asked, linestyle="--", linewidth=1.5, color="darkblue", label="cooling asked by the PID")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, t[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    _event_lines(ax, events, key_y=-0.32)
    return _save(fig, path)

def _by_topic(messages: list[tuple[float, str]]) -> dict[str, list[float]]:
    """Message times grouped by topic, in order of first appearance."""
    groups = {}
    for t_s, topic in messages:
        groups.setdefault(topic, []).append(t_s)
    return groups


def moving_average(t_s: np.ndarray, values: np.ndarray, window_s: float) -> np.ndarray:
    """Centred moving average (n,) of values (n,) over window_s seconds of t_s (n,)."""
    return np.array([values[np.abs(t_s - t) <= window_s / 2].mean() for t in t_s])


def plot_policy_comparison(
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    events: list[tuple[float, str]],
    path: str | Path,
    colors: dict[str, str] | None = None,
    title: str = "Focus brightness during the scenario: never re-measure vs. fixed rules",
    window_s: float = PLOTS["moving_average_s"],
) -> Path:
    """Focus enhancement eta over time for several operator policies.

    curves maps label -> (t_s (n,), eta (n,), measured (n,) bool). The main line is a window_s moving average,
    the per-step values faint behind it; circles mark new maps. A curve equal to an earlier one is drawn dashed
    and marked "(identical)". events: numbered grey lines, the key line below the legend. Time in minutes.
    """
    fig, ax = _new_plot(title, f"time (min); main lines: {window_s / 60:g}-min moving average, faint: every step",
                        "enhancement η (spot / background)")
    drawn = []
    for label, (t_s, eta, measured) in curves.items():
        color = (colors or {}).get(label)
        same = next((other for other, e in drawn if np.array_equal(e, eta)), None)
        style, note = ("--", f" (identical to {same})") if same else ("-", "")
        avg = moving_average(t_s, eta, window_s)
        ax.plot(t_s / 60.0, eta, linewidth=0.8, color=color, alpha=0.25)
        ax.plot(t_s / 60.0, avg, linewidth=2.0, linestyle=style, color=color,
                label=f"{label}: mean η {eta.mean():.1f}{note}")
        if measured.any():
            ax.plot(t_s[measured] / 60.0, avg[measured], "o", markersize=6, markerfacecolor="none",
                    markeredgecolor=color, label=f"{label}: new map measured")
        drawn.append((label, eta))
    t_all = np.concatenate([c[0] for c in curves.values()]) / 60.0
    ax.set_xlim(0, t_all.max())
    ax.set_ylim(0, 1.15 * max(c[1].max() for c in curves.values()))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=10)
    _event_lines(ax, events, key_y=-0.32, top=True)
    return _save(fig, path)


def plot_real_box_test(
    t_s: np.ndarray,
    T_box: np.ndarray,
    target: np.ndarray,
    rooms: list[tuple[str, np.ndarray]],
    power_pct: np.ndarray,
    path: str | Path,
    title: str = "Real box test",
) -> Path:
    """Logged real box, two stacked panels over time (minutes, from 0): box temperature, target and the
    room curves (label, values; the main sensor first, dashed, the other dotted), all (n,) in °C; below, the cooler power (n,) in % of full PWM (0 to 100).
    Room values may be NaN (failed reads). Grey vertical lines at each target change."""
    fig, (ax, ax_p) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 1.4 * FIGSIZE[1]), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    fig.suptitle(title)
    t = t_s / 60.0
    ax.plot(t, T_box, linewidth=1.5, color="black", label="box temperature")
    ax.plot(t, target, linewidth=1.2, linestyle="-.", color="green", label="target")
    for (label, T), style, width, color in zip(rooms, ("--", ":"), (1.5, 2.0), ("tab:orange", "tab:red")):
        ax.plot(t, T, linestyle=style, linewidth=width, color=color, label=label)
    for a in (ax, ax_p):
        for i in np.flatnonzero(np.diff(target) != 0) + 1:
            a.axvline(t[i], linewidth=1.0, color="gray")
        a.grid(alpha=GRID_ALPHA)
    for i in np.flatnonzero(np.diff(target) != 0) + 1:
        right = t[i] > 0.8 * t[-1]          # near the right end the label goes left of the line
        ax.text(t[i], 0.98, f" {target[i - 1]:g} → {target[i]:g} °C ", va="top", ha="right" if right else "left",
                fontsize=9, color="gray", transform=ax.get_xaxis_transform())
    # The scale follows the box and the room; a target far outside them (e.g. 30 °C = cooler off) leaves the panel.
    lo, hi = _y_range(ax, *[a[np.isfinite(a)] for a in (T_box, *(T for _, T in rooms))], min_span=1.0, margin=0.1)
    off = sorted({float(v) for v in target if v < lo or v > hi})
    ax.set_ylabel("temperature (°C)")
    ax.set_title(f"temperatures (scale {lo:.1f} to {hi:.1f} °C"
                 + (f"; target {', '.join(f'{v:g}' for v in off)} °C off the panel" if off else "") + ")", fontsize=11)
    ax_p.plot(t, power_pct, linewidth=1.2, color="tab:blue", label="cooler power")
    ax_p.set_ylim(0, 105)
    ax_p.set_ylabel("cooler (%)")
    ax_p.set_title("cooler power (scale 0 to 100 % of full PWM)", fontsize=11)
    ax_p.set_xlabel("time (min)")
    ax_p.set_xlim(0, t[-1])
    for a in (ax, ax_p):
        a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    return _save(fig, path)


def _phase_spans(ax: plt.Axes, spans: list[tuple[float, float, str]], label: bool = True) -> None:
    """Grey lines at the phase starts (x in minutes) and the phase names at the top; the hold is shaded."""
    for start, end, name in spans:
        ax.axvline(start, linewidth=1.0, color="gray")
        if name == "hold":
            ax.axvspan(start, end, color="gray", alpha=0.12)
        if label:
            ax.text((start + end) / 2, 0.98, name + (" (not fitted)" if name == "hold" else ""), ha="center",
                    va="top", fontsize=10, color="gray", transform=ax.get_xaxis_transform())


def plot_fit_overview(
    t_min: np.ndarray,
    T_meas: np.ndarray,
    T_fit: np.ndarray,
    duty_pct: np.ndarray,
    u_pct: np.ndarray,
    spans: list[tuple[float, float, str]],
    path: str | Path,
    title: str,
) -> Path:
    """Measured (raw) and fitted box temperature (n,) in °C over t_min (n,) in minutes; below, on its own axes,
    the cooler power (n,) in %: duty sent by the PID and the lagged cooling the box feels (fitted).
    spans: (start_min, end_min, name) of the phases; the hold is shaded.
    """
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 7), sharex=True, height_ratios=[3, 1])
    ax.set_title(title)
    ax.plot(t_min, T_meas, linewidth=1.0, color="black", label="measured (raw sensor)")
    ax.plot(t_min, T_fit, linewidth=1.5, linestyle="--", color="tab:orange", label="fitted model (real duty and room as input)")
    ax.set_ylabel("box temperature (°C)")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10)      # outside, never on the curves
    _phase_spans(ax, spans)
    ax2.plot(t_min, duty_pct, linewidth=1.0, color="tab:blue", label="duty sent (PWM)")
    ax2.plot(t_min, u_pct, linewidth=1.5, linestyle="--", color="darkblue", label="cooling felt (fitted lag)")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("time since the rest phase started (min)")
    ax2.set_ylabel("cooler (%)")
    lo, hi = ax.get_ylim()
    ax.set_title(f"{ax.get_title()}\nbox temperature (scale {lo:.1f} to {hi:.1f} °C)", fontsize=11)
    ax2.set_title("cooler (scale 0 to 100 %)", fontsize=10)
    ax2.grid(alpha=GRID_ALPHA)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    _phase_spans(ax2, spans, label=False)
    ax.set_xlim(0, t_min[-1])
    return _save(fig, path)


def plot_fit_error(
    t_min: np.ndarray,
    errors: dict[str, np.ndarray],
    spans: list[tuple[float, float, str]],
    path: str | Path,
    title: str,
) -> Path:
    """Fit error model - measured (n,) in °C of each model in errors over t_min (n,) in minutes; the label
    shows the RMS outside the hold. spans: phases as in plot_fit_overview."""
    fig, ax = _new_plot(title, "time since the rest phase started (min)", "model - measured (°C)")
    fitted = np.ones(len(t_min), bool)
    for start, end, name in spans:
        if name == "hold":
            fitted &= (t_min < start) | (t_min > end)
    colors = ["tab:red", "tab:purple", "black"]
    for (label, err), color in zip(errors.items(), colors):
        ax.plot(t_min, err, linewidth=1.5 if color == "black" else 1.0, color=color,
                label=f"{label} (RMS {np.sqrt(np.mean(err[fitted] ** 2)):.3f} °C outside the hold)")
    ax.axhline(0.0, linewidth=0.8, color="gray")
    _phase_spans(ax, spans)
    ax.set_xlim(0, t_min[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=10)
    return _save(fig, path)


def plot_hold_swing(
    t_meas_min: np.ndarray,
    T_meas: np.ndarray,
    t_sim_min: np.ndarray,
    T_sim: np.ndarray,
    target: float,
    path: str | Path,
    title: str,
) -> Path:
    """PID hold: measured temperature T_meas (n,) over t_meas_min (n,) and simulated box temperature T_sim (m,) over
    t_sim_min (m,), both in °C and minutes since the hold started, with the target."""
    fig, ax = _new_plot(title, "time since the hold started (min)", "box temperature (°C)")
    ax.plot(t_sim_min, T_sim, linewidth=1.5, linestyle="--", color="tab:orange",
            label="simulated (fitted box + PID + Kalman)")
    ax.plot(t_meas_min, T_meas, linewidth=1.5, color="black", label="measured (real box)")
    ax.axhline(target, linestyle="--", linewidth=1.2, color="green", label=f"target {target:g} °C")
    ax.set_xlim(0, max(t_meas_min[-1], t_sim_min[-1]))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    return _save(fig, path)


def plot_temperature_and_duty(
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    target: tuple[np.ndarray, np.ndarray],
    path: str | Path,
    title: str,
    colors: dict[str, str] | None = None,
) -> Path:
    """Box temperature (top) and cooler duty (bottom, own axes) over time for several runs.

    curves: label -> (t_min (n,), T (n,) in °C, duty_pct (n,) in % of full PWM); target: (t_min (m,), target (m,) in °C).
    """
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 7), sharex=True, height_ratios=[3, 1])
    ax.set_title(title)
    styles = ["-", "--", ":"]
    for (label, (t, T, duty)), style in zip(curves.items(), styles):
        color = None if colors is None else colors.get(label)
        ax.plot(t, T, linestyle=style, linewidth=1.5, color=color, label=label)
        ax2.plot(t, duty, linestyle=style, linewidth=1.0, color=color, label=label)
    ax.plot(*target, linestyle="--", linewidth=1.0, color="green", label="target")
    ax.set_ylabel("box temperature (°C)")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10)      # outside, never on the curves
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("time (min)")
    ax2.set_ylabel("duty (%)")
    lo, hi = ax.get_ylim()
    ax.set_title(f"{ax.get_title()}\nbox temperature (scale {lo:.1f} to {hi:.1f} °C)", fontsize=11)
    ax2.set_title("duty (scale 0 to 100 %)", fontsize=10)
    ax2.grid(alpha=GRID_ALPHA)
    ax.set_xlim(0, max(c[0][-1] for c in curves.values()))
    return _save(fig, path)


def plot_score_map(
    Kp: np.ndarray,
    Ki: np.ndarray,
    score: np.ndarray,
    point: tuple[float, float],
    point_label: str,
    path: str | Path,
    title: str,
) -> Path:
    """Heat map of a score (nKi, nKp) in °C over the grid Kp (nKp,) and Ki (nKi,), both log axes, log colour
    scale (darker = lower = better), with one point (Kp, Ki) marked."""
    fig, ax = _new_plot(title, "Kp", "Ki")
    # Cell edges halfway (in log) between the grid values.
    edges = lambda v: np.exp(np.concatenate([[1.5 * np.log(v[0]) - 0.5 * np.log(v[1])],
                                             (np.log(v[:-1]) + np.log(v[1:])) / 2,
                                             [1.5 * np.log(v[-1]) - 0.5 * np.log(v[-2])]]))
    mesh = ax.pcolormesh(edges(Kp), edges(Ki), score, cmap="Blues_r",
                         norm=matplotlib.colors.LogNorm(vmin=score.min(), vmax=score.max()))
    ax.set_xscale("log")
    ax.set_yscale("log")
    # The axes always include the marked point (10 % margin), also when it lies beyond the last cell.
    ax.set_xlim(min(edges(Kp)[0], point[0] / 1.1), max(edges(Kp)[-1], point[0] * 1.1))
    ax.set_ylim(min(edges(Ki)[0], point[1] / 1.1), max(edges(Ki)[-1], point[1] * 1.1))
    ax.set_xticks(Kp)
    ax.set_xticklabels([f"{v:g}" for v in Kp], fontsize=9)
    ax.set_yticks(Ki)
    ax.set_yticklabels([f"{v:g}" for v in Ki], fontsize=9)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(False)
    fig.colorbar(mesh, ax=ax, label="grid score (°C)")
    ax.plot(*point, marker="x", markersize=12, markeredgewidth=3, color="tab:red", linestyle="none", label=point_label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10)
    return _save(fig, path)


def plot_operator_panels(
    operators: list[str],
    rows: list[tuple[str, str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]]],
    path: str | Path,
    title: str,
) -> Path:
    """Grouped bars: one row per entry of rows (y label, number format, panel title -> groups) and one panel per
    panel title; groups map label -> (mean (n_ops,), error (n_ops,)), one bar per group for each operator (no number
    labels: the numbers are in the results tables). Panels share the y range within a row; titles on the first row."""
    n_cols = len(rows[0][2])
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(max(FIGSIZE[0], 6.5 * n_cols), 4.6 * len(rows) + 0.8),
                             squeeze=False, gridspec_kw={"hspace": 0.6})
    fig.suptitle(title, y=1.01)
    x = np.arange(len(operators))
    for r, (ylabel, fmt, panels) in enumerate(rows):
        top = max(float(np.max(m + e)) for groups in panels.values() for m, e in groups.values())
        for c, (panel, groups) in enumerate(panels.items()):
            ax = axes[r, c]
            width = 0.8 / len(groups)
            for i, (label, (mean, err)) in enumerate(groups.items()):
                ax.bar(x + (i - (len(groups) - 1) / 2) * width, mean, width, yerr=err, capsize=3, label=label)
            ax.set_ylim(0, 1.15 * top)
            ax.set_xticks(x)
            ax.set_xticklabels(operators, rotation=20, ha="right")
            ax.grid(alpha=GRID_ALPHA, axis="y")
            ax.set_title(f"{panel}: {ylabel}" if r == 0 else ylabel, fontsize=11)
            if c == 0:
                ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=10)
    return _save(fig, path)


def plot_kalman_summary(
    columns: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    windows: dict[str, tuple[float, float]],
    path: str | Path,
    title: str,
    colors: dict[str, str] | None = None,
) -> Path:
    """One column per PID (column title -> run label -> (t_s, T_true, target, duty %), all (n,)), each with its own
    y ranges. Top: box temperature minus target over the whole run, legend with std and max |deviation|. Bottom: the
    cooler duty in the time window windows[column] (s), legend with the std of the duty change per control step
    (whole run). Coinciding temperatures: the first run thick and light, later runs dashed on top; duty: the first run
    on top, later runs thin underneath."""
    n = len(columns)
    fig, axes = plt.subplots(2, n, figsize=(6.5 * n, 10), squeeze=False, gridspec_kw={"hspace": 0.85})
    fig.suptitle(title, y=0.98)
    for c, (column, runs) in enumerate(columns.items()):
        ax_T, ax_d = axes[0, c], axes[1, c]
        devs, window_duty = [], []
        w0, w1 = windows[column]
        for i, (label, (t_s, T_true, target, duty)) in enumerate(runs.items()):
            color = (colors or {}).get(label)
            dev = T_true - target
            devs.append(dev)
            # Temperature: the lines coincide, so the first is thick and light, later ones dashed on top.
            ax_T.plot(t_s, dev, linewidth=3.5 if i == 0 else 1.3, alpha=0.45 if i == 0 else 1.0,
                      linestyle="-" if i == 0 else "--", color=color,
                      label=f"{label}: std {dev.std():.4f} °C, max |dev| {np.abs(dev).max():.4f} °C")
            # Duty: the first (calm) line on top, later (noisy) ones thin underneath.
            w = (t_s >= w0) & (t_s <= w1)
            window_duty.append(duty[w])
            ax_d.plot(t_s[w], duty[w], linewidth=2.5 if i == 0 else 0.8, zorder=3 if i == 0 else 2, color=color,
                      label=f"{label}: duty change per step, std {np.diff(duty).std():.3f} %")
        ax_T.axhline(LIMIT_C, linestyle="--", linewidth=1.0, color="gray", label=f"limit ±{LIMIT_C:g} °C")
        ax_T.axhline(-LIMIT_C, linestyle="--", linewidth=1.0, color="gray")
        lim = max(1.5 * LIMIT_C, 1.15 * max(np.abs(d).max() for d in devs))
        ax_T.set_ylim(-lim, lim)
        ax_T.set_xlim(0, max(r[0][-1] for r in runs.values()))
        ax_T.set_title(f"{column}\nbox temperature, whole run (scale ±{lim:.2g} °C)", fontsize=11)
        ax_T.set_xlabel("time (s)")
        lo = min(d.min() for d in window_duty)
        hi = max(d.max() for d in window_duty)
        pad = 0.1 * (hi - lo) + 0.5
        ax_d.set_ylim(max(0.0, lo - pad), hi + pad)
        ax_d.set_xlim(w0, w1)
        ax_d.set_title(f"cooler duty, {w1 - w0:.0f} s with the cooler working "
                       f"(scale {max(0.0, lo - pad):.0f} to {hi + pad:.0f} %)", fontsize=11)
        ax_d.set_xlabel("time (s)")
        for ax in (ax_T, ax_d):
            ax.grid(alpha=GRID_ALPHA)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
    axes[0, 0].set_ylabel("from target (°C)")
    axes[1, 0].set_ylabel("cooler duty (%)")
    return _save(fig, path)


def plot_agent_run(steps: dict[str, np.ndarray], maps: np.ndarray, checks: tuple[np.ndarray, np.ndarray], path: str | Path,
                   title: str, rooms: list[tuple[str, np.ndarray]] | None = None) -> Path:
    """One agent run of the real setup over time (min), three panels: the focus enhancement eta of every step photo
    (steps "t_s", "eta" (n,)) with a vertical line at every new map (maps: t_s (k,)) and a dotted one at every map check;
    the check values (checks: t_s (j,), correlation (j,)); and the temperatures (steps "slm_C", "box_C" and the
    room curves (label, values (n,)), the main sensor first; None: steps "room_C")."""
    fig, (ax_e, ax_c, ax_t) = plt.subplots(3, 1, figsize=(FIGSIZE[0], 1.8 * FIGSIZE[1]), sharex=True, layout="constrained",
                                           gridspec_kw={"height_ratios": [3, 1.5, 2]})
    fig.suptitle(title)
    t = steps["t_s"] / 60.0
    ax_e.plot(t, steps["eta"], marker=".", color="black", label="focus η (every step)")
    for k, t_map in enumerate(maps):
        ax_e.axvline(t_map / 60.0, color="tab:green", linewidth=1.5, label="new map" if k == 0 else None)
    for k, t_check in enumerate(checks[0]):
        ax_e.axvline(t_check / 60.0, color="tab:blue", linestyle=":", linewidth=1, label="map check" if k == 0 else None)
    ax_c.plot(checks[0] / 60.0, checks[1], "o", color="tab:blue", label="map check (prediction correlation)")
    rooms = [("room", steps["room_C"])] if rooms is None else rooms
    for (name, T), style in zip([("SLM", steps["slm_C"]), ("box", steps["box_C"]), *rooms], ("-", "--", ":", "-.")):
        if np.isfinite(T).any():
            ax_t.plot(t, T, linestyle=style, linewidth=1.5, label=name)
    ax_e.set_ylabel("focus enhancement η")
    ax_c.set_ylabel("check")
    ax_t.set_ylabel("temperature (°C)")
    ax_t.set_xlabel("time since the start of the run (min)")
    for ax in (ax_e, ax_c, ax_t):
        ax.grid(alpha=GRID_ALPHA)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def plot_focus_test(table: dict[str, np.ndarray], path: str | Path, title: str) -> Path:
    """Focus test of the real maps (real_lab/focus_test.py columns, one row per run and point): left, eta vs N
    (unclipped filled, clipped hollow; squares for a scaled SLM phase) with pi/4 N + 1, log scales; right, check_map
    (right after the map, and after the focus test, dashed) vs map_L_ratio, one line per grid."""
    fig, (ax_e, ax_c) = plt.subplots(1, 2, figsize=FIGSIZE, layout="constrained")
    fig.suptitle(title)
    ratios = sorted(set(table["L_ratio"]))
    colors = dict(zip(ratios, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for i, ratio in enumerate(ratios):
        for scaled in (False, True):
            rows = (table["L_ratio"] == ratio) & ((table["phase_scale"] != 1.0) == scaled)
            if not rows.any():
                continue
            jitter = 1 + 0.04 * (i - (len(ratios) - 1) / 2)
            marker = "s" if scaled else "o"
            ax_e.plot(table["N"][rows] * jitter, table["eta"][rows], marker, color=colors[ratio], linestyle="none")
            ax_e.plot(table["N"][rows] * jitter, table["eta_clipped"][rows], marker, color=colors[ratio],
                      markerfacecolor="none", linestyle="none")
        ax_e.plot([], [], "o", color=colors[ratio], label=f"L = {ratio:g} N")
    N = np.geomspace(max(table["N"].min() / 1.5, 1), table["N"].max() * 1.5, 50)
    ax_e.plot(N, np.pi / 4 * (N - 1) + 1, color="gray", linestyle="--", label="π/4 (N - 1) + 1 (theory)")
    ax_e.plot([], [], "o", color="gray", label="unclipped η (filled)")
    ax_e.plot([], [], "o", color="gray", markerfacecolor="none", label="clipped η (hollow)")
    if (table["phase_scale"] != 1.0).any():
        ax_e.plot([], [], "s", color="gray", label=f"phase x{table['phase_scale'][table['phase_scale'] != 1.0][0]:.2f}")
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlabel("SLM inputs N")
    ax_e.set_ylabel("focus enhancement η")
    for grid in sorted(set(table["grid"])):
        rows = (table["grid"] == grid) & (table["phase_scale"] == 1.0) & (table["point"] == table["point"].min())
        if rows.any():
            line, = ax_c.plot(table["L_ratio"][rows], table["check"][rows], marker="o", label=f"grid {grid:g}")
            ax_c.plot(table["L_ratio"][rows], table["check_again"][rows], marker="o", linestyle="--",
                      color=line.get_color(), label=f"grid {grid:g}, after the focus test")
    ax_c.set_xlabel("patterns per input (map_L_ratio)")
    ax_c.set_ylabel("check_map")
    for ax in (ax_e, ax_c):
        ax.grid(alpha=GRID_ALPHA)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def plot_map_quality(results: dict[int, dict], scales: np.ndarray, point: int, path: str | Path, title: str) -> Path:
    """Map quality per grid (grid -> analysis.map_quality numbers), four panels: holdout check vs the share of
    patterns used for the fit (with the constant-light term as an open marker, the measured check_map as a cross);
    holdout check vs the phase scale; the eta each map promises at its 64 outputs (dots; the median with the
    uncontrolled light as a bar) vs the measured eta at `point` (star), pi/4 N (dashed) and the saturation limit
    255 / mean output (dotted), on a log scale; per-output holdout correlation vs the output's mean intensity."""
    fig, axes = plt.subplots(2, 2, figsize=(FIGSIZE[0], 1.6 * FIGSIZE[1]), layout="constrained")
    fig.suptitle(title)
    (ax_h, ax_s), (ax_e, ax_o) = axes
    colors = dict(zip(results, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for i, (grid, r) in enumerate(results.items()):
        c, label = colors[grid], f"grid {grid} (N {r['N']})"
        ax_h.plot([50, 75], [r["check_0.5"], r["check_0.75"]], marker="o", color=c, label=label)
        ax_h.plot([75], [r["check_const"]], marker="o", markerfacecolor="none", markersize=10, color=c)
        ax_h.plot([100], [r["check_meas"]], marker="x", markersize=9, color=c)
        ax_s.plot(scales, r["scale_checks"], marker="o", color=c, label=label)
        x = np.full(len(r["eta_pred"]), i) + np.linspace(-0.15, 0.15, len(r["eta_pred"]))
        ax_e.plot(x, r["eta_pred"], ".", color=c, alpha=0.5)
        ax_e.plot([i - 0.25, i + 0.25], [np.median(r["eta_pred_const"])] * 2, color=c, linewidth=3)
        ax_e.plot([i], [r["eta_meas"]], "*", markersize=14, color=c, markeredgecolor="black")
        ax_e.plot([i - 0.3, i + 0.3], [r["eta_theory"]] * 2, color="gray", linestyle="--")
        ax_e.plot([i - 0.3, i + 0.3], [r["eta_saturation"]] * 2, color="black", linestyle=":", linewidth=2)
        ax_o.plot(r["mean_I"], r["per_output"], ".", color=c, label=label)
    ax_h.plot([], [], "x", color="gray", label="check_map on the lab PC (100 %)")
    ax_h.plot([], [], "o", color="gray", markerfacecolor="none", markersize=10, label="75 % with constant light")
    ax_h.set_xlabel("patterns used for the fit (%)")
    ax_h.set_ylabel("holdout prediction correlation")
    ax_s.set_xlabel("phase scale (phase = scale · 2π g / 256)")
    ax_s.set_ylabel("holdout prediction correlation")
    ax_e.set_xticks(range(len(results)))
    ax_e.set_xticklabels([f"grid {g}" for g in results])
    ax_e.set_yscale("log")
    ax_e.set_ylabel("focus enhancement η")
    ax_o.set_xscale("log")
    ax_o.set_xlabel("mean intensity of the output (counts)")
    ax_o.set_ylabel("holdout correlation of the output")
    for ax in axes.ravel():
        ax.grid(alpha=GRID_ALPHA)
    for ax in (ax_h, ax_s, ax_o):
        ax.legend(fontsize=8, loc="lower right")
    for style, name in [(dict(marker=".", linestyle="none", alpha=0.6), "promised by the map (64 outputs)"),
                        (dict(linewidth=3), "the same, median with uncontrolled light"),
                        (dict(marker="*", linestyle="none", markersize=12, markeredgecolor="black"),
                         f"measured at point {point}"),
                        (dict(linestyle="--"), "π/4 N + 1 (theory)"),
                        (dict(linestyle=":", linewidth=2, color="black"), "saturation limit 255 / mean output")]:
        ax_e.plot([], [], **{"color": "gray", **style}, label=name)
    ax_e.legend(fontsize=8, loc="upper left")
    return _save(fig, path)


def plot_drift_runs(runs: dict[str, dict], path: str | Path, title: str) -> Path:
    """Stability runs of the real setup, one colour per run (label -> dict of (n,) arrays over "t_s"): the correlation of
    each reference frame to the run's first one, and the temperatures (SLM solid, box dashed, room dotted; box and room
    only where measured). Time in min."""
    fig, (ax_c, ax_t) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 1.5 * FIGSIZE[1]), sharex=True, layout="constrained")
    fig.suptitle(title)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (label, run), color in zip(runs.items(), colors):
        t = run["t_s"] / 60.0
        ax_c.plot(t, run["corr"], color=color, linewidth=1.5, marker=".", label=label)
        ax_t.plot(t, run["slm_C"], color=color, linewidth=1.5, label=f"{label}: SLM")
        for key, style, name in [("box_C", "--", "box"), ("room_C", ":", "room")]:
            if run.get(key) is not None and np.isfinite(run[key]).any():
                ax_t.plot(t, run[key], color=color, linewidth=1.5, linestyle=style, label=f"{label}: {name}")
    ax_c.set_ylabel("correlation to the first frame")
    ax_t.set_ylabel("temperature (°C)")
    ax_t.set_xlabel("time since the start of the run (min)")
    for ax in (ax_c, ax_t):
        ax.grid(alpha=GRID_ALPHA)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    return _save(fig, path)


def plot_drift_run(run: dict[str, np.ndarray], crossings: dict[float, float | None], path: str | Path, title: str,
                   dpi: int = 150, rooms: list[tuple[str, np.ndarray]] | None = None) -> Path:
    """One stability run (dict of (n,) arrays: t_s, corr, slm_C, box_C, room_C; NaN rows skipped). Top: the correlation
    of each frame to the first (dots and line), a grey line at 0, dashed lines at the crossings' levels with the time
    (min) the run first drops below each (None: never). Bottom: SLM, box air (the box sensor) and room temperature
    (rooms: (label, values (n,)), the main sensor first; None: run "room_C"), right axis the SLM rise since the start. Time
    in min."""
    fig, (ax_c, ax_t) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 1.5 * FIGSIZE[1]), sharex=True, layout="constrained")
    fig.suptitle(title)
    t = run["t_s"] / 60.0
    ax_c.plot(t, run["corr"], color="C0", linewidth=1.2, marker=".", markersize=4)
    ax_c.axhline(0.0, color="grey", linewidth=1.0)
    for level, t_cross in crossings.items():
        ax_c.axhline(level, color="black", linewidth=1.0, linestyle="--")
        ax_c.text(t[-1], level, f"{level:g} at {t_cross:.1f} min" if t_cross is not None else f"{level:g}: never",
                  ha="right", va="bottom", fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax_c.set_ylabel("correlation to the first frame")
    rooms = [("room", run["room_C"])] if rooms is None else rooms
    for (name, T), color, style in zip([("SLM", run["slm_C"]), ("box air (sensor)", run["box_C"]), *rooms],
                                       ("C3", "C0", "C2", "C2"), ("-", "-", "-", ":")):
        ok = np.isfinite(T)
        if ok.any():
            ax_t.plot(t[ok], T[ok], color=color, linewidth=1.5, linestyle=style, label=name)
    slm_0 = run["slm_C"][np.isfinite(run["slm_C"])][0]
    rise = ax_t.secondary_yaxis("right", functions=(lambda T: T - slm_0, lambda d: d + slm_0))
    rise.set_ylabel("SLM rise since the start (°C)")
    ax_t.set_ylabel("temperature (°C)")
    ax_t.set_xlabel("time since the start of the run (min)")
    ax_t.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=10)
    for ax in (ax_c, ax_t):
        ax.grid(alpha=GRID_ALPHA)
    return _save(fig, path, dpi)


def plot_real_runs_eta(runs: dict[str, dict], path: str | Path, title: str, dpi: int = 150) -> Path:
    """Focus eta of several real runs (label -> dict: t_s, eta, eta_rel (n,), map_t_s (k,)): top eta, bottom eta
    relative to the value right after the run's first map; each run's map times as dotted lines in its colour."""
    fig, (ax_e, ax_r) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 1.5 * FIGSIZE[1]), sharex=True, layout="constrained")
    fig.suptitle(title)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (label, run), color in zip(runs.items(), colors):
        t = run["t_s"] / 60.0
        ax_e.plot(t, run["eta"], color=color, linewidth=1.5, marker=".", label=label)
        ax_r.plot(t, run["eta_rel"], color=color, linewidth=1.5, marker=".", label=label)
        for k, t_map in enumerate(run["map_t_s"] / 60.0):
            for ax in (ax_e, ax_r):
                ax.axvline(t_map, color=color, linewidth=1.0, linestyle=":",
                           label=f"{label}: maps" if (k == 0 and ax is ax_e) else None)
    ax_e.set_ylabel("focus η")
    ax_r.set_ylabel("η / η after the first map")
    ax_r.set_xlabel("time since the start of the run (min)")
    for ax in (ax_e, ax_r):
        ax.grid(alpha=GRID_ALPHA)
    ax_e.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10)
    return _save(fig, path, dpi)


def plot_map_lifetime(maps: dict[str, dict], levels: list[float], path: str | Path, title: str, dpi: int = 150) -> Path:
    """One point per map (label -> dict of (k,) arrays: slm_rate (C/min), decay (%/min), and t_<level> (min, NaN: not
    reached) with t_<level>_bound (min, the time the map was in use)): top the eta decay rate, below one small panel
    per level with the time until eta < level x post-map eta (open markers: not reached before the next map or the
    end, plotted at the time the map was in use, a lower bound). Colour = run."""
    fig = plt.figure(figsize=(FIGSIZE[0], 1.5 * FIGSIZE[1]), layout="constrained")
    fig.suptitle(title)
    axes = fig.subplot_mosaic([["decay"] * len(levels), [f"t_{level:g}" for level in levels]])
    ax_d = axes["decay"]
    level_axes = [axes[f"t_{level:g}"] for level in levels]
    for ax in level_axes:
        ax.sharex(ax_d)
        ax.sharey(level_axes[0])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (label, m), color in zip(maps.items(), colors):
        ax_d.plot(m["slm_rate"], m["decay"], marker="o", color=color, linestyle="none", markersize=8, label=label)
        for level, ax in zip(levels, level_axes):
            t, bound = m[f"t_{level:g}"], m[f"t_{level:g}_bound"]
            reached = np.isfinite(t)
            ax.plot(m["slm_rate"][reached], t[reached], marker="o", color=color, linestyle="none", markersize=7)
            ax.plot(m["slm_rate"][~reached], bound[~reached], marker="o", color=color, linestyle="none",
                    markersize=7, markerfacecolor="none")
    ax_d.axhline(0.0, color="grey", linewidth=1.0)
    ax_d.set_ylabel("η slope after the map\n(% per min of the fit at the map time)")
    ax_d.set_xlabel("SLM warming rate while the map was used (°C/min)")
    ax_d.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    for level, ax in zip(levels, level_axes):
        ax.set_title(f"time until η < {level:g} × post-map η", fontsize=11)
        ax.set_xlabel("SLM warming rate (°C/min)")
    level_axes[0].set_ylabel("time after the map (min)")
    level_axes[-1].plot([], [], marker="o", color="black", linestyle="none", markersize=7, label="reached")
    level_axes[-1].plot([], [], marker="o", color="black", linestyle="none", markersize=7, markerfacecolor="none",
                        label="not reached before\nthe next map\n(time in use, ≥)")
    level_axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax_d.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))   # shared: few enough for the small panels
    for ax in [ax_d, *level_axes]:
        ax.grid(alpha=GRID_ALPHA)
    return _save(fig, path, dpi)


def plot_drift_vs_temperature(run: dict[str, np.ndarray], path: str | Path, title: str, dpi: int = 150) -> Path:
    """Drift run (dict of (n,) arrays t_s, corr, slm_C, box_C): correlation to the first frame against the SLM and the
    box air temperature on one temperature axis (circles SLM, squares box; NaN box rows skipped), coloured by the time
    in min."""
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    fig.suptitle(title)
    t_min = run["t_s"] / 60.0
    for key, marker, color, name in [("slm_C", "o", "C3", "SLM"), ("box_C", "s", "C0", "box air (sensor)")]:
        ok = np.isfinite(run[key])
        ax.plot(run[key][ok], run["corr"][ok], color=color, linewidth=1.0)
        ax.plot([], [], color=color, linewidth=1.0, marker=marker, markersize=5, markerfacecolor="grey",
                markeredgecolor="grey", label=name)
        points = ax.scatter(run[key][ok], run["corr"][ok], c=t_min[ok], cmap="viridis", marker=marker, s=14, zorder=3,
                            vmin=t_min.min(), vmax=t_min.max())
    fig.colorbar(points, ax=ax, label="time since the start of the run (min)")
    ax.axhline(0.0, color="grey", linewidth=1.0)
    ax.set_xlabel("temperature (°C)")
    ax.set_ylabel("correlation to the first frame")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncols=2, fontsize=10)
    ax.grid(alpha=GRID_ALPHA)
    return _save(fig, path, dpi)


def plot_drift_real_vs_sim(real: dict[str, tuple[np.ndarray, np.ndarray]], tau_I_s: float, t_sim_s: np.ndarray,
                           corr_sim: np.ndarray, corr_clean: np.ndarray, zoom_min: float, path: str | Path, title: str,
                           dpi: int = 150) -> Path:
    """Correlation to the first frame: real runs (label -> (t_s, corr), each (n,)), the pooled fit exp(-t / tau_I_s),
    and the simulation (t_sim_s (k,), corr_sim and corr_clean (n_seeds, k), with and without the lab noise): seed mean
    with the band of all seeds (min to max), noise-free mean dotted. Left the whole run, right the first zoom_min min."""
    fig, axes = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 1.3, FIGSIZE[1]), sharey=True, layout="constrained")
    fig.suptitle(title)
    t_sim = t_sim_s / 60.0
    t_end = max(t_sim[-1], *(t[-1] / 60.0 for t, _ in real.values()))
    t_fit = np.linspace(0.0, t_end, 600)
    for ax, x_max in zip(axes, [t_end, zoom_min]):
        for (label, (t, corr)), color in zip(real.items(), ["C0", "C1", "C2", "C4", "C5", "C6"]):
            ax.plot(t / 60.0, corr, color=color, linewidth=1.0, marker=".", markersize=3, label=f"real: {label}")
        ax.fill_between(t_sim, corr_sim.min(axis=0), corr_sim.max(axis=0), color="C3", alpha=0.2,
                        label=f"simulated, lab noise: {len(corr_sim)} seeds (min to max)")
        ax.plot(t_sim, corr_sim.mean(axis=0), color="C3", linewidth=2.0, label="simulated, lab noise: seed mean")
        ax.plot(t_sim, corr_clean.mean(axis=0), color="C3", linewidth=1.5, linestyle=":",
                label="simulated, no lab noise: seed mean")
        ax.plot(t_fit, np.exp(-60.0 * t_fit / tau_I_s), color="black", linewidth=1.5, linestyle="--",
                label=f"pooled real fit exp(-t / {tau_I_s / 60.0:.1f} min)")
        ax.axhline(0.0, color="grey", linewidth=1.0)
        ax.set_xlim(0.0, x_max)
        ax.set_xlabel("time since the first frame (min)")
        ax.grid(alpha=GRID_ALPHA)
    axes[0].set_ylabel("correlation to the first frame")
    axes[1].set_title(f"first {zoom_min:g} min", fontsize=11)
    axes[0].set_title("whole run", fontsize=11)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    return _save(fig, path, dpi)


def plot_warm_real_vs_sim(real_maps: dict[str, list[tuple[np.ndarray, np.ndarray]]], T_s: float, sim: dict[str, np.ndarray],
                          real_run: tuple[np.ndarray, np.ndarray, np.ndarray], sim_run: tuple[np.ndarray, np.ndarray, np.ndarray],
                          eta_good: float, path: str | Path, title: str, dpi: int = 150) -> Path:
    """Left: eta / eta_peak against the time since the map; real maps (label -> list of (age_s, rel), each (n,)), one
    colour per run, the pooled real fit exp(-t / T_s) dashed, the simulation (sim: age_s, median, p10, p90 (k,)) as its
    median with the 10-90 % band. Right: eta against time of one real and one simulated run ((t_s, eta, map times),
    maps as dotted lines in the run's colour) with a grey line at eta_good. Time in min."""
    fig, (ax_r, ax_t) = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 1.3, FIGSIZE[1]), layout="constrained")
    fig.suptitle(title)
    colors = ["C0", "C1", "C2", "C4", "C5"]
    age_max = max(max(a.max() for a, _ in maps) for maps in real_maps.values()) / 60.0
    ax_r.fill_between(sim["age_s"] / 60.0, sim["p10"], sim["p90"], color="C3", alpha=0.2, label="simulated: 10-90 % of maps")
    ax_r.plot(sim["age_s"] / 60.0, sim["median"], color="C3", linewidth=2.0, label="simulated: median")
    for (label, maps), color in zip(real_maps.items(), colors):
        for k, (age, rel) in enumerate(maps):
            ax_r.plot(age / 60.0, rel, color=color, linewidth=0.8, marker=".", markersize=4,
                      label=f"real: {label}" if k == 0 else None)
    t_fit = np.linspace(0.0, max(age_max, sim["age_s"].max() / 60.0), 300)
    ax_r.plot(t_fit, np.exp(-60.0 * t_fit / T_s), color="black", linewidth=1.5, linestyle="--",
              label=f"real pooled fit exp(-t / {T_s / 60.0:.1f} min)")
    ax_r.set_xlabel("time since the map (min)")
    ax_r.set_ylabel("η / η at the map time (fit)")
    ax_r.set_title("η decay after each map", fontsize=11)
    for (t, eta, maps), color, name in [(real_run, "C0", "real 7 Dec rules run"), (sim_run, "C3", "simulated run")]:
        ax_t.plot(t / 60.0, eta, color=color, linewidth=1.2, marker=".", markersize=4, label=f"{name}: η")
        for k, t_map in enumerate(maps / 60.0):
            ax_t.axvline(t_map, color=color, linewidth=0.8, linestyle=":", label=f"{name}: re-maps" if k == 0 else None)
    ax_t.axhline(eta_good, color="grey", linewidth=1.0, label=f"η = {eta_good:g}")
    ax_t.set_xlabel("time since the start of the run (min)")
    ax_t.set_ylabel("focus η")
    ax_t.set_title("η over a run", fontsize=11)
    for ax in (ax_r, ax_t):
        ax.grid(alpha=GRID_ALPHA)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.15), fontsize=9)
    return _save(fig, path, dpi)


def plot_drift_warm_real_vs_sim(real: tuple[np.ndarray, np.ndarray], warm_from_s: float,
                                warm_lag: tuple[np.ndarray, np.ndarray], sim: dict[str, tuple[np.ndarray, np.ndarray]],
                                zoom_min: float, path: str | Path, title: str, dpi: int = 150) -> Path:
    """Correlation to the reference frame: the real run (t_s, corr (n,)) with its warm part (from warm_from_s, shaded),
    the real warm part's correlation by lag (lags_s, corr (k,), all frame pairs of that part), and each simulated
    variant (label -> t_s (m,), corr (n_seeds, m)) as its seed mean with the band of all seeds (min to max).
    Left the whole run, right the first zoom_min min; the x axis is the time since the reference frame."""
    fig, axes = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 1.3, FIGSIZE[1]), sharey=True, layout="constrained")
    fig.suptitle(title)
    t_end = max(real[0][-1], *(t[-1] for t, _ in sim.values())) / 60.0
    for ax, x_max in zip(axes, [t_end, zoom_min]):
        for (label, (t, corr)), color in zip(sim.items(), ["C3", "C1"]):
            ax.fill_between(t / 60.0, corr.min(axis=0), corr.max(axis=0), color=color, alpha=0.2,
                            label=f"simulated {label}: {len(corr)} seeds (min to max)")
            ax.plot(t / 60.0, corr.mean(axis=0), color=color, linewidth=2.0, label=f"simulated {label}: seed mean")
        ax.plot(real[0] / 60.0, real[1], color="C0", linewidth=1.0, marker=".", markersize=3,
                label="real 2 Dec 14:08: to the first frame")
        ax.plot(warm_lag[0] / 60.0, warm_lag[1], color="C2", linewidth=2.0, marker="o", markersize=3,
                label=f"real warm part (from {warm_from_s / 60:.0f} min): by lag")
        ax.axvspan(warm_from_s / 60.0, real[0][-1] / 60.0, color="grey", alpha=0.15,
                   label=f"real warm part ({warm_from_s / 60:.0f} min to the end)")
        ax.axhline(0.0, color="grey", linewidth=1.0)
        ax.set_xlim(0.0, x_max)
        ax.set_xlabel("time since the reference frame (min)")
        ax.grid(alpha=GRID_ALPHA)
    axes[0].set_ylabel("correlation to the reference frame")
    axes[0].set_title("whole run", fontsize=11)
    axes[1].set_title(f"first {zoom_min:g} min", fontsize=11)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    return _save(fig, path, dpi)


def plot_eta_runs(real: tuple[np.ndarray, np.ndarray, np.ndarray], panels: dict[str, dict], eta_good: float,
                  path: str | Path, title: str, dpi: int = 150) -> Path:
    """eta against time, one panel per simulated variant (label -> dict: t_s, median, p10, p90 (n,) and singles: list
    of (seed, t_s, eta, map times)), each with the real run (t_s, eta, map times) in blue; re-maps as dotted lines in
    the run's colour, a grey line at eta_good. Time in min."""
    fig, axes = plt.subplots(1, len(panels), figsize=(FIGSIZE[0] * 1.3, FIGSIZE[1]), sharey=True, layout="constrained")
    fig.suptitle(title)
    for ax, (label, p) in zip(np.atleast_1d(axes), panels.items()):
        ax.fill_between(p["t_s"] / 60.0, p["p10"], p["p90"], color="C3", alpha=0.2, label="simulated: 10-90 % of seeds")
        ax.plot(p["t_s"] / 60.0, p["median"], color="C3", linewidth=2.0, label="simulated: median")
        for (seed, t, eta, maps), color in zip(p["singles"], ["C1", "C2", "C4"]):
            ax.plot(t / 60.0, eta, color=color, linewidth=0.9, label=f"simulated seed {seed}")
            for t_map in maps / 60.0:
                ax.axvline(t_map, color=color, linewidth=0.7, linestyle=":")
        ax.plot(real[0] / 60.0, real[1], color="C0", linewidth=1.8, marker=".", markersize=5, label="real 7 Dec rules run")
        for k, t_map in enumerate(real[2] / 60.0):
            ax.axvline(t_map, color="C0", linewidth=1.2, linestyle=":", label="re-maps (dotted, run colour)" if k == 0 else None)
        ax.axhline(eta_good, color="grey", linewidth=1.0, label=f"η = {eta_good:g}")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("time since the start of the run (min)")
        ax.grid(alpha=GRID_ALPHA)
    np.atleast_1d(axes)[0].set_ylabel("focus η")
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    return _save(fig, path, dpi)


def plot_drift_vs_slm_warming(curves: dict[str, tuple[np.ndarray, np.ndarray]], eta: tuple[np.ndarray, np.ndarray],
                              T_s: float, ref: tuple[str, np.ndarray, np.ndarray], path: str | Path, title: str,
                              dpi: int = 150) -> Path:
    """Left: frame correlation against the lag, one curve per window (label -> (lags_s, corr), each (k,)), the first
    the fastest-warming. Right: eta / eta at the map time (age_s, rel (n,)) with the fit exp(-t / T_s) dashed, against
    the reference window's lag curve (label, lags_s, corr). Time in min."""
    fig, (ax_c, ax_e) = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 1.3, FIGSIZE[1]), sharey=True, layout="constrained")
    fig.suptitle(title)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (label, (lags, corr)), color in zip(curves.items(), colors):
        ax_c.plot(lags / 60.0, corr, color=color, linewidth=1.5, marker=".", markersize=3, label=label)
    ax_c.set_xlabel("time between the two frames (min)")
    ax_c.set_ylabel("correlation (frames) / η ratio")
    ax_c.set_title("frame correlation by lag, per 15 min window", fontsize=11)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.0, -0.15), fontsize=9)
    age, rel = eta
    ax_e.plot(age / 60.0, rel, color="C3", linewidth=1.2, marker=".", markersize=5, label="η / η at the map time")
    t_fit = np.linspace(0.0, age.max() / 60.0, 300)
    ax_e.plot(t_fit, np.exp(-60.0 * t_fit / T_s), color="black", linewidth=1.5, linestyle="--",
              label=f"fit exp(-t / {T_s / 60.0:.1f} min)")
    ax_e.plot(ref[1] / 60.0, ref[2], color=colors[0], linewidth=1.5, marker=".", markersize=3,
              label=f"frame correlation, {ref[0]}")
    ax_e.set_xlabel("time since the map / between the frames (min)")
    ax_e.set_title("η after the single long map", fontsize=11)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.0, -0.15), fontsize=9)
    for ax in (ax_c, ax_e):
        ax.axhline(0.0, color="grey", linewidth=1.0)
        ax.grid(alpha=GRID_ALPHA)
    return _save(fig, path, dpi)


def plot_lagged_correlation(lags_s: np.ndarray, curves: dict[str, np.ndarray], path: str | Path, title: str,
                            dpi: int = 150) -> Path:
    """Correlation of d(corr)/dt with each temperature rate (name -> (n_lags,)) against the lag in min (positive: the
    temperature rate leads)."""
    fig, ax = _new_plot(title, "lag (min, positive: the temperature change comes first)", "correlation coefficient")
    for name, values in curves.items():
        ax.plot(lags_s / 60.0, values, linewidth=1.5, marker=".", label=name)
    ax.axhline(0.0, color="grey", linewidth=1.0)
    ax.axvline(0.0, color="grey", linewidth=1.0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10)
    return _save(fig, path, dpi)


RUN_COLORS = ("#257de0", "#f47230", "#00b894")   # three runs, told apart also with colour blindness
REAL_COLOR, SIM_COLOR = "#257de0", "#f47230"       # the warm simulation against the real runs


def plot_lag_curves(runs: dict[str, dict], levels: list[float], weak_s: float, path: str | Path, title: str,
                    dpi: int = 150) -> Path:
    """Correlation against the time lag for several runs in one panel (whole run) and again without the start of the run
    (label -> {"whole", "late"} -> dict: lags_s, corr, low, high (k,)). Band: spread; dashed: lags above weak_s."""
    fig, axes = plt.subplots(1, 2, figsize=(1.3 * FIGSIZE[0], 1.1 * FIGSIZE[1]), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(title, fontsize=13)
    for ax, key, name in zip(axes, ("whole", "late"), ("whole run", "without the first 5 minutes")):
        for (label, curves), color in zip(runs.items(), RUN_COLORS):
            c = curves[key]
            t, weak = c["lags_s"] / 60.0, c["lags_s"] >= weak_s
            ax.fill_between(t, c["low"], c["high"], color=color, alpha=0.15, linewidth=0)
            ax.plot(t[~weak], c["corr"][~weak], color=color, linewidth=2, label=f"box {label}")
            ax.plot(t[weak], c["corr"][weak], color=color, linewidth=2, linestyle=(0, (3, 1.5)))
        for level in levels:
            ax.axhline(level, color="0.45", linewidth=1.0, linestyle=":")
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("time between the two photos (min)")
        ax.grid(alpha=GRID_ALPHA)
    axes[0].set_ylabel("correlation")
    axes[0].set_ylim(-0.05, 1.03)
    axes[0].set_xlim(0, None)
    handles = axes[0].get_legend_handles_labels()[0] + [
        plt.Line2D([], [], color="0.3", linewidth=2, linestyle=(0, (3, 1.5)), label=f"over {weak_s / 60:g} min: few separate pairs"),
        plt.Line2D([], [], color="0.45", linewidth=1.0, linestyle=":", label="levels " + " and ".join(f"{v:g}" for v in levels))]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=11, frameon=False)
    return _save(fig, path, dpi)


def plot_runs_small(runs: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path, xlabel: str, ylabel: str,
                    xlim: tuple[float, float], ylim: tuple[float, float] | None = None, legend: str = "best",
                    dpi: int = 200) -> Path:
    """Up to three runs, label -> (minutes (k,), values (k,)), as plain lines with large text and no title, for a picture
    about 8 cm wide in a report. Saved without the tight cut of _save, so that all these pictures have the same size."""
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained", facecolor="white")
    for (label, (t_min, values)), color in zip(runs.items(), RUN_COLORS):
        ax.plot(t_min, values, color=color, linewidth=2.5, label=label)
    ax.set_xlabel(xlabel, fontsize=17)
    ax.set_ylabel(ylabel, fontsize=17)
    ax.tick_params(labelsize=15)
    ax.xaxis.set_major_locator(plt.MultipleLocator(5))
    ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=GRID_ALPHA)
    ax.legend(loc=legend, fontsize=15)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _band_line(ax: plt.Axes, x: np.ndarray, values: dict[str, np.ndarray], color: str, name: str) -> None:
    """Median as a line and 10 - 90 % as a light band in one color, each (k,) over x (k,)."""
    ax.fill_between(x, values["p10"], values["p90"], color=color, alpha=0.2, linewidth=0, label=f"{name}: 10-90 %")
    ax.plot(x, values["median"], color=color, linewidth=2.5, label=f"{name}: median")


def _large_text(fig: plt.Figure, title: str, axes: list, legend: list | None = None) -> None:
    """Title, axis text and a one-line legend below the panels in sizes that stay readable in a document."""
    fig.suptitle(title, fontsize=17)
    for ax in axes:
        ax.tick_params(labelsize=13)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        ax.title.set_size(14)
        ax.grid(alpha=GRID_ALPHA)
    if legend is not None:
        fig.legend(handles=legend, loc="outside lower center", ncols=len(legend), fontsize=13, frameon=False)


def plot_map_age(panels: dict[str, dict], ylabel: str, path: str | Path, title: str, dpi: int = 150) -> Path:
    """A value against the age of the map (min), one panel per real run, at most three in a row, the same value axis: real (one
    (age, value) pair of arrays per map) over the simulated band of this run (sim: x, median, p10, p90 (k,))."""
    columns = min(3, len(panels))
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(1.3 * FIGSIZE[0], (0.35 + 0.95 * rows) * FIGSIZE[1]), sharey=True, layout="constrained",
                             squeeze=False)
    for ax, (name, p) in zip(axes.ravel(), panels.items()):
        _band_line(ax, p["sim"]["x"], p["sim"], SIM_COLOR, "simulation")
        for k, (age, value) in enumerate(p["real"]):
            ax.plot(age, value, color=REAL_COLOR, linewidth=1.3, label="real, one line per map" if k == 0 else None)
        ax.set_title(name)
        ax.set_xlabel("time since the map (min)")
        ax.set_xlim(0, None)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    handles = axes[0, 0].get_legend_handles_labels()[0]
    _large_text(fig, title, list(axes.ravel()[:len(panels)]), [handles[2], handles[1], handles[0]])
    return _save(fig, path, dpi)


def plot_lag_real_vs_sim(runs: dict[str, dict], path: str | Path, title: str, dpi: int = 150) -> Path:
    """Correlation of two photos against the time between them, one panel per run (panel title -> lags_s (k,) and "real", "new":
    median, p10, p90 (k,)). Bands: real over the choices of camera points, simulated over the seeds."""
    fig, axes = plt.subplots(1, len(runs), figsize=(1.3 * FIGSIZE[0], 1.25 * FIGSIZE[1]), sharex=True, sharey=True, layout="constrained")
    for ax, (name, c) in zip(axes, runs.items()):
        _band_line(ax, c["lags_s"] / 60.0, c["new"], SIM_COLOR, "simulation")
        _band_line(ax, c["lags_s"] / 60.0, c["real"], REAL_COLOR, "real")
        ax.set_title(name)
        ax.set_xlabel("time between photos (min)")
    axes[0].set_ylabel("correlation")
    axes[0].set_xlim(0, None)
    axes[0].xaxis.set_major_locator(plt.MultipleLocator(5))
    handles = axes[0].get_legend_handles_labels()[0]
    _large_text(fig, title, list(axes), [handles[3], handles[2], handles[1], handles[0]])
    return _save(fig, path, dpi)


def plot_eta_hour(panels: dict[str, dict], path: str | Path, title: str, note: str, dpi: int = 150) -> Path:
    """eta over a run, one row per real run (panel title -> "real" and "sim": t_s, eta (n,), maps_s (k,)); triangles at the
    bottom: new maps, real in the lower row. note: small text under the legend."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(1.2 * FIGSIZE[0], 1.7 * FIGSIZE[1]), sharex=True, sharey=True, layout="constrained")
    for ax, (name, p) in zip(axes, panels.items()):
        for key, color, label, height in (("sim", SIM_COLOR, "one simulated run", 0.09), ("real", REAL_COLOR, "real run", 0.03)):
            ax.plot(p[key]["t_s"] / 60.0, p[key]["eta"], color=color, linewidth=2, label=label)
            ax.plot(p[key]["maps_s"] / 60.0, np.full(len(p[key]["maps_s"]), height), color=color, marker="^", markersize=9, linestyle="none",
                    transform=ax.get_xaxis_transform(), clip_on=False, label=f"new map, {'real' if key == 'real' else 'simulated'}")
        ax.set_title(name)
        ax.set_ylabel("focus brightness η")
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low - 0.15 * (high - low), high)          # room for the triangles
    axes[-1].set_xlabel("time since the start of the run (min)")
    handles = axes[0].get_legend_handles_labels()[0]
    _large_text(fig, title, list(axes))
    fig.get_layout_engine().set(rect=(0, 0.11, 1, 0.89))       # room for the legend and the note below it
    fig.legend(handles=[handles[2], handles[3], handles[0], handles[1]], loc="lower center", bbox_to_anchor=(0.5, 0.055), ncols=4,
               fontsize=13, frameon=False)
    fig.text(0.5, 0.01, note, fontsize=12, ha="center", va="bottom")
    return _save(fig, path, dpi)


def plot_closed_runs(panels: dict[str, dict], path: str | Path, title: str, dpi: int = 150) -> Path:
    """Correlation of two photos against the time between them, the same axes in every panel (panel title -> run label -> lags_s,
    corr (k,)); a run has the same color in every panel."""
    colors = ("#4b2e83", "#009e73", "#cc79a7")         # not the blue and orange of real and simulation; clear with colour blindness
    fig, axes = plt.subplots(1, len(panels), figsize=(1.3 * FIGSIZE[0], 1.35 * FIGSIZE[1]), sharex=True, sharey=True, layout="constrained")
    for ax, (name, runs) in zip(axes, panels.items()):
        for (label, c), color in zip(runs.items(), colors):
            ax.plot(c["lags_s"] / 60.0, c["corr"], color=color, linewidth=3, label=label)
        ax.set_title(name)
        ax.set_xlabel("time between photos (min)")
    axes[0].set_ylabel("correlation")
    axes[0].set_xlim(0, None)
    axes[0].set_ylim(0, 1.03)
    axes[0].xaxis.set_major_locator(plt.MultipleLocator(5))
    _large_text(fig, title, list(axes))
    for ax in axes:
        ax.title.set_size(17)
        ax.xaxis.label.set_size(16)
        ax.yaxis.label.set_size(16)
        ax.tick_params(labelsize=15)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside lower center", ncols=1, fontsize=15, frameon=False)
    return _save(fig, path, dpi)


def plot_corr_and_temperatures(runs: dict[str, dict], pair_lag_s: float, path: str | Path, title: str, dpi: int = 150) -> Path:
    """One column per run, the same axes in a row, time in min. Top: correlation to the first photo and of photos
    pair_lag_s apart (pair_t_s, pair_corr, at the middle of the two). Middle: SLM. Bottom: box air, room probe (main) and
    built-in room sensor. runs: label -> dict of arrays over t_s."""
    fig, axes = plt.subplots(3, len(runs), figsize=(1.3 * FIGSIZE[0], 1.7 * FIGSIZE[1]), sharex=True, sharey="row",
                             layout="constrained", squeeze=False, height_ratios=(1.4, 1, 1))
    fig.suptitle(title, fontsize=13)
    for column, (label, run) in zip(axes.T, runs.items()):
        t, (ax_c, ax_s, ax_r) = run["t_s"] / 60.0, column
        ax_c.set_title(f"box {label}", fontsize=12)
        ax_c.plot(t, run["corr"], color="0.5", linewidth=1.5, label="to the first photo (as saved)")
        ax_c.plot(run["pair_t_s"] / 60.0, run["pair_corr"], color="#6a4ce2", linewidth=2,
                  label=f"photos {pair_lag_s / 60:g} min apart (at their middle)")
        ax_s.plot(t, run["slm_C"], color="#ec4647", linewidth=2, label="SLM")
        for key, name, color, style in (("box_C", "box air", "#257de0", "-"), ("room_probe_C", "room, external probe (main)", "#008a17", "-"),
                                        ("room_C", "room, sensor in the room box", "#008a17", ":")):
            ok = np.isfinite(run[key])
            ax_r.plot(t[ok], run[key][ok], color=color, linewidth=2, linestyle=style, label=name)
        ax_r.set_xlabel("time in the run (min)")
        for ax in column:
            ax.grid(alpha=GRID_ALPHA)
    axes[0, 0].set_ylim(-0.05, 1.03)
    for ax, name in zip(axes[:, 0], ("correlation", "SLM (°C)", "air (°C)")):
        ax.set_ylabel(name)
    handles = [h for ax in axes[:, 0] for h in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=11, frameon=False)
    return _save(fig, path, dpi)


def plot_neighbour_corr(runs: dict[str, tuple[np.ndarray, np.ndarray]], low: float, path: str | Path, title: str,
                        dpi: int = 150) -> Path:
    """Correlation of neighbouring photos over time, one panel per run with the same axes (label -> (t_s, corr), each
    (n,)), with the median and the count below low (dotted) in the panel title."""
    fig, axes = plt.subplots(len(runs), 1, figsize=(FIGSIZE[0], 1.5 * FIGSIZE[1]), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=13)
    for ax, (label, (t_s, corr)), color in zip(axes[:, 0], runs.items(), RUN_COLORS):
        ax.plot(t_s / 60.0, corr, color=color, linewidth=1.5, marker=".", markersize=5)
        ax.axhline(low, color="0.45", linewidth=1.0, linestyle=":")
        ax.set_title(f"box {label}: median {np.median(corr):.3f}, {np.sum(corr < low)} of {len(corr)} below {low:g}", fontsize=12)
        ax.set_ylabel("correlation")
        ax.grid(alpha=GRID_ALPHA)
    axes[-1, 0].set_xlabel("time in the run (min)")
    return _save(fig, path, dpi)


def plot_hardware_test(rows: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path, title: str,
                       names: tuple[str, str] = ("reference", "pattern")) -> Path:
    """Hardware test frames, one row per kind (e.g. "raw" (96, 96) and "intensity" (48, 48)): the two frames (names)
    on one 0..255 scale, and their difference (second - first) on a symmetric scale; one colorbar per quantity and
    row."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(FIGSIZE[0], 0.8 * FIGSIZE[1] * len(rows)), layout="constrained",
                             squeeze=False)
    fig.suptitle(title)
    for row, (kind, (blank, pattern)) in zip(axes, rows.items()):
        diff = pattern.astype(float) - blank.astype(float)
        for ax, image, name in [(row[0], blank, names[0]), (row[1], pattern, names[1])]:
            im = _show_image(ax, image, 0, 255)
            ax.set_title(f"{kind}, {name} {image.shape[1]}×{image.shape[0]}\nmean {image.mean():.1f}, max {image.max():.0f}",
                         fontsize=10)
        fig.colorbar(im, ax=row[:2], shrink=0.8, label=f"{kind} (counts)")
        span = max(float(np.abs(diff).max()), 1.0)
        im = row[2].imshow(diff, cmap="RdBu_r", vmin=-span, vmax=span)
        row[2].set_xticks([])
        row[2].set_yticks([])
        row[2].set_title(f"{kind}, {names[1]} - {names[0]}\nmean |diff| {np.abs(diff).mean():.1f}", fontsize=10)
        fig.colorbar(im, ax=row[2], shrink=0.8, label="difference (counts)")
    return _save(fig, path)


if __name__ == "__main__":
    import tempfile

    from box_simulation import thermostat
    from optics_simulation import ggs, lab, metrics

    N = M = 64
    shape = (8, 8)

    fake = lab.FakeLab(N=N, M=M, seed=10)
    E_in = fake.patterns(8 * N)
    X_est, info = ggs.recover(E_in, lab.amplitude(fake.measure(E_in)), np.random.default_rng(1))
    I_random = fake.measure(fake.patterns(1))[0]
    I_focus = fake.measure(metrics.focus_pattern(X_est, 27))[0]
    res = metrics.focus_test(fake, X_est)

    # Demo time series: drift a little at every step; the old X_est stays fixed.
    t = np.linspace(0, 5, 21)
    E_test = lab.make_slm_patterns(100, N, np.random.default_rng(5))
    drift_rng = np.random.default_rng(7)
    correlations = {}
    for label, a in [("no temperature control", 0.15), ("with temperature control", 0.02)]:
        X = fake.X_true
        r = []
        for step in range(len(t)):
            if step > 0:
                X = lab.drift_step(X, a, drift_rng)
            r.append(metrics.prediction_correlation(E_test, X_est, lab.measure(E_test, X)))
        correlations[label] = np.array(r)

    hold = thermostat.simulate(60, control=True, T_start=TARGET_C, target=TARGET_C, seed=0, warmup_s=60)
    off = thermostat.simulate(60, control=False, T_start=TARGET_C, seed=0)
    step = thermostat.simulate(60, control=True, T_start=TARGET_C + 1.0, target=TARGET_C, seed=1)
    colors = {"no temperature control": "red", "with temperature control": "blue"}

    # Test plots go into a temporary folder that is deleted at the end.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        paths = [
            plot_ggs_convergence(info["history"], out / "ggs_convergence.png"),
            plot_focus(I_random, I_focus, shape, 27, out / "focus.png"),
            plot_enhancement(res["eta"], res["eta_theory"], N, out / "enhancement.png"),
            plot_focus_grid({"case A": (I_focus, I_random), "case B": (I_focus, I_focus)},
                            {"case A": (50.0, 1.0), "case B": (50.0, 50.0)}, shape, 27, out / "focus_grid.png"),
            plot_box_deviation({"step": (step["t_s"], step["T_true"], step["target"]),
                                "hold": (hold["t_s"], hold["T_true"], hold["target"])}, out / "box_step_deviation.png",
                               "Step deviation"),
            plot_kalman_error(hold["t_s"], hold["T_true"], hold["T_raw"], hold["T_filtered"], out / "kalman_error.png"),
            plot_scenario(hold["t_s"], hold["T_true"], hold["T_filtered"], hold["target"], np.full_like(hold["t_s"], 22.0),
                          [(30.0, "event")], out / "scenario.png", (19.5, 24.5), "Scenario (seed 0)", broken=(20.0, 40.0),
                          messages=[(25.0, "box unstable"), (45.0, "box stable again")]),
            plot_cooler_power(hold["t_s"], hold["duty"] / 10.23, hold["duty"] / 10.23, [(30.0, "event")], (20.0, 40.0),
                              out / "cooler_power.png"),
            plot_policy_comparison({"a": (t * 60, correlations["no temperature control"] * 50, t > 2),
                                    "b": (t * 60, correlations["with temperature control"] * 50, t < 0)},
                                   [(60.0, "event")], out / "policy_comparison.png"),
            plot_real_box_test(hold["t_s"], hold["T_filtered"], np.where(hold["t_s"] < 30, TARGET_C, TARGET_C + 0.5),
                               [("room (probe)", np.full_like(hold["t_s"], 22.0)), ("room (internal)", np.full_like(hold["t_s"], np.nan))],
                               hold["duty"] / 10.23, out / "real_box_test.png"),
            plot_fit_overview(hold["t_s"] / 60, hold["T_raw"], hold["T_true"], hold["duty"] / 10.23, hold["duty"] / 10.23,
                              [(0.0, 2.0, "rest"), (2.0, 4.0, "hold")], out / "fit_overview.png", "Fit"),
            plot_fit_error(hold["t_s"] / 60, {"a": hold["T_raw"] - hold["T_true"]}, [(2.0, 4.0, "hold")],
                           out / "fit_error.png", "Fit error"),
            plot_hold_swing(hold["t_s"] / 60, hold["T_raw"], step["t_s"] / 60, step["T_true"], TARGET_C,
                            out / "hold_swing.png", "Hold swing"),
            plot_temperature_and_duty({"a": (hold["t_s"] / 60, hold["T_true"], hold["duty"] / 10.23),
                                       "b": (step["t_s"] / 60, step["T_true"], step["duty"] / 10.23)},
                                      (hold["t_s"] / 60, hold["target"]), out / "temperature_and_duty.png", "T and duty"),
            plot_policy_comparison({"a": (t * 60, correlations["no temperature control"] * 50, t > 2),
                                    "b": (t * 60, correlations["no temperature control"] * 50, t > 2)},
                                   [(60.0, "event")], out / "policy_identical.png"),
            plot_score_map(np.array([100.0, 200.0, 400.0]), np.array([0.1, 1.0]),
                           np.array([[0.1, 0.05, 0.02], [0.2, 0.1, 0.01]]), (300.0, 0.5), "point",
                           out / "score_map.png", "Score map"),
            plot_correlation_panels(t, {"no drift": correlations, "drift": {k: v / 2 for k, v in correlations.items()}},
                                    out / "correlation_panels.png", "Correlation panels", colors=colors),
            plot_operator_panels(["a", "b"], [("mean η", ".1f", {"PID 1": {"x": (np.array([40.0, 50.0]), np.array([2.0, 3.0]))},
                                                                 "PID 2": {"x": (np.array([45.0, 52.0]), np.array([1.0, 2.0]))}}),
                                              ("lab time (s)", ".0f", {"PID 1": {"x": (np.array([400.0, 900.0]), np.array([20.0, 30.0]))},
                                                                       "PID 2": {"x": (np.array([450.0, 520.0]), np.array([10.0, 20.0]))}})],
                                 out / "operator_panels.png", "Operators (error bars: standard error)"),
            plot_kalman_summary({"PID a": {"Kalman": (hold["t_s"], hold["T_true"], hold["target"], hold["duty"] / 10.23),
                                           "raw": (off["t_s"], off["T_true"], off["target"], off["duty"] / 10.23)},
                                 "PID b": {"Kalman": (hold["t_s"], hold["T_true"], hold["target"], hold["duty"] / 10.23)}},
                                {"PID a": (10.0, 40.0), "PID b": (5.0, 30.0)}, out / "kalman_summary.png",
                                "Kalman filter: same temperature, much calmer cooler"),
            plot_agent_run({"t_s": np.arange(10.0) * 30, "eta": np.linspace(40, 20, 10), "slm_C": np.full(10, 27.0),
                            "box_C": np.full(10, 22.4), "room_C": np.full(10, 20.6)}, np.array([0.0, 150]),
                           (np.array([60.0, 120, 180]), np.array([0.8, 0.6, 0.85])), out / "agent_run.png", "Agent run"),
            plot_focus_test({"grid": np.array([4.0, 4, 8]), "N": np.array([16.0, 16, 64]), "L_ratio": np.array([8.0, 16, 8]),
                             "phase_scale": np.array([1.0, 1.0, 1.0]), "check": np.array([0.8, 0.85, 0.84]),
                             "check_again": np.array([0.79, 0.84, 0.82]), "point": np.array([0.0, 0, 0]),
                             "eta": np.array([10.0, 11, 40]), "eta_clipped": np.array([4.4, 4.4, 5.0])},
                            out / "focus_test.png", "Focus test"),
            plot_map_quality({4: {"N": 16, "check_0.5": 0.7, "check_0.75": 0.8, "check_const": 0.82, "check_meas": 0.81,
                                  "scale_checks": np.linspace(0.7, 0.8, 3), "eta_pred": np.linspace(5, 12, 64),
                                  "eta_pred_const": np.linspace(4, 10, 64), "eta_meas": 4.4, "eta_theory": 12.8,
                                  "mean_I": np.linspace(5, 100, 64), "per_output": np.linspace(0.5, 0.9, 64),
                                  "eta_saturation": 4.4}},
                             np.array([0.9, 1.0, 1.1]), 27, out / "map_quality.png", "Map quality"),
            plot_drift_runs({"a": {"t_s": np.arange(5.0) * 10, "corr": np.linspace(1, 0.9, 5), "slm_C": np.full(5, 27.0)},
                             "b": {"t_s": np.arange(5.0) * 10, "corr": np.linspace(1, 0.95, 5), "slm_C": np.full(5, 27.2),
                                   "box_C": np.full(5, 22.0), "room_C": np.full(5, 20.6)}},
                            out / "drift_runs.png", "Drift runs"),
            plot_real_runs_eta({"a": {"t_s": np.arange(5.0) * 30, "eta": np.linspace(40, 30, 5), "eta_rel": np.linspace(1, 0.75, 5),
                                      "map_t_s": np.array([0.0, 90.0])}}, out / "real_runs_eta.png", "Real runs"),
            plot_map_lifetime({"a": {"slm_rate": np.array([0.05, 0.02]), "decay": np.array([-2.0, -0.5]),
                                     "t_0.9": np.array([3.0, np.nan]), "t_0.9_bound": np.array([5.0, 10.0]),
                                     "t_0.8": np.array([np.nan, np.nan]), "t_0.8_bound": np.array([5.0, 10.0])}},
                              [0.9, 0.8], out / "map_lifetime.png", "Map lifetime"),
            plot_drift_vs_temperature({"t_s": np.arange(5.0) * 60, "corr": np.linspace(1, 0, 5), "slm_C": np.linspace(24, 25, 5),
                                       "box_C": np.array([21.5, np.nan, 21.6, 21.7, 21.8])},
                                      out / "drift_vs_slm.png", "Drift vs SLM"),
            plot_lagged_correlation(np.arange(-2.0, 3.0) * 60, {"SLM": np.linspace(-0.5, 0.2, 5)}, out / "lags.png", "Lags"),
            plot_drift_real_vs_sim({"run": (np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 3))}, 180.0,
                                   np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 3) + np.array([[0.0], [0.05]]),
                                   np.exp(-np.arange(5.0) / 3)[None, :], 2.0, out / "drift_real_vs_sim.png", "Real vs sim"),
            plot_warm_real_vs_sim({"run": [(np.arange(1.0, 5.0) * 30, np.exp(-np.arange(1.0, 5.0) / 60))]}, 1800.0,
                                  {"age_s": np.arange(1.0, 5.0) * 30, "median": np.linspace(1, 0.9, 4),
                                   "p10": np.linspace(0.95, 0.8, 4), "p90": np.ones(4)},
                                  (np.arange(5.0) * 30, np.linspace(40, 35, 5), np.array([60.0])),
                                  (np.arange(5.0) * 30, np.linspace(41, 34, 5), np.array([90.0])), 35.0,
                                  out / "warm_real_vs_sim.png", "Warm real vs sim"),
            plot_drift_warm_real_vs_sim((np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 3)), 180.0,
                                        (np.arange(3.0) * 60, np.exp(-np.arange(3.0) / 5)),
                                        {"closed": (np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 8)[None, :] + np.array([[0.0], [0.02]]))},
                                        2.0, out / "drift_warm_real_vs_sim.png", "Warm drift real vs sim"),
            plot_eta_runs((np.arange(5.0) * 30, np.linspace(40, 35, 5), np.array([60.0])),
                          {"closed": {"t_s": np.arange(5.0) * 30, "median": np.linspace(41, 36, 5),
                                      "p10": np.linspace(38, 33, 5), "p90": np.linspace(44, 39, 5),
                                      "singles": [(0, np.arange(5.0) * 30, np.linspace(42, 35, 5), np.array([90.0]))]}},
                          35.0, out / "eta_runs.png", "Eta runs"),
            plot_drift_vs_slm_warming({"0-15 min": (np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 3))},
                                      (np.arange(1.0, 5.0) * 60, np.exp(-np.arange(1.0, 5.0) / 20)), 1200.0,
                                      ("0-15 min", np.arange(5.0) * 60, np.exp(-np.arange(5.0) / 3)),
                                      out / "drift_vs_slm_warming.png", "Drift vs SLM warming"),
            plot_drift_run({"t_s": np.arange(5.0) * 60, "corr": np.linspace(1, -0.1, 5), "slm_C": np.linspace(24, 25, 5),
                            "box_C": np.full(5, 21.5), "room_C": np.array([20.5, np.nan, 20.5, 20.6, 20.6])},
                           {0.5: 2.0, 0.1: None}, out / "drift_run.png", "Drift run"),
            plot_lag_curves({"a": {k: {"lags_s": np.arange(5.0) * 300, "corr": np.linspace(1, 0.5, 5), "low": np.linspace(1, 0.4, 5),
                                       "high": np.linspace(1, 0.6, 5)} for k in ("whole", "late")}}, [0.8, 0.5], 900, out / "lag_curves.png", "Lag"),
            plot_corr_and_temperatures({"a": {"t_s": np.arange(5.0) * 60, "corr": np.linspace(1, 0, 5), "slm_C": np.full(5, 28.0),
                                              "box_C": np.array([22.0, np.nan, 22, 22, 22]), "room_C": np.full(5, 24.0),
                                              "room_probe_C": np.full(5, 21.5), "pair_t_s": np.arange(3.0) * 60, "pair_corr": np.full(3, 0.8)}},
                                       120, out / "corr_temps.png", "Temperatures"),
            plot_neighbour_corr({"a": (np.arange(5.0) * 10, np.linspace(1, 0.8, 5))}, 0.9, out / "neighbours.png", "Neighbours"),
            plot_hardware_test({"raw": (np.full((96, 96), 20.0), np.random.default_rng(0).uniform(0, 255, (96, 96))),
                                "intensity": (np.full((48, 48), 20.0), np.random.default_rng(1).uniform(0, 255, (48, 48)))},
                               out / "hardware_test.png", "Hardware test"),
        ]
        for p in paths:
            assert p.exists() and p.stat().st_size > 0, f"{p.name} is missing or empty"
            print(f"ok: {p.name}")
    print("plots.py self-test passed")
