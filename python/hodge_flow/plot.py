"""Convergence and spectrum plots of collected results (matplotlib).

These plot the tables of a results file. Plots of the fields themselves
(solutions, errors, eigenforms on the mesh) go through ``declib.post``, in
:mod:`hodge_flow.fields`.

Every function takes an optional Axes (or Figure) to draw into, returns the
Figure, and does not show or save it; :func:`save_all` writes PNGs for a
folder of runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import results as res

# Categorical slots in fixed order (validated light palette), text inks and a
# neutral for references; levels use one hue from light to dark.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"
LEVEL_RAMP = ["#a9cdf5", "#6eaaee", "#257de0", "#1a5ca8", "#103c70", "#0a2547"]

ERROR_LABELS = {
    "error_max": r"$\|e\|_\infty$",
    "error_l2": r"$\|e\|_{L^2}$",
    "error_l2_d": r"$\|de\|_{L^2}$",
    "error_l2_delta": r"$\|\delta e\|_{L^2}$",
    "field_error_l2": r"field $\|e\|_{L^2}$",
    "field_error_max": r"field $\|e\|_\infty$",
}


def _plt():
    try:
        import matplotlib

        if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "cairo") and not _interactive():
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plots need matplotlib: pip install matplotlib") from e
    return plt


def _interactive() -> bool:
    import sys

    return hasattr(sys, "ps1") or "ipykernel" in sys.modules


def _style(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _title(text: str, width: int = 90) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(text, width)) if text else ""


def _level_color(j: int, levels: int):
    """Level j of ``levels``, from light (coarse) to dark (fine) on one hue."""
    if levels == 1:
        return LEVEL_RAMP[2]
    t = j / (levels - 1)
    return LEVEL_RAMP[round(1 + t * (len(LEVEL_RAMP) - 2))]


def _reference_slopes(ax, h, e, orders=(2, 4)):
    """Reference slopes ending a little below the finest point, labelled at their coarse end."""
    h = np.asarray(h, dtype=float)
    e = np.asarray(e, dtype=float)
    ok = np.isfinite(e) & (e > 0)
    if ok.sum() < 2:
        return
    h0, e0 = h[ok][-1], 0.5 * e[ok][-1]  # offset so the lines do not hide the data
    hs = np.array([h[ok].max(), h0])
    for i, p in enumerate(orders):
        ys = e0 * (hs / h0) ** p
        ax.plot(hs, ys, color=REFERENCE, linewidth=1.2, linestyle=(0, (4, 3)) if i == 0 else (0, (1, 2)),
                zorder=1)
        ax.annotate(f"order {p}", (hs[0], ys[0]), textcoords="offset points", xytext=(-4, -4),
                    ha="right", va="top", color=MUTED, fontsize=8)


def plot_convergence(r: res.Results, *, ax=None, errors=res.SOURCE_ERRORS + res.FIELD_ERRORS,
                     title: str | None = None):
    """Relative errors against h (log-log) for a source problem, with reference slopes 2 and 4.

    The cochain errors, and the errors of the reconstructed field (open
    markers) when the table has them (:func:`hodge_flow.fields.field_errors`).
    """
    plt = _plt()
    if r.problem != "source":
        raise ValueError("plot_convergence needs a source-problem results file")
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5.2, 4), layout="constrained")
    h = r.table["h"]
    shown = []
    for i, name in enumerate(errors):
        if name not in r.table:
            continue
        e = np.asarray(r.table[name], dtype=float)
        if not np.any(np.isfinite(e) & (e > 0)):
            continue  # an exact solved form (e = 0) has nothing to show
        rate = res.rates(h, e)
        last = f"  ({rate[-1]:.2f})" if len(rate) and np.isfinite(rate[-1]) else ""
        field = name in res.FIELD_ERRORS
        ax.loglog(h, e, color=SERIES[i], marker=MARKERS[i], markersize=6, linewidth=2,
                  linestyle=(0, (5, 2)) if field else "-", markerfacecolor="white" if field else SERIES[i],
                  markeredgewidth=1.5, label=ERROR_LABELS.get(name, name) + last, zorder=3)
        shown.append(e)
    if shown:
        _reference_slopes(ax, h, shown[0])
    ax.set_xlabel("mesh size $h$")
    ax.set_ylabel("relative error")
    ax.set_title(_title(title or r.attrs.get("summary", ""), 70), fontsize=8, loc="left")
    if shown:
        ax.legend(frameon=False, fontsize=8, title="last observed rate", title_fontsize=8)
    _style(ax)
    return fig


def _last_referenced(r: res.Results) -> int:
    """The finest level with a reference spectrum: the last, or the one before it under self-convergence."""
    exact = np.asarray(r.table["exact"])
    for j in range(r.levels - 1, -1, -1):
        if np.isfinite(exact[j]).any():
            return j
    return r.levels - 1


def plot_spectrum(r: res.Results, *, fig=None, title: str | None = None):
    """Eigenproblem: computed and exact eigenvalues per mode, and relative errors per mode and level."""
    plt = _plt()
    if r.problem != "eigen":
        raise ValueError("plot_spectrum needs an eigenproblem results file")
    if fig is None:
        fig = plt.figure(figsize=(9, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    exact, computed = r.table["exact"], r.table["computed"]
    last = _last_referenced(r)
    modes = np.arange(exact.shape[1])
    self_ref = last < r.levels - 1
    ax1.plot(modes, exact[last], linestyle="none", marker="o", markersize=9, markerfacecolor="none",
             markeredgecolor=MUTED, markeredgewidth=1.5,
             label=f"next level (h = {r.table['h'][last + 1]:.3g})" if self_ref else "exact", zorder=2)
    ax1.plot(modes, computed[last], linestyle="none", marker="o", markersize=5, color=SERIES[0],
             label=f"computed (h = {r.table['h'][last]:.3g})", zorder=3)
    ax1.set_xlabel("mode")
    ax1.set_ylabel(r"eigenvalue $\lambda$")
    ax1.legend(frameon=False, fontsize=8)
    _style(ax1)

    rel = res.eigenvalue_errors(r)
    nonzero = exact[last] > 0
    for j in range(last + 1):
        color = _level_color(j, r.levels)
        y = np.where(nonzero, rel[j], np.nan)
        ax2.semilogy(modes, y, color=color, marker="o", markersize=5, linewidth=2,
                     label=f"h = {r.table['h'][j]:.3g}")
    ax2.set_xlabel("mode")
    ax2.set_ylabel("relative difference to the next level" if self_ref else "relative eigenvalue error")
    ax2.legend(frameon=False, fontsize=8)
    _style(ax2)
    fig.suptitle(_title(title or r.attrs.get("summary", ""), 140), fontsize=8, x=0.01, ha="left", color=TEXT)
    return fig


def plot_eigen_convergence(r: res.Results, *, ax=None, title: str | None = None):
    """Eigenproblem: per eigenspace, the eigenvalue error against h (log-log), with reference slopes."""
    plt = _plt()
    if r.problem != "eigen":
        raise ValueError("plot_eigen_convergence needs an eigenproblem results file")
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5.2, 4), layout="constrained")
    last = _last_referenced(r)
    h = r.table["h"][: last + 1]
    rel = res.eigenvalue_errors(r)[: last + 1]
    exact = r.table["exact"][last]
    # One line per distinct nonzero exact eigenvalue (its copies have the same error).
    distinct = []
    for i, lam in enumerate(exact):
        if lam > 0 and not any(abs(lam - exact[j]) <= 1e-10 * lam for j in distinct):
            distinct.append(i)
    shown = distinct[: len(SERIES)]
    for n, i in enumerate(shown):
        ax.loglog(h, rel[:, i], color=SERIES[n], marker=MARKERS[n], markersize=6, linewidth=2,
                  label=rf"$\lambda = {exact[i]:.4g}$", zorder=3)
    if shown:
        _reference_slopes(ax, h, rel[:, shown[0]])
        ax.legend(frameon=False, fontsize=8, ncols=2)
    ax.set_xlabel("mesh size $h$")
    ax.set_ylabel("relative difference to the next level" if last < r.levels - 1 else "relative eigenvalue error")
    ax.set_title(_title(title or r.attrs.get("summary", ""), 70), fontsize=8, loc="left")
    _style(ax)
    return fig


def plot_rates(runs: list[res.Run], *, ax=None):
    """One dot per run: its lowest last observed rate (source) or eigenvalue rate (eigen), with a line at 2."""
    plt = _plt()
    records = [r.summary() for r in runs]
    vals, names, kinds = [], [], []
    for rec in records:
        if rec.get("problem") == "source":
            rs = [rec.get(f"rate_{e}") for e in res.SOURCE_ERRORS]
            rs = [x for x in rs if x is not None]
            if rs:
                vals.append(min(rs)), names.append(rec["name"]), kinds.append(0)
        elif rec.get("problem") == "eigen" and rec.get("min_eigenvalue_rate") is not None:
            vals.append(rec["min_eigenvalue_rate"]), names.append(rec["name"]), kinds.append(1)
    height = max(2.5, 0.22 * len(vals) + 1)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, height), layout="constrained")
    y = np.arange(len(vals))
    for kind, label in ((0, "source: lowest error rate"), (1, "eigen: lowest eigenvalue rate")):
        sel = [i for i, k in enumerate(kinds) if k == kind]
        if sel:
            ax.plot(np.array(vals)[sel], y[sel], linestyle="none", marker=MARKERS[kind], markersize=6,
                    color=SERIES[kind], label=label)
    ax.axvline(2, color=REFERENCE, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.set_yticks(y, names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("observed rate (finest two levels)")
    if vals:
        # A wide fixed window, so that rates near 2 look alike and outliers stand out.
        ax.set_xlim(min(0.5, min(vals) - 0.1), max(2.5, max(vals) + 0.1))
        ax.legend(frameon=False, fontsize=8, loc="best")
    _style(ax)
    return fig


def save_all(runs: list[res.Run], directory: str | Path, fmt: str = "png", dpi: int = 150) -> list[Path]:
    """Write one convergence or spectrum figure per run, and a rates overview, into ``directory``."""
    plt = _plt()
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    written = []
    for run in runs:
        if run.results is None:
            continue
        r = run.results
        figs = {}
        if r.problem == "source":
            figs["convergence"] = plot_convergence(r)
        else:
            figs["spectrum"] = plot_spectrum(r)
            if r.levels > 1:
                figs["convergence"] = plot_eigen_convergence(r)
        for kind, fig in figs.items():
            p = d / f"{run.name}-{kind}.{fmt}"
            fig.savefig(p, dpi=dpi)
            plt.close(fig)
            written.append(p)
    if len(runs) > 1:
        fig = plot_rates(runs)
        p = d / f"rates.{fmt}"
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        written.append(p)
    return written
