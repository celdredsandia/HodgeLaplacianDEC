"""Fields on the mesh, through DecLib's ``declib.post``.

hodge-flow reads the HodgeLaplacianDEC tables of a results file itself
(:mod:`hodge_flow.results`). The meshes and forms in the same file are DecLib
data, so they are loaded, reconstructed and plotted with ``declib.post``,
which needs only h5py and NumPy (matplotlib for 1D and 2D plots, pyvista for
3D). ``declib.post`` lives in DecLib's ``python/`` folder: put that folder on
``PYTHONPATH`` (or install DecLib's Python package) to use this module.

- :func:`field_errors`: the error of the reconstructed field, per level: the
  point values of the computed form at the cell centres
  (:func:`declib.post.proxy`, the same reconstruction as DecLib's
  ``ProxyReconstruction``) against the exact field there
  (``exact_field_<j>``), relative to the exact field.
- :func:`plot_fields`: the computed and exact solution and the error at one
  level (source problems), or a gallery of eigenforms (eigenproblems).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from . import results as res

INSTALL_HINT = ("field errors and field plots need declib.post: put DecLib's python/ folder on PYTHONPATH "
                "(or install DecLib's Python package)")


def post():
    """The ``declib.post`` module; ImportError with a hint when it is not available."""
    try:
        import declib.post as dp
    except ImportError as e:
        raise ImportError(INSTALL_HINT) from e
    return dp


def available() -> bool:
    """Whether ``declib.post`` can be imported."""
    try:
        post()
    except ImportError:
        return False
    return True


def pyvista_available() -> bool:
    """Whether pyvista (3D field plots) can be imported."""
    try:
        import pyvista  # noqa: F401
    except ImportError:
        return False
    return True


def field_kind(attrs: dict) -> str:
    """How the saved forms are read as vectors: ``one_form`` (1-forms in 2D) or ``components``."""
    if "field_kind" in attrs:
        return attrs["field_kind"]
    n, k = int(attrs["dimension"]), int(attrs["degree"])
    if attrs.get("solved_form") == "star_u":
        k = n - k
    return "one_form" if n == 2 and k == 1 else "components"


def _norm_l2(dp, f) -> float:
    return float(np.sqrt(np.sum(dp.norms(f, "l2")[-1] ** 2)))


def _norm_max(dp, f) -> float:
    return float(np.max(dp.norms(f, "max")[-1]))


def field_errors(r: res.Results) -> dict[str, np.ndarray] | None:
    """Relative errors of the reconstructed field per level, or None without the exact fields.

    Returns ``{"field_error_l2": ..., "field_error_max": ...}``, one entry per
    level. The L2 error sums over the cell centres weighted by the cell
    volumes (and over the components); the max error is the largest
    component. Both are divided by the same norm of the exact field (unless
    that is zero). Source problems only; files written before the exact
    fields were saved give None.
    """
    if r.problem != "source":
        return None
    dp = post()
    forms = dp.list_forms(r.path)
    if not all(f"exact_field_{j}" in forms for j in range(r.levels)):
        return None
    kind = field_kind(r.attrs)
    l2, mx = [], []
    for j in range(r.levels):
        x = dp.load_form(r.path, f"exact_field_{j}")
        e = dp.difference(dp.proxy(dp.load_form(r.path, f"solution_{j}"), kind), x)
        nx2, nxm = _norm_l2(dp, x), _norm_max(dp, x)
        l2.append(_norm_l2(dp, e) / (nx2 if nx2 > 0 else 1.0))
        mx.append(_norm_max(dp, e) / (nxm if nxm > 0 else 1.0))
    return {"field_error_l2": np.array(l2), "field_error_max": np.array(mx)}


def add_field_errors(run: res.Run) -> bool:
    """Add :func:`field_errors` to the run's table; False (and a warning) when they cannot be computed."""
    if run.results is None or run.results.problem != "source":
        return False
    try:
        errs = field_errors(run.results)
    except ImportError:
        return False
    except (OSError, KeyError, ValueError, TypeError) as e:
        warnings.warn(f"{run.name}: no field errors ({e})", stacklevel=2)
        return False
    if errs is None:
        return False
    run.results.table.update(errs)
    return True


# -- Plots ---------------------------------------------------------------------


def _is_vector(dim: int, degree: int) -> bool:
    return 0 < degree < dim


def _level(r: res.Results, level: int | None) -> int:
    j = r.levels - 1 if level is None else level
    if j < 0:
        j += r.levels
    if not 0 <= j < r.levels:
        raise ValueError(f"level {level} out of range (the run has {r.levels})")
    return j


def _range(dp, forms, vector: bool, kind: str):
    """Common colour limits for several forms: of the density, or of |v| for vector fields."""
    lo, hi = np.inf, -np.inf
    for f in forms:
        if vector:
            a = dp.magnitude(dp.vector_field(f, kind)).array(step=-1)
        else:
            d = dp.density(f) if f.degree > 0 else f
            a = np.concatenate([v[-1].ravel() for v in d.values.values()])
        if a.size:
            lo, hi = min(lo, float(np.nanmin(a))), max(hi, float(np.nanmax(a)))
    if not np.isfinite(lo):
        return 0.0, 1.0
    if vector:
        lo = 0.0
    scale = max(abs(lo), abs(hi), 1e-300)
    if hi - lo <= 1e-8 * scale:  # a constant field: centre it instead of colouring round-off
        return (lo - 0.5 * scale, hi + 0.5 * scale) if not vector else (0.0, 2 * hi if hi > 0 else 1.0)
    return lo, hi


def _signed(dp, f, kind: str):
    """Diverging colours around zero for a signed scalar, the magnitude colours for a vector field."""
    if _is_vector(f.dim, f.degree):
        return None, "magma"
    lo, hi = _range(dp, [f], False, kind)
    m = max(abs(lo), abs(hi))
    return (-m, m), "RdBu_r"


def _draw_2d(dp, f, ax, title: str, kind: str, limits=None, cmap: str = "viridis"):
    vmin, vmax = limits if limits else _range(dp, [f], _is_vector(f.dim, f.degree), kind)
    if _is_vector(f.dim, f.degree):
        dp.plot_vector_2d(f, kind=kind, style="magnitude", arrows=True, ax=ax, vmin=vmin, vmax=vmax, cmap=cmap)
    else:
        dp.plot_scalar_2d(f, ax=ax, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_title(title, fontsize=10)


def _draw_3d(dp, f, pl, title: str, kind: str, limits=None):
    if _is_vector(f.dim, f.degree):
        dp.plot_vector_3d(f, kind=kind, plotter=pl, clim=limits)
    else:
        dp.plot_scalar_3d(f, plotter=pl, clim=limits)
    # VTK's fonts have no Greek letters or star.
    pl.add_text(title.replace("λ", "lambda").replace("⋆", "*"), font_size=10, position="upper_edge")


def _grid(count: int, max_columns: int = 3) -> tuple[int, int]:
    cols = min(math.ceil(math.sqrt(count)), max_columns)
    return (count + cols - 1) // cols, cols


def _save_3d(dp, panels, path: Path, kind: str, shared: bool):
    """Panels of (form, title) side by side in one off-screen pyvista window."""
    import pyvista as pv

    rows, cols = _grid(len(panels))
    pl = pv.Plotter(shape=(rows, cols), off_screen=True, window_size=(420 * cols, 400 * rows))
    limits = _range(dp, [f for f, _ in panels], _is_vector(panels[0][0].dim, panels[0][0].degree), kind) \
        if shared else None
    for i, (f, title) in enumerate(panels):
        pl.subplot(i // cols, i % cols)
        _draw_3d(dp, f, pl, title, kind, limits if shared else None)
    pl.screenshot(str(path))
    pl.close()


def _source_figures(dp, r: res.Results, j: int, directory: Path, stem: str, fmt: str, dpi: int) -> list[Path]:
    from .plot import SERIES, _plt, _style

    kind = field_kind(r.attrs)
    sol = dp.load_form(r.path, f"solution_{j}")
    exact = dp.load_form(r.path, f"exact_{j}")
    err = dp.load_form(r.path, f"error_{j}")
    n = sol.dim
    cells = "x".join(str(c) for c in sol.mesh.cells)
    what = "u" if r.attrs.get("solved_form", "u") == "u" else "⋆u"
    head = f"{r.attrs.get('summary', '')}, level {j} ({cells} cells)"
    out = directory / f"{stem}-fields.{'png' if n == 3 else fmt}"
    if n == 3:
        _save_3d(dp, [(sol, f"computed {what}"), (exact, f"exact {what}")], out, kind, shared=True)
        err_path = directory / f"{stem}-error.png"
        _save_3d(dp, [(err, f"error in {what}")], err_path, kind, shared=False)
        return [out, err_path]
    plt = _plt()
    if n == 1:
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(6, 5.4), sharex=True, layout="constrained")
        dp.plot_1d(exact, ax=a0, color=SERIES[1], linewidth=2, linestyle=(0, (4, 2)), label=f"exact {what}")
        dp.plot_1d(sol, ax=a0, color=SERIES[0], linewidth=1.6, label=f"computed {what}")
        a0.legend(frameon=False)
        dp.plot_1d(err, ax=a1, color=SERIES[0], linewidth=1.6)
        a0.set_title("solution", fontsize=10)
        a1.set_title("error", fontsize=10)
        for a in (a0, a1):
            _style(a)
            a.set_xlabel("")
        a1.set_xlabel("x")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
        limits = _range(dp, [sol, exact], _is_vector(n, sol.degree), kind)
        _draw_2d(dp, sol, axes[0], f"computed {what}", kind, limits)
        _draw_2d(dp, exact, axes[1], f"exact {what}", kind, limits)
        _draw_2d(dp, err, axes[2], f"error in {what}", kind, *_signed(dp, err, kind))
    from .plot import _title

    fig.suptitle(_title(head, int(12 * fig.get_figwidth())), fontsize=10)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return [out]


def _mode_names(dp, r: res.Results, j: int) -> list[str]:
    forms = dp.list_forms(r.path)
    names = []
    i = 0
    while f"mode_{j}_{i}" in forms:
        names.append(f"mode_{j}_{i}")
        i += 1
    return names


def _eigen_figures(dp, r: res.Results, j: int, directory: Path, stem: str, fmt: str, dpi: int,
                   modes: int) -> list[Path]:
    from .plot import SERIES, _plt, _style, _title

    kind = field_kind(r.attrs)
    names = _mode_names(dp, r, j)[:modes]
    if not names:
        return []
    computed = np.asarray(r.table["computed"])[j]
    forms = [dp.load_form(r.path, nm) for nm in names]
    def lam(v: float) -> str:
        return "0" if abs(v) < 1e-10 * max(1.0, float(np.max(np.abs(computed)))) else f"{v:.4g}"

    titles = [f"mode {i}, λ = {lam(computed[i])}" if i < len(computed) else f"mode {i}" for i in range(len(forms))]
    n = forms[0].dim
    cells = "x".join(str(c) for c in forms[0].mesh.cells)
    head = f"{r.attrs.get('summary', '')}, level {j} ({cells} cells)"
    if n == 3:
        out = directory / f"{stem}-modes.png"
        _save_3d(dp, list(zip(forms, titles)), out, kind, shared=False)
        return [out]
    plt = _plt()
    out = directory / f"{stem}-modes.{fmt}"
    if n == 1:
        fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
        for i, (f, t) in enumerate(zip(forms, titles)):
            dp.plot_1d(f, ax=ax, color=SERIES[i % len(SERIES)], linewidth=1.8, label=t)
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
        _style(ax)
    else:
        rows, cols = _grid(len(forms))
        fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows), layout="constrained", squeeze=False)
        for i, (f, t) in enumerate(zip(forms, titles)):
            lim, cmap = _signed(dp, f, kind)
            _draw_2d(dp, f, axes.flat[i], t, kind, lim, cmap if lim else "viridis")
        for a in list(axes.flat)[len(forms):]:
            a.set_visible(False)
    fig.suptitle(_title(head, int(12 * fig.get_figwidth())), fontsize=10)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return [out]


def _coefficient_figures(dp, r: res.Results, j: int, directory: Path, stem: str, fmt: str, dpi: int) -> list[Path]:
    """The material coefficients of level ``j`` (``coefficient_<name>_<j>``), one panel per (component of a) name."""
    from .plot import SERIES, _plt, _style, _title

    suffix = f"_{j}"
    names = sorted(nm for nm in dp.list_forms(r.path) if nm.startswith("coefficient_") and nm.endswith(suffix))
    if not names:
        return []
    forms = [dp.load_form(r.path, nm) for nm in names]
    n = forms[0].dim
    if n == 3:  # 3D coefficient views are left to ParaView (the .xmf of the results file)
        return []
    panels = []
    for nm, f in zip(names, forms):
        label = nm[len("coefficient_"):-len(suffix)]
        rank = f.bundle_rank
        for c in range(rank):
            panels.append((f, c if rank > 1 else None, label + (f" ({'xyz'[c]}{'xyz'[c]})" if rank > 1 else "")))
    plt = _plt()
    out = directory / f"{stem}-coefficients.{fmt}"
    cells = "x".join(str(c) for c in forms[0].mesh.cells)
    head = f"{r.attrs.get('coefficients', '')}, level {j} ({cells} cells)"
    if n == 1:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
        for i, (f, c, t) in enumerate(panels):
            dp.plot_1d(f, ax=ax, component=c, color=SERIES[i % len(SERIES)], linewidth=1.8, label=t)
        ax.legend(frameon=False, fontsize=8)
        _style(ax)
    else:
        rows, cols = _grid(len(panels))
        fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows), layout="constrained", squeeze=False)
        for i, (f, c, t) in enumerate(panels):
            dp.plot_scalar_2d(f, ax=axes.flat[i], component=c, cmap="cividis")
            axes.flat[i].set_title(t, fontsize=10)
        for a in list(axes.flat)[len(panels):]:
            a.set_visible(False)
    fig.suptitle(_title(head, int(12 * fig.get_figwidth())), fontsize=10)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return [out]


def plot_fields(run: res.Run, directory: str | Path, *, level: int | None = None, modes: int = 6,
                fmt: str = "png", dpi: int = 150) -> list[Path]:
    """Field figures of one run at ``level`` (the finest by default), written into ``directory``.

    Source problems: ``<run>-fields`` (computed and exact solved form, and
    the error; 3D runs write the error to ``<run>-error.png``). Eigenproblems:
    ``<run>-modes``, the first ``modes`` eigenforms. Runs with material
    coefficients add ``<run>-coefficients`` (1D and 2D), the coefficients at
    the cell centres, one panel per diagonal-tensor entry. 3D figures are PNG
    screenshots rendered off screen by pyvista and are skipped (with a
    warning) without it.
    """
    if run.results is None:
        return []
    dp = post()
    r = run.results
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    if int(r.attrs["dimension"]) == 3 and not pyvista_available():
        warnings.warn(f"{run.name}: 3D field plots need pyvista (pip install pyvista)", stacklevel=2)
        return []
    j = _level(r, level)
    if r.problem == "source":
        out = _source_figures(dp, r, j, d, run.name, fmt, dpi)
    else:
        out = _eigen_figures(dp, r, j, d, run.name, fmt, dpi, modes)
    return out + _coefficient_figures(dp, r, j, d, run.name, fmt, dpi)
