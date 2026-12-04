"""Regenerate the figures and tables of the worked examples from real runs.

Runs the configurations in ``configs/`` with hodge-cli through hodge-flow,
then writes the figures and Markdown tables the examples page includes into
``figures/``. Field plots need declib.post (DecLib's ``python/`` folder) and,
for the 3D example, pyvista.

.. code-block:: console

   python docs/examples/make_figures.py --cli build/hodge-cli \\
       --declib-python ../DecLib/python -j 4

The runs go to ``docs/_build/examples`` (``--work``); a second call reuses
the runs that are up to date.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))

EXAMPLES = ["source-2d", "eigen-2d", "eigen-3d"]
MODES = {"eigen-2d": 9, "eigen-3d": 6}


def _fmt(v: float, rate: bool = False) -> str:
    import math

    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.2f}" if rate else f"{v:.2e}"


def source_table(r) -> str:
    """Errors and observed rates per level of a source run, as Markdown."""
    from hodge_flow import results as res

    t = r.table
    cols = [("error_l2", "‖e‖ (L²)"), ("error_max", "‖e‖ (max)"), ("error_l2_d", "‖de‖ (L²)"),
            ("error_l2_delta", "‖δe‖ (L²)"), ("field_error_l2", "field (L²)")]
    cols = [(k, lab) for k, lab in cols if k in t]
    head = "| cells | h | " + " | ".join(f"{lab} | rate" for _, lab in cols) + " |"
    lines = [head, "|" + "---|" * (2 + 2 * len(cols))]
    rates = {k: res.rates(t["h"], t[k]) for k, _ in cols}
    for j in range(r.levels):
        cells = "×".join(str(int(c)) for c in t["cells"][j])
        row = [cells, f"{t['h'][j]:.4f}"]
        for k, _ in cols:
            row += [_fmt(float(t[k][j])), _fmt(float(rates[k][j - 1]), True) if j else ""]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def eigen_table(r, modes: int = 12) -> str:
    """Exact and computed eigenvalues at the finest level, with the observed rate per mode, as Markdown."""
    import numpy as np

    from hodge_flow import results as res

    t = r.table
    exact, computed = t["exact"], t["computed"]
    rel = res.eigenvalue_errors(r)
    lines = ["| mode | exact λ | computed λ (finest) | relative error | rate |", "|---|---|---|---|---|"]
    for i in range(min(modes, exact.shape[1])):
        rate = res.rates(t["h"], rel[:, i])[-1] if r.levels > 1 and exact[-1, i] > 0 else float("nan")
        err = "" if exact[-1, i] == 0 else _fmt(float(rel[-1, i]))
        lam = "0" if abs(computed[-1, i]) < 1e-9 else f"{computed[-1, i]:.6f}"
        lines.append(f"| {i} | {exact[-1, i]:.6f} | {lam} | {err} | {_fmt(float(rate), True)} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    """Run the examples and write ``figures/``."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cli", default=None, help="hodge-cli (default: $HODGE_CLI or PATH)")
    p.add_argument("--declib-python", default=None, help="DecLib's python/ folder, for declib.post")
    p.add_argument("--work", default=str(HERE.parent / "_build" / "examples"), help="folder for the runs")
    p.add_argument("-j", "--jobs", type=int, default=2)
    args = p.parse_args(argv)
    if args.declib_python:
        sys.path.insert(0, str(Path(args.declib_python).resolve()))

    import matplotlib

    matplotlib.use("Agg")
    from hodge_flow import config as cfg
    from hodge_flow import fields, plot, results, run, sweep

    if not fields.available():
        print(fields.INSTALL_HINT, file=sys.stderr)
        return 1
    work = Path(args.work)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    cli = str(Path(run.find_cli(args.cli)).resolve())

    configs = [cfg.load(HERE / "configs" / f"{name}.yaml") for name in EXAMPLES]
    sweep_runs = sweep.expand(sweep.load(HERE / "configs" / "sweep-1d.yaml")).configs
    done = run.run_many(configs, work / "examples", jobs=args.jobs, cli=cli)
    done += run.run_many(sweep_runs, work / "sweep-1d", jobs=args.jobs, cli=cli)
    failed = [r for r in done if r.status not in ("ok", "skipped")]
    if failed:
        for r in failed:
            print(f"failed: {r.directory / 'log.txt'}", file=sys.stderr)
        return 1

    import matplotlib.pyplot as plt

    for r in results.collect(work / "examples"):
        name = r.name.rsplit("-", 1)[0]
        if r.results.problem == "source":
            figs = {"convergence": plot.plot_convergence(r.results)}
            (out / f"{name}-table.md").write_text(source_table(r.results))
        else:
            figs = {"spectrum": plot.plot_spectrum(r.results)}
            (out / f"{name}-table.md").write_text(eigen_table(r.results))
        for kind, fig in figs.items():
            fig.savefig(out / f"{name}-{kind}.png", dpi=110)
            plt.close(fig)
        for path in fields.plot_fields(r, work / "fields", modes=MODES.get(name, 6), dpi=110):
            shutil.copy(path, out / f"{name}-{path.stem.rsplit('-', 1)[1]}.png")

    runs = results.collect(work / "sweep-1d")
    fig = plot.plot_rates(runs)
    fig.savefig(out / "sweep-1d-rates.png", dpi=110)
    plt.close(fig)
    results.write_summary(runs, work / "sweep-1d")
    print(f"wrote {len(list(out.iterdir()))} files to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
