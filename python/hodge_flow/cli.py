"""The ``hodge-flow`` command line.

::

    hodge-flow template                     # commented configuration template
    hodge-flow schema [--rst]               # the JSON Schema (or the docs reference table)
    hodge-flow validate CONFIG...           # schema and semantic checks
    hodge-flow options CONFIG               # the PETSc options hodge-cli gets
    hodge-flow generate SWEEP -o DIR        # one configuration per valid combination
    hodge-flow run CONFIG|DIR... -r RESULTS [--jobs N] [--mpi N] [--dry-run] [--force]
    hodge-flow collect RESULTS [--plots] [--fields]   # summary.json, summary.md and figures
    hodge-flow plot RUN... [-o DIR] [--level J] [--modes N]   # field plots (declib.post)
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from . import __version__
from . import config as cfg


def _config_paths(items: list[str]) -> list[Path]:
    out = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix in (".yaml", ".yml", ".json"))
        else:
            out.append(p)
    return out


def _load_valid(paths: list[Path]) -> list[dict]:
    configs, bad = [], 0
    for p in paths:
        try:
            configs.append(cfg.validate(cfg.load(p), str(p)))
        except cfg.ConfigError as e:
            bad += 1
            print(f"invalid: {e.source}", file=sys.stderr)
            for msg in e.errors:
                print(f"  - {msg}", file=sys.stderr)
    if bad:
        raise SystemExit(2)
    return configs


def cmd_template(args) -> int:
    """``hodge-flow template``: print the commented configuration template."""
    sys.stdout.write(cfg.template())
    return 0


def cmd_schema(args) -> int:
    """``hodge-flow schema``: print the JSON Schema, or with ``--rst`` its reference table."""
    sys.stdout.write(cfg.reference_rst() if args.rst else json.dumps(cfg.schema(), indent=2) + "\n")
    return 0


def cmd_validate(args) -> int:
    """``hodge-flow validate``: check configuration files; 1 if any is invalid."""
    bad = 0
    for p in _config_paths(args.configs):
        try:
            found = cfg.errors(cfg.load(p))
        except cfg.ConfigError as e:
            found = e.errors
        except Exception as e:  # unreadable YAML
            found = [str(e)]
        if found:
            bad += 1
            print(f"invalid: {p}")
            for msg in found:
                print(f"  - {msg}")
        elif not args.quiet:
            print(f"ok:      {p}")
    return 1 if bad else 0


def cmd_options(args) -> int:
    """``hodge-flow options``: print the PETSc options a configuration becomes."""
    (c,) = _load_valid([Path(args.config)])
    print("\n".join(cfg.to_options(c)))
    return 0


def cmd_generate(args) -> int:
    """``hodge-flow generate``: expand a sweep into configuration files."""
    from . import sweep

    exp = sweep.expand(sweep.load(args.sweep))
    if args.dry_run:
        for c in exp.configs:
            print(cfg.stem(c))
    else:
        paths = sweep.write(exp, args.output)
        print(f"wrote {len(paths)} configurations to {args.output}")
    if exp.excluded:
        print(f"excluded by rules: {exp.excluded}")
    if exp.dropped:
        print(f"dropped as invalid: {len(exp.dropped)}")
        if args.verbose:
            for c, problems in exp.dropped:
                print(f"  - {json.dumps(c, sort_keys=True)}: {problems[0]}")
    return 0


def cmd_run(args) -> int:
    """``hodge-flow run``: run configurations with hodge-cli; 1 if any run failed."""
    from . import run

    configs = _load_valid(_config_paths(args.configs))
    cli = args.cli if args.dry_run and args.cli else None
    if not args.dry_run or cli is None:
        try:
            cli = run.find_cli(args.cli)
        except FileNotFoundError as e:
            if not args.dry_run:
                print(f"hodge-flow: {e}", file=sys.stderr)
                return 2
            cli = args.cli or "hodge-cli"
    flags = shlex.split(args.mpiexec_flags) if args.mpiexec_flags else []
    if args.dry_run:
        for c in configs:
            argv = run.command(c, cli, args.mpi, args.mpiexec, flags)
            print(f"{cfg.stem(c)}: (cd {Path(args.results) / cfg.stem(c)} && {shlex.join(argv)})")
        return 0
    out = run.run_many(configs, args.results, jobs=args.jobs, cli=cli, ranks=args.mpi, force=args.force,
                       mpiexec=args.mpiexec, mpiexec_flags=flags, timeout=args.timeout)
    failed = [r for r in out if r.status == "failed"]
    counts = {s: sum(r.status == s for r in out) for s in ("ok", "skipped", "failed")}
    print(f"{counts['ok']} ran, {counts['skipped']} up to date, {counts['failed']} failed")
    for r in failed:
        print(f"  failed: {r.directory / 'log.txt'}")
    return 1 if failed else 0


def cmd_collect(args) -> int:
    """``hodge-flow collect``: summary tables, and optionally table and field plots, of a results folder."""
    from . import results

    if args.fields and not _need_post():
        return 1
    runs = results.collect(args.results, field_errors=not args.no_field_errors)
    if not runs:
        print(f"no runs under {args.results}", file=sys.stderr)
        return 1
    out = Path(args.output) if args.output else Path(args.results)
    jpath, mpath = results.write_summary(runs, out)
    print(f"{len(runs)} runs: wrote {jpath} and {mpath}")
    if args.plots:
        from . import plot

        written = plot.save_all(runs, out / "plots", fmt=args.format)
        print(f"wrote {len(written)} figures to {out / 'plots'}")
    if args.fields:
        n = _field_plots(runs, out / "plots" / "fields", None, args.modes, args.format)
        print(f"wrote {n} field figures to {out / 'plots' / 'fields'}")
    if args.print:
        sys.stdout.write(mpath.read_text())
    bad = [r for r in runs if r.results is None]
    return 1 if bad and args.strict else 0


def _need_post() -> bool:
    from . import fields

    if fields.available():
        return True
    print(f"hodge-flow: {fields.INSTALL_HINT}", file=sys.stderr)
    return False


def _field_plots(runs, directory: Path, level, modes: int, fmt: str) -> int:
    import warnings

    from . import fields

    count = 0
    for run in runs:
        if run.results is None:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                count += len(fields.plot_fields(run, directory, level=level, modes=modes, fmt=fmt))
            except (OSError, KeyError, ValueError, TypeError) as e:
                print(f"  {run.name}: no field plots ({e})", file=sys.stderr)
        for w in caught:
            print(f"  {w.message}", file=sys.stderr)
    return count


def cmd_plot(args) -> int:
    """``hodge-flow plot``: field plots of run folders through declib.post."""
    from . import results

    if not _need_post():
        return 1
    runs = [results.load_run(p, field_errors=False) for p in args.runs]
    missing = [r.name for r in runs if r.results is None]
    for name in missing:
        print(f"  {name}: no readable results.h5", file=sys.stderr)
    out = Path(args.output)
    n = _field_plots(runs, out, args.level, args.modes, args.format)
    print(f"wrote {n} field figures to {out}")
    return 1 if missing or n == 0 else 0


def parser() -> argparse.ArgumentParser:
    """The argument parser of the ``hodge-flow`` command."""
    p = argparse.ArgumentParser(prog="hodge-flow", description="Configurations, sweeps and batch runs for "
                                "HodgeLaplacianDEC's hodge-cli.")
    p.add_argument("--version", action="version", version=f"hodge-flow {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("template", help="print a commented configuration template")
    s.set_defaults(func=cmd_template)

    s = sub.add_parser("schema", help="print the configuration JSON Schema")
    s.add_argument("--rst", action="store_true", help="print the reference table (reStructuredText) instead")
    s.set_defaults(func=cmd_schema)

    s = sub.add_parser("validate", help="check configuration files")
    s.add_argument("configs", nargs="+", help="files, or folders of .yaml/.json files")
    s.add_argument("-q", "--quiet", action="store_true", help="report only invalid files")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("options", help="print the PETSc options for a configuration")
    s.add_argument("config")
    s.set_defaults(func=cmd_options)

    s = sub.add_parser("generate", help="expand a sweep into configuration files")
    s.add_argument("sweep")
    s.add_argument("-o", "--output", default="configs", help="folder for the configurations (default: configs)")
    s.add_argument("-n", "--dry-run", action="store_true", help="list the runs without writing them")
    s.add_argument("-v", "--verbose", action="store_true", help="say why each dropped combination is invalid")
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("run", help="run configurations with hodge-cli")
    s.add_argument("configs", nargs="+", help="files, or folders of .yaml/.json files")
    s.add_argument("-r", "--results", default="results", help="results folder (default: results)")
    s.add_argument("-j", "--jobs", type=int, default=1, help="runs at a time (default 1)")
    s.add_argument("--mpi", type=int, default=None, help="MPI ranks per run (default: the configuration's ranks)")
    s.add_argument("--cli", default=None, help="hodge-cli executable (default: $HODGE_CLI or hodge-cli on PATH)")
    s.add_argument("--mpiexec", default="mpiexec", help="MPI launcher (default mpiexec)")
    s.add_argument("--mpiexec-flags", default="", help='extra launcher flags, e.g. "--oversubscribe"')
    s.add_argument("--timeout", type=float, default=None, help="seconds before a run is stopped")
    s.add_argument("-f", "--force", action="store_true", help="rerun runs that are up to date")
    s.add_argument("-n", "--dry-run", action="store_true", help="print the commands only")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("collect", help="summarize a results folder")
    s.add_argument("results")
    s.add_argument("-o", "--output", default=None, help="where to write the summary (default: the results folder)")
    s.add_argument("--plots", action="store_true", help="also write convergence and spectrum figures")
    s.add_argument("--fields", action="store_true",
                   help="also write field plots at the finest level (needs declib.post; pyvista in 3D)")
    s.add_argument("--modes", type=int, default=6, help="eigenforms per field plot (default 6)")
    s.add_argument("--no-field-errors", action="store_true",
                   help="skip the reconstructed-field errors (computed with declib.post when available)")
    s.add_argument("--format", default="png", help="figure format (default png)")
    s.add_argument("-p", "--print", action="store_true", help="print the Markdown summary")
    s.add_argument("--strict", action="store_true", help="exit 1 if a run has no readable results")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("plot", help="field plots of run folders (declib.post)")
    s.add_argument("runs", nargs="+", help="run folders (each holding results.h5)")
    s.add_argument("-o", "--output", default="fields", help="folder for the figures (default: fields)")
    s.add_argument("--level", type=int, default=None, help="refinement level (default: the finest; -1 counts back)")
    s.add_argument("--modes", type=int, default=6, help="eigenforms per plot (default 6)")
    s.add_argument("--format", default="png", help="figure format for 1D and 2D (default png; 3D is always png)")
    s.set_defaults(func=cmd_plot)
    return p


def main(argv: list[str] | None = None) -> int:
    """Run ``hodge-flow`` with ``argv`` (default: the command line) and return its exit code."""
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except cfg.ConfigError as e:
        print(f"hodge-flow: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
