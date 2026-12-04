"""Running configurations with hodge-cli.

Each run gets its own folder ``<results>/<stem>/`` with:

- ``config.yaml``: the configuration as given;
- ``hodge.opts``: the PETSc options file hodge-cli reads;
- ``log.txt``: hodge-cli's output;
- ``results.h5`` and ``results.xmf``: the results file (unless ``output: false``);
- ``run.json``: command, exit status, timings, configuration hash, and the
  DecLib and HodgeLaplacianDEC versions recorded in the results file.

A run whose ``run.json`` says it succeeded for the same configuration hash
(and whose results file exists) is skipped, so an interrupted batch resumes
where it stopped.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from . import config as cfg

RESULTS = "results.h5"


@dataclass
class RunResult:
    """Outcome of one run."""

    name: str
    directory: Path
    status: str  # "ok", "failed", "skipped" (up to date) or "dry-run"
    returncode: int | None = None
    seconds: float | None = None


def find_cli(cli: str | None = None) -> str:
    """The hodge-cli executable: ``cli``, else ``$HODGE_CLI``, else ``hodge-cli`` on PATH."""
    candidate = cli or os.environ.get("HODGE_CLI") or "hodge-cli"
    path = shutil.which(candidate)
    if path is None:
        raise FileNotFoundError(
            f"hodge-cli not found ({candidate!r}); pass --cli, set HODGE_CLI or put it on PATH"
        )
    return path


def command(config: dict, cli: str, ranks: int | None = None, mpiexec: str = "mpiexec",
            mpiexec_flags: list[str] | None = None) -> list[str]:
    """The command line for one run, relative to its run folder."""
    c = cfg.normalize(config)
    n = ranks if ranks is not None else c["ranks"]
    argv = []
    if n > 1:
        argv += [mpiexec, "-n", str(n), *(mpiexec_flags or [])]
    argv += [cli, "-options_file", "hodge.opts", "-hodge_solve"]
    if c["output"]:
        argv += ["-hodge_output", RESULTS]
    return argv


def _versions(results: Path) -> dict:
    try:
        import h5py

        with h5py.File(results, "r") as f:
            out = {}
            for key, where in (("declib_version", f.attrs), ("hodge_version", f["hodge"].attrs),
                               ("hodge_revision", f["hodge"].attrs)):
                if key in where:
                    v = where[key]
                    out[key] = v.decode() if isinstance(v, bytes) else str(v)
            return out
    except Exception:  # a missing or partial file: the run failed anyway
        return {}


def up_to_date(directory: Path, config: dict) -> bool:
    """True if ``directory`` holds a successful run of this configuration."""
    meta = directory / "run.json"
    if not meta.exists():
        return False
    try:
        info = json.loads(meta.read_text())
    except json.JSONDecodeError:
        return False
    if info.get("status") != "ok" or info.get("config_hash") != cfg.config_hash(config):
        return False
    return not cfg.normalize(config)["output"] or (directory / RESULTS).exists()


def prepare(config: dict, directory: Path) -> None:
    """Write the configuration and its options file into ``directory``."""
    import yaml

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (directory / "hodge.opts").write_text("\n".join(cfg.to_options(config)) + "\n")


def run_one(config: dict, results_dir: str | Path, *, cli: str, ranks: int | None = None,
            force: bool = False, dry_run: bool = False, mpiexec: str = "mpiexec",
            mpiexec_flags: list[str] | None = None, timeout: float | None = None) -> RunResult:
    """Run one configuration in ``results_dir/<stem>``."""
    cfg.validate(config)
    name = cfg.stem(config)
    d = Path(results_dir) / name
    argv = command(config, cli, ranks, mpiexec, mpiexec_flags)
    if dry_run:
        return RunResult(name, d, "dry-run")
    if not force and up_to_date(d, config):
        return RunResult(name, d, "skipped")
    prepare(config, d)
    for stale in (RESULTS, "results.xmf", "run.json"):
        (d / stale).unlink(missing_ok=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    start = time.time()
    started = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    with open(d / "log.txt", "w") as log:
        log.write("$ " + shlex.join(argv) + "\n")
        log.flush()
        try:
            proc = subprocess.run(argv, cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            log.write(f"\nhodge-flow: timed out after {timeout} s\n")
            code = -1
    seconds = time.time() - start
    ok = code == 0 and (not cfg.normalize(config)["output"] or (d / RESULTS).exists())
    info = {
        "name": name,
        "status": "ok" if ok else "failed",
        "returncode": code,
        "command": argv,
        "started": started,
        "seconds": round(seconds, 3),
        "config_hash": cfg.config_hash(config),
        "host": socket.gethostname(),
        "hodge_flow_version": __version__,
        **_versions(d / RESULTS),
    }
    (d / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return RunResult(name, d, info["status"], code, seconds)


def run_many(configs: list[dict], results_dir: str | Path, *, jobs: int = 1, progress=print, **kwargs) -> list[RunResult]:
    """Run configurations, ``jobs`` at a time; returns one result per configuration, in order."""
    def one(c):
        r = run_one(c, results_dir, **kwargs)
        if progress:
            extra = f" ({r.seconds:.1f} s)" if r.seconds is not None else ""
            progress(f"{r.status:8s} {r.name}{extra}")
        return r

    if jobs <= 1:
        return [one(c) for c in configs]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, configs))
