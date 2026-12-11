"""Sphinx configuration for the HodgeLaplacianDEC documentation.

Builds the user guide, the theory document and the C++ API reference. The
API is extracted by Doxygen (``Doxyfile``) into XML and rendered by Breathe.
Set ``HODGE_SKIP_DOXYGEN=1`` to reuse XML from an earlier run.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

project = "HodgeLaplacianDEC"
author = "HodgeLaplacianDEC developers"
copyright = "2026, HodgeLaplacianDEC developers"
release = "0.1.0"
version = "0.1"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "breathe",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
# Plans live in ../plans/, outside this source directory, so Sphinx never
# reads them. Keep it that way: do not include or symlink them into docs/.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "examples/figures/*.md"]
myst_enable_extensions = ["dollarmath", "amsmath"]
nitpicky = True
# Breathe does not emit namespace targets for qualified names, and PETSc, MPI,
# DecLib and the standard library have no C++ Sphinx inventory to link to.
nitpick_ignore = [
    ("cpp:identifier", "hodge"),
    ("cpp:identifier", "std"),
    ("cpp:identifier", "declib"),
]
nitpick_ignore_regex = [
    ("cpp:identifier", r"(Vec|Mat|IS|KSP|KSPConvergedReason|MPI_Comm|Petsc[A-Za-z]+)"),
    ("cpp:identifier", r"(std|declib)::.*"),
    # DecLib types re-exported into namespace hodge by using-declarations.
    ("cpp:identifier", r"(Real|Scalar|Complex|Orientation|GridMapping)(::.*)?"),
    # Standard-library and third-party Python types in hodge_flow signatures.
    ("py:class", r"(numpy|pathlib|argparse|collections\.abc)\..*"),
    ("py:func", r"declib\.post\..*"),
]
# Each doxygenfile directive re-declares namespace hodge.
suppress_warnings = ["duplicate_declaration.cpp"]
todo_include_todos = True

html_theme = "furo"
html_title = "HodgeLaplacianDEC"
html_static_path = ["_static"]

mathjax3_config = {
    "tex": {
        "macros": {
            "tr": r"\operatorname{tr}",
            "R": r"\mathbb{R}",
        }
    }
}

# -- Doxygen and Breathe -------------------------------------------------------

DOCS_DIR = Path(__file__).resolve().parent
DOXYGEN_XML = DOCS_DIR / "_build" / "doxygen" / "xml"

def _run_doxygen(extra: str = "") -> None:
    try:
        subprocess.run(["doxygen", "-"], cwd=DOCS_DIR, check=True,
                       input=(DOCS_DIR / "Doxyfile").read_text() + extra, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("doxygen not found on PATH; it is required to build the API docs") from exc


if os.environ.get("HODGE_SKIP_DOXYGEN") != "1":
    (DOCS_DIR / "_build" / "doxygen").mkdir(parents=True, exist_ok=True)
    _run_doxygen()
    # Every public C++ entity must be documented: a second pass without
    # EXTRACT_ALL reports the undocumented ones, and any report fails the build.
    _check = DOCS_DIR / "_build" / "doxygen-check"
    _check.mkdir(parents=True, exist_ok=True)
    _run_doxygen(f"\nEXTRACT_ALL = NO\nOUTPUT_DIRECTORY = {_check}\n"
                 f"WARN_LOGFILE = {_check / 'warnings.log'}\n")
    _undocumented = (_check / "warnings.log").read_text().strip()
    if _undocumented:
        raise RuntimeError("undocumented C++ API (docs/Doxyfile with EXTRACT_ALL = NO):\n" + _undocumented)

breathe_projects = {"HodgeLaplacianDEC": str(DOXYGEN_XML)}
breathe_default_project = "HodgeLaplacianDEC"
breathe_default_members = ("members",)
breathe_show_include = False

# -- hodge-flow configuration reference -------------------------------------
# Generated from the JSON Schema, the single source of truth for run
# configurations, into a file the workflow guide includes.

import sys

sys.path.insert(0, str(DOCS_DIR.parent / "python"))

# -- hodge_flow Python API (autodoc) ---------------------------------------------
# Third-party modules are imported lazily inside functions or mocked here, so
# the API pages build with Sphinx alone.
autodoc_mock_imports = ["numpy", "h5py", "yaml", "jsonschema", "matplotlib", "pyvista", "declib"]
autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_typehints = "description"
autodoc_typehints_format = "short"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
from hodge_flow import config as _hodge_flow_config  # noqa: E402

_generated = DOCS_DIR / "user-guide" / "_generated"
_generated.mkdir(exist_ok=True)
(_generated / "config-reference.rst").write_text(_hodge_flow_config.reference_rst())
(_generated / "config-template.yaml").write_text(_hodge_flow_config.template())
