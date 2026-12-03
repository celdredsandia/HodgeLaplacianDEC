"""Sphinx configuration for the HodgeLaplacianDEC documentation.

Step 1 builds the user guide and the theory document. The C++ API
(Doxygen + Breathe, as in DecLib) is added in step 2.
"""

from __future__ import annotations

project = "HodgeLaplacianDEC"
author = "HodgeLaplacianDEC developers"
copyright = "2026, HodgeLaplacianDEC developers"
release = "0.1.0"
version = "0.1"

extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
myst_enable_extensions = ["dollarmath", "amsmath"]
nitpicky = True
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
