"""hodge-flow: run configurations, sweeps, batch runs and collected results for HodgeLaplacianDEC.

The command-line tool is ``hodge-flow`` (:mod:`hodge_flow.cli`). Its parts:

- :mod:`hodge_flow.config`: the run-configuration schema, validation and
  translation to PETSc options;
- :mod:`hodge_flow.sweep`: expanding a sweep into configurations;
- :mod:`hodge_flow.run`: running configurations with ``hodge-cli``;
- :mod:`hodge_flow.results`: reading results files and collecting runs;
- :mod:`hodge_flow.plot`: convergence and spectrum plots (matplotlib).
"""

__version__ = "0.1.0"
