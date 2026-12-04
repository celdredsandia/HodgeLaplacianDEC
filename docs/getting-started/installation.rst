Installation
============

Requirements
------------

- A C++20 compiler, CMake 3.24 or later, MPI.
- PETSc 3.22 or later with Kokkos and real scalars (as DecLib requires), with
  SLEPc for eigenproblems. DecLib's ``petsc-cache`` release (built by its
  ``petsc-cache`` workflow) includes SLEPc, MUMPS, ScaLAPACK, METIS/ParMETIS,
  hypre and HDF5; ``tools/cloud-setup.sh`` in DecLib installs it into
  ``/opt/petsc``. Results files (``-hodge_output``) need PETSc with HDF5, so
  that DecLib builds its ``CheckpointFile``; ``-DDECLIB_ENABLE_HDF5=ON``
  makes that a configure-time requirement.
- DecLib. CMake looks for it in this order: an exported CMake package, an
  installation under ``DECLIB_ROOT`` (library in ``lib/``, headers in
  ``include/declib/``), a source tree in ``DECLIB_SOURCE_DIR``, and finally a
  checkout of ``HODGE_DECLIB_GIT_TAG`` (default ``main``) fetched from GitHub.

Building
--------

.. code-block:: bash

   export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig
   export Kokkos_DIR=/opt/petsc/lib/cmake/Kokkos
   export DECLIB_ROOT=/opt/declib          # optional: an installed DecLib
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
         -DHODGE_MPIEXEC_PREFLAGS=--oversubscribe
   cmake --build build -j
   ctest --test-dir build --output-on-failure

``HODGE_WITH_SLEPC`` (``AUTO``, ``ON``, ``OFF``) controls SLEPc; ``AUTO`` uses
it when ``pkg-config`` finds it.

hodge-flow (Python)
-------------------

The workflow tool needs Python 3.10 or later; from the repository root:

.. code-block:: bash

   pip install -e ".[plot]"       # numpy, h5py, pyyaml, jsonschema, matplotlib
   pip install pyvista            # 3D field plots (headless: also OSMesa or EGL)
   export PYTHONPATH=/path/to/DecLib/python:$PYTHONPATH   # declib.post, for field plots

CTest runs its tests (``hodge_flow``) when pytest and these packages are
installed, with declib.post taken from the DecLib sources it builds against
(or ``-DHODGE_DECLIB_PYTHON_DIR``).

Documentation
-------------

.. code-block:: bash

   pip install -r docs/requirements.txt   # Doxygen must be on PATH too
   sphinx-build -W -b html docs build-docs/html

The build fails on any Sphinx warning and on any undocumented public C++
declaration (a second Doxygen pass without ``EXTRACT_ALL``). The published
copy at https://celdredsandia.github.io/HodgeLaplacianDEC/ is rebuilt from
``main`` by the ``Pages`` workflow.
