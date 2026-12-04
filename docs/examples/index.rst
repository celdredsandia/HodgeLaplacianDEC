Worked examples
===============

Every figure and table on this page comes from real runs: the configurations
are in ``docs/examples/configs/``, and

.. code-block:: console

   python docs/examples/make_figures.py --cli build/hodge-cli --declib-python ../DecLib/python -j 4

runs them with ``hodge-flow`` and rewrites ``docs/examples/figures/`` (about a
minute on a laptop). The field plots use DecLib's ``declib.post``, the 3D ones
pyvista.

A flux with mixed boundary conditions
-------------------------------------

A twisted 1-form in 2D is a flux: its proxy is a vector field :math:`F` read
through :math:`i_F\,\mathrm{vol}`. Here it has essential conditions on the
left face, natural ones on the right, is periodic in :math:`y`, and has
nonzero data in all four boundary traces. It is solved in the mixed
formulation on four levels (``configs/source-2d.yaml``):

.. literalinclude:: configs/source-2d.yaml
   :language: yaml

.. code-block:: console

   hodge-flow run docs/examples/configs/source-2d.yaml -r results
   hodge-flow collect results --plots --fields

The twisted 1-form is hosted on the dual complex, where DecLib has no
natural-condition mechanism, so the solver works with :math:`\star u`, a
straight 1-form on the primal complex with the conditions swapped (see
:doc:`../theory/discrete`). The figures and the table are therefore about
:math:`\star u`.

.. figure:: figures/source-2d-fields.png
   :width: 100%

   The computed and exact :math:`\star u` on :math:`128^2` cells (magnitude,
   with arrows for the direction), and the error. The point values come from
   declib.post's reconstruction of the cochains at the cell centres.

.. include:: figures/source-2d-table.md
   :parser: myst_parser.sphinx_

Every error, including that of the reconstructed field (the last column,
measured at the cell centres against the exact field), converges at
order 2:

.. figure:: figures/source-2d-convergence.png
   :width: 70%

   Relative errors against :math:`h`, with the last observed rate in the
   legend. The dashed lines with open markers are the field errors.

Eigenforms and a harmonic form
------------------------------

Straight 1-forms in the unit square with essential conditions in :math:`x`
and natural ones in :math:`y` have one harmonic form, :math:`dy`
(``configs/eigen-2d.yaml``):

.. literalinclude:: configs/eigen-2d.yaml
   :language: yaml

.. include:: figures/eigen-2d-table.md
   :parser: myst_parser.sphinx_

The computed spectrum has one zero eigenvalue and the exact multiplicities;
each eigenvalue converges at order 2.

.. figure:: figures/eigen-2d-spectrum.png
   :width: 100%

   Exact and computed eigenvalues at every level (left) and the relative
   error per mode (right).

.. figure:: figures/eigen-2d-modes.png
   :width: 100%

   The first nine eigenforms on :math:`128^2` cells. Mode 0 is the harmonic
   form :math:`dy` (constant, so its colour scale is centred on its value).
   Eigenvalues 1 and 2, 3 and 4, and 5 and 6 are double: the solver returns
   some orthonormal basis of each eigenspace.

Eigenforms in 3D
----------------

Straight 2-forms (fluxes) in the unit cube, essential in :math:`x`, natural
in :math:`y`, periodic in :math:`z`, in the mixed formulation
(``configs/eigen-3d.yaml``):

.. literalinclude:: configs/eigen-3d.yaml
   :language: yaml

.. include:: figures/eigen-3d-table.md
   :parser: myst_parser.sphinx_

.. figure:: figures/eigen-3d-spectrum.png
   :width: 100%

   Exact and computed eigenvalues on :math:`8^3` and :math:`16^3` cells.

.. figure:: figures/eigen-3d-modes.png
   :width: 100%

   The first six eigenforms on :math:`16^3` cells (pyvista glyphs of the
   flux vector, coloured by magnitude).

A sweep over every form type in 1D
----------------------------------

A sweep spec expands into one run per valid combination: here every degree,
orientation, formulation and boundary set in 1D, 24 runs
(``configs/sweep-1d.yaml``):

.. literalinclude:: configs/sweep-1d.yaml
   :language: yaml

.. code-block:: console

   hodge-flow generate docs/examples/configs/sweep-1d.yaml -o configs/sweep-1d
   hodge-flow run configs/sweep-1d -r results/sweep-1d -j 4
   hodge-flow collect results/sweep-1d --plots

.. figure:: figures/sweep-1d-rates.png
   :width: 80%

   The lowest observed rate of each run between the two finest levels.

Every run converges at order 2 in :math:`u`. The three lower points are the
boundary-cell effect described under "Observed convergence" in
:doc:`../theory/discrete`. They are the twisted 0-forms with essential ends
(:math:`du`, rate 1.5, from the half dual cells of a dual-hosted form with
data) and the straight 1-form with essential ends in the primal formulation
(:math:`\delta u`, rate 1.5). The primal formulation computes :math:`\delta u`
through :math:`\star u` and the half dual cells at the ends. The mixed
formulation solves for :math:`\sigma = \delta u` with its boundary values
imposed directly, and it shows order 2 there.
