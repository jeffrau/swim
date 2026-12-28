# Swim 0.3.0

The [eight example notebooks](../notebooks/) each start from a spin
Hamiltonian and include the calculated figures. Try the
[square antiferromagnet](../notebooks/01_square_neel.ipynb) for a first
spectrum or [K₂IrCl₆](../notebooks/07_k2ircl6.ipynb) for a comparison
with neutron scattering across three magnetic domains.

## Magnetic domains

`calc.symmetries()` now finds spatial symmetries of the Hamiltonian
even when they rotate the magnetic translation cell into a different
orientation. Use `calc.symmetries(grid_compatible=True)` to restrict
the result to operations that preserve the whole momentum grid.

To average over [distinct spatial domains](python.md#domains), use
`calc.run(path, rotations=calc.domain_rotations())`. This gives equal
weight to each orientation and counts chemically translated copies
only once. Without `rotations`, Swim still uses the supplied order.
Exact sampling continues to require an allowed momentum in each domain.

## Spectra and plotting

- On CPU and CUDA, `diagrams="auto"` skips the cubic bubble sum for
  [paired models without cubic terms](solver.md#nonlinear-diagrams).
  The transverse response retains the static corrections and the
  longitudinal two-magnon continuum is included. Use `diagrams="full"`
  for a comparison.
- [Custom magnetic form factors](python.md#form-factors-and-kinematics)
  accept four Gaussian pairs and a constant, as well as the original
  three-pair fits. Notebook 07 uses the four-pair fit for Ir⁴⁺.
- Python intensity maps now use `turbo`. Pass `cmap="magma"` to restore
  the previous colours.

## Upgrading

Rebuild the native extensions after updating the source. Existing HDF5
measurements retain their original metadata and can be opened with
`sw.load`. The public C++ entry point is `<swim/solver.hpp>`. The old
on-shell and pole iteration routines in `spin-waves.hpp` have been
retired. The [quartic iteration](solver.md#quartic-self-consistency)
remains available through `self_consistent="quartic"`.
