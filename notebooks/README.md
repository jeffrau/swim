# Spin waves with Swim

Open any notebook to read it with the figures in place. Each builds the
model from [crystal symmetry](../docs/symmetry.md). Start with the square
lattice for a first spectrum, or go straight to a material.

| Notebook | Question | [Swim](https://jeffrau.github.io/swim/) example |
| --- | --- | --- |
| [01 · Square antiferromagnet](01_square_neel.ipynb) | Where does the intensity above the magnon come from? | Square Heisenberg |
| [02 · Magnon decay](02_square_field.ipynb) | How much of a linewidth comes from the numerical broadening? | Square in a field |
| [03 · 120° order](03_triangular.ipynb) | Why do the same modes look different in adjacent zones? | Triangular Heisenberg |
| [04 · Directional exchange](04_kitaev_field.ipynb) | How do the three bond directions enter the Hamiltonian? | Honeycomb Kitaev |
| [05 · Yb₂Ti₂O₇](05_yb2ti2o7.ipynb) | How do polarization, momentum acceptance and domains affect a cut? | Yb₂Ti₂O₇ |
| [06 · Er₂Ti₂O₇](06_er2ti2o7.ipynb) | What sets the gap and how does it vary with temperature and spin? | Er₂Ti₂O₇ |
| [07 · K₂IrCl₆](07_k2ircl6.ipynb) | How do spin-wave interactions gap the nodal lines, and what does a finite momentum window do to a neutron peak? | [K₂IrCl₆](../docs/solver.md#compare-notebook-07) |
| [08 · Classical compass ferromagnet](08_classical_compass.ipynb) | Why does a gap open as √T, and how does it affect the magnetization? | Python only |

For 01–07, choose **Examples → Spin-wave models** on the website and
select the name in the last column. The notebooks request four CPU threads and use
CUDA automatically when available. Keep [default.mplstyle](default.mplstyle)
in the same directory as the notebooks. All eight use it for plotting.

### Check the model

Notebooks 01–03 and 07 start with one site and one exchange in the
chemical cell. `model.supercell(q=...)` generates the magnetic cell
and all its bonds. In 01–03 the rotation axis fixes how the spins
turn from site to site. In 07 the four spins are collinear, so we
assign the type-III pattern explicitly.

In 04, read the allowed matrix on the vertical honeycomb bond. In 05
and 06, both the g tensor and the exchange use local axes. In 08 the
square lattice relates the two compass bonds by a quarter turn.
See [checking an exchange matrix](../docs/symmetry.md#check-an-exchange-matrix-from-a-paper)
for a worked example of an invalid input and its correction.

### Reading the intensity scales

Swim gives [weight per magnetic cell](../docs/normalization.md).
The spectra are densities per unit energy. Integrating an energy window
gives the weight in it. The magnetic cell contains two spins in 01, 02
and 04, three in 03, four in 05–07 and one in 08. In 05 and 06 divide
by four for the weight per rare-earth ion or by two for the weight per
formula unit. Notebook 07 already makes the per-Ir conversion.

When comparing with the [website presets](../docs/solver.md#set-a-magnetic-field),
check g separately from the number of spins. Notebooks 01–04 and 07
use unit moment scales. With dipoles off and matching normalization,
projection and solver settings, the website's moment intensities
scale by g². This gives a factor of four for 01–04 and 3.2041 for
the current K₂IrCl₆ preset (g = 1.79). For 02 and 04 the
notebook field h is an energy. With h in meV, the website field is
`h / (2 * 0.05788382)` tesla. This preserves the canting and excitation
energies. Notebooks 05 and 06 use the material g tensors.

The neutron spectra use the nonlinear solver. Notebook 01 also runs
`linear=True` for a direct comparison. The dashed harmonic curves in
02, 04 and 06 and the mode weights in 03 provide a reference for the
interacting spectrum. The polarization maps and window and domain
averages in 05 all use the full response.
Notebook 04 compares the harmonic and on-shell energies as the field
changes. In 06 the 700 mK spectrum at (220) has no resolved peak
between 20 and 45 μeV on the 12³ grid. On both 48³ and 64³ the
brightest bin in that interval is at 32.875 μeV. The temperature
sweep estimates the leading gap separately from the self-energy
at zero frequency.

The perturbative response gives negative intensity in some bins in 02,
03 and 05. Gray marks these unphysical values. The notebooks keep their
signs in the data. See the [stability notes](../docs/observation_window.md)
for the triangular antiferromagnet and zero-field Yb₂Ti₂O₇.

In **K₂IrCl₆**, space group 225 generates the twelve neighbours of
an Ir ion from one exchange matrix. The cubic wavevector (1, 0, ½)
gives four sites with the type-III order (+z, +z, −z, −z).
`calc.domains()` finds the three
orientations. The neutron plots use `domains="average"` with quartic
self-consistency. Swim averages the transverse response and
longitudinal two-magnon continuum over the grid points in each
experimental window, then weights the three domains equally.
The mixed channel vanishes for this state.

On the website, open **K₂IrCl₆** and run the default path. The example
starts with **Quartic** enabled, pinning off and an initial shift of
0.1 meV. For the same 12³ grid in notebook 07, use `solve(12, .1)`.
The default Anderson iteration takes 14 solves on both 12³ and 24³.
The Z domain on 12³ has a gap of 0.655303 meV at cubic
(001). On the website, select
**Calculation → Measurement → Domains → Domain average**
and run again. The X and Y domains each have a lowest energy of
0.906160 meV there. The three grids share 31 points along the website
path. The preset selects Ir⁴⁺ under **Model → Sites → Magnetic ion**
and applies the same [magnetic form factor](../docs/solver.md#magnetic-form-factor)
as the notebook by default. The
[Fig. 3](https://jeffrau.ca/assets/papers/k2ircl6-2024.pdf#page=4)
comparison in the notebook also includes momentum windows and Gaussian
resolution.

**Classical compass ferromagnet** follows [Khatua, Gingras and Rau (2023)](https://doi.org/10.1103/PhysRevLett.130.266702).
Notebook 08 compares the curvature of the harmonic free energy with
the gap from quartic self-consistency. It includes the spin spectrum,
the six sizes in Fig. S2 and the logarithmic magnetization derivative
in Fig. 3. The spectral width is for display. The paper uses separate
spin-dynamics simulations to determine the intrinsic linewidth.

Both 07 and 08 use [Anderson](../docs/python.md#quartic-self-consistency)
for quartic self-consistency. To reproduce their earlier iteration
histories, add `quartic_solver="mixing"` to the existing `solver`
dictionary in `solve` or `mean_field`.

## Run the notebooks

Follow the [Python installation instructions](../spinwaves/README.md#installation)
in a virtual environment. The standard build includes the minimizer used
in the Yb₂Ti₂O₇ notebook. All eight notebooks use the native symmetry module,
which `spinwaves_python` builds by default. If you previously disabled
it, configure with `-Dswim_symmetry=ON` and rebuild that target.
From the repository root in the same environment, run

```sh
python3 -m pip install jupyterlab
python3 -m jupyterlab notebooks
```

If you already built the Python modules and want to run directly from
this checkout without an editable install, start Jupyter from the
repository root with `PYTHONPATH="$PWD" python3 -m jupyterlab notebooks`.

Choose the kernel you built Swim with, then **Restart Kernel and Run
All Cells**. You can edit and rerun the plotting cells without repeating
the calculations. The [Python reference](../docs/python.md) describes
the arrays, units and conventions.
