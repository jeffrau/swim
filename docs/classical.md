# Classical spin waves at finite temperature

Set `statistics="classical"` and pass a positive `kbt` in exchange energy units.
The temperature is $\tau=k_B T$. Set `spin` to the length of the classical spin.
The default remains `statistics="quantum"`. Statistics and the choice of approximation
are independent on both CPU and CUDA.

Increasing `kbt` alone keeps the quantum terms in a quantum
calculation. Classical statistics evaluate the limiting expressions
directly, even at small k_B T. The ordered-state expansion requires a
spin reduction small compared with the spin length.

- Use `linear=True` for the bare harmonic response.
- The default nonlinear calculation includes the quartic correction and cubic
  bubbles, with the same diagram selection as the quantum calculation.
- Use `self_consistent="quartic"` for the iterated quartic approximation.
  This omits the cubic vertex.

In C++, set `swim::settings` fields `statistics` and `temperature` to
`"classical"` and the desired energy. The standard linear and nonlinear
command-line runs accept `-statistics classical -temperature 0.016`.
Use Python or C++ for the finite-temperature quartic iteration.

## Reading a spectrum

Choose a negative lower energy bound to see energy gain. The loss and
gain poles each carry k_B T divided by the corresponding positive
excitation energy. For nonreciprocal bands these energies can differ at
the same Q. The returned intensity already includes this weight.

```python
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
model = sw.spin_model(cell, fields=[[0, 0, .7]], order=[[0, 0, 1]])
calc = sw.calculation(
    model, spin=.5, grid=4, statistics="classical", kbt=.07,
    energy=(-1., 1.), bins=200, delta=.01,
)
cut = calc.run(sw.point([.25, 0, 0]))
print(calc.site_averages().density[0])       # 0.1
print(cut.source["settings"]["statistics"])  # classical
```

This single spin precesses at energy 0.7. Its transverse response has
peaks at ±0.7. In the nonlinear calculation fluctuations of the mode
occupation give a connected longitudinal peak at zero energy with
variance (0.07 / 0.7)². The elastic Bragg contribution is excluded.

Saved classical measurements record `statistics="classical"` in the
settings and model header. An absent statistics key means quantum.
`sw.average` requires matching statistics across results.

## Thermal gap of the square-lattice compass ferromagnet

Open [notebook 08](../notebooks/08_classical_compass.ipynb) for the
free-energy curvature, self-consistent spectra, finite-size gap and
magnetization derivative from the 2023 paper.

Run `PYTHONPATH=. python3 examples/classical_compass.py` from the source tree
with the CPU extension built. The [example](../examples/classical_compass.py)
uses unit spins ordered along $x$, $J=1$, and $K=5$ as in
[Phys. Rev. Lett. 130, 266702 (2023)](https://doi.org/10.1103/PhysRevLett.130.266702).
The two exchange tensors are $-J I - K \hat{x}\hat{x}^t$ and
$-J I - K \hat{y}\hat{y}^t$ on the positive $x$ and $y$ bonds.

```python
import swim as sw
from examples.classical_compass import compass_model

calc = sw.calculation(
    compass_model(), spin=1., grid=40, kbt=.016, statistics="classical",
    self_consistent="quartic", solver=dict(initial_shift=.1, quartic_tol=1.e-12),
)
gap = calc.quasiparticles([0, 0, 0]).energies[0]  # 0.30758332
moment = calc.site_averages().longitudinal[0]     # 0.99689920
```

The bare zone-center mode has zero energy. The initial diagonal shift `initial_shift`
makes the first covariance finite. The target self-energy contains no such
shift. The calculation keeps all $40^2$ periodic momenta, including the zone
center, with `pinning=0`. The gap comes from the thermal quartic terms.
The cubic vertex vanishes for this order.

Use `quasiparticles()` for the converged energies. Both `harmonic_modes()` and
`thermodynamics()` use the bare harmonic Hamiltonian. An exact zero mode
makes the bare thermal covariance divergent. Swim leaves the choice of
physical pinning to the caller.

## Classical contractions and spectra

The classical limit takes $S\to\lambda S$, $h\to\lambda h$ for a Zeeman
energy coefficient, and $\tau\to\lambda^2\tau$, holding exchange fixed.
Harmonic energies grow as $\lambda$. Keeping the leading power in each
term gives expressions evaluated directly at the input spin and temperature.

Both orderings of a normal mode have weight $n_i=\tau/\epsilon_i$. This removes
the vacuum contractions. For one reciprocal band with real pairing, the
normal and anomalous covariances reduce to $\tau A/\Omega^2$ and
$-\tau B/\Omega^2$ with $\Omega^2=A^2-B^2$. The quartic iteration uses the
updated coefficients in both averages.

The pair-creation factor becomes $n_1+n_2$. For a scattering transition
$E=\epsilon_1-\epsilon_2$, use
$n_1-n_2=-E n_1 n_2/\tau$. At exact degeneracy the retarded residue vanishes.
The static bubble retains the limit $-n_1 n_2/\tau$ in the solver's
$1/(E-z)$ convention. For each spin-response tensor the classical
fluctuation-dissipation relation gives the weighted resolvent

$$
\frac{\tau}{z}\left[R(z)-R_{\rm static}\right],
\qquad z=\omega+i\delta.
$$

Here $R_{\rm static}$ is the connected zero-Matsubara response. Replacing it
with the retarded zero-frequency limit would lose the fluctuation from
degenerate transitions. The formula applies the thermal weight before
broadening and needs no auxiliary quantum frequency sums.

The harmonic free energy per magnetic cell uses
$F=E_{\rm cl}+(\tau/N)\sum_{q,b}\log(\epsilon_{qb}/\tau)$ for $N$ cells.
This fixes the phase-space normalization. Both the normal-ordering and
zero-point terms vanish. Thermal Hall conductivity currently requires
quantum statistics.

## Checks

The regression tests use all 30 finite-grid
gap markers in [Fig. S2 of the supplement](https://arxiv.org/pdf/2301.11948v2#page=9).
The references are vector marker centers rounded to six decimal places.
An independent real-coordinate Hessian calculation checks the entire
$12\times12$ dispersion and the site density. The direct, bond and FFT
sums must agree with it.

For cubic terms, the tests use a displaced oscillator and a model with
complex pairing and nonreciprocal modes. Only the latter test extrapolates
quantum results to the classical limit. It checks the full TT, LL and TL
tensors, self-energies and perturbative contractions. The local-moment
test checks that the ordered moment squared plus the connected variance
is $S^2$ through the retained order.
