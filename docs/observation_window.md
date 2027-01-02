# Exponential observation window

Use `broadening="window"` to apply the Lorentzian to the physical connected
structure factor. The default `broadening="legacy"` preserves the original
zero-temperature convention. Both choices work with linear, nonlinear and
self-consistent quartic calculations. At positive temperature both use the
existing thermal response, including the connected zero-frequency term.

For a [single-peak comparison](../spinwaves/README.md#observation-time-and-broadening)
use the square ferromagnet. This nonlinear example uses the Yb₂Ti₂O₇
model and its energy-minimized order. Run it from the repository root.

```python
import swim as sw
from examples.yb_cut import model, order

calc = sw.calculation(
    model, order=order, grid=8, spin=.5,
    energy=(-1., 1.), bins=512, delta=.01,
    broadening="window",
)
point = sw.point([2, 4, 6], frame="grid")
result = calc.run(point, keep="sites")
print(result.source["settings"].get("broadening", "legacy"))  # window
print(result.intensity().values.shape)                         # (512,)
```

In C++ set `options.broadening = "window"` on `swim::settings` before
constructing the solver. Pass the width to `solver.point` as usual. The
standard native commands accept `-broadening window` or `-broadening legacy`.
Omitting the option reproduces the legacy setting. New Python results
record both choices explicitly. Swim reads a missing convention in
historical results as `"legacy"`.
Use `.get("broadening", "legacy")` when loading a recipe that may omit
the default. `sw.average` requires matching settings even at positive
temperature.

## Interpretation

In units with $\hbar=1$, the window multiplies the time correlation by
$e^{-\delta |t|}$. Its Fourier transform gives

```math
S_\delta(q,\omega) = \int dx\, L_\delta(\omega-x)S(q,x),\qquad
L_\delta(y) = \frac{\delta}{\pi(y^2+\delta^2)}.
```

Here $\delta$ is the half width at half maximum in energy units. The
observation time is $\hbar/\delta$. The calculation keeps the same
periodic momentum grid, external complex frequency and diagram set.
It adds no decay channel. The self-energy and quasiparticle diagnostics
are unchanged, including their dependence on the chosen numerical width.

At zero temperature a positive transition contributes a Lorentzian with
tails on both sides of zero. Its negative-frequency tail comes from the
window. The unbroadened ground state has no energy-gain transition there.
The total weight is preserved on the **whole real line**. Integrating
a finite output range, clipping negative frequencies or using coarse
frequency bins can lose weight. The disconnected Bragg peak is excluded.

For a reciprocal unit-weight line at $E>0$, the legacy prescription is
$\Theta(\omega)[L_\delta(\omega-E)-L_\delta(\omega+E)]$. Its integral is
$2\arctan(E/\delta)/\pi$. The window prescription gives
$L_\delta(\omega-E)$ with unit integral.

## Frequency projection

Let $`C(z)=\int dx\,\rho(x)/(z-x)`$ be the complete causal response
in one channel. The required zero-temperature resolvent is
$`F(z)=\int_{x>0}dx\,\rho(x)/(z-x)`$. Insert the identity

$$
\Theta(x)=\frac12+\int_0^\infty\frac{dv}{2\pi}
\left[\frac1{x-iv}+\frac1{x+iv}\right],\qquad x\ne 0.
$$

Then

$$
F(z)=\frac{C(z)}{2}+\int_0^\infty \frac{dv}{2\pi}
\left[\frac{C(z)-C(iv)}{z-iv}+\frac{C(z)-C(iv)^\dagger}{z+iv}\right].
$$

The physical tensor is $i[F(z)-F(z)^\dagger]/(2\pi)$ at
$z=\omega+i\delta$. The native raw arrays retain the existing factor
of $i$ in their storage convention. Only the final spectral projection
changes. In particular a two-magnon denominator still has a single
$+i\delta$.

Linear spectra sum the creation poles directly. The harmonic
number-conserving vacuum also has a direct projection. The general
calculation uses one zero-frequency Green function and a set of positive
imaginary frequencies per momentum, shared by the complete frequency
sweep. The cost of the additional response samples depends on the
spectral range, and the final matrix products scale linearly with the
number of requested frequencies.

For a stable zero-temperature response, write the extended one- and
two-magnon Hamiltonian in blocks $A,V,V^\dagger,D$, with $D$ the positive
pair energies. The Schur complement $A-VD^{-1}V^\dagger$ is $-G(0)^{-1}$.
Writing $d$ and $D_{\max}$ for the smallest and largest pair energies at
both momentum signs, bounds on the absolute pole energies are

```math
a = \frac{d}{1+(d+\|A\|)\|G(0)\|},\qquad
b = D_{\max}+\|A\|.
```

These follow from the block inverse and $VD^{-1}V^\dagger\le A$.
The solver uses Frobenius norms as upper bounds on the operator norms.
An elliptic change of variable spreads the integration nodes across this
range. The node count grows logarithmically with $b/a$. Imaginary-axis
samples reuse the CPU or CUDA moment expansion when every expanded
interval is sufficiently far from the axis.

## Stability and tests

The projection requires a stable state and a well-defined separation
of positive and negative poles. A singular harmonic problem or an
unstable dressed static matrix can prevent it even when the legacy
spectrum is finite. For an unstable dressed response the solver reports
the reduced grid index and, when available, the minimum static stiffness.
It keeps every momentum. To check the bare harmonic grid, use
[`calc.zero_modes()`](python.md#zero-modes-and-pinning). A numerical
pinning field, including one selected with `pinning="auto"`, changes
the Hamiltonian being tested. The estimate cannot guarantee stability
of the dressed response.

One example is the unpinned, zero-field Thompson parameter set in
`examples/yb_cut.py` at Γ. The harmonic modes are positive, yet the
frequency-dependent Dyson response has an imaginary-axis pole. Reconstructing
the Nambu inverse from the harmonic modes and self-energies gives
$z/i\simeq 0.0269920, 0.0262501, 0.0262498$ meV at $L=4,8,12$ respectively.
This is a property of the approximate response for this model and order.
It does not establish a physical instability of the material.

In noncollinear magnets, check the grid and pinning dependence close to
a Goldstone point. For example, the nearest-neighbour triangular Heisenberg
antiferromagnet with 120° order, three sites per magnetic cell, a 36 × 36
grid and `pinning=0.0003` in units of J has a pole at approximately
1.381 i J at the magnetic zone centre for S = 5/2. The effect persists
there at S = 10, even though all other grid momenta pass the static
stability check. Changing `delta` cannot stabilize the underlying response.

For stable examples we verified the full tensors and integrated weight
by enclosing the positive poles on a separate contour in the complex
plane. Further checks covered explicit one- and two-magnon poles, the
low-temperature limit, direct and accelerated sums, saved settings and
agreement with the original broadening convention in legacy mode.
