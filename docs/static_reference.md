# Static self-consistency, the cubic response and relaxation of the order

These are three separate decisions. First choose the ordered spin directions.
Then choose which static terms to sum in the propagator. Finally decide
which residual diagrams to evaluate. The last step can change a pole or a
spectral weight without changing the order or the fixed point.

## Which terms enter each calculation?

| Studio nonlinear setting | Static solve | Subsequent calculation |
| --- | --- | --- |
| Off | Bare quadratic matrix | Ordinary nonlinear calculation |
| Quartic | Single-ion contacts and quartic contraction | One displacement, its tadpole and the remaining one-loop terms |
| Quartic + tadpole | Contacts, quartic contraction and the static tadpole together | Remaining one-loop terms with the accepted displacement |

Existing Gaussian-only inputs retain their response. In Python, asking only
for `self_consistent="quartic"` still selects that calculation. Add
`corrections="one_loop"` for the second row, and also `tadpole="iterate"` for
the third. The diagnostic `tadpole="off"` suppresses the displacement while
retaining a requested cubic bubble. The experimental
[vertex product](python.md#product-of-corrected-spin-vertices) defaults to off and changes only the
inelastic probe. It cannot stabilize the reference, change its torque or
repair a negative dressed stiffness.

## The quadratic problem

Use one spin length $S$, one local frame per ordered site and $N$ momenta
on the specified periodic grid. All energies below are per magnetic cell.
At fixed pitch use the periodic rotating frame and transform the measured
response back to the laboratory. Define the Nambu vector
$\Psi_k=(a_k,a^\dagger_{-k})^T$ and $\tau_3=\mathrm{diag}(I,-I)$.
Let $Q[M]$ denote the **normal-ordered** quadratic operator, including
the anomalous factor $1/2$. Use the [free-energy conventions](free_energy.md#quadratic-convention)
for the contact matrix $C$, its constant $c_{\rm ion}$ and the covariance
pairing $X:G=\langle Q[X]\rangle/N$. The bare spin-wave matrix $M$ includes
any requested order pinning. The reference is $H_X=Q[M+X]$. Exactly the
same modes and occupations define $G_X$, the contractions, and every
internal and external line of the subsequent calculation.

The single-ion term $\mathbf S^T J\mathbf S/2$ has $J=2K$ for the Python
input $K$. It gives $c_{\rm ion}=S J_{-+}/2$,
$A_C=(J_{zz}-J_{+-})/2$ and $B_C=-J_{++}/4$ in the quantum problem.
Classical statistics omit these normal-ordering terms. A bond to a
translated copy of a site remains a bond even on a one-point grid.

The quartic Wick energy $\Phi(G)=\langle V_4\rangle_G/N$ has derivative
$\Sigma_4(G)$. The independent variations of
$$
 {\cal F}(R,G,X)= e_{\rm cl}(R)+c_{\rm ion}(R)
 +f_2(M_R+X)+\Phi_R(G)+(C_R-X):G
$$
give $G=G_X$ and $X=C+\Sigma_4(G_X)$, since
$\partial_X f_2=G_X$. This is the centred Gaussian branch. Odd words
have zero expectation in each centred trial, including trials with
nonzero classical torque. Equivalently the transverse mean is constrained
to zero while evaluating this objective. A trial need not be an
unconstrained classical ground state.

## Displacement and subtraction

Use the sign convention in which the linear part of the energy is
$-2\operatorname{Re}(b^\dagger v)$ for $v_i=\langle a_i\rangle$.
Write $b=b_{\rm cl}+b_{\rm fl}$. In the solver's local, spin-scaled field
convention,
$$
 b_{{\rm cl},i}=S^{3/2}\left[h_{i,+}
          -\sum_j J^{\rm uniform}_{+z,ij}(0)\right].
$$
The second term $b_{\rm fl}$ is the **negative** coefficient of
$a_i^\dagger$ left by contracting one pair of legs of $H_3$, including
the single-ion linear contact. All Wick contractions use $G_X$.
If $B=(b,b^*)^T$ and $V=(v,v^*)^T$, completing the square gives
$$
 (M_0+X_0)V=B,\qquad
 \Delta f_1=-\tfrac12 B^\dagger V=-\operatorname{Re}(b^\dagger v).
$$
A finite force along an unresolved null direction is an error. A free
null component gets no added displacement. The oscillator normalization
and positive-stiffness checks still apply. For bulk dipoles the ordered
uniform field uses the true uniform tensor. The oscillator at the origin
uses the specified directional limit. Isolated chains and layers have a
unique dipolar origin.

A rotation of the reference by $O(1/S)$ changes $b_{\rm cl}$ at the
same order as $b_{\rm fl}$. At a relaxed minimum these two can cancel
to leading order. The full Gaussian derivative also includes the derivative
of the quartic Wick energy. It would be incorrect either to set the
remaining source identically to zero or to apply the full fluctuation
tilt again. The four fields classical, fluctuation, remaining and
displacement returned by `reference()` separate these quantities. The
remaining field is the sum **before** inversion.

Write $T_3[v]$ for the quadratic coefficient of $H_3(a+v)$ linear in
the displacement. For the two static choices iterate the unmixed residual
$$
 r_X=C+\Sigma_4(G_X)+s T_3[v_X]-X,\qquad
 s=0\ \text{(Quartic)},\quad s=1\ \text{(Quartic + tadpole)} .
$$
Only the second option solves the source at every iteration. It mixes
the complete normal and anomalous blocks. The two-particle bubble
vanishes at infinite frequency and stays outside this iteration, even
its value at zero frequency. This is the SC∞ prescription. A diagonal
initial shift seeds $X$ only. A specified pinning field stays in $M$.
The stopping test uses the largest absolute entry of the two residual
blocks on the entire grid, before mixing or acceleration.

Once the solve has converged, set $z=\omega+i\delta$. For the corrected
response the extra self-energy and the retarded inverse are
$$
 \begin{aligned}
 \Sigma_{\rm extra}(k,z)&= r_{X_*}(k)+(1-s)T_3[v_*]\,(k)
                         +\Sigma_{33}(k,z;M+X_*),\\
 {\cal G}^{-1}(k,z)&=z\tau_3-(M_k+X_{*,k})-\Sigma_{\rm extra}(k,z).
 \end{aligned}
$$
Use $v_*=0$ if the source was disabled. The explicit $-X_*$ in the
residual cancels the term already included in the reference. Expanding
the right hand side shows that the self-energy relative to the bare
matrix is $C+\Sigma_4+T_3+\Sigma_{33}$ in either mode. The contractions,
displacement and pair denominators generally differ between modes.
The reference can have positive modes even when $M$ has negative
stiffness. No bare eigensystem is required for this calculation.

In Python, `reference_shift()` returns $X_*$ and `self_energy()` reports
the total self-energy relative to $M$. The shifts from `quasiparticles()`
are **incremental** relative to its `reference_energies`. The dynamical
response uses the Dyson inverse above. Equal-time and moment calculations
use their order-by-order insertions. Integrating a broadened Dyson spectrum
need not give the strict moments. Density, pair, mixed vertices and
displaced spin operators must use the same state. In particular the mean
spin used for the elastic terms starts with
$(S-n_i)\hat z_i+2\sqrt S\,\operatorname{Re}(e_i^-v_i)$.

For a centred one-loop reference, the interacting energy adds
$\Delta f_1$ and the connected three-line cubic cumulant to the Gaussian
functional. The quartic contribution is $\Phi+(C-X):G$, distinct from
the matrix residual. See [the three-line term](free_energy.md#three-lines-joining-the-cubic-vertices).
For an iterated tadpole the fixed-point equation has changed. Swim does
not assign it the centred stationary functional. Interacting thermal
derivatives on the new references are unavailable.

## Rotating the order

The outer search varies one unit vector per site in the chosen cell.
It keeps the grid, pitch, temperature, moment tensors, Hamiltonian and
pinning fixed. The objective is $f(R)={\cal F}(R,G_*(R),X_*(R))$ on the
centred branch, including zero-point fluctuations at $T=0$. At a
stationary covariance both implicit first derivatives vanish, giving
$$
 df=d(e_{\rm cl}+c_{\rm ion})+(dM+dC):G_*
                +(d_R\Phi_R)(G_*).
$$
The last differential acts only on the frame-dependent coefficients.
Dropping it misses the orientation dependence of the four-boson energy.
For one bond counted once, use the
[bond polynomial](free_energy.md#check-for-an-arbitrary-exchange-bond).
Its angle differential at fixed contractions is
$$
\begin{aligned}
 df_{ij}={}&[S^2-S(n_i+n_j)+n_i n_j+|u|^2+|v|^2]\,dZ\\
 &+2S\,\operatorname{Re}(u\,dt+v^*\,dw)\\
 &-\tfrac12\operatorname{Re}\big[
 \{2(n_i+n_j)u+p_i^*v+p_jv^*\}\,dt\\
 &\qquad\quad+\{2(n_i+n_j)v^*+p_i^*u^*+p_j^*u\}\,dw\big].
\end{aligned}
$$
Here $Z=J_{zz}$, $t=J_{+-}$, $w=J_{++}$,
$u=\langle a_i^\dagger a_j\rangle$, $v=\langle a_i a_j\rangle$,
$n_i=\langle a_i^\dagger a_i\rangle$ and $p_i=\langle a_i a_i\rangle$.
The $v$ in this bond formula is a pair contraction, distinct from
the displacement $v_i$.
Choose the parallel-transport gauge. For a tangent increment $d\hat z$,
$d e^\pm=-(e^\pm\cdot d\hat z)\hat z$. Differentiate the local coupling
$J_{\mu\nu}=e_i^\mu\cdot J_{ij}e_j^\nu$ at **both** ends, including
when $j$ is a translated image of $i$. Add the field derivative
$-(S-n_i)\mathbf h_i^{\rm physical}\cdot d\hat z_i$ in spin coordinates
and the contact derivatives above. A pin that follows the order has
zero explicit angle derivative. For long-range couplings the implementation
uses momentum-space contractions and an FFT convolution for the connected
longitudinal product.

To leading order the transverse variation of the ordered spin is
$2\sqrt S\,\operatorname{Re}(e_i^-\,dv_i)$. The linear force therefore
gives the classical torque and the leading fluctuation torque upon the
substitution $dv_i=\sqrt S\,e_i^+\cdot d\hat z_i$. The full torque
includes $d_R\Phi$ and the contacts, so small angular gradient and
exactly zero displacement are distinct tests.

A projected inverse BFGS step proposes a tangent move $u_i$. The trial
direction is $(\hat z_i+u_i)/|\hat z_i+u_i|$. To reuse the accepted
shift at a trial, transport each tangent vector $w$ by
$$
 w' = w-(\hat z+\hat z')\frac{w\cdot\hat z'}{1+\hat z\cdot\hat z'}.
$$
The extra circular-basis phase and its conjugate act on the particle
and hole blocks. Each trial reconverges its covariance. Failed or uphill
trials shorten the step. Failed searches raise an error and leave the
original calculation unchanged. No stabilizing field is increased behind
the scenes. If automatic pinning was requested, it was resolved on the
starting order and is held fixed.

## Which stability tests matter?

1. Each accepted oscillator solve must admit the required positive,
   normalizable covariance. A nonzero initial shift does not override
   the final residual or positivity test.
2. Even an oscillator-stable fixed point can be an unstable Gaussian
   extremum. Set $P=-dG_X/dX$ and $K=d\Sigma_4/dG$. Eliminating $G$
   from the functional gives $d{\cal F}=r_X:dG_X$ for the centred
   solve. At stationarity the curvature along a trial $Y$ is
   $Y:P(I+KP)Y$. A deterministic Lanczos probe of $I+KP$ in the $P$
   inner product tests up to twelve directions. A resolved negative
   Ritz value causes rejection. A positive probe does not prove that
   the whole covariance Hessian is positive.
3. Small torque can indicate a saddle. At an angular candidate take
   central differences of **reconverged** gradients along both unit
   tangents of every site. The initial step is $10^{-4}$ and shrinks
   if a neighbouring solve fails. Project back into the central tangent
   space, check reciprocity and diagonalize the full symmetrized
   $2n_s\times2n_s$ Hessian. A negative collective direction beyond
   numerical tolerance gives an escape step. Symmetry zeros are allowed.
   This costs at least $4n_s$ neighbouring solves per curvature check.
4. After choosing the order, the dynamical calculation can still be
   unstable. Check the zero-frequency inverse separately and vary grid
   size and regulator. A converged reference does not validate the
   one-loop truncation or establish a global minimum.

For example, two parallel unit spins opposite a field $h=0.4$ with
intra-cell ferromagnetic $J=-1$ and following pinning of 1 have zero
torque. Each transverse angular block is
$\left(\begin{smallmatrix}0.6&-1\\-1&0.6\end{smallmatrix}\right)$.
Tilting one spin costs energy. Tilting both gives curvature $-0.4$.
The search escapes to the field-aligned pair, lowering the energy
from $-2.2$ to $-3.8$. At zero field the same common rotation is free.

The search can only follow a branch accessible from the supplied seed.
Compare distinct seeds and magnetic periods when selecting a phase. This
method does not vary the pitch, include a cubic vacuum correction in
the minimized functional or introduce a two-particle ladder. Requesting
the iterated tadpole after the search freezes the accepted directions and
solves a separate static equation there.

## Reproduce a canted example

Use the solver revision containing this feature. The following spin-3/2
dimer has one bond per cell, no coupling between cells, unit moment
tensors and a field along $+z$. The two spins initially have $z=0.45$.

~~~python
import numpy as np
import swim as sw

x, y, z = np.eye(3)
m = sw.spin_model([x])
for i in range(2):
    m.add_site(0.5*i*x, field=1.1475*z,
               order=(-1)**i*np.sqrt(1-0.45**2)*x + 0.45*z)
m.add_exchange(0, 1, [0, 0, 0], np.diag([1., .4, .7]))
opts = dict(grid=4, spin=1.5, threads=1, use_gpu=False,
            energy=(0., 3.), bins=300, delta=.05, supersample=1,
            self_consistent="quartic", solver=dict(quartic_tol=1e-12))
base = sw.calculation(m, **opts)
pert = base.with_corrections()
sc = sw.calculation(m, **opts, corrections="one_loop", tadpole="iterate")
for calc in (base, pert, sc):
    value = calc.run(sw.point(.5*x)).intensity().values.flat[130]
    print(calc.effective_tadpole, value, calc.reference().residual)

s = base.relax_order(tol=1e-9)
print(s.order[:, 2], s.energy, s.angular_minimum, s.covariance_probe)
np.testing.assert_allclose(s.order[:, 2], .37947109935, atol=2e-9, rtol=0)
np.testing.assert_allclose(s.energy, -3.181774593371632, atol=2e-12, rtol=0)
after = sw.calculation(m, **opts, order="quartic_minimize",
                       corrections="one_loop", tadpole="iterate").prepare()
print(after.relaxation.energies, after.reference().remaining)
~~~

For an automatic order search, the saved Python result retains
`result.relaxation` with the accepted directions, energies, inner residuals,
final gradient, trial rejection count and both curvature diagnostics.
The input model retains the starting directions.

At the original angles, the spectral sample in bin 130 is 6.27153488 for
the Gaussian response, 4.07270687 for Quartic followed by one loop and
4.79376453 for Quartic + tadpole followed by one loop. The first two
reuse exactly the same static shift. The last one changes the reference.
The iteration residual and the difference between these physical
predictions measure different things.

The development regression suite also covers an axial
chain where a contact raises the bare gap from $-0.2$ to $+0.2$. The
analytic pair denominators require two **positive** dressed energies.
Other checks include rotated and explicitly folded spirals, an inequivalent
dimer, direct and FFT sums, Ewald interactions in one to three dimensions,
finite-temperature gradients and both kinds of saddle. In the development checkout run

~~~sh
python -m pytest -q tests/test_static_reference.py tests/test_documentation_index.py
~~~
