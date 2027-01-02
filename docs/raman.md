# Magnetic Raman scattering

Swim computes the connected response of the exchange Loudon–Fleury
operator at zero photon momentum transfer. The same six optical operators
describe every polarization pair. Their cross terms carry the phases
needed for interference and circular polarization.

For use, see the [Python reference](python.md#harmonic-raman-scattering),
[C++ interface](solver.md#harmonic-raman-scattering) and
[polarized square example](../examples/raman.py).

## Which exchange enters?

Let $N$ denote the number of magnetic cells. A directed bond $b=(i,j,t)$
connects site $i$ in cell $L$ to site $j$ in cell $L+t$. Use the physical
unit direction

$$
 \hat d_b=\frac{r_j-r_i+\sum_\alpha t_\alpha a_\alpha}
                 {|r_j-r_i+\sum_\alpha t_\alpha a_\alpha|}.
$$

Keep this displacement before reducing $t$ modulo the grid. Two bonds
can have the same lattice Fourier phase and different optical weights.
For $A=\mu\nu$ in the order $xx,yy,zz,xy,xz,yz$ write

```math
 w_b^A=\hat d_{b\mu}\hat d_{b\nu},\qquad
 R_A=\frac12\sum_{L,b}w_b^A\,
 {\bf S}_{Li}^{\mathsf T}J_b{\bf S}_{L+t,j}.
```

The two directions of an exchange carry transposed matrices. The factor
$1/2$ counts each bond once. Use the entire real exchange matrix in the
site spin axes, including its antisymmetric part. The optical directions
are Cartesian lab vectors. This convention gives no extra factor of
squared bond length. It fixes a model for the light coupling with no
absolute photon prefactor or additional electronic processes.

The modes include all terms in the bare Hamiltonian. Only off-site
exchanges couple directly to the light. A true on-site tensor, field,
pinning and dipolar lattice sum have no optical vertex here. A bond to
a translated copy of the same sublattice does contribute, even on a
one-cell grid. A distinct pair at zero separation has no unit direction
and raises an error.

For normalized incoming and outgoing polarizations $u,v$ set

$$
 R_c=\sum_A c_A R_A,\quad
 c_{\mu\mu}=v_\mu^*u_\mu,\qquad
 c_{\mu\nu}=v_\mu^*u_\nu+v_\nu^*u_\mu\quad(\mu<\nu).
$$

This is `project`. The more general `contract` takes $c$ directly,
including its scale. Crossed diagonals in the $xy$ plane give
$(R_{xx}-R_{yy})/2$ and one quarter of the intensity of the difference.

## From weighted bonds to the normal modes

In the spin axes of site $i$ let $z_i$ point along the ordered direction
and $p_i=(x_i+i y_i)/\sqrt2$. Keeping the terms of degree at most two gives

$$
 {\bf S}_{Li}=z_i(S-a^\dagger_{Li}a_{Li})
 +\sqrt S(p_i a^\dagger_{Li}+p_i^*a_{Li})+\cdots .
$$

Use $J_b^{+z}=p_i^{\mathsf T}J_b z_j$ and likewise $+, -, z$ for
$p,p^*,z$ at either end. Define $J_A^{ab}(k)_{ij}$ as the sum of
$w_b^A J_b^{ab}\exp(i k\cdot t)$ over directed bonds from $i$ to $j$,
where $t$ in the phase denotes the Cartesian cell translation.
In the following formulas a sum over $b:i$ runs over bonds leaving $i$.

The constant per cell, creation vertex at the zone centre, hopping and
pairing blocks follow by substitution,

$$
\begin{aligned}
 C_A&=\tfrac12S^2\sum_b w_b^A J_b^{zz},\\
 t_{Ai}&=S^{3/2}\sum_{b:i} w_b^A J_b^{+z},\\
 A_A(k)_{ij}&=S J_A^{+-}(k)_{ij}
       -S\delta_{ij}\sum_{b:i}w_b^A J_b^{zz},\\
 B_A(k)_{ij}&=S J_A^{++}(k)_{ij}.
\end{aligned}
$$

The derivatives at the two ends cancel the directed-list factor of
$1/2$. The weighted torque $t_A$ can be nonzero even when the total
torque vanishes. Keep the spin directions fixed while forming the probe.
Minimizing again with the optical weights would change this derivative.

Write $\Psi_k=(a_k,a^\dagger_{-k})^{\mathsf T}=V_k
(b_k,b^\dagger_{-k})^{\mathsf T}$, using the Bogoliubov transformation
of the physical spin-wave Hamiltonian. For each optical component put

```math
 M_A(k)=
 \begin{pmatrix}A_A(k)&B_A(k)\\B_A(k)^\dagger&A_A(-k)^{\mathsf T}\end{pmatrix},
 \qquad
 V_k^\dagger M_A(k)V_k=
 \begin{pmatrix}D_A(k)&P_A(k)\\P_A(k)^\dagger&D_A(-k)^{\mathsf T}\end{pmatrix}.
```

The first half of $V_0^\dagger(t_A,t_A^*)^{\mathsf T}$ gives $\ell_A$.
The quadratic operator is $\tfrac12\sum_k\Psi_k^\dagger M_A(k)\Psi_k$
with $`\tfrac12\sum_k\mathrm{tr}\,A_A(k)`$ subtracted for quantum normal
ordering. Commuting the transformed annihilators past the creators then
gives the mean per magnetic cell,

```math
 \frac{\langle R_A\rangle}{N}
 =C_A+\frac1N\sum_k\left[
 \sum_a(n_{ka}+\tfrac{\nu}{2})D_A(k)_{aa}
 -\tfrac{\nu}{2}\mathrm{tr}\,A_A(k)\right].
```

Here $\nu=1$ with $n=(\exp(\epsilon/k_BT)-1)^{-1}$ in the quantum
calculation, including $n=0$ at zero temperature. For classical spins
$\nu=0$ and $n=k_BT/\epsilon$ at positive temperature. This removes both
vacuum terms. The mean of a general operator is linear in $c$.

## Signed connected spectrum

Subtracting the mean leaves three kinds of terms,

$$
\begin{aligned}
 \delta R_A={}&\sqrt N\sum_a(\ell_{Aa} b^\dagger_{0a}+\mathrm{h.c.})\\
 &+\tfrac12\sum_{kab}
 \left(P_A(k)_{ab} b^\dagger_{ka}b^\dagger_{-k,b}+\mathrm{h.c.}\right)\\
 &+\sum_{kab}D_A(k)_{ab}
 \left(b^\dagger_{ka}b_{kb}-\delta_{ab}n_{ka}\right).
\end{aligned}
$$

The quantum convention is positive energy $E$ for photon energy loss,

$$
 I_{AB}(E)=\frac{1}{N}\sum_{i,f}p_i
 \langle i|\delta R_A|f\rangle\langle f|\delta R_B|i\rangle
 \delta(E-E_f+E_i),\qquad I_c(E)=c^\dagger I(E)c .
$$

For a vector of amplitudes $v$ each line contributes the outer product
$v_A^*v_B$ times the factor below. Use $i=(k,a)$, $j=(-k,b)$,
$l=(k,b)$ and $s=(0,a)$. These expressions follow by contracting the
oscillators with $\langle b^\dagger b\rangle=n$ and
$\langle b b^\dagger\rangle=\nu+n$.

| Process | Amplitude | Energy | Factor |
| --- | --- | --- | --- |
| One created | $\ell_a$ | $+\epsilon_s$ | $\nu+n_s$ |
| One removed | $\ell_a^*$ | $-\epsilon_s$ | $n_s$ |
| Pair created | $P_{ab}(k)$ | $\epsilon_i+\epsilon_j$ | $(\nu+n_i)(\nu+n_j)/(2N)$ |
| Pair removed | $P_{ab}(k)^*$ | $-\epsilon_i-\epsilon_j$ | $n_i n_j/(2N)$ |
| Thermal transfer | $D_{ab}(k)$ | $\epsilon_i-\epsilon_l$ | $(\nu+n_i)n_l/N$ |

There are two pair contractions and two factors of $1/2$ in the
correlator. This leaves $1/2$ on the full ordered pair grid, including
identical modes and momenta with $k=-k$ modulo a reciprocal vector.
The transfer sum already covers both directions. Keeping the two
momenta distinct allows nonreciprocal bands.

Before broadening, quantum detailed balance reads
$I(-E)=\exp(-E/k_BT)I(E)^{\mathsf T}$. For a complex channel the reverse
partner therefore uses $c^*$. The classical counterpart has unit factor.
Broadening a positive line spreads a tail to negative energy even at
zero temperature.

### Zero energy and moments

Equal-energy transfers survive subtraction of the mean. The sum over
the entire degenerate block gives the connected `zero_energy_weight`,
independent of basis within that block. Swim groups energies differing
by at most 32 double-precision machine epsilons times the larger energy.
The linewidth and bin width do not enter this comparison. Resolving
smaller splittings requires more accurate modes.

The three densities in `total` contain only nonzero transfers. Every
line of area $W$ at $E_0$ contributes the bin average

$$
 \frac{W}{\pi(b-a)}
 \left[\arctan\frac{b-E_0}{\delta}-\arctan\frac{a-E_0}{\delta}\right]
$$

on $[a,b)$, with $\delta$ the Lorentzian half-width. Both backends
form the vertices and line areas on the host. The CPU or CUDA kernel
sums these profiles in bounded batches. No neutron resampling or
frequency-dependent self-energy enters.

The two moments sum $W$ and $E_0W$ over the full signed line list.
The first sum includes connected zero transfer. The disconnected
elastic product of means is absent throughout. A finite plotting
window generally misses some area. In particular the signed first
moment of the original lines should be computed before applying the
Lorentzian tails. See [normalization](normalization.md#harmonic-raman-scattering).

## Checks and scope

When the exchange bonds make up the entire Hamiltonian,
$R_{xx}+R_{yy}+R_{zz}=H$ since $\hat d\cdot\hat d=1$ on every bond.
For stationary order the linear term of this sum vanishes, its pair
vertex is zero and its transfer vertex is diagonal with entries
$\epsilon_i$. Its mean is the harmonic internal energy per cell and
its only connected weight is

```math
 \frac1N\sum_i\epsilon_i^2 n_i(\nu+n_i)
 =(k_BT)^2\,\frac{C_V}{k_B},
```

with $C_V$ per cell. The coherent sum can be dark even when each
polarization separately produces both one- and two-magnon lines.

A second check uses a single dimer with
$J=\mathrm{diag}(0.6,-0.6,-1)$ and equal longitudinal fields $2S$.
Its two degenerate modes have $\epsilon=S\sqrt{9-0.6^2}$. The exchange
along the bond has pair coefficient $1.2S/\sqrt{9-0.6^2}$. Its positive
line at $2\epsilon$ has weight $S^2/6$ in the quantum vacuum.

This is the Gaussian response of the linear and quadratic optical
vertices. When the linear vertex vanishes, the direct pair response
can be the leading signal of order $S^2$. With a linear vertex the
one-magnon area starts at $S^3$. A cubic Hamiltonian vertex can convert
a one-magnon amplitude into a pair amplitude of order
$S^{3/2}\sqrt S/S=S$, the same order as the direct pair amplitude.
The harmonic calculation omits this interference and the corrections
to the single line. It has no two-magnon binding or resummation.

## Strict expansion through order S squared

`perturbative_raman` computes the first two powers in the **integrated**
connected intensity. Hold field divided by $S$ and $\tau/S=k_BT/S$
fixed. With $\lambda=S^{-1/2}$, suppressing constants, the expansion is

$$
 H/S=H_2+\lambda H_3+\lambda^2 H_4+\cdots,\qquad
 R/S^{3/2}=R_1+\lambda R_2+\lambda^2 R_3+\cdots .
$$

Here the subscript denotes the degree before contractions. Stationarity
eliminates the classical linear term in $H$. Gaussian parity eliminates
the term linear in $\lambda$ in the connected response. At order
$\lambda^2$ the full list of insertions is

| Optical vertices | Hamiltonian insertions |
| --- | --- |
| $R_2,R_2$ | none |
| $R_3,R_1$ and reverse | none |
| $R_2,R_1$ and reverse | one $H_3$ |
| $R_1,R_1$ | one $H_4$ or two $H_3$ |

Only connected contractions survive. The factors of $S$ are restored
below. `order_s3` comes from the linear vertex at both ends with free
propagation. `order_s2` is the sum of the table. Each loses one power
of $S$ as a density if the window and broadening also scale with $S$.

### Shifting the reference and contracting a single external leg

Put $`T_A=(t_A,t_A^*)^{\mathsf T}`$, assembled into the columns of $T$.
Let $M$ be the physical harmonic Hamiltonian matrix in the site Nambu
basis. The uniform one-point function per site
$`u=(\alpha,\alpha^*)^{\mathsf T}`$ obeys

$$
 M(0)u=-f_3,\qquad
 f_{3,i}=\left\langle\frac{\partial H^{\rm phys}_3}
                               {\partial a_{Li}^\dagger}\right\rangle_0
$$

in its particle block, with conjugate hole block. This follows by
requiring the linear term to vanish after the shift $a\to a+\alpha$
and contracting the two remaining fields in $H^{\rm phys}_3$.
Use the normal-ordered Hamiltonian, including any linear terms from
on-site contractions. The mean through order $S$ is the harmonic mean
above plus $T_A^\dagger u$. This mean is removed before taking the
connected product.

Shifting the quadratic optical operator changes its linear vertex by
$M_A(0)u$. The remaining change comes from contracting two fields in
the physical cubic optical operator. With $n_i=a_i^\dagger a_i$ and
cell labels implicit, that operator is

$$
 -\frac{1}{4S}\sum_{Li}\left[t_{Ai}a_i^\dagger n_i+
                  t_{Ai}^* n_i a_i\right]
 -\sqrt S\sum_{L,b} w_b^A
           (J_b^{+z}a_i^\dagger+J_b^{-z}a_i)n_j .
$$

The first term comes from the transverse spin length. Its creation
coefficient after contraction is
$-(2\rho_i t_{Ai}+\kappa_i t_{Ai}^*)/(4S)$, where
$\rho_i=\langle n_i\rangle_0$ and $\kappa_i=\langle a_i a_i\rangle_0$.
Each directed bond in the second term adds

$$
\begin{aligned}
 i:\ &-\sqrt S w_b^A J_b^{+z}\rho_j,\\
 j:\ &-\sqrt S w_b^A\left(J_b^{+z}\langle a_i^\dagger a_j\rangle_0+
                              J_b^{-z}\langle a_i a_j\rangle_0\right).
\end{aligned}
$$

Site $j$ is in the translated cell of the bond. The correlators carry
that phase. Denote the sum of all these changes by $\delta T$.
In the propagator the same shift generates a static quadratic matrix
from $H_3$. Add the single contraction of $H_4$, including quantum
normal-ordering terms, to obtain $\Sigma_{\rm stat}$. These are the
same one-point function and static insertion as in the
[equal-time expansion](equal_time.md).

### Combining the conversion and the two-magnon line

Write the uniform bare retarded resolvent as
$`G(z)=V_0\,\mathrm{diag}(\sigma_i/(z-x_i))V_0^\dagger`$, where
$x_i=\sigma_i\epsilon_{0a}$ and $\sigma_i=\pm1$. Its leading optical
response is $T^\dagger G T$. The one-line corrections are

```math
 \delta T^\dagger G T+T^\dagger G\,\delta T+
 T^\dagger G\,\Sigma_{\rm stat}\,G T .
```

For each signed two-mode transition in the harmonic table, write $E$
for its energy, $d$ for its row of six direct amplitudes and $W$ for
its occupation factor with the measure $\eta$ removed. The measure
is $1/(2N)$ for the two pair terms and $1/N$ for thermal transfer.
Define the cubic column $g$ by taking the same two-mode coefficient
in the derivative of the physical cubic Hamiltonian with respect to
the uniform Nambu field. Equivalently the coupling to the transition
from a uniform displacement $u$ is $g^\dagger u$. The uniform-leg
normalization is per cell, so $g$ includes the physical $-\sqrt S$
of the transverse-density vertex. These are the cubic amplitudes of
the dynamical self-energy.

For quantum statistics let $w$ be the forward occupation factor minus
its reverse, for example $1+n_i+n_j$ for creation and $n_l-n_i$ for
transfer. For classical statistics take $w=EW/\tau$. At nonzero $E$,
$W=w h(E)$ with

$$
 h(E)=\begin{cases}
 (1-e^{-E/\tau})^{-1}&\text{quantum},\\
 \tau/E&\text{classical}.
 \end{cases}
$$

Use the positive-energy step for $h$ at zero temperature. Contracting
the two-mode fluctuation with itself gives $\eta w/(z-E)$. At either
end the linear optical source can first propagate to the cubic vertex.
The sum of the remaining diagrams is consequently

$$
 \sum_{\rm transitions}
 \frac{\eta w}{z-E}
 \left[d^\dagger+T^\dagger G(z)g\right]
 \left[d+g^\dagger G(z)T\right].
$$

Expanding the brackets gives the bare pair or transfer line, both
mixed orderings, and the dynamical self-energy insertion exactly once.
Both $G$ factors have the same analytic argument. Replacing one by
its adjoint at complex $z$ would lose the repeated-pole structure.
Adding the harmonic pair spectrum again would count it twice.

### Taking the spectral weight, including coincident poles

For an observable tested against a smooth function $p$, the spectral
integral of a product of retarded denominators is

$$
 \prod_{j=0}^m (z-x_j)^{-1}
 \quad\longmapsto\quad (hp)[x_0,\ldots,x_m].
$$

For distinct poles this follows by partial fractions, with each
residue multiplied by $h(x_j)p(x_j)$. Square brackets are divided
differences. At coincidence they become derivatives, for example
$f[x,x]=f'(x)$ and $f[x,x,x]=f''(x)/2$. This includes the change in
occupation as well as the shift of the line. The product rule gives,
for example,

$$
 w(hp)[x,y,E]=w h[x,y,E]p(x)+w h[y,E]p[x,y]+W p[x,y,E].
$$

Swim combines the thermal factors before evaluation, as in the
imaginary-axis sums. It uses $p=1$ and $p(x)=x$ for the moments.
For a density bin, $p$ is the analytic bin average of a Lorentzian
centred at $x$. Within a span of $\delta/16$, differences of this
profile use its Taylor series through degree 17, including the exact
derivative limits. The physical width enters only in this profile.
There is no added width in the energy differences.

For a degenerate transfer $E=0$, $w$ vanishes while $W$ can remain
finite. Taking the limit above gives the connected area

```math
 \eta W\,[d+g^\dagger G(0)T]^\dagger[d+g^\dagger G(0)T].
```

This contributes to `zero_energy_weight` and `zeroth_moment` only.
A stable positive bare spectrum is required. A zero-energy transfer
between equal positive modes is allowed.

### Interpretation and independent tests

A shifted pole contributes a derivative of the line profile at fixed
order. If the shift is comparable to the width, the correction can be
larger than the leading peak on either side. Even `total` can have
negative bins. Swim preserves these signs. They indicate how well the
expansion resolves the chosen observable at this width. The calculation
does not resum the pole or predict an intrinsic linewidth.

The quantum test diagonalizes a small oscillator problem with the full
Holstein–Primakoff square roots and extracts the first two coefficients
from its transition sum. It includes an exact one-to-two resonance and
a nearby detuning. The classical test integrates the expanded Gibbs
measure in real canonical coordinates and evaluates the first moment
from the Poisson bracket. Further tests use the exchange-only trace,
folding into a larger cell, the spin scaling above and rebinning.

When $T c=0$ and the adjoint source also vanishes, the projected
response through $S^2$ reduces to the bare two-magnon result. Its
first relative $1/S$ correction is of absolute order $S$. This needs
the interactions of the two propagating magnons, higher optical
vertices and the corresponding line and conversion terms. It lies
outside this expansion.

### A finite square with two lines

Take a square Néel state with $S=1/2$ on a $4\times4$ torus, nearest-neighbour
exchange $J=1$, zero temperature and normalized crossed diagonals. A
$2\times2$ real-space cell and a $2\times2$ grid represent this torus.
Divide Swim's result for that four-site cell by two to quote the
weight per two-site magnetic cell.

For pinning $p>0$ put $a=2+p/2$ and $b=\cos k_x+\cos k_y$.
In the one-site rotated frame the energy is
$\epsilon_k=\sqrt{a^2-b^2}$ and the crossed pair amplitude is
$a(\cos k_x-\cos k_y)/(2\epsilon_k)$. Count the full 16 momenta.
Per two sites each contributes the amplitude squared divided by 16,
since the site count cancels the pair factor $1/2$. Six momenta are
dark. Eight have $|b|=1$ and $|\cos k_x-\cos k_y|=1$. Two have
$b=0$ and $|\cos k_x-\cos k_y|=2$. The two lines are therefore

| Energy | Area per two sites |
| --- | --- |
| $2\sqrt{a^2-1}$ | $a^2/[8(a^2-1)]$ |
| $2a$ | $1/8$ |

As $p$ tends to zero the total area approaches $7/24$ and the first
moment approaches $1/2+1/\sqrt3$. The numerical regression uses the
formulas at finite $p$ for every bin and both moments. It also checks that
$R_{xx}-R_{yy}$ gives four times the crossed weight. Both Raman
methods give the same answer here because the linear vertex vanishes.
