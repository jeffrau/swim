# Interacting free energy

For `self_consistent="quartic"`, see the
[Gaussian free energy](#self-consistent-quartic-free-energy) and
[its thermal response](#self-consistent-temperature-derivatives) below.

Without self-consistency, `interacting=True` on
[thermodynamics and free_energy](python.md#free-energy) includes the leading
interaction correction per magnetic cell. It evaluates the free energy
of the specified stationary order. Use a positive harmonic spectrum on
the full unshifted grid. The setter for the order does not impose
stationarity, so check the classical torque when supplying a trial state.
Any pinning field is part of the Hamiltonian. Use the same field and grid
when comparing candidate orders.

For the shift of a spiral wavevector, see the
[quantum pitch expansion](quantum_pitch.md). It uses the derivatives
of the zero-temperature energy on the relaxed classical branch.

## Expansion

Let $N$ denote the number of magnetic cells and $\tau=k_B T$. Count orders
at fixed $\tau/S$ and field divided by $S$. The classical term is of order
$S^2$, the harmonic correction of order $S$, and the following terms of
order $S^0$. For $\beta=1/\tau$ the connected expansion of $-\tau\log Z$
gives

```math
\delta F=\frac{\langle H_4\rangle_0}{N}
-\frac{1}{2N}\int_0^\beta d\lambda\,
  \langle T_\lambda H_3(\lambda)H_3(0)\rangle_{0,c}.
```

All contractions use the bare harmonic state. The odd expectation
$\langle H_3\rangle_0$ vanishes. A contraction within each cubic vertex
still leaves one line joining the vertices. Dropping this connected
diagram would remove the energy gain from the leading displacement.
For the zero-temperature limit, integrate at finite $\beta$ before
taking $\beta\to\infty$. Both ends of the imaginary-time interval
contribute.

## Quartic term

Let $A_k,B_k$ be the normal and pairing blocks of the single-contraction
quartic Hamiltonian, including the quadratic single-ion contact terms
$A_c,B_c$ from [normal ordering](equal_time.md). Exclude the cubic
displacement. Write $D_{ab}(k)=\langle a^\dagger_{ka} a_{kb}\rangle_0$
and $P_{ab}(k)=\langle a_{ka}a_{-kb}\rangle_0$. With the pairing block
multiplying two creation operators, the energy is

```math
 F_4=\frac{1}{2N}\mathrm{Re}\,\sum_{kab}
 \left[(A_k+A_c)_{ab}D_{ab}(k)+(B_k+B_c)_{ab}P_{ab}^*(k)\right].
```

Contracting the two remaining legs after one contraction counts each
pairing of four legs twice. An already quadratic contact term has just
one contraction, hence the extra copy inside the brackets. For example,
$K(S^z)^2$ leaves $K n^2=K(a^{\dagger 2}a^2+n)$ at this order. For an
unpaired oscillator of mean occupation $f$, this gives $K(2f^2+f)$ in
the quantum calculation and $2Kf^2$ classically.

## One line joining the cubic vertices

Contracting two legs of $H_3$ with the harmonic state gives a uniform
linear source. Include the single-ion source at the same order. Denote
the harmonic Nambu Hamiltonian by $M_k$. The leading local mean
$\alpha=\langle a\rangle$ solves the static equation for the negative
of this source. With $v=(\alpha,\alpha^*)^T$ per cell, completing the
square gives

$$
 F_{\rm tadpole}=-\tfrac12 v^\dagger M_0 v .
$$

This term is nonpositive for a stable reference. It is already included
in the result. A separate shift of the order to account for that same
displacement would count the energy change twice.

## Three lines joining the cubic vertices

Use a mode label $i=(q,r)$ and positive energy $e_i$. For the annihilator
of mode $i$ the local particle and hole coefficients on site $a$ are
$x_{ia}, y_{ia}$. Define the transverse exchange field acting on the
site density by

```math
 u_{ia}=\sum_m\left[
 J_{+z}(q)_{ma}^*\,x_{im}+J_{+z}(-q)_{ma}\,y_{im}\right].
```

For a creation leg $\bar i$, replace $(x,y,u)$ by $`(y^*,x^*,u^*)`$.
Define the symmetric vertex without the common factor $-\sqrt{S/N}$,

$$
 V(i,j,l)=\sum_a\sum_{\rm cyclic} u_{ia}(x_{ja}y_{la}+y_{ja}x_{la}).
$$

There are two classes of fully connected contraction. In the first
$k_-$ has momentum $-q-p$ and in the second $k_+$ has momentum $q+p$,
where $i=(q,r)$ and $j=(p,s)$. Both third legs use band $t$.

$$
 F_{\rm three\ magnon}=-\frac S{N^2}\sum_{i,j,t}
 \left[\frac{|V(i,j,k_-)|^2}{6}W_+(i,j,k_-)
 +\frac{|V(i,j,\bar k_+)|^2}{2}W_-(i,j,k_+)\right].
$$

The two time orderings cancel the factor $1/2$ of the cumulant. The
remaining factors are $1/3!$ for three interchangeable legs and $1/2!$
for two. The sums count ordered mode labels even when two energies or
momenta coincide. The second power of $N$ comes from the two vertices
and the normalization per cell.

For $a=e_i$, $b=e_j$, $c=e_k$ and Bose factors $x,y,z$ at these energies,

$$
W_+=\frac{1+x+y+z+xy+xz+yz}{a+b+c},\qquad
W_-=\frac{(1+x)(1+y)z-xy(1+z)}{a+b-c}.
$$

For nonzero temperature set $d=a+b-c$. Detailed balance rewrites $W_-$
as the larger of the two products in its numerator multiplied by
$(1-\exp(-|d|/\tau))/|d|$. At $d=0$ this last factor is $1/\tau$.
This is the finite weight of exactly degenerate states. No linewidth,
threshold or deleted grid point enters the sum.

At zero temperature $W_+=1/(a+b+c)$ and $W_-=0$. In the classical
limit both weights equal $\tau^2/(abc)$, as follows directly from
$-\langle H_3^2\rangle_{0,c}/(2N\tau)$ with commuting Gaussian fields.

The three-magnon sum is quadratic in the number of momenta. The CPU
and CUDA implementations precompute the exchange field and stream mode
pairs, using storage linear in $N$ at fixed cell size. A vanishing cubic
vertex removes the double sum. At zero temperature a number-conserving
harmonic vacuum also has zero three-magnon contribution.

## Temperature derivatives

The [thermodynamics interface](python.md#internal-energy-entropy-and-heat-capacity)
holds the Hamiltonian, ordered directions, grid and dipolar approach fixed.
In the strict expansion the harmonic energies, eigenvectors and vertices
are therefore constant. All temperature dependence is explicit. Write
$`f_1=\tau\,\partial_\tau f`$ and $`f_2=\tau^2\,\partial_\tau^2 f`$ for each
free-energy contribution $f$ per cell. From $U=\partial_\beta(\beta F)$
and $C=\partial_T U$ we have

$$
 U_f=f-f_1,\qquad
 \frac{\mathcal S_f}{k_B}=-\frac{f_1}{\tau},\qquad
 \frac{C_f}{k_B}=-\frac{f_2}{\tau}.
$$

The subscript $2$ denotes the ordinary second derivative multiplied by
$\tau^2$. In particular $(fg)_2=f_2g+2f_1g_1+fg_2$. This rule lets us
evaluate the three thermal weights in one pass over the mode pairs.
For a self-consistent spectrum the modes themselves change with
temperature. This section applies only to bare harmonic and strict
perturbative results.

### Harmonic modes

Set $x_i=e_i/\tau$ and $n_i=(\exp x_i-1)^{-1}$. Differentiating the
thermal part $\tau\sum_i\log(1-e^{-x_i})/N$ gives

$$
 \begin{aligned}
 U_0 &= E_{\rm ground}+\frac1N\sum_i e_i n_i,\\
 \frac{\mathcal S_0}{k_B}&=\frac1N\sum_i
     [x_i n_i-\log(1-e^{-x_i})],\\
 \frac{C_0}{k_B}&=\frac1N\sum_i x_i^2 n_i(1+n_i).
 \end{aligned}
$$

Here $E_{\rm ground}$ includes the classical, normal-ordering and
zero-point terms. Keeping these constants out of the entropy sum
preserves exponentially small thermal contributions. For the interaction
diagrams we also need

$$
 n_1=xn(1+n),\qquad n_2=n_1[x(1+2n)-2].
$$

For small $x$ the bracket is $x^2/6-x^4/360+x^6/15120-\cdots$.
Using the series avoids subtracting two numbers close to two.
On a finite grid with positive modes the quantum limit at $T=0$ gives
$U=F$ and zero entropy and heat capacity for every contribution.

### Quartic and displacement terms

Collect the bare normal and anomalous contractions in $G$. Define the
pairing $Y:G$ by the real momentum and site sum in the quartic formula
above with prefactor $1/N$. Write $Y=Y_c+\Sigma[G]$ for the quadratic
contact and the linear single-contraction map. Interchanging the two
Wick contractions leaves the quartic energy invariant, so
$\Sigma[G]:H=\Sigma[H]:G$. It follows that

$$
 \begin{aligned}
 F_4 &= Y_c:G+\tfrac12\Sigma[G]:G,\\
 (F_4)_1 &=Y:G_1,\\
 (F_4)_2 &=Y:G_2+\Sigma[G_1]:G_1 .
 \end{aligned}
$$

To obtain $G_r$, replace the Bose factors at both momenta by $n_r$.
The vacuum and commutator constants have zero derivative. Keep $Y_c$
in $Y$ in both lines. For instance, differentiating $K(2n^2+n)$
gives $(F_4)_2=K[(4n+1)n_2+4n_1^2]$.

The displacement solves a temperature-independent linear system, so
$v_r$ follows from the same solve with the differentiated source.
A constant single-ion source contributes only to $v$. Differentiating
the completed square gives

```math
 \begin{aligned}
 (F_{\rm tadpole})_1&=-\mathrm{Re}\, v_1^\dagger M_0 v,\\
 (F_{\rm tadpole})_2&=-\mathrm{Re}\, v_2^\dagger M_0 v
                       -v_1^\dagger M_0 v_1 .
 \end{aligned}
```

### Resonant three-magnon weight

Apply the product rule directly to the polynomial in $W_+$. For $W_-$,
use $W_-=w g$, where $w$ is the larger occupation product above.
Its choice depends only on the sign of $d=a+b-c$. With $u=|d|/\tau$,

$$
 g=\frac{1-e^{-u}}{|d|},\qquad
 g_1=-\frac{e^{-u}}{\tau},\qquad
 g_2=\frac{(2-u)e^{-u}}{\tau}.
$$

At exact resonance these three entries become $(1,-1,2)/\tau$.
For example, $(W_-)_2=(w_2-2w_1+2w)/\tau$ at $d=0$.
The explicit $\tau$ dependence of the imaginary-time interval matters
even when the two occupation products coincide. For small detuning,
evaluate the numerator of $g$ with `expm1`. The CPU and CUDA sums
include all resonant pairs with their original multiplicities.

### Classical limit

In the [classical normalization](classical.md#entropy-and-heat-capacity)
the harmonic thermal term is $F_{\rm th}=\tau\sum_i\log(e_i/\tau)/N$.
For $n_s$ spins per cell this gives $U_0=E_{\rm cl}+n_s\tau$,
$\mathcal S_0/k_B=n_s-F_{\rm th}/\tau$ and $C_0/k_B=n_s$.
A constant rescaling of the phase-space measure shifts the entropy
by a constant and leaves the heat capacity unchanged.

Each contraction scales as $\tau$, the displacement scales as $\tau$,
and both three-line weights are $\tau^2/(abc)$. With no quantum contact
terms, every strict classical correction is proportional to $\tau^2$.
Thus at positive temperature

$$
 \delta U=-\delta F,\qquad
 \frac{\delta\mathcal S}{k_B}=\frac{\delta C}{k_B}
 =-\frac{2\delta F}{\tau}.
$$

## Checks of the perturbative expansion

* **Displaced oscillator.** For $H_3=-n_2(g a_1^\dagger+g^*a_1)$,
  the exact shift is $-|g|^2\langle n_2^2\rangle/e_1$. The tadpole
  supplies the square of the mean and the three-line diagram supplies
  the variance. A separate two-mode trace tests $e_2=2e_1$ and nearby
  detunings.
* **Spin partition functions.** Diagonalizing spin ladders at increasing
  spin length and extracting like powers gives independent coefficients
  for an anisotropic dimer and a tilted single-ion tensor. This tests
  both $T=0$ and $T>0$ without a boson-vertex calculation.
* **Longitudinal derivative.** For a local field $-h_a S_a^z$ along
  the fixed order, $\partial\delta F/\partial h_a=\delta\langle n_a\rangle$.
  Compare with the density correction including $|\alpha_a|^2$. Changing
  a transverse field would also change the stationary order.
* **Internal energy.** Fourier-transform the complete equal-time spin
  tensor back to the bonds and include the field energy. The result
  must equal $`F-\tau\,\partial F/\partial\tau`$ through the retained order.
  This checks energy constants that a field derivative can miss.

## Self-consistent quartic free energy

Choose `self_consistent="quartic"` and call `calc.quartic_free_energy()`
or `calc.quartic_thermodynamics()`. The C++ solver has the same two methods.
All terms are per magnetic cell. The ordered spin directions are held fixed.
The Gaussian state has zero one-point function. This approximation omits
all of $H_3$, including any linear source from normal ordering. It requires
a stable dressed grid. The bare spectrum can be unstable.

This is the objective used for [order relaxation](python.md#relax-the-order-at-fixed-pitch).
An iterated tadpole changes the fixed point and excludes these
centred energy calls. On a centred one-loop reference the separate
[interacting energy](python.md#free-energy) adds the remaining
tadpole and connected cubic vacuum terms to the Gaussian result.
The self-consistent temperature derivatives below apply to the
Gaussian objective at fixed directions.

The result at the fixed point is the free energy of the dressed quadratic
Hamiltonian, including the classical and normal-ordering constants, **minus
the expectation of the normal-ordered four-boson interaction**. Already
quadratic single-ion terms enter the spectrum once. Subtracting them again
would give an incorrect molecular field.

### Quadratic convention

Use $N$ momenta, $\tau=k_B T$ and the per-cell energy $e_{\rm cl}$ of the
ordered spins. Write the retained Hamiltonian as

$$
H=N(e_{\rm cl}+c_{\rm ion})+Q[M]+Q[C]+V_4 .
$$

Here $M$ is the bare spin-wave matrix, $V_4$ contains exactly four
normal-ordered boson operators and $C$ contains the quadratic contacts
arising at the same order as $V_4$. For any shift $X=(A_X,B_X)$ define

$$
Q[X]=\sum_{kab}\left[
 (A_X)_{ab}(k)a^\dagger_{ka}a_{kb}
 +\frac12\left((B_X)_{ab}(k)a^\dagger_{ka}a^\dagger_{-kb}
              +{\rm h.c.}\right)\right].
$$

For a genuine on-site term $\mathbf S_i^T J_i\mathbf S_i/2$ the bare
constant and the two diagonal contacts, in the circular basis, are

$$
 c_{\rm ion}=\frac{S}{2}\sum_i J_{-+,i},\qquad
 (A_C)_{ii}=\frac{J_{zz,i}-J_{+-,i}}{2},\qquad
 (B_C)_{ii}=-\frac{J_{++,i}}4.
$$

Sum contributions if a site occurs more than once. The input convention
for `add_single_ion(i, K)` is $J_i=2K$. See [single-ion normal ordering](equal_time.md#single-ion-anisotropy).
A translated bond remains a bond when its displacement wraps to zero on
a short grid. In classical statistics $c_{\rm ion}=0$ and $C=0$.

Take $G=(D,P)$ with $D_{ab}(k)=\langle a^\dagger_{ka}a_{kb}\rangle$
and $P_{ab}(k)=\langle a_{ka}a_{-kb}\rangle$. The real pairing

```math
 X:G=\frac{\langle Q[X]\rangle}{N}
 =\frac1N\mathrm{Re}\,\sum_{kab}
 \left[(A_X)_{ab}(k)D_{ab}(k)+(B_X)_{ab}(k)P^*_{ab}(k)\right]
```

counts each anomalous contraction and its conjugate with weight $1/2$.
This convention works also at self-inverse momenta and for nonreciprocal
bands. In the solver $D_{ab}(k)$ is `yy[-k](b,a)` and $P_{ab}(k)$ is
`yx[-k](a,b)` with the grid indices wrapped periodically.

### Stationarity

Let $\Phi[G]=\langle V_4\rangle_G/N$ for a centred Gaussian state.
Write $\Sigma_4[G]$ for the matrix obtained by contracting one pair of
legs in $V_4$. Each Wick pairing of four legs is a product of two
contractions. Varying either factor leaves the other as the coefficient
of the corresponding quadratic operator. Consequently

$$
 \delta\Phi=\Sigma_4[G]:\delta G,\qquad
 \Sigma_4[G]:G=2\Phi[G].
$$

The second relation follows by scaling all contractions together.
The same argument gives $C:G$ with coefficient one for a quadratic contact.

Let $f_2[M+X]$ be the free energy per cell of $Q[M+X]$, and let $G_X$
be its covariance. The derivative of the log partition function gives
$\delta f_2=G_X:\delta X$. Introduce independent $X$ and $G$ in

$$
 \mathcal F[G,X]=e_{\rm cl}+c_{\rm ion}+f_2[M+X]
                +\Phi[G]+(C-X):G .
$$

With $G=G_X$ this is the Gaussian expectation of $H$ per cell minus
$\tau$ times the entropy per cell. Before eliminating either variable,

$$
 \delta\mathcal F=(G_X-G):\delta X+
                (C+\Sigma_4[G]-X):\delta G .
$$

The stationary equations therefore set $G=G_X$ and

$$
 \boxed{R=C+\Sigma_4[G_X]-X=0.}
$$

This is exactly the residual used by the quartic solver. `tdM` holds $X$,
the normal and anomalous residual arrays hold $R$, and each diagonalization
uses `tM + tdM`. Bond sums, the momentum-space sum and the Ewald FFT
evaluate the same contraction. Mixing, Anderson and Broyden change the
steps taken to the root. The initial shift only seeds the solve. A physical
pinning field stays in $e_{\rm cl}$ and $M$.

The zero-temperature limit uses the Gaussian ground state of the positive
quadratic Hamiltonian. The independent-variable derivation avoids assuming
that every change of the quadratic spectrum changes its vacuum. The joint
functional is stationary in $G,X$. Judging stability requires variations of
the physical Gaussian state on the chosen branch. Convergence alone proves
neither a minimum nor uniqueness.

### Check for an arbitrary exchange bond

For one bond counted once, set $Z=J_{zz}$, $t=J_{+-}$, $w=J_{++}$.
Use $n_i=\langle a_i^\dagger a_i\rangle$, $p_i=\langle a_i a_i\rangle$,
$u=\langle a_i^\dagger a_j\rangle$ and $v=\langle a_i a_j\rangle$.
Wick contraction of the density product and the two transverse spin
operators through the cubic term in each spin gives

```math
\begin{aligned}
 \Phi_{ij}={}&Z(n_i n_j+|u|^2+|v|^2)\\
 &-\tfrac12\mathrm{Re}\big[
 t\{2(n_i+n_j)u+p_i^*v+p_jv^*\}\\
 &\hspace{36mm}{}+w\{2(n_i+n_j)v^*+p_i^*u^*+p_j^*u\}\big].
\end{aligned}
```

Treating a complex contraction and its conjugate as independent when
taking derivatives gives the four coefficients used in the bond sum,

```math
\begin{aligned}
 \partial_u\Phi_{ij}
 &= Zu^*-\tfrac12t(n_i+n_j)-\tfrac14(w^*p_i+wp_j^*),\\
 \partial_{v^*}\Phi_{ij}
 &= Zv-\tfrac14(t^*p_i+tp_j)-\tfrac12w(n_i+n_j),\\
 \partial_{n_i}\Phi_{ij}
 &= Zn_j-\mathrm{Re}(tu+wv^*),\\
 2\partial_{p_i^*}\Phi_{ij}
 &= -\tfrac12(tv+wu^*).
\end{aligned}
```

The last factor of two accounts for the two identical on-site legs.
Reversing the bond supplies the other endpoint. The complex coefficients
allow for local axes, anisotropic exchange and antisymmetric exchange.

### Spectrum and counterterm

Let $\widetilde A=A_M+A_X$ and let $\epsilon_{k\nu}>0$ be the dressed
positive energies. The quantum subtotal `gaussian` is

```math
 f_{\rm G}=e_{\rm cl}+c_{\rm ion}
 -\frac1{2N}\sum_k\mathrm{Tr}\,\widetilde A_k
 +\frac1{2N}\sum_{k\nu}\epsilon_{k\nu}
 +\frac{\tau}{N}\sum_{k\nu}\log(1-e^{-\epsilon_{k\nu}/\tau}).
```

At zero temperature the final term vanishes. The trace subtracts the
commutator introduced by writing the **dressed** quadratic operator in
Nambu form. The classical convention instead gives

$$
 f_{\rm G}^{\rm cl}=e_{\rm cl}
       +\frac{\tau}{N}\sum_{k\nu}\log(\epsilon_{k\nu}/\tau).
$$

For either statistic the exact fixed-point value is

$$
 \boxed{F_{\rm SC}=f_{\rm G}-\Phi[G_X]
                  =f_{\rm G}-\tfrac12(X-C):G_X.}
$$

A numerical solve accepts a small residual. Swim evaluates the original
variational functional on that same state, using

$$
 \text{counterterm}=\Phi[G_X]+(C-X):G_X
             =\tfrac12(R-X+C):G_X .
$$

This last identity holds for any trial shift. Keeping the residual term
avoids a spurious contribution linear in the remaining error of the
iteration. The solver contracts the final residual before releasing the
work arrays and saves one scalar. This costs $O(N n_s^2)$ operations for
$n_s$ sites per cell and needs no extra diagonalization. The CPU and CUDA
builds share this final host reduction. The FFT contraction in the quartic
iteration uses Eigen on CPU and cuFFT on CUDA.

### Limits and checks

Scale $C$ and $V_4$ by a common $\lambda$. When the bare spectrum is
stable, the first-order change of $f_2$ is $X:G_0$. This cancels the
subtraction of $Q[X]$ in $\mathcal F$, leaving
$\lambda(C:G_0+\Phi[G_0])$. This is the [strict quartic correction](#quartic-term).
The two cubic diagrams are absent at every iteration.

For one ion with $H=-hS^z+K(S^z)^2$, write $n=\langle a^\dagger a\rangle$
on the number-conserving branch. The quantum solution obeys

$$
 \epsilon=h-2KS+K+4Kn,\quad
 n=(e^{\epsilon/\tau}-1)^{-1},\quad
 F_{\rm SC}=KS^2-hS+\tau\log(1-e^{-\epsilon/\tau})-2Kn^2 .
$$

The $K$ in the spectrum is the commutator from normal ordering.
Subtracting $Kn$ again would change the stationary equation.
Classically $\epsilon=h-2KS+4Kn$ and $n=\tau/\epsilon$. The functional
along the occupation direction is

$$
 F(n)=KS^2-hS+(h-2KS)n+2Kn^2-\tau(1+\log n).
$$

For $S=1$, $K=-0.1$, $h=0.4$ and $\tau=0.15$, the two roots
$\epsilon=0.3\pm\sqrt{0.03}$ are both positive. The curvature
$4K+\tau/n^2$ is positive at the higher energy and negative at the lower
one. The latter state is unstable along this direction.

At a stationary solution and fixed spin directions, varying an independent
longitudinal field gives $-\partial F_{\rm SC}/\partial h_i=S-n_i$.
The entropy follows from the dressed oscillators, since the implicit
variation of the self-consistent state drops out at stationarity. A
separate check uses the ordered equal-time tensors, including the Bragg
term, to reconstruct the expectation of the original spin Hamiltonian
through quartic order. This must give $`F_{\rm SC}-\tau\,\partial_\tau F_{\rm SC}`$
on the same branch and finite grid.

## Self-consistent temperature derivatives

Use [quartic thermodynamics with derivatives](python.md#self-consistent-heat-capacity)
on a single stationary branch. Hold the ordered directions, Hamiltonian,
grid, dipolar approach and physical pinning fixed. The quartic mean fields
follow the branch as $\tau=k_B T$ changes. The initial stabilizing shift
is absent from the equations. All expressions below are per magnetic
cell and omit the cubic Hamiltonian.

### Entropy and energy

Let $H=M+X$ denote the dressed quadratic matrix and $G=G(H,\tau)$
its normal and anomalous covariance. A prime denotes a **total**
temperature derivative with respect to $\tau$. In the
[stationary functional](#stationarity) the two implicit derivatives have
coefficients $G_X-G$ and $C+\Sigma_4[G]-X$. Both vanish at the solution.
Consequently

$$
 s=\frac{\mathcal S}{k_B}=-F_{\rm SC}'=-\left.\partial_\tau f_2(H,\tau)\right|_H,
 \qquad U=F_{\rm SC}+\tau s .
$$

Use the functional with $G$ and $X$ independent when taking this derivative.
In particular the value $f_{\rm G}-\Phi$ is only guaranteed on the
solution. Differentiating the two terms of that expression at fixed
$X$ while changing the contractions would introduce a spurious term.

Thus $s$ is the entropy of the dressed oscillators. Use the harmonic
mode sums above with the **dressed** positive energies $\epsilon_i$.
The internal energy is the oscillator internal energy including all
constants, plus the same counterterm as in the free energy. Equivalently,

$$
 U=e_{\rm cl}+c_{\rm ion}+(M+C):G+\Phi[G].
$$

This is a useful independent check with the equal-time spin correlations.
The shortcuts for $s$ and $U$ need no response solve.

### Linear response of the Gaussian state

Define the fixed-matrix thermal source $B=\tau(\partial_\tau G)_H$,
the linear covariance response $L[Z]=D_H G[Z]$, and the induced shift
$Y=\tau X'$. Because $\Sigma_4$ is linear in $G$, differentiating the
fixed-point equation gives

$$
 \tau G'= B+L[Y],\qquad
 \boxed{(I-\Sigma_4 L)Y=\Sigma_4[B].}
$$

The contact $C$ stays in the dressed matrix and has zero derivative.
No derivative of a mixing fraction, Anderson history, or Broyden update
appears. Different solvers give the same response when they reach the
same branch.

The same operator acts for other uniform parameter changes at fixed
order. For example, if $\lambda$ changes $M,C,\Sigma_4$ at fixed
temperature, then

```math
 (I-\Sigma_4 L)\,\partial_\lambda X =
 \partial_\lambda C + (\partial_\lambda\Sigma_4)[G]
 +\Sigma_4\big[L[\partial_\lambda M]\big].
```

Only the drive changes. The internal response routines accept an arbitrary
quadratic insertion, a covariance variation and a packed right-hand side.
A perturbation that also rotates the classical order would require the
corresponding additional equations.

For quantum statistics construct $B$ by replacing each thermal occupation
by $x_i n_i(1+n_i)$ for $x_i=\epsilon_i/\tau$, leaving out the constant
vacuum contractions. For classical statistics $B=G$. The insertion
$L[Z]$ is the static quadratic insertion in the [equal-time
correlator](equal_time.md). In the signed mode basis let $e_i$ be
$\epsilon_{ki}$ or $-\epsilon_{-k,i}$ and $s_i=\mathrm{sgn}(e_i)$.
Write $V$ for the transformation from these modes to the site Nambu
basis. For the covariance with the annihilator on the left, the
variation is $V D V^\dagger$ with

```math
 D_{ij}=s_i s_j\, (V^\dagger Z V)_{ij}
 \frac{n_B(e_i)-n_B(e_j)}{e_i-e_j}.
```

Use $n_B(-e)=-1-n_B(e)$ in the quantum case. Repeated poles use
$n_B'(e)=-n_B(e)[1+n_B(e)]/\tau$ exactly. In the classical case the
entire signed kernel becomes $`-\tau/(|e_i|\,|e_j|)`$.
The unit commutator has zero variation. This construction includes
changes of the mode vectors, stays well defined within degenerate
subspaces and allows distinct spectra at opposite momenta.

### Heat capacity

The mixed derivative of the Gaussian free energy obeys
$D_H s[Z]=-(\partial_\tau G)_H:Z$ since $D_H f_2[Z]=G:Z$. Thus

$$
 \boxed{\frac{C_{\rm heat}}{k_B}=\tau s'
     =c_{\rm fixed}-\frac{B:Y}{\tau}.}
$$

This contraction uses the real normal and anomalous pairing defined above.
It includes the response of the entire grid without tracking individual
band labels. The two terms are returned as `fixed_heat_capacity` and
`response_heat_capacity`. For quantum statistics,

$$
 c_{\rm fixed}=\frac1N\sum_i x_i^2 n_i(1+n_i),\qquad
 \frac{C_{\rm heat}}{k_B}
 =\frac1N\sum_i x_i^2 n_i(1+n_i)
 \left(1-\frac{\tau}{\epsilon_i}\epsilon_i'\right).
$$

For classical statistics the corresponding expressions are

$$
 s=n_s-\frac1N\sum_i\log(\epsilon_i/\tau),\qquad
 \frac{C_{\rm heat}}{k_B}
 = n_s-\frac1N\sum_i\frac{\tau}{\epsilon_i}\epsilon_i'.
$$

At zero temperature on a regular positive quantum branch, $U=F_{\rm SC}$
and both $s$ and $C_{\rm heat}$ vanish. No solve is needed for a zero drive.
At a jump between branches these local derivatives do not include latent
heat or select the equilibrium state.

### Solving and checking the response

The response is real-linear because the contractions contain complex
conjugation. Swim uses restarted GMRES with $\mathrm{Re}(u^\dagger v)$,
two orthogonalization passes and at most 20 basis steps per restart.
Finite bonds use the same short list of Fourier coefficients as the
nonlinear iteration. Direct sums and Ewald FFT use the full two upper
Nambu blocks. The operator acts on the existing dressed modes without
rediagonalizing the system or overwriting the accepted shift. Both builds
use the host mode contractions and linear solver. FFT contractions use
Eigen on CPU and cuFFT on CUDA.

For $A=I-\Sigma_4 L$ and $b=\Sigma_4[B]$, `response_residual` is the
recomputed $`\|b-AY\|_2/\|b\|_2`$. The independent `response_gain` is
$`\|Y\|_2/\|b\|_2`$. A large gain means strong amplification of this
particular perturbation. Other directions, including undriven null
directions, can remain invisible. A zero drive returns zero for both
diagnostics. A singularity encountered in the solve or failure to reach
the requested response tolerance raises an error. Entropy and internal
energy can still be read separately.

These are derivatives of the stationary equations evaluated at the
accepted state. At finite nonlinear residual $R$, the chain rule for the
variational functional would leave a term $R:G'$ in $dF/d\tau$.
The state and its derivative can both be sensitive to small errors
near a merger. Check the nonlinear `quartic_tol` separately from
`response_tol` and verify that the same branch is traced as the
tolerances change.

### One-ion instability

For the [axial ion](#limits-and-checks) above, $X=C+4Kn$ and
$\epsilon'=4Kn'$. Put $v=n(1+n)$ for quantum statistics and $v=n^2$
classically. In both cases

$$
 n'=v\left(\frac{\epsilon}{\tau^2}-\frac{4Kn'}{\tau}\right),\qquad
 \frac{C_{\rm heat}}{k_B}=\epsilon n'
      =\frac{(\epsilon/\tau)^2v}{1+4Kv/\tau}.
$$

The numerator is the fixed-spectrum result. The denominator can vanish
even at a finite excitation energy. For the classical example
$K=-0.1$, $h=0.4$, $S=1$, one has
$\epsilon=0.3\pm\sqrt{0.09-0.4\tau}$ and
$C_{\rm heat}/k_B=\epsilon/(2\epsilon-0.6)$.
At $\tau=0.15$ the two values are $1.3660254$ and $-0.3660254$.
The negative value diagnoses the unstable stationary solution here.
At $\tau=0.225$ the roots merge at $\epsilon=0.3$ and the driven
linear system is singular.
