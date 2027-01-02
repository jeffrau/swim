# Quantum correction to a spiral pitch

[Rotating frames](rotating_frame.md) · [Interacting energy](free_energy.md) · [Equal-time correlations](equal_time.md)

**Both shifts come from derivatives at the classical minimum.** The
first uses the harmonic vacuum torque. The second also needs the
harmonic curvature, the third derivative of the classical energy and
the interaction torque. Swim obtains the last of these from equal-time
spin correlations. A nearby trial pitch may have unstable spin waves.

[Expansion](#expansion-of-the-optimum) · [Stability](#why-a-local-calculation-is-possible) · [Reference spins](#relaxing-the-reference-spins) · [Harmonic derivatives](#harmonic-derivatives) · [Interaction derivative](#interaction-derivative) · [Worked check](#reconstruct-both-shifts-from-the-example)

## Example

Start with a single-axis spiral near a classical minimum. The following
single-layer example uses the exchange constants of Cs₂CuCl₄ in meV.
The two primitive translations have positive components along $b$ and
opposite components along $c$. The pitch along $b$ in turns is the **sum**
of the two primitive components.

```python
import numpy as np
import swim as sw

m = sw.spin_model([[.5, -.8146444064677271, 0], [.5, .8146444064677271, 0]])
m.add_site([0, 0, 0], order=[1, 0, 0])
m.add_exchange(0, 0, [1, 1, 0], .374)
for d in ([1, 0, 0], [0, 1, 0]):
    m.add_exchange(0, 0, d, [[.128, -.020, 0], [.020, .128, 0], [0, 0, .128]])

seed = m.rotating_frame(q=[.275, .275], axis=[0, 0, 1], frame="primitive")
s = seed.minimize_pitch(spin=.5, tol=1.e-13)
c = sw.calculation(s, grid=12, pinning=5.e-6)
r = c.quantum_pitch(order=2)
print(r.classical_q.sum(), r.shift_1.sum(), r.shift_2.sum(), r.q.sum())
np.testing.assert_allclose(r.q.sum(), .51896856018, atol=1.e-10, rtol=0)
```

The small grid makes this example quick to run. For a convergence study
increase the grid and vary the regulator. `s.minimize_pitch()` searches
locally over all primitive pitch components and all reference spins with
the axis fixed. Repeat with distinct seeds to compare competing branches.
`s.minimize()` still holds the pitch fixed. If the stationary pitch and
order are already known, pass them straight to `sw.calculation`.

`c.quantum_pitch()` computes the first shift. `order=2` adds the next one
and can cost a double momentum sum. Both use the specified classical
order, or the order prepared at the specified pitch with
`order="minimize"`. The shifts already contain the powers of $S$.
The result keeps the input reciprocal frame and lift. Energy derivatives
are per reference cell in **primitive turns**, regardless of the input
frame. The calculation and its spectra remain at the classical pitch.

## Expansion of the optimum

Use $u$ for the $p$ independent pitch components in turns per primitive
translation, with $p=1,2,3$. Let $x$ describe the reference spins. At
each pitch, consider the **classical** stationary branch $x(u)$ through
the chosen minimum. Derivatives of an energy on this branch include the
motion of the reference spins. We will obtain that motion by implicit
differentiation at $u_0$.

At zero temperature the energy per reference cell on this branch is

$$
E(u)=S^2 e_0(u)+S e_1(u)+e_2(u)+O(S^{-1}).
$$

Count powers at fixed external field divided by $S$. The energy of the
co-rotating pinning field on the classical state is constant along the
branch, so we can omit it from $e_0$. The coefficients $e_1$ and $e_2$
include the effect of the chosen regulator on the spin waves.

For **one** pitch coordinate $Q$, write
$Q_\star=Q_0+Q_1/S+Q_2/S^2+O(S^{-3})$. Expanding $E'(Q_\star)=0$ at
$Q_0$ and using $e_0'(Q_0)=0$ leaves two equations, at orders $S$ and
$S^0$ respectively,

$$
\begin{aligned}
0&=e_0''Q_1+e_1',\\
0&=e_0''Q_2+\tfrac12 e_0'''Q_1^2+e_1''Q_1+e_2'.
\end{aligned}
$$

Thus

$$
Q_1=-\frac{e_1'}{e_0''},\qquad
Q_2=-\frac{e_2'+e_1'' Q_1+\tfrac12 e_0''' Q_1^2}{e_0''}.
$$

All derivatives on the right are at $Q_0$. The second line explains
why the interaction energy alone cannot give the second shift. The
first shift has already changed the classical and harmonic torques.

### Vector form and the returned values

Swim uses the actual energy contributions
$E_0=S^2e_0$, $E_1=Se_1$, $E_2=e_2$. Define the derivatives at $u_0$ by

$$
K=\nabla^2 E_0,\quad T=\nabla^3 E_0,\quad
g_1=\nabla E_1,\quad H_1=\nabla^2 E_1,\quad g_2=\nabla E_2 .
$$

To obtain the vector equations, set $s=u-u_0$ and expand the
gradient along the stationary branch. Keeping terms through order
$S^0$ for $s=O(1/S)$ gives

```math
 0=K s+g_1+\tfrac12 T[\,\cdot\,,s,s]+H_1s+g_2+O(S^{-1}).
```

Inserting $s=s_1+s_2$ and separating the orders gives two linear
systems with the same relaxed stiffness,

```math
\begin{aligned}
K s_1 &= -g_1,\\
K s_2 &= -g_2-H_1s_1-\tfrac12 T[\,\cdot\,,s_1,s_1],\\
u_\star &= u_0+s_1+s_2+O(S^{-3}).
\end{aligned}
```

Here $`T[\,\cdot\,,w,w]_i=\sum_{jl}T_{ijl}w_jw_l`$. The increments
$s_1$ and $s_2$ include their factors of $1/S$ and $1/S^2$.
**Do not divide the returned shifts by spin again.**

| Quantity | Result field | Coordinates |
|---|---|---|
| $K$ | `stiffness` | Primitive turns |
| $g_1$, $H_1$ | `harmonic_gradient`, `harmonic_curvature` | Primitive turns |
| $g_2$ | `interaction_gradient` | Primitive turns |
| $u_0$, $s_1$, $s_2$, $u_\star$ | `classical_q`, `shift_1`, `shift_2`, `q` | Input `frame` |

At first order the second shift, harmonic curvature and interaction
gradient are `None`. In either case the derivatives refer to energy
per reference cell. A change of basis transforms the increments before
adding them to the original pitch. For row vectors, pad a primitive
increment with zeros along open directions and multiply on the right by
$B_{\rm prim} B_{\rm input}^{-1}$, where the rows of each $B$ are the
corresponding reciprocal basis vectors. This preserves the specified
reciprocal lift.

For the scalar expansion see [Dalidovich et al., Eqs. (27)–(30) and
Appendix A](https://arxiv.org/pdf/cond-mat/0601486). For the breakdown
of perturbation theory near small stiffness see
[Du et al.](https://arxiv.org/abs/1506.05211).

## Why a local calculation is possible

There are three separate tests.

1. **Local stationarity.** The classical torque on every reference
   spin vanishes. This removes terms linear in the bosons.
2. **Pitch stationarity.** The classical energy has zero slope under
   a change of the pitch. This selects the expansion point.
3. **Stability.** The quadratic energy must have no negative directions
   on the full unpinned grid. The reference cell and pitch must also
   have positive curvature after removing the common phase.

For a planar Bravais spiral with isotropic exchange the fields from
neighbors at $d$ and $-d$ add along the local spin for **any** pitch.
It can therefore pass the first test and fail either of the others.
With $J(k)=\sum_d J(d)e^{2\pi i k\cdot d}$, the in-plane and
out-of-plane stiffnesses are proportional to

$$
\tfrac12[J(k+u)+J(k-u)]-J(u),\qquad J(k)-J(u).
$$

Consider a chain with $J_2=1$, $J_1=-4\cos(2\pi/5)$ and $20$ cells.
Its minimum $u_0=1/5$ is on the grid. At $k=u_0$ the second stiffness
is negative for both $u=0.199$ and $u=0.201$. A centered difference of
the unpinned spin-wave energy would try to use two unstable states.
At $u_0$ itself the bare grid has zeros at $0,\pm u_0$ and no negative
directions. Both pitch shifts can be computed there with positive pinning.

A stable interval is possible too. For example, easy-plane exchange can
give a positive out-of-plane stiffness. If every mode except the
symmetry-protected phase mode has strictly positive stiffness on a
finite grid, continuity preserves that property over a sufficiently
small interval. The algorithm needs no estimate of the interval.
At fixed positive pinning the quadratic form is positive definite at
the minimum and has well-defined local derivatives. Removing the
regulator and increasing the system size are separate limits.

## Differentiating the rotating Hamiltonian

Let $R$ and $d$ be integer cell coordinates, $a,b$ site indices and
$Lv=\hat n\times v$ for the fixed unit spiral axis $\hat n$. Write
$`U_d(u)=\exp(2\pi u\cdot d\,L)`$. The Hamiltonian must admit continuous
rotations about this axis. In solver spin coordinates its summed
directed bonds and effective fields obey

$$
[J_{ab}(d),L]=0,\qquad Lh_a=0,\qquad
J_{ba}(-d)=J_{ab}(d)^T,\qquad h_a=g_a^T B_a.
$$

A discrete half turn alone would allow more exchanges. A pitch
derivative requires the continuous family. Let $R_a$ be an orthogonal,
right-handed local frame whose last column is the unit reference spin
$z_a$. Write the original spin as $S_{Ra}=U_R R_a \sigma_{Ra}$.
The local Hamiltonian, using both directions of each bond, is

$$
\begin{aligned}
\mathcal H &=
 \tfrac12\sum_{R,a,b,d}\sigma_{Ra}^T\mathcal J_{ab}(d)\sigma_{R+d,b}
 -\sum_{R,a} f_a^T \sigma_{Ra},\\
\mathcal J_{ab}(d)&=R_a^T J_{ab}(d) U_d R_b,\qquad
f_a=R_a^T h_a .
\end{aligned}
$$

The pinning term $-S\eta\sum_{R,a}\sigma_{Ra}^z$ will enter the
spin-wave calculation separately. At finite size the periodic
$\sigma$ grid corresponds to a twist of $L_i u_i$ turns in laboratory
spins around a row of $L_i$ cells. We keep the solver grid fixed and
differentiate the exchange on each bond.

Define $p_i(d)=2\pi d_i$ and, at fixed reference frames,

$$
\mathcal J^{[r]}_{ab}(d)=R_a^T J_{ab}(d) U_d L^r R_b,\qquad
\partial_{u_i}\mathcal J^{[r]}_{ab}=p_i(d)\mathcal J^{[r+1]}_{ab}.
$$

Here $\mathcal J^{[0]}=\mathcal J$ and $\mathcal J^{[3]}=-\mathcal J^{[1]}$
since $L^3=-L$. The factor $p_i(d)$ uses the **full** integer bond
translation, even for multiple wraps. Only the Fourier phase at a
fixed grid momentum permits reducing $d$ modulo the grid lengths.

## Relaxing the reference spins

Let $x_a$ denote two orthonormal tangent coordinates at site $a$.
Use $\perp$ for the first two components of the local frame and $z$
for the third. Before eliminating $x$, the classical energy per cell is

$$
F_0(x,u)=\tfrac12 S^2\sum_{a,b,d}\mathcal J_{ab}^{zz}(d)
             -S\sum_a f_a^z .
$$

The spin gradient $\tau$ and partial pitch gradient $P$ are

$$
\begin{aligned}
\tau_a &= S^2\sum_{b,d}\mathcal J_{ab}^{\perp z}(d)-S f_a^\perp,\\
P_i &= \tfrac12 S^2\sum_{a,b,d}p_i(d)
       \big(\mathcal J^{[1]}_{ab}(d)\big)_{zz}.
\end{aligned}
$$

The two ends of each directed exchange give equal contributions to the
spin gradient. This cancels the factor of one half in $\tau_a$.

### Relaxed stiffness

Set $\ell_a^{(0)}=f_a^z-S\sum_{b,d}\mathcal J_{ab}^{zz}(d)$.
The blocks of the classical Hessian at the stationary state are

$$
\begin{aligned}
H_{ab} &= S^2\sum_d \mathcal J_{ab}^{\perp\perp}(d)
                  +\delta_{ab} S\ell_a^{(0)} I_2,\\
B_{ai} &= S^2\sum_{b,d}p_i(d)
             \big(\mathcal J^{[1]}_{ab}(d)\big)_{\perp z},\\
A_{ij} &= \tfrac12 S^2\sum_{a,b,d}p_i(d)p_j(d)
             \big(\mathcal J^{[2]}_{ab}(d)\big)_{zz}.
\end{aligned}
$$

Here $H=F_{0,xx}$, $B=F_{0,xu}$ and $A=F_{0,uu}$. The diagonal term
in $H$ follows from keeping each spin at unit length. A common azimuthal
rotation has zero cost. Swim fixes the azimuth of a site with maximal
transverse component by removing its tangent along $Lz_a$.
Only the classical linear systems omit this coordinate. The spin-wave
grid retains the phase mode.

Differentiate $\tau(x(u),u)=0$ and then $E_0(u)=F_0(x(u),u)$.
With $X=\partial x/\partial u$ this gives

$$
 H X=-B,\qquad \nabla E_0=P,\qquad
 K=A+B^T X=A-B^T H^{-1}B .
$$

The last term is the change in stiffness from relaxing the internal
spins. It allows the relative phases and cone angles to move. Holding
them fixed would give $A$ and could change the answer simply by folding
the unit cell.

`minimize_pitch` uses the joint gradient and Hessian for a damped Newton
search in spin tangents and pitch **radians**. It rescales $P$ and $B$
by $1/(2\pi)$ and $A$ by $1/(2\pi)^2$, then normalizes the spins and
tests the classical energy in a line search. `tol` controls gradient
components relative to the per-site energy scale. The reference Hessian
on the remaining coordinates and the relaxed stiffness must both be
positive definite. Extra free phases, purely axial order and flat
pitch directions require separate treatment.

### First and second derivatives along the branch

Consider $u(t)=u_0+tw$. A dot denotes the derivative at $t=0$.
The spin velocity is $v=Xw$. For a two-component tangent $y$, define

```math
 D(y)=\begin{pmatrix}0_{2\times2}&y\\-y^T&0\end{pmatrix},
 \qquad D_a=D(v_a),\qquad \beta=2\pi w\cdot d.
```

First move each frame as $R_a\exp(tD_a)$. For a bond with site and
translation indices suppressed, differentiate the left frame, bond
rotation and right frame in turn,

$$
\begin{aligned}
 \dot{\mathcal J}&=-D_a\mathcal J+\beta\mathcal J^{[1]}+\mathcal J D_b,\\
 \dot f_a&=-D_a f_a .
\end{aligned}
$$

A field constant in solver axes can have nonzero derivatives in local
axes. The second derivatives **before** adding spin acceleration are

```math
\begin{aligned}
 \mathcal J_*'' &=
 D_a^2\mathcal J-2D_a\mathcal J D_b+\mathcal J D_b^2\\
 &\quad+2\beta(\mathcal J^{[1]}D_b-D_a\mathcal J^{[1]})
       +\beta^2\mathcal J^{[2]},\\
 f_{a,*}''&=D_a^2 f_a.
\end{aligned}
```

Insert these derivatives into the spin gradient to obtain the residual
second derivative of the torque. Solve once more with $H$ to find the
tangent acceleration $y$,

```math
 (Hy)_a=-S^2\sum_{b,d}(\mathcal J_{ab,*}'')_{\perp z}
                     +S(f_{a,*}'')_\perp .
```

Writing $D_a^{(2)}=D(y_a)$, the **total** second derivatives are

```math
 \ddot{\mathcal J}=\mathcal J_*''-D_a^{(2)}\mathcal J+\mathcal J D_b^{(2)},
 \qquad
 \ddot f_a=f_{a,*}''-D_a^{(2)} f_a .
```

The same rule gives the classical third derivative without constructing
a rank-three array. Since the relaxed gradient equals $P$, take its
second derivative along $w$,

```math
 T[\,\cdot\,,w,w]_i=
 \tfrac12 S^2\sum_{a,b,d}p_i(d)
          \big(\ddot{\mathcal J}^{[1]}_{ab}(d)\big)_{zz}.
```

In the preceding bond formulas replace
$(\mathcal J,\mathcal J^{[1]},\mathcal J^{[2]})$ by
$(\mathcal J^{[1]},\mathcal J^{[2]},-\mathcal J^{[1]})$ and retain the
same velocity and acceleration. For the second pitch shift set $w=s_1$.

## Harmonic derivatives

Use Fourier coordinates $k_i=m_i/L_i$ in primitive turns and $N=\prod_i L_i$.
With the spin transform proportional to $e^{-2\pi i k\cdot R}$ the bond
matrix has the opposite sign in its transform,

$$
\mathcal J_{ab}(k)=\sum_d e^{2\pi i k\cdot d}\mathcal J_{ab}(d).
$$

In this section a momentum argument denotes this Fourier sum. In
particular $\mathcal J(0)$ includes bonds of **all** lengths.

Let $\xi=(q_1,p_1,\ldots,q_n,p_n)$ denote canonical spin-wave variables
for $n$ sites, with $`\sigma_a^\perp=\sqrt S\,\xi_a`$ to leading order.
The commutator matrix is
$`G=I_n\otimes\begin{pmatrix}0&i\\-i&0\end{pmatrix}`$.
The quadratic kernel and longitudinal field are

$$
 M_{ab}(k)=S\mathcal J_{ab}^{\perp\perp}(k)
             +\delta_{ab}\ell_a I_2,\qquad
 \ell_a=f_a^z-S\sum_b\mathcal J_{ab}^{zz}(0)+S\eta .
$$

The pinning strength $\eta$ is held fixed in the local axes throughout
the derivative, even when chosen by `pinning="auto"`. Replace
$\mathcal J,f$ by their dotted or double-dotted values to obtain
$\dot M,\ddot M$ and $\dot\ell,\ddot\ell$. The constant $S\eta$
drops out of those derivatives and remains in the mode calculation.

### Signed modes and the first derivative

At each $k$ use signed frequencies and bosonic normalization,

$$
 M u_\nu=\epsilon_\nu G u_\nu,\qquad
 u_\mu^\dagger G u_\nu=\mathrm{sgn}(\epsilon_\nu)\delta_{\mu\nu}.
$$

Swim factors $M=CC^\dagger$, diagonalizes the Hermitian matrix
$C^\dagger G C$ and maps its normalized eigenvectors $v_\nu$ back by
$u_\nu=G C v_\nu/\sqrt{|\epsilon_\nu|}$. Let $U_+$ collect the
positive-frequency columns. The harmonic energy and its derivative are

$$
\begin{aligned}
 E_1&=\frac{1}{2N}\sum_{k,\nu+}\epsilon_\nu(k)-\frac12\sum_a\ell_a,\\
 \dot E_1&=\frac{1}{2N}\sum_k
   \mathrm{Tr}(U_+^\dagger\dot M U_+)-\frac12\sum_a\dot\ell_a .
\end{aligned}
$$

The subtraction comes from normal ordering,
$a^\dagger a=(q^2+p^2-1)/2$. Keeping only the positive-frequency sum
would omit its derivative. The trace follows from differentiating the
eigenvalue equation and projecting back onto a positive mode.

### Harmonic curvature

For distinct frequencies, projecting the differentiated equation
onto another mode gives

$$
 u_\mu^\dagger G\dot u_\nu =
 \frac{u_\mu^\dagger\dot M u_\nu}{\epsilon_\nu-\epsilon_\mu},
 \qquad \mu\ne\nu .
$$

Resolving $\dot u_\nu$ in the signed basis introduces the metric sign
of each intermediate mode. In the sum over positive frequencies the
terms mixing two positive modes cancel in pairs. Equivalently one can
differentiate the trace over the whole positive subspace, which remains
well defined at degeneracies within that subspace. The result is

$$
\begin{aligned}
 w^T H_1 w
 &=\frac{1}{2N}\sum_k\mathrm{Tr}(U_+^\dagger\ddot M U_+)
      -\frac12\sum_a\ddot\ell_a\\
 &\quad-\frac1N\sum_{k,\nu+,\mu-}
 \frac{|u_\mu^\dagger\dot M u_\nu|^2}{\epsilon_\nu-\epsilon_\mu}.
\end{aligned}
$$

The last denominator is the sum of two positive magnitudes. No
same-sign energy difference appears. For mixed derivatives the code
uses $[D^2(e_i+e_j)-D^2(e_i)-D^2(e_j)]/2$ for each directional second
derivative and the real part of the mixed product in the mode sum.
All these operations use the matrices at the same $u_0$.

## Interaction derivative

The zero-temperature interaction energy through order $S^0$ has the
vacuum perturbation expansion

$$
 E_2=\frac1N\left(
 \langle 0|\mathcal H_4|0\rangle
 -\sum_{m\ne 0}\frac{|\langle m|\mathcal H_3|0\rangle|^2}
                        {E_m^{\rm harm}-E_{\rm vac}^{\rm harm}}
 \right).
$$

Here $\mathcal H_3,\mathcal H_4$ are the cubic and quartic Hamiltonians
and $|m\rangle$ are harmonic many-boson states. Acting on the vacuum,
the cubic Hamiltonian can create one or three bosons. The one-boson
term is the tadpole, including the energy gain from the leading
displacement of the internal spins. Minimizing those spins a second
time using the harmonic correction would double count the displacement.
A quartic self-consistent calculation alone also misses the three-boson
term. See [interacting free energy](free_energy.md).

### What the equal-time calculation supplies

Take the normalized perturbative vacuum $|\Psi(t)\rangle$ on the chosen
stationary branch with fixed regulator. For an eigenstate, differentiating
its energy produces a state-derivative term proportional to

$$
 \langle\dot\Psi|\Psi\rangle+\langle\Psi|\dot\Psi\rangle
 =\frac{d}{dt}\langle\Psi|\Psi\rangle=0 .
$$

The same cancellation holds order by order when the state and energy
are expanded consistently. It is local to the chosen branch. There is
no assumption that a spiral with arbitrary pitch is the global ground
state. In particular, $\tau=0$ and $\dot\tau=0$ on the classical branch,
so the linear boson term and its derivative both vanish. Using
Hellmann–Feynman in the moving local axes gives

$$
 \dot E=\frac1N\langle\dot{\mathcal H}\rangle
 =\frac1{2N}\sum_{R,a,b,d}
     \langle\sigma_{Ra}^T\dot{\mathcal J}_{ab}(d)\sigma_{R+d,b}\rangle
   -\sum_a \dot f_a^T\langle\sigma_a\rangle .
$$

The operators in this expression have fixed local components. The
derivative of the change of axes is already in $\dot{\mathcal J}$ and
$\dot f$. In particular the field term must be kept for a moving cone.

Separate the mean $m_a=\langle\sigma_a\rangle$ from the fluctuations.
Use $\delta\sigma_{ka}=N^{-1/2}\sum_R e^{-2\pi i k\cdot R}
(\sigma_{Ra}-m_a)$ and the connected, ordered matrix
$C_{ab}(k)=\langle\delta\sigma_{ka}\delta\sigma_{kb}^\dagger\rangle$.
Then

```math
 \dot E=
 \frac1{2N}\sum_k\mathrm{Re\,Tr}[\dot{\mathcal J}(k)C(k)]
 +\tfrac12 m^T\dot{\mathcal J}(0)m-\dot f^T m .
```

The [equal-time response](equal_time.md) supplies $C$ through order
$S^0$ as `tt + ll + tl`. The mixed term includes both orientations.
The code uses site blocks in periodic solver coordinates, with no
laboratory sector shifts, basis-position phases or moment tensors.
It transforms the local bond derivative back to those axes as
$R_a\dot{\mathcal J}_{ab}R_b^T$ and contracts it with the site block
using $e^{-2\pi i k\cdot d}$. The imaginary parts of the site blocks
must survive until this contraction. The disconnected `bragg` term
enters only in the following step.

### Why the unknown transverse displacement cancels

Stack the local unit vectors $e_z$ into $Z$ and expand the mean as
$m=SZ+a+b+\cdots$, where $a=O(1)$ and $b=O(S^{-1})$. The energy
derivative of the mean product contains the classical term, a term
linear in $a+b$, and $\tfrac12 a^T\dot{\mathcal J}(0)a$ at the
retained orders. To simplify the linear term, use stationarity along
the relaxed branch. At each site $j$,

$$
\begin{aligned}
 [S\mathcal J(0)Z-f]_j &= -\ell_j^{(0)}e_z,\\
 [S\dot{\mathcal J}(0)Z-\dot f]_j &= -\dot\ell_j e_z .
\end{aligned}
$$

The transverse part of the second line vanishes precisely because we
included the reference-spin velocity. Consequently the unknown
transverse part of $b$ drops out. The full leading displacement $a$
is still needed in the quadratic term. Swim takes it from
`site_averages().spin`, subtracts $S z_j$ in solver axes and rotates
the difference into local coordinates.

Let $W_j$ be the longitudinal diagonal entry of the elastic tensor at
$k=0$ **divided by $N$**, in the local axes of site $j$. Expanding the
mean product through order one gives

$$
 W_j=S^2+2S(a_{jz}+b_{jz})+a_{jz}^2,\qquad
 a_{jz}+b_{jz}=\frac{W_j-S^2-a_{jz}^2}{2S}.
$$

After removing the classical derivative, the coefficient needed in
the pitch equation is

```math
\begin{aligned}
 w^T g_2 &=
 \frac1{2N}\sum_k\mathrm{Re\,Tr}[\dot{\mathcal J}(k)C(k)]\\
 &\quad+\tfrac12 a^T\dot{\mathcal J}(0)a
       -\sum_j\dot\ell_j(a_{jz}+b_{jz})-w^Tg_1 .
\end{aligned}
```

The last subtraction removes the harmonic derivative already present
in the correlations. This is how Swim obtains the cubic and quartic
energy slope without differentiating each diagram explicitly.

## Following the implementation

Swim implements the expansion in `spinwaves/_pitch.py`.
The following steps all refer to a single call with `order=2`.

| Step | Routine | Output |
|---|---|---|
| Check continuous symmetry and assemble directed bonds | `_bonds` | $\mathcal J^{[r]}$ inputs |
| Eliminate the internal spin tangents | `_Branch._classical` and `prepare` | $X$ and $K$ |
| Differentiate bonds and fields | `_Branch.first` and `second` | $\dot M$ and $\ddot M$ inputs |
| Sum the positive modes and their mixing with negative modes | `_harmonic` | $g_1$ and $H_1$ |
| Contract the nonlinear equal-time response | `_interaction` | $g_2$ |
| Differentiate $P$ twice along $s_1$ | `_Branch.second` with `pitch_gradient=True` | $`T[\,\cdot\,,s_1,s_1]`$ |
| Solve for both shifts and convert coordinates | `quantum_pitch` | `shift_1`, `shift_2` and `q` |

The line search for the seed evaluates only classical energies.
Only the verification calculations use neighboring spin-wave energies
where a stable interval exists. The production derivatives are analytic
at the supplied classical minimum.

## Conditions and convergence

* Use `spiral_q="exact"` for the expansion. Rounding would give a
  staircase as a function of the requested pitch. Open directions have
  no pitch variable. The common generator must commute with each summed
  exchange and leave each effective field invariant. A single half turn
  can be allowed even when this continuous family is forbidden.
* The bare classical state must pass the unpinned stiffness check on
  the full calculation grid. A finite grid can miss a negative mode
  between its points. Inspect several sizes. Discrete metastability
  and a local pitch minimum cannot establish the global ground state.
* Supply positive `pinning` or `"auto"` when the grid has zero modes.
  Use the same resolved strength throughout a derivative. The regulator
  follows the classical local axes, so its classical energy is constant
  along this branch. It enters the harmonic propagator as $S\eta$.
  It never repairs a negative bare stiffness. Results are for the
  chosen grid and regulator. Track both independently when taking limits.
* `order=2` requires nonlinear quantum spin waves at zero temperature
  with the full interaction terms. Leave self-consistency off. The
  existing restrictions on rotating frames, including the exclusion
  of dipoles, still apply.
* Tiny pinning can cause cancellation between large terms, especially
  on coarse grids with several exact zeros. Swim warns for exceptionally
  weak pinning and when the second shift is at least as large as the
  first in the stiffness norm $\sqrt{s^T K s}$. Neither test certifies
  convergence. Also check the size of the ordered-moment correction.
  An unstable or poorly converged expansion does not determine a new
  ordered phase. In particular, a finite shift in a chain need not imply
  long-range order.
* The corrected pitch is an estimate of the location of a minimum.
  It does not establish the stability of a **bare** spin-wave spectrum
  calculated at that new pitch. There is no automatic substitution
  into response functions.

## Numerical checks

### Reconstruct both shifts from the example

In the copper layer, symmetry restricts the optimum to
$u=(Q/2,Q/2)$ with $Q=q_b$. For this example $w=du/dQ=(1/2,1/2)$.
The field-free classical energy per spin is

$$
 E_0(Q)=S^2[J\cos(2\pi Q)+2J'\cos(\pi Q)-2D\sin(\pi Q)] .
$$

The triple derivative below is specific to this scalar check. The
general solver obtains it from the differentiated pitch gradient.
Run this block after the example at the top of the page.

```python
w = np.array([.5, .5])
K = w @ r.stiffness @ w
g1 = w @ r.harmonic_gradient
H1 = w @ r.harmonic_curvature @ w
g2 = w @ r.interaction_gradient

t = np.pi * r.classical_q.sum()
J, Jp, D, S = .374, .128, .020, .5
T = S**2 * np.pi**3 * (8*J*np.sin(2*t) + 2*Jp*np.sin(t) + 2*D*np.cos(t))

s1 = -g1 / K
terms = -np.array([.5*T*s1**2, H1*s1, g2]) / K
np.testing.assert_allclose(r.shift_1[:2], w*s1, atol=1.e-11, rtol=0)
np.testing.assert_allclose(r.shift_2[:2], w*terms.sum(), atol=1.e-11, rtol=0)
print(terms)  # classical, harmonic, interaction
```

On the $12^2$ grid this gives $K=3.68886848$, $g_1=0.08447269$,
$H_1=-0.88805942$, $g_2=0.02326208$ and $T=-5.71502711$ in meV
per appropriate power of a turn. The three contributions to the second
shift are $+0.00040620$, $-0.00551280$ and $-0.00630602$ turns.
Their sum is $-0.01141262$ turns. The standalone calculation below
also separates the two interaction terms.

### Grid convergence and literature comparison

For the example above, $J=0.374$, $J'=0.128$, $D=0.020$ meV, $S=1/2$,
the classical pitch is $0.553280526$. At fixed $\eta=5\times10^{-6}$
meV the shifts in turns along $b$ are

| Grid | First shift | Second shift | Sum with classical pitch |
|---|---:|---:|---:|
| $12^2$ | −0.02289935 | −0.01141262 | 0.51896856 |
| $24^2$ | −0.02280956 | −0.01129277 | 0.51917820 |
| $64^2$ | −0.02279784 | −0.01127727 | 0.51920542 |
| $96^2$ | −0.02279738 | −0.01127669 | 0.51920645 |
| $188^2$ | −0.02279722 | −0.01127648 | 0.51920683 |

The second correction is about half the first. For $S=1/2$ this is
a substantial truncation uncertainty. The table tests the expansion
and does not fit a measured pitch.

**Literature comparison.** The first shift agrees with Eq. (30) of
[Dalidovich et al.](https://arxiv.org/pdf/cond-mat/0601486). Setting
$D=0$ and reoptimizing gives $u_b=0.554739549$ and a first shift near
$-0.0324$, consistent with Eq. (29). Appendix A explicitly uses $D=0$.
Its Eq. (A12) quotes a second shift of about $-0.011$. **We have not
reproduced that number at zero DM.** On $64^2$ at $\eta=10^{-6}$ meV
the four terms contributing to the second shift are

| Term | Shift |
|---|---:|
| Classical third derivative | +0.00086003 |
| Harmonic curvature | −0.02958062 |
| Quartic expectation | −0.05778360 |
| Two cubic vertices | +0.06301013 |
| Total | −0.02349407 |

A separate differentiation of the scalar sums in Eqs. (A2) and (A6)
with the pinning included only in the quadratic Hamiltonian gives the
same total. On $96^2$ it gives $-0.02352740$ and on $188^2$ it gives
$-0.02349713$ at the same pinning. Direct integration at zero pinning
gives $-0.02348839$ turns. The classical and harmonic contributions
are $+0.00085995$ and $-0.03087259$. The quartic and cubic contributions
are $-0.06039684$ and $+0.06692109$. With these classical and harmonic
derivatives, the value in (A12) would require an interaction slope
of about $-0.0290J$ per radian, compared with $-0.00995J$ from the
integrals. The paper omits the intermediate derivatives. The numerical
proximity of the **nonzero** DM result to Eq. (A12) is insufficient to
explain the discrepancy.

To reproduce each term without importing Swim, run the
[standalone scalar calculation](../examples/check_quantum_pitch.py)
from the repository root. The first command uses the example's DM
coupling. The second reproduces the zero-DM table. Both differentiate
the cubic vacuum amplitude sum by a complex step.

```sh
python3 examples/check_quantum_pitch.py --length 64
python3 examples/check_quantum_pitch.py --length 64 --dm 0 --pinning 1e-6
```
