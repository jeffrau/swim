# Interacting free energy

The option `interacting=True` on
[thermodynamics and free_energy](python.md#free-energy) includes the leading
interaction correction per magnetic cell. It evaluates the free energy
of the specified stationary order. Use a positive harmonic spectrum on
the full unshifted grid. The setter for the order does not impose
stationarity, so check the classical torque when supplying a trial state.
Any pinning field is part of the Hamiltonian. Use the same field and grid
when comparing candidate orders.

## Expansion

Let $N$ denote the number of magnetic cells and $\tau=k_B T$. Count orders
at fixed $\tau/S$ and field divided by $S$. The classical term is of order
$S^2$, the harmonic correction of order $S$, and the following terms of
order $S^0$. For $\beta=1/\tau$ the connected expansion of $-\tau\log Z$
gives

$$
\delta F=\frac{\langle H_4\rangle_0}{N}
-\frac{1}{2N}\int_0^\beta d\lambda\,
  \langle T_\lambda H_3(\lambda)H_3(0)\rangle_{0,c}.
$$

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

$$
 F_4=\frac{1}{2N}\operatorname{Re}\sum_{kab}
 \left[(A_k+A_c)_{ab}D_{ab}(k)+(B_k+B_c)_{ab}P_{ab}^*(k)\right].
$$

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

$$
 u_{ia}=\sum_m\left[
 J_{+z}(q)_{ma}^*\,x_{im}+J_{+z}(-q)_{ma}\,y_{im}\right].
$$

For a creation leg $\bar i$, replace $(x,y,u)$ by $(y^*,x^*,u^*)$.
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

## Checks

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
  must equal $F-\tau\,\partial F/\partial\tau$ through the retained order.
  This checks energy constants that a field derivative can miss.
