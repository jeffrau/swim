#pragma once
#include "spin-waves.hpp"

// Signed cubic vertices and confluent thermal kernels shared by the
// ordered spin sum rules and the optical response.
namespace bubbles::poles {
// L = A + B + C, omitting the common -sqrt(S). A is the XX contraction
// with conj(T), B and C the two XY contractions with T. The deltas in
// tT collapse each double site sum to a single sum. For the hole branch
// use (conj(Y),conj(X)) at the opposite momentum.
template <bool hq, bool hp, class value>
void amplitude(spin_waves &sw, int k, int q, int p, int r, int s,
               vector<value> &result) {
  const int mq = sw.ineg(q), mp = sw.ineg(p);
  const auto &Xq = sw.tX[q], &Yq = sw.tY[q], &Xp = sw.tX[p], &Yp = sw.tY[p];
  const auto &K = sw.tJ_PZ[k];
  const auto &Q = sw.tJ_PZ[hq ? mq : q], &mQ = sw.tJ_PZ[hq ? q : mq];
  const auto &P = sw.tJ_PZ[hp ? mp : p], &mP = sw.tJ_PZ[hp ? p : mp];
  for (int a = 0; a < sw.ns; ++a) {
    const value xa = hq ? conj(Yq(r, a)) : Xq(r, a);
    const value ua = hp ? conj(Yp(s, a)) : Xp(s, a);
    value sum = 0;
    for (int m = 0; m < sw.ns; ++m) {
      const value x = hq ? conj(Yq(r, m)) : Xq(r, m);
      const value y = hq ? conj(Xq(r, m)) : Yq(r, m);
      const value u = hp ? conj(Yp(s, m)) : Xp(s, m);
      const value v = hp ? conj(Xp(s, m)) : Yp(s, m);
      sum += xa * (value(conj(P(m, a))) * u + value(mP(m, a)) * v) +
             ua * (value(conj(Q(m, a))) * x + value(mQ(m, a)) * y) +
             value(K(a, m)) * (x * v + y * u);
    }
    result[a] = sum;
  }
}

// For G0 = V diag(sign(e)/(z-e)) V^dagger, the equal-time sum
// -T sum_z G0 Sigma G0 contains f[a,b] for a static insertion and
// w f[a,b,E] for w/(z-E). Here f is the Bose function on signed energies.
// Use positive-energy populations and never form f(E) at a zero transfer.
struct bose_node {
  double energy, population;
};

inline double phi(double x) {
  return x == 0. ? 1. : -std::expm1(-x) / x;
}

// Second divided difference of exp(-x) on 0, s, s+t, including repeated nodes.
inline double exponential_second(double s, double t) {
  const double x = s + t;
  if (x >= .1) return (phi(s) - std::exp(-s)*phi(t)) / x;
  double power = 1., h = 1., coefficient = .5, sum = .5;
  for (int j = 1; j <= 10; ++j) {
    power *= x;
    h = s*h + power;
    coefficient /= -(j + 2.);
    sum += h*coefficient;
  }
  return sum;
}

inline double bose_first(bose_node a, bose_node b, double tau) {
  if ((a.energy < 0.) != (b.energy < 0.))
    return (1. + a.population + b.population) / (std::abs(a.energy) + std::abs(b.energy));
  if (tau == 0.) return 0.;
  if (std::abs(a.energy) > std::abs(b.energy)) std::swap(a, b);
  return -a.population * (1. + b.population) * phi(std::abs(a.energy-b.energy)/tau) / tau;
}

struct pair_pole {
  double energy, weight, weighted_population;

  // w f[x,E] for the mixed response. Work with |w| n(|E|) even when
  // the retarded residue vanishes. The E=0 term is a covariance.
  double first(bose_node x, double tau) const {
    if (energy == 0.) return -weighted_population / x.energy;
    const double w = std::abs(weight), a = std::abs(x.energy), b = std::abs(energy);
    if ((x.energy < 0.) != (energy < 0.))
      return (energy < 0. ? -1. : 1.) *
          (w * (1. + x.population) + weighted_population) / (a + b);
    if (tau == 0.) return 0.;
    const double product = a < b ? x.population * (w + weighted_population)
                                 : weighted_population * (1. + x.population);
    return (energy < 0. ? 1. : -1.) * product * phi(std::abs(a-b)/tau) / tau;
  }

  double second(bose_node x, bose_node y, double tau) const {
    // At E=0 the difference channel lives only at Matsubara index zero.
    // Its exact contribution is n(1+n)/(xy), including the external signs.
    if (energy == 0.) return weighted_population / x.energy / y.energy;
    const double w = std::abs(weight);
    struct node { double e, n, wn; };
    node a{x.energy,x.population,w*x.population}, b{y.energy,y.population,w*y.population};
    node c{energy,w == 0. ? 0. : weighted_population / w,weighted_population};
    // Put the two like signs first. When E is near zero it is the
    // smallest like-signed pole, so only the bounded product |w| n(E)
    // is needed. Detailed balance supplies this product directly.
    if ((a.e < 0.) != (b.e < 0.)) {
      if ((a.e < 0.) == (c.e < 0.)) std::swap(b,c);
      else std::swap(a,c);
    }
    if (std::abs(a.e) > std::abs(b.e)) std::swap(a,b);
    if ((a.e < 0.) != (c.e < 0.)) {
      const double ab = tau == 0. ? 0. : -a.wn * (1. + b.n) * phi(std::abs(a.e-b.e)/tau) / tau;
      const double bc = (w + b.wn + c.wn) / (std::abs(b.e) + std::abs(c.e));
      return (energy < 0. ? -1. : 1.) * (ab - bc) / (a.e - c.e);
    }
    if (tau == 0.) return 0.;
    if (std::abs(b.e) > std::abs(c.e)) std::swap(b,c);
    if (std::abs(a.e) > std::abs(b.e)) std::swap(a,b);
    if (a.wn == 0.) return 0.;
    // f = h/(1-h), h = exp(-|e|/T). Product differences avoid a
    // subtraction of two almost equal Bose derivatives at resonance.
    const double s = std::abs(b.e-a.e)/tau, t = std::abs(c.e-b.e)/tau;
    return a.wn * (1. + c.n) * (exponential_second(s,t) + b.n*phi(s)*phi(t)) / tau / tau;
  }
};

} // namespace bubbles::poles
