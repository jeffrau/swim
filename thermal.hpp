#pragma once
#include <cmath>

#ifdef __CUDACC__
#define swim_hd __host__ __device__
#else
#define swim_hd
#endif

namespace bubbles {
// A classical normal mode has the same occupation for both orderings.
inline double population(double energy, double temperature, bool classical) {
  if (classical) return temperature / energy;
  const double x = energy / temperature;
  return x > 40. ? std::exp(-x) : 1. / std::expm1(x);
}

// Scaled quantum derivatives keep low-temperature exponentials small and
// avoid powers of 1/tau. x*coth(x/2)-2 needs a series near the origin.
inline double population_derivative(double x, double n, int order) {
  if (!n) return 0.;
  const double first = n*(x*(1.+n));
  if (order == 1) return first;
  const double x2 = x*x;
  const double factor = x < .05 ? x2*(1./6. + x2*(-1./360. + x2*(1./15120. - x2/604800.)))
                                : x*(1.+2.*n)-2.;
  return first*factor;
}

// The two Fourier momenta always sum to k. Each leg independently uses
// b(q) or b^dagger(-q). Keep the vacuum layout as the first two branches.
struct signed_pair {
  bool first, second;
  swim_hd explicit signed_pair(int branch)
      : first(branch & 1), second(branch == 1 || branch == 2) {}

  swim_hd double energy(double a, double b) const {
    return (first ? -a : a) + (second ? -b : b);
  }

  // Numerator for 1/(energy - z), opposite to the retarded commutator.
  // The zero Matsubara value includes the connected degenerate covariance.
  swim_hd double weight(double e, double a, double b, double temperature,
                          bool is_static = false, bool classical = false) const {
    if (classical) {
      if (first == second) return first ? a + b : -(a + b);
      // n_out - n_in = -E n_out n_in / T. Keep the degenerate
      // covariance at zero Matsubara frequency only.
      if (e == 0.) return is_static ? -a * (b / temperature) : 0.;
      return -e * (a / temperature) * b;
    }
    if (first == second)
      return first ? (1. + a + b) : -(1. + a + b);
    if (e == 0.)
      return is_static ? -a * (1. + a) / temperature : 0.;
    const double incoming = first ? a : b, outgoing = first ? b : a;
    // Avoid subtracting adjacent occupations. Choose the sign so that
    // expm1 never overflows, even if a mode is thermally inaccessible.
    if (fabs(e) < 0.25 * temperature)
      return e > 0 ? incoming * (1. + outgoing) * expm1(-e / temperature)
                   : -outgoing * (1. + incoming) * expm1(e / temperature);
    return outgoing - incoming;
  }
};
} // namespace bubbles
#undef swim_hd
