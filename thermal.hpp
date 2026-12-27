#pragma once
#include <cmath>

#ifdef __CUDACC__
#define vertex_hd __host__ __device__
#else
#define vertex_hd
#endif

namespace bubbles {
// The two Fourier momenta always sum to k. Each leg independently uses
// b(q) or b^dagger(-q). Keep the vacuum layout as the first two branches.
struct signed_pair {
  bool first, second;
  vertex_hd explicit signed_pair(int branch)
      : first(branch & 1), second(branch == 1 || branch == 2) {}

  vertex_hd double energy(double a, double b) const {
    return (first ? -a : a) + (second ? -b : b);
  }

  // Numerator for 1/(energy - z), opposite to the retarded commutator.
  // The zero Matsubara value includes the connected degenerate covariance.
  vertex_hd double weight(double e, double a, double b, double temperature,
                          bool is_static = false) const {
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
#undef vertex_hd
