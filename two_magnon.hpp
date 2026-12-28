#pragma once
#include "spin-waves.hpp"
#include <cstdint>

// The solver requests edges or a histogram. The command-line driver needs
// both, so it combines them in a single traversal of the momentum pairs.
namespace bubbles {
struct two_magnon_result {
  double minimum, maximum;
  vector<double> dos;
};

// Exchanging (q,a) and (k-q,b) preserves their energy, even when the
// dispersion differs at q and -q. Each bin receives identical increments.
// Repeat the addition for the exchanged pair to preserve DOS rounding.
template <bool edges, bool histogram>
two_magnon_result two_magnon_stats(spin_waves &sw, int k,
                                   const vector<double> &ws) {
  const int nw = ws.size();
  const double lo = nw ? ws.front() : 0., hi = nw ? ws.back() : 0.;
  // Seed with an allowed pair. Two magnons at k generally carry 2k.
  const double initial = sw.tE[0][0] + sw.tE[k][0];
  two_magnon_result stats{initial, initial, vector<double>(nw)};
  const double weight = 1. / sw.nk;
  const int threads = omp_in_parallel() ? 1 : std::max(1, std::min(sw.num_threads, sw.nk / 256));
  // Count occupations exactly in thread-private histograms. Replay each
  // bin's identical increments in order, even when 1/nk is inexact.
  vector<size_t> counts(size_t(threads) * nw);
  double low = initial, high = initial;
#pragma omp parallel for num_threads(threads) if (threads > 1) reduction(min:low) reduction(max:high)
  for (int q = 0; q < sw.nk; ++q) {
    const int p = sw.iadd(k, sw.ineg(q));
    if (p < q)
      continue;
    for (int a = 0; a < sw.ns; ++a)
      for (int b = 0; b < sw.ns; ++b) {
        const double energy = sw.tE[q][a] + sw.tE[p][b];
        if constexpr (edges) {
          low = std::min(low, energy);
          high = std::max(high, energy);
        }
        if constexpr (histogram) {
          // The original conversion truncates toward zero at the low edge.
          const double bin = (energy - lo) / (hi - lo) * nw;
          if (bin > -1. && bin < nw) {
            counts[size_t(omp_get_thread_num()) * nw + int(bin)] += (q == p ? 1 : 2);
          }
        }
      }
  }
  stats.minimum = low;
  stats.maximum = high;
  if constexpr (histogram) {
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static, 1)
    for (int i = 0; i < nw; ++i) {
      size_t count = 0;
      for (int t = 0; t < threads; ++t)
        count += counts[size_t(t) * nw + i];
      double value = 0.;
      if ((sw.nk & (sw.nk - 1)) == 0 && static_cast<std::uint64_t>(count) <= (1ULL << 53))
        value = double(count) * weight;
      else
        for (size_t j = 0; j < count; ++j)
          value += weight;
      stats.dos[i] = value;
    }
  }
  return stats;
}
} // namespace bubbles
