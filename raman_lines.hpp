#pragma once
#include <cmath>
#include <cstddef>

namespace swim::raman_detail {
// A Hermitian 6 by 6 matrix has 36 real degrees of freedom. Pack the
// diagonal followed by real and imaginary parts of the upper triangle.
struct packed {
  double v[36];
};

struct line {
  double energy;
  packed area;
};

// Mean density over a bin, including both Lorentzian tails. atan2 avoids
// subtracting almost equal arctangents far from a line.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double profile(double lo, double hi, double e, double delta) {
  const double width = hi-lo;
  return atan2(width*delta, delta*delta + (lo-e)*(hi-e)) /
         (3.14159265358979323846*width);
}

#ifdef SW_CUDA
void broaden_cuda(const line *lines, int count, const double *edges,
                  int bins, double delta, packed *output);
#endif
} // namespace swim::raman_detail
