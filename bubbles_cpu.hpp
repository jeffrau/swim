#pragma once

#include "bubbles_cuda.hpp"
#include "spin-waves.hpp"

namespace bubbles {
// One ordered pair of external momenta. The state belongs to the caller's
// Batch, so changes to a public spin_waves table cannot leave a global cache.
class CpuSums {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  CpuSums(spin_waves &sw, double temperature, const vector<double> &occupation,
          diagram_set diagrams = diagram_set::full);
  ~CpuSums();
  void prepare(int k, size_t count, double delta);
  bool prepare_cut(int k, const std::vector<double> &ws, double delta);
  int moment_bins() const;
  bool add(Channel channel, int k, const vector<complex> &ws, vector<mat> &out);
};
} // namespace bubbles
