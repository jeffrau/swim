#pragma once
#include "bubbles_cuda.hpp"
#include "spin-waves.hpp"

namespace bubbles {
class CpuSums;
void apply_bond_identities(spin_waves &sw, const string &mode);
diagram_set select_diagrams(const spin_waves &sw, double temperature, const string &mode);
const char *diagram_name(diagram_set diagrams);
// All tables in one batch refer to a single, unchanged tabulation of sw.
// Standalone solver calls create a fresh batch, since the tables are public.
struct EqualTime {
  spin_waves &sw;
  vector<mat> yy, yx;
  const double temperature;
  const diagram_set diagrams;
  vector<double> occupation;
  explicit EqualTime(spin_waves &sw, double temperature = 0.,
                     diagram_set diagrams = diagram_set::full);
  bool vacuum() const { return diagrams == diagram_set::vacuum || diagrams == diagram_set::decay; }
  bool block_diagonal() const { return vacuum() || diagrams == diagram_set::density; }
  vector<complex> expectations() const;
  mat correction(int k, const vector<complex> &one, bool anomalous) const;
};

struct Response {
  vector<mat> ll;
  // Each mixed channel stores retarded frequencies then advanced frequencies.
  vector<mat> pm, pp;
};

using Parts = tuple<vector<mat>, vector<mat>, vector<mat>>;

struct Batch : EqualTime {
  explicit Batch(spin_waves &sw, double temperature = 0.,
                 diagram_set diagrams = diagram_set::full);
  bool mixed() const { return !sw.no_decay && !block_diagonal(); }
  ~Batch();
  Batch(const Batch &) = delete;
  Batch &operator=(const Batch &) = delete;
  Device &device(int k);
  CpuSums &cpu();
  void prepare_sweep(int k, size_t count, double delta);
  vector<complex> one, pair;
  vector<double> density;
  vector<mat> corrections(bool anomalous) const;
  const mat &base(int k, bool anomalous);
  vector<mat> mp(int k, const vector<complex> &ws);
  vector<mat> mm(int k, const vector<complex> &ws);
  vector<mat> green(int k, const vector<double> &ws, double delta,
                    vector<mat> *advanced = nullptr,
                    const vector<double> *widths = nullptr);
  vector<complex> shifts(int k, double delta);
  Parts parts(int k, const vector<double> &ws, double delta, bool spectral);
  Response response(int k, const vector<double> &ws, double delta,
                    const vector<double> *widths = nullptr);

private:
  void prepare_static(int k);
  Parts assemble(int k, const vector<double> &ws, double delta, bool spectral,
                 const vector<double> *widths = nullptr);
  Parts thermal_parts(int k, const vector<double> &ws, double delta);
  vector<std::pair<double,double>> bose_nodes;
  struct Backend;
  std::unique_ptr<Backend> backend;
  // At most one external momentum and its inverse.
  struct Entry {
    int k = -1;
    mat normal, anomalous;
  } current, opposite;
  Entry &entry(int k);
};
} // namespace bubbles
