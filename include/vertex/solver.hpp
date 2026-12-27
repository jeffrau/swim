#pragma once

#include <model.hpp>
#include <array>
#include <memory>

struct spin_waves;

namespace vertex {

using grid = std::array<int, 3>;

struct settings {
  grid size{1, 1, 1};
  double spin = 0.5;
  int threads = 1;
  double pinning = 0;
  bool dipolar = false;
  double ew_lambda = 0;
  int ew_cutoff = 8;
  double temperature = 0.;       // k_B T in exchange energy units
  string diagrams = "auto";      // auto, full, or number_conserving
};

struct spectrum {
  vec3 q;                         // Cartesian, including the reciprocal lift
  vector<double> frequencies;
  vector<double> energies;
  pair<double, double> edges;
  vector<mat> tt, ll, tl;         // unbinned, in site / Cartesian order
  vector<complex> shifts;          // requested with a diagnostic grid
  vector<double> dos;
};

// All four terms are energies per magnetic cell.
struct energy_terms {
  double classical, normal_ordering, zero_point, thermal;
  double total() const { return classical + (normal_ordering + zero_point) + thermal; }
};

struct mode_shifts {
  vector<double> bare, energies, linewidths; // linewidths are half widths
  vector<complex> shifts;
};

struct self_energies {
  vector<mat> normal, anomalous; // retarded, one site matrix per frequency
};

enum class curvature_method { velocity, plaquette };

// A solver owns the prepared tables and the backend for one model. Call
// point serially on each instance. Returned spectra own their matrices.
class solver {
  struct state;
  std::unique_ptr<state> data;
  spin_waves &transport_modes();
  double temperature() const;

public:
  solver(const heisenberg_model &model, const vector<vec3> &order, settings options);
  ~solver();
  solver(const solver &) = delete;
  solver &operator=(const solver &) = delete;

  static const char *backend();
  const vector<vec3> &sites() const;
  matd order() const;
  mat ep() const;
  void prepare_harmonic(vec3 approach = vec3::Zero());
  void prepare(vec3 approach = vec3::Zero());
  const char *diagram_path();
  energy_terms thermodynamics();
  double zero_point_energy();
  double thermal_free_energy();
  double free_energy() { return thermodynamics().total(); }
  mode_shifts quasiparticles(grid indices, double delta);
  self_energies self_energy(grid indices, const vector<double> &frequencies, double delta);
  // Rows run over grid points (last index fastest), then bands. A nonempty
  // selection returns one trace per point. Columns are yz, zx, xy.
  matd berry_curvature(const vector<int> &bands = {},
                       curvature_method method = curvature_method::velocity);
  double chern_number(const vector<int> &bands, std::array<int, 2> axes = {0, 1},
                      int slice = 0);
  matd thermal_hall_spectrum(const vector<int> &bands = {},
                            curvature_method method = curvature_method::velocity);
  vec3 thermal_hall(curvature_method method = curvature_method::velocity);
  spectrum point(grid indices, double lo, double hi, int samples, double delta,
                 int diagnostic_bins = 0);
};

} // namespace vertex
