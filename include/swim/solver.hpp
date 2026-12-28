#pragma once

#include <model.hpp>
#include <array>
#include <memory>

struct spin_waves;

namespace swim {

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
  bool linear = false;           // one-magnon response, without interaction corrections
  string self_consistent;         // empty or "quartic" (omit the cubic vertex)
  double mu = 0.;                 // initial diagonal shift in energy units
  double mixing = .5;
  double mf_tol = 1e-8;
  int mf_iter = 1000;
  string quartic_sum = "auto";    // auto selects FFT for dipoles, direct keeps the reference
  string statistics = "quantum"; // classical uses equipartition at positive k_B T
  string broadening = "legacy";  // window projects onto positive energies before broadening at T=0
};

struct spectrum {
  vec3 q;                         // Cartesian, including the reciprocal lift
  vector<double> frequencies;
  vector<double> energies;
  pair<double, double> edges;    // linear mode leaves edges and requested DOS at zero
  vector<mat> tt, ll, tl;         // unbinned, in site / Cartesian order
  vector<complex> shifts;          // requested with a diagnostic grid
  vector<double> dos;
};

// Select bins of the original half-open grid. For integration each row of
// fractions gives the fraction of each selected bin assigned to one band.
// A resolution kernel may redistribute these fractions across nearby bins.
class energy_selection {
  vector<double> samples;
  vector<int> targets;
  vector<vector<pair<int,double>>> weights;
  int bins, outputs;

public:
  energy_selection(double lo, double hi, int bins, int nraw, const vector<int> &take,
                   const matd &fractions = {});
  const vector<double> &frequencies() const { return samples; }
  int bin(size_t i) const { return targets.at(i); }
  int selected() const { return bins; }
  int bands() const { return outputs; }
  vector<mat> integrate(const vector<mat> &values) const;
};

struct band_response {
  vector<mat> tt, ll, tl;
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

struct site_data {
  vector<double> density, longitudinal, fraction;
  vector<complex> one, pair;
  matd spin, moment;              // Cartesian, before and after the site frame
};

struct perturbative_data {
  // Local ordered spin length, <a^dagger a>, <a a> through absolute order 1/S.
  vector<double> magnitude, density;
  vector<complex> pair, one;  // one is the leading <a> only
  vector<double> magnitude_correction, density_correction;
  vector<complex> pair_correction;
  // Optional, in grid order. Entries ab are <a^dagger_ka a_kb>, <a_ka a_-kb>.
  vector<mat> normal, anomalous, normal_correction, anomalous_correction;
};

struct mode_data {
  vector<double> energies, gain_energies; // signed, sorted by absolute energy
  mat x, y, amplitudes;           // positive modes in rows, amplitudes before Bose factors
  vector<mat3c> weights, gain_weights;
  mat3c equal_time = mat3c::Zero();
};

struct convergence_data {
  vector<double> residuals;       // maximum unmixed matrix element at each solve
  size_t iterations() const { return residuals.size(); }
  double residual() const { return residuals.at(residuals.size()-1); }
};

enum class curvature_method { velocity, plaquette };

// A solver owns the prepared tables and the backend for one model. Call
// point serially on each instance. Returned spectra own their matrices.
class solver {
  struct state;
  std::unique_ptr<state> data;
  spin_waves &transport_modes();
  double temperature() const;
  void prepare_grid(vec3 approach, bool quartic);
  spectrum evaluate(grid indices, vector<double> frequencies, double delta,
                    bool selected, int diagnostic_bins, double lo, double hi);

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
  convergence_data convergence();
  site_data site_averages();
  perturbative_data perturbative_averages(bool matrices = false);
  // Bare harmonic poles at continuous Cartesian Q, with the full basis phase.
  mode_data modes(vec3 q, vec3 approach = vec3::Zero());
  mat3c harmonic_structure_factor(vec3 q, vec3 approach = vec3::Zero()) {
    return modes(q, approach).equal_time;
  }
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
  // Unbinned TT, LL and TL in the requested order. Skips continuum
  // diagnostics (edges are zero, DOS and shifts are empty).
  spectrum sample(grid indices, vector<double> frequencies, double delta);
  // Integrated site tensors in the order of the weight rows.
  band_response bands(grid indices, const energy_selection &cut, double delta);
  spectrum point(grid indices, double lo, double hi, int samples, double delta,
                 int diagnostic_bins = 0);
};

} // namespace swim
