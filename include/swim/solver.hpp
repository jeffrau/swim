#pragma once

#include <model.hpp>
#include <array>
#include <memory>
#include <stdexcept>

struct spin_waves;

namespace swim {

using grid = std::array<int, 3>;

// H_i = S_i^T K S_i, in the site's input spin coordinates. A self-link
// occurs once in the directed list, whose entire sum has a factor 1/2.
inline void add_single_ion(heisenberg_model &model, int i, const mat3 &tensor) {
  if (i < 0 || size_t(i) >= model.cell.sites.size())
    throw std::out_of_range("Invalid single-ion site index.");
  const mat3 j = tensor + tensor.transpose();
  if (!j.allFinite() || !tensor.isApprox(tensor.transpose(), 1.e-12))
    throw std::invalid_argument("Single-ion anisotropy needs a finite symmetric tensor.");
  model.exchanges.emplace_back(i, i, vec3::Zero(), j);
}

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
  string self_consistent;         // empty or "quartic" (static reference)
  double mu = 0.;                 // initial diagonal shift in energy units
  double mixing = .5;
  double mf_tol = 1e-8;
  int mf_iter = 1000;
  string quartic_sum = "auto";    // auto selects FFT for dipoles, direct keeps the reference
  string statistics = "quantum"; // classical uses equipartition at positive k_B T
  string broadening = "legacy";  // window projects onto positive energies before broadening at T=0
#ifdef SWIM_STUDIO
  void (*ewald_row)(int, double *, size_t) = nullptr;
  void (*ewald_progress)(int, int) = nullptr;
  void (*iteration)(int, double) = nullptr;
  // The browser can seed the grid from a previous converged calculation.
  void (*initial_shifts)(vector<mat> &) = nullptr;
  // Only the accepted angular minimum, never a trial or curvature probe.
  void (*accepted_order)(const vector<mat> &, const vector<double> &) = nullptr;
#endif
  bool refine_green = false;     // repeat sensitive cubic sums in host extended precision
  string quartic_solver = "auto";  // auto selects anderson, also mixing or broyden
  bool auto_pinning = false;      // resolve once on the unpinned harmonic grid
  bool vertex_product = false;
  string corrections = "auto";   // auto, none or one_loop
  string tadpole = "auto";       // auto, off, perturbative or iterate
  string resummation = "dyson";
};

struct order_solution {
  matd order, gradient;
  vector<double> energies, residuals;
  int rejected = 0;
  double angular_minimum = 0., covariance_probe = 1.;
};

struct reference_data {
  vec classical, fluctuation, remaining, displacement;
  double residual = 0.;
};

struct zero_mode {
  grid index;
  int nullity, singular;  // dimensions of ker(H) and ker(Z^* eta Z), Z spans ker(H)
  double tolerance;
};

struct zero_mode_report {
  vector<zero_mode> points;
  grid minimum_index{};
  double minimum = 0., first_positive = 0.;
  bool unstable = false;
  double suggested = 0., trial_gap = 0.;
  vector<double> trial_density; // per-site contribution from the affected grid points
  string reason; // nonempty if no field can be recommended
  double pinning_scale() const {
    if (!reason.empty()) throw std::domain_error(reason);
    return suggested;
  }
};

// Unshifted grid, last axis fastest. The rows k*bands+b of eigenvectors
// are normalized Fourier amplitudes in the cell-translation phase convention.
struct order_spectrum {
  matd q, eigenvalues, torque, axes;
  mat eigenvectors;
};

// Exchange kernel in site-major xyz order, without S^2. No Zeeman term.
order_spectrum luttinger_tisza(const heisenberg_model &model, const settings &options,
                               bool vectors=true, vec3 approach=vec3::Zero());
// Constrained energy Hessian for unit direction changes (x_1..x_n,y_1..y_n).
// The rows of axes give the transverse directions in the same order.
order_spectrum classical_stability(const heisenberg_model &model, const vector<vec3> &order,
                                   const settings &options, bool vectors=true,
                                   vec3 approach=vec3::Zero());

// Continuous Cartesian wavevectors in rows, independent of options.size.
order_spectrum luttinger_tisza(const heisenberg_model &model, const settings &options,
                               const matd &momenta, bool vectors=true, vec3 approach=vec3::Zero());
order_spectrum classical_stability(const heisenberg_model &model, const vector<vec3> &order,
                                   const settings &options, const matd &momenta, bool vectors=true,
                                   vec3 approach=vec3::Zero());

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

struct interacting_energy_terms {
  energy_terms harmonic;
  double quartic, tadpole, three_magnon;
  double cubic() const { return tadpole + three_magnon; }
  double correction() const { return quartic + cubic(); }
  double total() const { return harmonic.total() + correction(); }
};

// Energies per magnetic cell. Entropy and heat capacity are in k_B per cell.
struct thermal_values {
  double free_energy, internal_energy, entropy, heat_capacity;
  thermal_values operator+(const thermal_values &v) const {
    return {free_energy+v.free_energy, internal_energy+v.internal_energy,
            entropy+v.entropy, heat_capacity+v.heat_capacity};
  }
};

struct thermodynamic_data {
  thermal_values harmonic{}, quartic{}, tadpole{}, three_magnon{};
  thermal_values cubic() const { return tadpole + three_magnon; }
  thermal_values correction() const { return quartic + cubic(); }
  thermal_values total() const { return harmonic + correction(); }
};

struct quartic_energy_terms {
  energy_terms gaussian; // classical energy plus the dressed quadratic free energy
  double counterterm;
  double total() const { return gaussian.total() + counterterm; }
};

struct quartic_thermal_data {
  quartic_energy_terms energy;
  double internal_energy, entropy, heat_capacity;
  double fixed_heat_capacity, response_heat_capacity;
  int response_iterations;
  double response_residual, response_gain;
  double free_energy() const { return energy.total(); }
  double total() const { return energy.total(); }
};

struct mode_shifts {
  vector<double> bare, energies, linewidths; // linewidths are half widths
  vector<complex> shifts;
};

enum class stability_level { automatic, harmonic, quartic, dressed };
struct stiffness_data {
  mat nambu, matrix; // -G(0)^-1, and its equivalent in real transverse axes
  vecd eigenvalues;
  mat eigenvectors; // rows in x_1..x_n, y_1..y_n coordinates
  matd axes;        // transverse unit vectors in the same order
  mat distortions, moments; // mode rows, site-major xyz columns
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

struct static_data {
  vec3 q;
  mat tt, ll, tl, bragg;  // ordered equal-time tensors per cell, bragg empty if excluded
  mat connected() const { return tt + ll + tl; }
  mat total() const {
    if (!bragg.size()) throw std::logic_error("Bragg weight was not requested");
    return connected() + bragg;
  }
};

struct susceptibility_data {
  vec3 q;
  mat tt, ll, tl;  // connected isothermal response per cell
  mat total() const { return tt + ll + tl; }
};

struct polarized_response {
  vector<double> energy;
  vec3c polarization;
  vector<complex> tt, ll, tl;
  complex total(size_t i) const { return tt.at(i) + ll.at(i) + tl.at(i); }
  double loss(size_t i) const { return total(i).imag(); }
  double absorption(size_t i) const { return energy.at(i) * loss(i); }
};

struct dynamic_susceptibility_data {
  vec3 q;
  vector<double> energy;
  vector<mat> tt, ll, tl;  // retarded response to -b.M, per magnetic cell
  bool sites, moments;
  mat total(size_t i) const { return tt.at(i) + ll.at(i) + tl.at(i); }
  mat loss(size_t i) const {
    const mat x = total(i);
    return (x - x.adjoint()) * complex(0., -.5);
  }
  polarized_response project(vec3c polarization) const;
};

struct first_moment_data {
  vec3 q;
  mat tt, ll, tl;  // signed energy times spectral weight per cell
  mat total() const { return tt + ll + tl; }
};

struct mode_data {
  vector<double> energies, gain_energies; // signed, sorted by absolute energy
  mat x, y, amplitudes;           // positive modes in rows, amplitudes before Bose factors
  vector<mat3c> weights, gain_weights;
  mat3c equal_time = mat3c::Zero();
};

struct convergence_data {
  vector<double> residuals;       // maximum unmixed matrix element at each solve
  size_t rejected = 0;     // evaluated trials discarded after residual growth
  size_t backtracks = 0;   // inadmissible trial Hamiltonians, before a grid solve
  size_t restarts = 0;     // history discarded for a return to ordinary mixing
  size_t iterations() const { return residuals.size(); }
  double residual() const { return residuals.at(residuals.size()-1); }
};

enum class curvature_method { velocity, plaquette };

// Loudon–Fleury optical tensor. Each bin holds a density per magnetic
// cell. Moments and connected zero-energy area precede broadening and cuts.
using optical_vector = Eigen::Matrix<complex, 6, 1>;
using optical_matrix = Eigen::Matrix<complex, 6, 6>;

struct raman_spectrum {
  vector<double> energy, edges;
  vector<double> one_magnon, magnon_pair, thermal_scattering;
  complex mean;
  double zero_energy_weight, zeroth_moment, first_moment;
  vector<double> total() const;
};

struct raman_data {
  static constexpr std::array<const char *, 6> components{"xx","yy","zz","xy","xz","yz"};
  vector<double> energy, edges;
  vector<optical_matrix> one_magnon, magnon_pair, thermal_scattering;
  optical_vector mean = optical_vector::Zero();
  optical_matrix zero_energy_weight = optical_matrix::Zero();
  optical_matrix zeroth_moment = optical_matrix::Zero();
  optical_matrix first_moment = optical_matrix::Zero();
  vector<optical_matrix> total() const;
  // project normalizes both lab polarizations. contract keeps the supplied scale.
  raman_spectrum project(const vec3c &incoming, const vec3c &outgoing) const;
  raman_spectrum contract(const optical_vector &coefficients) const;
};

// Absolute powers refer to integrated spectral weight at fixed kBT/S.
// The order S^2 term can be leading if the linear optical vertex vanishes.
struct perturbative_raman_spectrum {
  vector<double> energy, edges, order_s3, order_s2;
  complex mean;
  double zero_energy_weight, zeroth_moment, first_moment;
  vector<double> total() const;
};

struct perturbative_raman_data {
  static constexpr auto components = raman_data::components;
  vector<double> energy, edges;
  vector<optical_matrix> order_s3, order_s2;
  optical_vector mean = optical_vector::Zero();
  optical_matrix zero_energy_weight = optical_matrix::Zero();
  optical_matrix zeroth_moment = optical_matrix::Zero();
  optical_matrix first_moment = optical_matrix::Zero();
  vector<optical_matrix> total() const;
  perturbative_raman_spectrum project(const vec3c &incoming, const vec3c &outgoing) const;
  perturbative_raman_spectrum contract(const optical_vector &coefficients) const;
};

// A solver owns the prepared tables and the backend for one model. Call
// point serially on each instance. Returned spectra own their matrices.
class solver {
  struct state;
  std::unique_ptr<state> data;
  spin_waves &transport_modes();
  spin_waves &raman_modes(bool perturbative = false);
  double temperature() const;
  void prepare_grid(vec3 approach, bool quartic);
  int prepare_correlation(grid indices, bool covariance);
  spectrum evaluate(grid indices, vector<double> frequencies, double delta,
                    bool selected, int diagnostic_bins, double lo, double hi);

public:
  solver(const heisenberg_model &model, const vector<vec3> &order, settings options);
  ~solver();
  solver(const solver &) = delete;
  solver &operator=(const solver &) = delete;

#ifdef SWIM_STUDIO
  // Internal access to the prepared grid for projected poles and band overlays.
  spin_waves &prepared_modes();
  // Partition the strict cubic equal-time Bragg sum across identically
  // prepared workers. Zero means use static_structure_factor as usual.
  // Each block contains count columns starting at first (last axis fastest).
  // Gather all 5*ns by nk doubles in flat k order on the origin worker.
  int bragg_size();
  matd bragg_block(int first, int count);
  void finish_bragg(const Eigen::Ref<const matd> &columns);
#endif
  static const char *backend();
  const vector<vec3> &sites() const;
  matd order() const;
  mat ep() const;
  double pinning() const;
  // Unpinned bare Hamiltonian, including when the calculation itself is pinned.
  zero_mode_report zero_modes(vec3 approach = vec3::Zero(), bool require_gap = false) const;
  double pinning_scale(vec3 approach = vec3::Zero(), bool require_gap = false) const {
    return zero_modes(approach, require_gap).pinning_scale();
  }
  void prepare_harmonic(vec3 approach = vec3::Zero());
  void prepare(vec3 approach = vec3::Zero());
  const char *diagram_path();
  convergence_data convergence();
  // Centred Gaussian envelope gradient and independent fixed-pitch search.
  matd order_gradient(vec3 approach = vec3::Zero());
  order_solution relax_order(vec3 approach = vec3::Zero(), double tol = 1.e-7,
                             int max_iter = 100) const;
  reference_data reference();
  mat reference_shift(grid indices);
  std::unique_ptr<solver> with_corrections(string corrections, string tadpole = "auto");
  // Check the converged quartic correction on the complete internal grid.
  // The caller verifies the bare symmetry and integer reciprocal action.
  bool preserves_quartic(const Eigen::Matrix3i &action, const vector<int> &sites,
                         const vector<Eigen::Vector3i> &offsets, const vector<mat3> &spin,
                         double tolerance);
  site_data site_averages();
  perturbative_data perturbative_averages(bool matrices = false);
  // Exchange-only optical vertex on the bare grid. For 3D dipoles first call
  // prepare_harmonic with a nonzero approach. delta is the Lorentzian HWHM.
  raman_data harmonic_raman(double lo, double hi, int bins, double delta);
  // Strict expansion through S^2, without Dyson resummation or clipping.
  perturbative_raman_data perturbative_raman(double lo, double hi, int bins, double delta);
  // Bare harmonic poles at continuous Cartesian Q, with the full basis phase.
  mode_data modes(vec3 q, vec3 approach = vec3::Zero());
  // Custom 3 x 3N operator on site spins. Its blocks include any basis
  // phases and moment tensors. q is the momentum of the periodic solver.
  mode_data projected_modes(vec3 q, vec3 approach, const mat &vertex);
  mat3c harmonic_structure_factor(vec3 q, vec3 approach = vec3::Zero()) {
    return modes(q, approach).equal_time;
  }
  // Exact finite-grid momenta, with the reciprocal lift. Site blocks omit
  // basis phases. Set moments=false for spin coordinates before site frames.
  static_data static_structure_factor(grid indices, bool include_bragg = true,
                                      bool sites = false, bool moments = true);
  // Zero Matsubara frequency, including degenerate connected fluctuations.
  // Harmonic or perturbative response. A quartic reference needs one_loop.
  susceptibility_data static_susceptibility(grid indices, bool sites = false,
                                            bool moments = true);
  susceptibility_data mori_static_susceptibility(grid indices, bool sites = false,
                                                 bool moments = true);
  // Retarded tensor at the actual signed energies plus i*delta. No thermal
  // weighting of the external legs, binning or neutron projection.
  dynamic_susceptibility_data susceptibility(grid indices, const vector<double> &energy,
                                              double delta, bool sites = false,
                                              bool moments = true);
  polarized_response esr(vec3c polarization, const vector<double> &energy, double delta) {
    return susceptibility({0,0,0}, energy, delta).project(polarization);
  }
  // Both energy signs, before broadening. Symmetrized averages with
  // the transposed tensor at the opposite momentum (quantum f-sum).
  first_moment_data first_moment(grid indices, bool sites = false, bool moments = true,
                                 bool symmetrized = false);
  energy_terms thermodynamics();
  // Strict order S^0 on the bare grid. A centred one_loop reference uses
  // the Gaussian counterterm and the remaining cubic contributions.
  interacting_energy_terms interacting_thermodynamics();
  // Analytic temperature derivatives at fixed order, fields and couplings.
  // Interacting derivatives require self-consistency off.
  thermodynamic_data thermal_properties(bool interacting = false);
  double internal_energy(bool interacting = false) {
    return thermal_properties(interacting).total().internal_energy;
  }
  double entropy(bool interacting = false) {
    return thermal_properties(interacting).total().entropy;
  }
  double heat_capacity(bool interacting = false) {
    return thermal_properties(interacting).total().heat_capacity;
  }
  // Fixed-order Gaussian free energy on the centred branch. No iterated tadpole.
  quartic_energy_terms quartic_thermodynamics();
  // Fixed order, per cell. Only heat capacity needs a linear response solve.
  quartic_thermal_data quartic_thermal_properties(double response_tol = 1.e-11,
                                                   int response_max_iter = 200);
  double quartic_internal_energy();
  double quartic_entropy();
  double quartic_heat_capacity(double response_tol = 1.e-11, int response_max_iter = 200) {
    return quartic_thermal_properties(response_tol,response_max_iter).heat_capacity;
  }
  double zero_point_energy();
  double thermal_free_energy();
  double free_energy() { return thermodynamics().total(); }
  double interacting_free_energy() { return interacting_thermodynamics().total(); }
  double quartic_free_energy() { return quartic_thermodynamics().total(); }
  // A zero Matsubara frequency, independent of spectral broadening. Harmonic
  // stiffness can be negative even when the corresponding poles are undefined.
  stiffness_data stability(grid indices, stability_level level=stability_level::automatic,
                           vec3 approach=vec3::Zero());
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
