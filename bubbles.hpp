#pragma once
#include "bubbles_cuda.hpp"
#include "spin-waves.hpp"
#include <array>
#include <functional>

namespace swim { struct static_data; struct first_moment_data; struct susceptibility_data; struct perturbative_data; class energy_selection;
                 struct interacting_energy_terms; struct thermodynamic_data; }
namespace bubbles {
class CpuSums;
void apply_bond_identities(spin_waves &sw, const string &mode);
diagram_set select_diagrams(const spin_waves &sw, double temperature, const string &mode);
const char *diagram_name(diagram_set diagrams);
// Lower-degree quantum terms from normal ordering a single spin twice.
// The source is on the right of the static linear system.
struct single_ion_terms {
  vec source, normal, pairing;
  single_ion_terms() = default;
  explicit single_ion_terms(const spin_waves &sw);
  void add(mat &block, bool anomalous) const {
    if (normal.size()) block.diagonal() += anomalous ? pairing : normal;
  }
};

// All tables in one batch refer to a single, unchanged tabulation of sw.
// Standalone solver calls create a fresh batch, since the tables are public.
struct EqualTime {
  spin_waves &sw;
  vector<mat> yy, yx;
  const double temperature;
  const diagram_set diagrams;
  const single_ion_terms ion;
  vector<double> occupation;
  // Tangents carry no vacuum, contact or subtraction of the current shift.
  const bool variation;
  struct tangent {};
  EqualTime(spin_waves &sw, double temperature, tangent);
  // Positive derivative orders form tau^r d^r/dtau^r at fixed Hamiltonian.
  explicit EqualTime(spin_waves &sw, double temperature = 0.,
                     diagram_set diagrams = diagram_set::full, int derivative = 0);
  bool vacuum() const { return diagrams == diagram_set::vacuum || diagrams == diagram_set::decay; }
  bool block_diagonal() const { return vacuum() || diagrams == diagram_set::density; }
  vec contraction_source() const;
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
                 diagram_set diagrams = diagram_set::full, bool cubic = true,
                 int derivative = 0);
  explicit Batch(const Batch &state, tangent);
  void update_onsite();
  bool mixed() const {
    return !sw.no_decay && !block_diagonal() && diagrams != diagram_set::longitudinal;
  }
  bool dressed = false;  // the static self-energy is already included in tdM
  ~Batch();
  Batch(const Batch &) = delete;
  Batch &operator=(const Batch &) = delete;
  Device &device(int k);
  CpuSums &cpu();
  void prepare_cut(int k, const vector<double> &ws, double delta);
  void prepare_sweep(int k, size_t count, double delta);
  vector<complex> one, pair;
  mat bragg; // expanded Bragg tensor in the local spin basis, for this prepared grid
  vector<double> density;
  vector<mat> corrections(bool anomalous) const;
  const mat &base(int k, bool anomalous);
  mat static_self_energy(int k, bool quartic_only = false);
  vector<mat> mp(int k, const vector<complex> &ws);
  vector<mat> mm(int k, const vector<complex> &ws);
  vector<mat> green(int k, const vector<double> &ws, double delta,
                    vector<mat> *advanced = nullptr,
                    const vector<double> *widths = nullptr);
  vector<complex> shifts(int k, double delta);
  Parts integrated(int k, const swim::energy_selection &cut, double delta);
  Parts parts(int k, const vector<double> &ws, double delta, bool spectral);
  swim::susceptibility_data mori_static(int k, vec3 q, bool sites, bool moments);
  Parts mori_parts(int k, const vector<double> &ws, double delta, bool spectral, bool moments);
  Parts retarded(int k, const vector<double> &ws, double delta, bool moments) {
    if (sw.mori) return mori_parts(k, ws, delta, false, moments);
    return assemble(k, ws, delta, false, nullptr, nullptr, moments);
  }
  Response response(int k, const vector<double> &ws, double delta,
                    const vector<double> *widths = nullptr);

private:
  void prepare_static(int k);
  void refine(int k, const vector<complex> &z, const vector<int> &indices,
              vector<mat> &ret, vector<mat> *advanced);
  Parts assemble(int k, const vector<double> &ws, double delta, bool spectral,
                 const vector<double> *widths = nullptr,
                 const swim::energy_selection *cut = nullptr, bool moments = true);
  Parts thermal_parts(int k, const vector<double> &ws, double delta);
  Parts thermal_project(const Parts &ret, const Parts &zero, const vector<double> &ws,
                        double delta, bool mix, double bandwidth,
                        const std::function<Parts(const vector<double> &)> &probe);
  double bose_bandwidth = 0.;
  Parts window_parts(int k, const vector<double> &ws, double delta);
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

mat mori_poles(Batch &b, int k, const vector<complex> &z, vector<mat> &divided,
               const mat *drive=nullptr, mat *elastic=nullptr);
using window_rule = vector<pair<double,double>>;
window_rule window_projector(double low, double high, double delta);
void project_window(Parts &real, const Parts &imag, const vector<double> &ws, double delta,
                    const window_rule &probes, int threads, bool mixed);

swim::perturbative_data perturbative_averages(const Batch &state, bool matrices);
void free_energy_correction(const Batch &state, swim::interacting_energy_terms &out);
void thermal_correction(const Batch &state, swim::thermodynamic_data &out);
double gaussian_counterterm(const Batch &state, const vector<mat> &normal,
                            const vector<mat> &anomalous);
enum class spectral_sum { equal_time, first, symmetrized };
swim::first_moment_data first_moment(Batch &b, int k, vec3 q, bool linear,
                                      bool sites, bool moments, bool symmetrized);
mat connected_correction(const Batch &b, int k, bool cubic, const mat &normal,
                         const mat &anomalous, const mat &reverse, mat *mixed = nullptr,
                         spectral_sum rule = spectral_sum::equal_time, mat *ll = nullptr);
#ifdef SWIM_STUDIO
int bragg_size(const Batch &b);
matd bragg_block(const Batch &b, int first, int count);
void finish_bragg(Batch &b, const Eigen::Ref<const matd> &columns);
#endif
swim::static_data static_response(Batch &b, int k, vec3 q, bool linear, bool include_bragg,
                                  bool sites, bool moments);
swim::susceptibility_data susceptibility(spin_waves &sw, Batch *b, int k, vec3 q,
                                         bool sites, bool moments);

// Reuse the finite-grid Fourier support across quartic-only iterations.
struct quartic_grid {
  explicit quartic_grid(spin_waves &sw, const string &method = "auto");
  bool uses_bonds() const { return !roots.empty(); }
  bool uses_fft() const { return bool(fft); }
  void residual(const Batch &state, vector<mat> &normal, vector<mat> &anomalous);

  // For finite exchange the iterates live on the distinct bond characters.
  // Direct sums and Ewald retain the top two blocks on the grid instead.
  vec initial_shift(const spin_waves &sw, double mu) const;
  vec pack_residual(const vec &shift, const vector<mat> &normal,
                    const vector<mat> &anomalous) const;
  void expand(const spin_waves &sw, const vec &shift, int k,
              Eigen::Ref<mat> normal, Eigen::Ref<mat> anomalous) const;
  void install(spin_waves &sw, const vec &shift) const;

private:
  vec onsite, onsite_pair;
  std::unique_ptr<quartic_fft> fft;
  vector<complex> y, x;
  void fft_residual(const Batch &state, vector<mat> &normal, vector<mat> &anomalous);
  struct link {
    int a, b;
    std::array<int,3> step;
    complex zz, pm, pp, reverse_pm, reverse_pp;
    complex normal, anomalous, onsite_normal, onsite_anomalous;
  };
  vector<link> links;
  vector<complex> roots;
  complex phase(const link &bond, int i, int j, int k) const;
};
} // namespace bubbles
