#include <vertex/solver.hpp>
#include <bubbles.hpp>
#include <limits>
#include <stdexcept>

namespace vertex {
namespace {
class thread_scope {
#ifndef __EMSCRIPTEN__
  int previous = omp_get_max_threads();
public:
  explicit thread_scope(int threads) { omp_set_num_threads(threads); }
  ~thread_scope() { omp_set_num_threads(previous); }
#else
public:
  explicit thread_scope(int) {}
#endif
};

void validate(const heisenberg_model &model, const vector<vec3> &order,
              const settings &options) {
  const auto n = model.cell.sites.size();
  if (!n || n != order.size() || model.cell.frames.size() != n || model.fields.size() != n)
    throw std::invalid_argument("Supply a field, frame and order vector per site.");
  if (!(options.spin > 0 && std::isfinite(options.spin)) ||
      options.threads < 1 || !std::isfinite(options.pinning))
    throw std::invalid_argument("Check the spin, pinning field and thread count.");
  if (!(options.temperature >= 0. && std::isfinite(options.temperature)))
    throw std::invalid_argument("Temperature must be finite and nonnegative.");
  if (options.dipolar && (options.ew_cutoff < 1 || !std::isfinite(options.ew_lambda) ||
                          options.ew_lambda < 0))
    throw std::invalid_argument("Check the Ewald cutoff and splitting parameter.");
  if (model.cell.dim < 1 || model.cell.dim > 3 ||
      !model.cell.b1.allFinite() || !model.cell.b2.allFinite() || !model.cell.b3.allFinite())
    throw std::invalid_argument("Invalid lattice basis.");
  for (int axis = model.cell.dim; axis < 3; ++axis)
    if (options.size[axis] != 1)
      throw std::invalid_argument("Unused grid dimensions must have length one.");
  for (size_t i = 0; i < n; ++i)
    if (!model.cell.sites[i].allFinite() || !model.cell.frames[i].allFinite() ||
        !model.fields[i].allFinite())
      throw std::invalid_argument("Site positions, frames and fields must be finite.");
  int count = 1;
  for (int length : options.size) {
    if (length < 1 || length > std::numeric_limits<int>::max() / count)
      throw std::invalid_argument("Invalid grid dimensions.");
    count *= length;
  }
  for (const auto &v : order)
    if (!v.allFinite() || !(v.squaredNorm() > 0))
      throw std::invalid_argument("Order vectors must be finite and nonzero.");
  for (const auto &bond : model.exchanges)
    if (bond.site1 < 0 || bond.site2 < 0 || size_t(bond.site1) >= n ||
        size_t(bond.site2) >= n || !bond.t.allFinite() || !bond.index.allFinite())
      throw std::invalid_argument("Invalid exchange or site index.");
#ifdef __EMSCRIPTEN__
  if (options.dipolar || options.threads != 1)
    throw std::invalid_argument("The browser solver is serial and does not support dipoles.");
#endif
}
} // namespace

struct solver::state {
  spin_waves sw;
  const double temperature;
  const string diagrams;
  bubbles::diagram_set active = bubbles::diagram_set::full;
  // Destroy the batch before the tables it references.
  std::unique_ptr<bubbles::Batch> batch;
  vec3 direction = vec3::Zero();
  bool harmonic_ready = false;

  int index(grid q) const {
    return indr(q[0], q[1], q[2], sw.l1, sw.l2, sw.l3);
  }

  state(const heisenberg_model &model, const vector<vec3> &order, const settings &options)
      : sw(options.spin, model, order), temperature(options.temperature), diagrams(options.diagrams) {
    sw.num_threads = options.threads;
    bubbles::apply_bond_identities(sw, diagrams);
#ifndef __EMSCRIPTEN__
    if (options.dipolar) {
      const double lambda = options.ew_lambda == 0
          ? std::sqrt(pi / std::abs(sw.model.cell.volume())) : options.ew_lambda;
      sw.enable_dipolar(lambda, options.ew_cutoff);
    }
#endif
    for (auto &h : sw.local_fields)
      h += options.pinning * vec3(0, 1, 0);
    const auto &l = options.size;
    sw.tabulate_ks(l[0], l[1], l[2]);
    sw.tabulate_Js();
  }
};

solver::solver(const heisenberg_model &model, const vector<vec3> &order, settings options) {
  validate(model, order, options);
  thread_scope scope(options.threads);
  data = std::make_unique<state>(model, order, options);
}

solver::~solver() = default;

const char *solver::backend() {
#if defined(__EMSCRIPTEN__)
  return "wasm";
#elif defined(SW_CUDA)
  return "cuda";
#else
  return "cpu";
#endif
}

const vector<vec3> &solver::sites() const { return data->sw.model.cell.sites; }

spin_waves &solver::transport_modes() {
  if (data->sw.ew_dipolar && data->direction.isZero())
    throw std::invalid_argument("Call prepare_harmonic with a dipolar approach direction.");
  prepare_harmonic(data->direction);
  return data->sw;
}

double solver::temperature() const { return data->temperature; }

matd solver::order() const {
  matd result(data->sw.ns, 3);
  for (int i = 0; i < data->sw.ns; ++i)
    result.row(i) = data->sw.ez[i].real().transpose();
  return result;
}

mat solver::ep() const {
  mat result(data->sw.ns, 3);
  for (int i = 0; i < data->sw.ns; ++i)
    result.row(i) = data->sw.ep[i].transpose();
  return result;
}

void solver::prepare_harmonic(vec3 approach) {
  if (!approach.allFinite())
    throw std::invalid_argument("The approach direction must be finite.");
  auto &sw = data->sw;
  if (data->harmonic_ready && (!sw.ew_dipolar || approach == data->direction))
    return;
  thread_scope scope(sw.num_threads);
  data->batch.reset();
  data->harmonic_ready = false;
#ifndef __EMSCRIPTEN__
  if (sw.ew_dipolar)
    sw.tabulate_zone_center(approach);
#endif
  sw.tabulate_ham0(approach);
  Eigen::LLT<mat> chol;
  for (const auto &h : sw.tM)
    if (!h.allFinite() || !h.isApprox(h.adjoint(), 1e-10) ||
        chol.compute(h).info() != Eigen::Success)
      throw std::runtime_error("Hamiltonian is not positive definite or Hermitian. Check order, fields and pinning.");
  sw.tabulate_eig0();
  for (int k = 0; k < sw.nk; ++k) {
    if (!sw.tX[k].allFinite() || !sw.tY[k].allFinite())
      throw std::runtime_error("Nonfinite modes. Check order, fields and pinning.");
    for (double e : sw.tE[k])
      if (!(e >= 0 && std::isfinite(e)))
        throw std::runtime_error("Unstable spectrum. Check order, fields and pinning.");
  }
  data->active = bubbles::select_diagrams(sw, data->temperature, data->diagrams);
  data->direction = approach;
  data->harmonic_ready = true;
}

void solver::prepare(vec3 approach) {
  prepare_harmonic(approach);
  if (!data->batch) {
    thread_scope scope(data->sw.num_threads);
    data->batch = std::make_unique<bubbles::Batch>(data->sw, data->temperature, data->active);
  }
}

const char *solver::diagram_path() {
  prepare_harmonic(data->direction);
  return bubbles::diagram_name(data->active);
}

double solver::zero_point_energy() {
  prepare_harmonic(data->direction);
  return data->sw.zero_point_energy();
}

double solver::thermal_free_energy() {
  prepare_harmonic(data->direction);
  if (data->temperature == 0.) return 0.;
  for (const auto &bands : data->sw.tE)
    if (bands.front() <= 0.)
      throw std::runtime_error("A thermal zero mode needs explicit regularization. Check pinning.");
  return data->sw.free_energy(data->temperature);
}

energy_terms solver::thermodynamics() {
  prepare_harmonic(data->direction);
  const auto &sw = data->sw;
  // The field, including any pinning, is stored in units of S.
  double classical = .5 * sw.tJ_ZZ_true_0.sum().real();
  for (const auto &h : sw.local_fields) classical -= h[iZ].real();
  double trace = 0.;
  for (const auto &h : sw.tM) trace += h.topLeftCorner(sw.ns, sw.ns).trace().real();
  // Normal ordering a single-ion term also contracts a_i a_i^dagger.
  // Only a genuine on-site term contributes, even on a one-cell grid.
  double onsite = 0.;
  for (const auto &ex : sw.local_exchanges)
    if (ex.site1 == ex.site2 && ex.index.isZero(0.))
      onsite += ex.t(iM, iP).real();
  return {sw.S * sw.S * classical, .5 * (sw.S * onsite - trace / sw.nk),
          zero_point_energy(), thermal_free_energy()};
}

mode_shifts solver::quasiparticles(grid indices, double delta) {
  if (!(delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Broadening must be finite and positive.");
  prepare(data->direction);
  const auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  const int k = data->index(indices);
  mode_shifts out;
  out.bare = sw.tE[k];
  out.shifts = data->batch->shifts(k, delta);
  for (int b = 0; b < sw.ns; ++b) {
    out.energies.push_back(out.bare[b] + out.shifts[b].real());
    out.linewidths.push_back(-out.shifts[b].imag());
  }
  return out;
}

self_energies solver::self_energy(grid indices, const vector<double> &frequencies, double delta) {
  if (!(delta > 0. && std::isfinite(delta)) || frequencies.empty() ||
      frequencies.size() > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Supply frequencies and a finite positive broadening.");
  vector<complex> z;
  z.reserve(frequencies.size());
  for (double w : frequencies) {
    if (!std::isfinite(w)) throw std::invalid_argument("Frequencies must be finite.");
    z.emplace_back(delta, -w); // internal convention i*z = w + i*delta
  }
  prepare(data->direction);
  thread_scope scope(data->sw.num_threads);
  const int k = data->index(indices);
  auto &batch = *data->batch;
  batch.prepare_sweep(k, z.size(), delta);
  return {batch.mp(k, z), batch.mm(k, z)};
}

spectrum solver::point(grid indices, double lo, double hi, int samples, double delta,
                       int diagnostic_bins) {
  if (samples < 2 || !(hi > lo && std::isfinite(hi - lo)) ||
      !(delta > 0 && std::isfinite(delta)) || diagnostic_bins < 0 ||
      diagnostic_bins == 1 || diagnostic_bins > samples)
    throw std::invalid_argument("Invalid frequency grid or broadening.");
  if (!data->batch)
    prepare(data->direction);
  auto &sw = data->sw;
  auto &batch = *data->batch;
  thread_scope scope(sw.num_threads);
  const auto [i, j, l] = indices;
  const int k = data->index(indices);
  spectrum result;
  result.q = sw.get_q(i, j, l);
  result.frequencies = linspace(lo, hi, samples);
  batch.prepare_sweep(k, samples, delta);
  result.energies = sw.tE[k];
  result.edges = sw.two_magnon_edges(k);
  if (diagnostic_bins) {
    result.dos = sw.two_magnon_dos(k, linspace(lo, hi, diagnostic_bins));
    result.shifts = batch.shifts(k, delta);
  }
  tie(result.tt, result.ll, result.tl) = batch.parts(k, result.frequencies, delta, true);
  return result;
}
} // namespace vertex
