#include <swim/solver.hpp>
#include <bubbles.hpp>
#include "thermal.hpp"
#include "quartic.hpp"
#include "quartic_response.hpp"
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace swim {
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
  if (options.broadening != "legacy" && options.broadening != "window")
    throw std::invalid_argument("Use legacy or window broadening.");
  if (options.corrections != "auto" && options.corrections != "one_loop" &&
      options.corrections != "none")
    throw std::invalid_argument("Use corrections=auto, none or one_loop.");
  if (options.tadpole != "auto" && options.tadpole != "off" &&
      options.tadpole != "perturbative" && options.tadpole != "iterate")
    throw std::invalid_argument("Use tadpole=auto, off, perturbative or iterate.");
  if (options.self_consistent.empty() &&
      (options.corrections != "auto" || options.tadpole != "auto"))
    throw std::invalid_argument("Reference corrections and tadpole require quartic self-consistency.");
  if (options.tadpole == "perturbative" && options.corrections != "one_loop")
    throw std::invalid_argument("A perturbative tadpole requires corrections=one_loop.");
  const auto &mode = options.resummation;
  if (mode != "dyson" && mode != "vertex_product" && mode != "mori" && mode != "mori_angular")
    throw std::invalid_argument("Use resummation dyson, vertex_product, mori or mori_angular.");
  if (mode == "mori" || mode == "mori_angular") {
    if (options.linear || options.statistics != "quantum" ||
        options.vertex_product || options.refine_green)
      throw std::invalid_argument("Experimental Mori requires nonlinear quantum spin waves "
                                  "without vertex_product or refine_green.");
    if (!options.self_consistent.empty() && options.corrections != "one_loop")
      throw std::invalid_argument("Experimental Mori on a quartic reference requires corrections=one_loop.");
  }
  if ((options.vertex_product || mode == "vertex_product") && options.linear)
    throw std::invalid_argument("vertex_product requires nonlinear spin waves.");
  if (options.statistics != "quantum" && options.statistics != "classical")
    throw std::invalid_argument("Use quantum or classical statistics.");
  if (options.statistics == "classical" && options.temperature == 0.)
    throw std::invalid_argument("Classical spin waves require a positive temperature.");
  if (options.quartic_solver != "auto" &&
      (options.self_consistent != "quartic" ||
       (options.quartic_solver != "anderson" && options.quartic_solver != "broyden" &&
        options.quartic_solver != "mixing")))
    throw std::invalid_argument("Use quartic_solver auto, anderson, broyden or mixing with quartic self-consistency.");
  if (options.quartic_sum != "auto" &&
      (options.self_consistent != "quartic" ||
       (options.quartic_sum != "direct" && options.quartic_sum != "fft")))
    throw std::invalid_argument("Use quartic_sum auto, direct or fft with quartic self-consistency.");
  if (!options.self_consistent.empty()) {
    if (options.self_consistent != "quartic" || options.linear ||
        options.diagrams == "number_conserving")
      throw std::invalid_argument("Quartic self-consistency requires nonlinear mode and auto or full diagrams.");
    if (!(options.mixing > 0. && options.mixing <= 1. && options.mf_tol > 0. &&
          std::isfinite(options.mf_tol) && std::isfinite(options.mu) && options.mf_iter > 0))
      throw std::invalid_argument("Check mu, mixing, mf_tol and mf_iter.");
  }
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
  if (options.threads != 1)
    throw std::invalid_argument("The browser solver is serial.");
#endif
}
} // namespace

struct solver::state {
  spin_waves sw;
  const grid size;
  const bool linear;
  const double temperature;
  const string diagrams;
  const settings options;
  convergence_data history;
  double counterterm = 0.;
  bubbles::diagram_set active = bubbles::diagram_set::full;
  // Destroy the batch before the tables it references.
  std::unique_ptr<bubbles::Batch> batch;
  vec3 direction = vec3::Zero();
  bool grid_ready = false, prepared_quartic = false;
  bool loop() const { return options.corrections == "one_loop"; }
  bool gaussian_only() const { return quartic() && !loop(); }
  bool iterate_source() const { return options.tadpole == "iterate"; }
  bool use_source() const {
    return iterate_source() || (loop() && options.tadpole != "off");
  }
  reference_data forces;
  vector<mat> seed;

  bool quartic() const { return options.self_consistent == "quartic"; }

  int index(grid q) const {
    return indr(q[0], q[1], q[2], sw.l1, sw.l2, sw.l3);
  }

  vec3 momentum(grid q, bool wrap) {
    if (wrap)
      for (int i = 0; i < 3; ++i) q[i] = sh(q[i], size[i]);
    return sw.get_q(q[0], q[1], q[2], size[0], size[1], size[2]);
  }

  void tabulate() {
    sw.tabulate_ks(size[0], size[1], size[2]);
    sw.tabulate_Js();
  }

  state(const heisenberg_model &model, const vector<vec3> &order, const settings &options)
      : sw(options.spin, model, order), size(options.size), linear(options.linear),
        temperature(options.temperature), diagrams(options.diagrams), options(options) {
    sw.num_threads = options.threads;
    sw.classical = options.statistics == "classical";
    sw.observation_window = options.broadening == "window";
    sw.refine_green = options.refine_green;
    sw.vertex_product = options.vertex_product || options.resummation == "vertex_product";
    sw.mori_angular = options.resummation == "mori_angular";
    sw.mori = sw.mori_angular || options.resummation == "mori";
    bubbles::apply_bond_identities(sw, diagrams);
    if (options.dipolar) {
      const double lambda = options.ew_lambda == 0
          ? ewald_splitting(sw.model.cell) : options.ew_lambda;
      sw.enable_dipolar(lambda, options.ew_cutoff);
#ifdef SWIM_STUDIO
      sw.ewald_row = options.ewald_row;
      sw.ewald_progress = options.ewald_progress;
#endif
    }
    // Row sum bound for ||H(k)||, including at a cancellation such as
    // the uniform ferromagnet at Gamma. No matrix scan on the linear path.
    vector<double> scale(sw.ns);
    for (int i = 0; i < sw.ns; ++i) {
      sw.local_fields[i][iZ] += options.pinning;
      scale[i] = std::abs(sw.local_fields[i][iZ]);
    }
    for (const auto &bond : sw.local_exchanges) {
      const auto &t = bond.t;
      scale[bond.site1] += std::abs(t(iZ,iZ)) + std::abs(t(iP,iM)) + std::abs(t(iP,iP));
    }
    sw.stiffness_scale = sw.S * *std::max_element(scale.begin(),scale.end());
    sw.soft_energy = sw.stiffness_scale *
                     std::sqrt(64 * sw.ns * std::numeric_limits<double>::epsilon());
  }

  grid coordinates(int k) const {
    return {k / size[2] / size[1], k / size[2] % size[1], k % size[2]};
  }

  [[noreturn]] void fail_mode(int k, bool dressed, const char *problem) const {
    const auto q = coordinates(k);
    std::ostringstream message;
    message << problem << " at grid index " << k << " (" << q[0] << ", " << q[1]
            << ", " << q[2] << "). Hamiltonian is not positive definite";
    if (dressed)
      message << " in quartic iteration " << history.iterations()+1
              << ". Check the initial mu, mixing and order.";
    else
      message << ". Check order, fields and pinning.";
    throw std::runtime_error(message.str());
  }

  void diagonalize(bool dressed, detail::quartic_steps *steps = nullptr,
                   const bubbles::quartic_grid *grid = nullptr) {
    Eigen::LLT<mat> chol;
    mat shifted;
    for (;;) {
      int bad = -1;
      double screen = sw.soft_energy;
      for (int k = 0; k < sw.nk; ++k) {
        if (dressed) shifted = sw.tM[k] + sw.tdM[k];
        const mat &h = dressed ? shifted : sw.tM[k];
        if (!h.allFinite() || !h.isApprox(h.adjoint(), 1e-10))
          fail_mode(k, dressed, "Nonfinite or non-Hermitian matrix");
        if (chol.compute(h).info() != Eigen::Success) {
          bad = k;
          break;
        }
        if (dressed || sw.ew_dipolar)
          screen = std::max(screen, h.norm() *
                            std::sqrt(64 * sw.ns * std::numeric_limits<double>::epsilon()));
      }
      if (bad < 0) {
        sw.tabulate_eig0();
        for (int k = 0; k < sw.nk; ++k) {
          // min |omega|^2 <= lambda_min(H) ||H||, by applying
          // sqrt(H) eta sqrt(H) to a soft eigenvector of H. The opposite
          // sign is checked at -k. Reuse the existing sorted energies.
          if (sw.tE[k].front() <= screen) {
            if (dressed) shifted = sw.tM[k] + sw.tdM[k];
            const mat &h = dressed ? shifted : sw.tM[k];
            auto z = sw.check_kernel(h, sw.stiffness_tolerance(h));
            if (z.negative || z.singular || (temperature > 0. && z.nullity)) {
              bad = k;
              break;
            }
          }
          if (!sw.tX[k].allFinite() || !sw.tY[k].allFinite())
            throw std::runtime_error("Nonfinite modes. Check order, fields and pinning.");
          for (double e : sw.tE[k])
            if (!(e >= 0 && std::isfinite(e)))
              throw std::runtime_error("Unstable spectrum. Check order, fields and pinning.");
        }
      }
      if (bad < 0) return;
      if (steps && steps->backtrack(history)) {
        grid->install(sw,steps->x);
        continue;
      }
      if (dressed) shifted = sw.tM[bad] + sw.tdM[bad];
      const mat &h = dressed ? shifted : sw.tM[bad];
      auto z = sw.check_kernel(h, sw.stiffness_tolerance(h));
      fail_mode(bad, dressed, z.negative ? "Unstable order (negative stiffness)" :
                z.nullity ? "Unregulated zero mode" : "Failed harmonic factorization");
    }
  }

  // Positive rhs conventions as in EqualTime::expectations. For a rotated
  // reference include the physical linear term, not just the contraction.
  void displacement(bubbles::Batch &b) {
    const int n = sw.ns;
    auto &f = forces;
    f.fluctuation = b.contraction_source().head(n);
    f.classical.resize(n);
    for (int a=0; a<n; ++a)
      f.classical[a] = sw.S * std::sqrt(sw.S) *
          (sw.local_fields[a][iP] - sw.tJ_PZ_true_0.row(a).sum());
    f.remaining = f.fluctuation + f.classical;
    f.displacement = vec::Zero(n);
    if (!use_source() || f.remaining.isZero(0.)) return;
    const mat h = sw.tM[0]+sw.tdM[0];
    vec rhs(2*n);
    rhs << f.remaining, f.remaining.conjugate();
    Eigen::SelfAdjointEigenSolver<mat> eig(h);
    if (eig.info()!=Eigen::Success)
      throw std::runtime_error("Failed static tadpole solve.");
    vec coeff = eig.eigenvectors().adjoint()*rhs;
    const double threshold = sw.stiffness_tolerance(h);
    for (int i=0;i<2*n;++i) {
      if (eig.eigenvalues()[i] > threshold)
        coeff[i] /= eig.eigenvalues()[i];
      else if (std::abs(coeff[i]) > 128*std::numeric_limits<double>::epsilon() *
               (rhs.norm() + sw.stiffness_scale*std::sqrt(sw.S)))
        throw std::domain_error("Tadpole force along a zero mode. Check order and pinning.");
      else coeff[i] = 0.;
    }
    const vec v = eig.eigenvectors()*coeff;
    f.displacement = .5*(v.head(n)+v.tail(n).conjugate());
    if (!f.displacement.allFinite()) throw std::domain_error("Nonfinite displacement.");
    b.one.assign(f.displacement.data(),f.displacement.data()+n);
  }

  void add_tadpole(const vector<complex> &one, vector<mat> &normal, vector<mat> &pair) {
    // Same contraction as StaticColumns::finish. The short-range and
    // FFT quartic sums know nothing about the one-point source.
    const int n = sw.ns;
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1)
    for (int k=0; k<sw.nk; ++k)
      for (int a=0; a<n; ++a)
        for (int b=0; b<n; ++b)
          for (int m=0; m<n; ++m) {
            pair[k](a,b) += sw.tT(a,b,m,k,sw.ineg(k))*one[m];
            normal[k](a,b) += conj(sw.tT(b,m,a,k,0))*one[m] +
                              sw.tT(m,a,b,0,k)*conj(one[m]);
          }
  }

  void iterate_quartic() {
    const int n = sw.ns;
    // The dynamic pair bubble is never iterated. A full batch retains the
    // cubic vertices for the optional static source and the final pass.
    const auto response = diagrams == "full" || loop() || iterate_source() ? bubbles::diagram_set::full
                                             : bubbles::diagram_set::longitudinal;
    history = {};
    // A stabilizing initial guess. No chemical potential enters the target.
    const bool warm = !seed.empty();
    if (warm) sw.tdM = std::move(seed);
    else for (auto &shift : sw.tdM) shift.diagonal().setConstant(options.mu);
#ifdef SWIM_STUDIO
    // Restored shifts go through the same positivity and residual checks.
    if (options.initial_shifts) {
      if (options.mf_iter != 1)
        throw std::invalid_argument("A restored shift must be verified in a single solve.");
      options.initial_shifts(sw.tdM);
    }
#endif
    bubbles::quartic_grid grid(sw, options.quartic_sum);
    // Retain the fast contraction, but mix the actual Nambu blocks when
    // the proposed shift is not the packed pure-quartic polynomial.
    bubbles::quartic_grid dense(sw, "direct");
    auto &space = iterate_source() || warm ? dense : grid;
    std::unique_ptr<detail::quartic_steps> steps;
    vector<mat> normal, anomalous;
    for (int step = 0; step < options.mf_iter; ++step) {
      diagonalize(true,steps.get(),&space);
      auto trial = std::make_unique<bubbles::Batch>(sw, temperature, response, false);
      grid.residual(*trial, normal, anomalous);
      if (iterate_source()) {
        displacement(*trial);
        add_tadpole(trial->one,normal,anomalous);
      }
      double residual = 0.;
      for (int k = 0; k < sw.nk; ++k) {
        if (!normal[k].allFinite() || !anomalous[k].allFinite())
          throw std::runtime_error("Nonfinite quartic self-energy.");
        residual = std::max({residual, normal[k].cwiseAbs().maxCoeff(),
                            anomalous[k].cwiseAbs().maxCoeff()});
      }
      history.residuals.push_back(residual);
#ifdef SWIM_STUDIO
      if (options.iteration) options.iteration(step+1, residual);
#endif
      if (residual <= options.mf_tol) {
        // Keep the modes, covariance and Hamiltonian from this same solve.
        // Contract the final residual now, before releasing both work arrays.
        if (!iterate_source()) {
          counterterm = bubbles::gaussian_counterterm(*trial,normal,anomalous);
          if (loop()) displacement(*trial);
        }
        forces.residual = residual;
        trial->dressed = !loop();
        batch = std::move(trial);
        return;
      }
      if (step+1 == options.mf_iter) break;
      if (options.quartic_solver != "mixing") {
        if (!steps) {
          vec x = space.initial_shift(sw,options.mu);
          if (warm)
            for (int k=0; k<sw.nk; ++k) {
              auto *p = x.data()+2*size_t(k)*n*n;
              Eigen::Map<mat>(p,n,n) = sw.tdM[k].topLeftCorner(n,n);
              Eigen::Map<mat>(p+n*n,n,n) = sw.tdM[k].topRightCorner(n,n);
            }
          steps = std::make_unique<detail::quartic_steps>(options,std::move(x));
        }
        steps->next(space.pack_residual(steps->x,normal,anomalous),residual,history);
        space.install(sw,steps->x);
        continue;
      }
      for (int k = 0; k < sw.nk; ++k) {
        mat &shift = sw.tdM[k];
        shift.topLeftCorner(n,n) += options.mixing * normal[k];
        shift.bottomRightCorner(n,n) += options.mixing * normal[sw.ineg(k)].transpose();
        shift.topRightCorner(n,n) += options.mixing * anomalous[k];
        shift.bottomLeftCorner(n,n) += options.mixing * anomalous[k].adjoint();
      }
    }
    std::ostringstream message;
    message << "Quartic iteration did not converge after " << options.mf_iter
            << " solves. Residual " << history.residual() << " exceeds mf_tol " << options.mf_tol;
    throw std::runtime_error(message.str());
  }
};

solver::solver(const heisenberg_model &model, const vector<vec3> &order, settings options) {
  validate(model, order, options);
  if (options.self_consistent == "quartic" && options.quartic_solver == "auto")
    options.quartic_solver = "anderson";
  thread_scope scope(options.threads);
  data = std::make_unique<state>(model, order, options);
  if (options.auto_pinning) {
    if (options.pinning != 0.)
      throw std::invalid_argument("Choose either automatic or explicit pinning.");
    options.pinning = pinning_scale();
    if (options.pinning > 0.) data = std::make_unique<state>(model, order, options);
  }
}

double solver::pinning() const { return data->options.pinning; }

zero_mode_report solver::zero_modes(vec3 approach, bool require_gap) const {
  if (!approach.allFinite()) throw std::invalid_argument("Invalid approach direction.");
  if (data->sw.directional_dipoles() && approach.isZero())
    throw std::invalid_argument("Dipoles need a direction. Use pinning_scale with an approach and set an explicit pinning.");
  if (!approach.isZero()) approach.normalize();
  // A private workspace leaves prepared modes, including a converged quartic
  // solution, unchanged. Rebuild at zero pinning rather than subtracting it.
  auto options = data->options;
  options.pinning = 0.;
  options.auto_pinning = false;
  thread_scope scope(options.threads);
  state bare(data->sw.model, data->sw.order, options);
  bare.tabulate();
  auto &sw = bare.sw;
  if (sw.directional_dipoles()) sw.tabulate_zone_center(approach);
  sw.tabulate_ham0(approach);
  zero_mode_report out;
  bool needs_gap = require_gap || options.temperature > 0.;
  Eigen::SelfAdjointEigenSolver<mat> eig;
  for (int k = 0; k < sw.nk; ++k) {
    const auto &h = sw.tM[k];
    if (!h.allFinite() || !h.isApprox(h.adjoint(), 1.e-10))
      throw std::domain_error("Nonfinite or non-Hermitian harmonic matrix.");
    const double tol = sw.stiffness_tolerance(h);
    eig.compute(h, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success)
      throw std::runtime_error("Cannot determine harmonic stiffness.");
    const auto &v = eig.eigenvalues();
    if (!k || v[0] < out.minimum) {
      out.minimum = v[0];
      out.minimum_index = bare.coordinates(k);
    }
    if (v[0] < -tol) out.unstable = true;
    if (v[0] <= tol && v[0] >= -tol) {
      auto z = sw.check_kernel(h, tol);
      out.points.push_back({bare.coordinates(k), z.nullity, z.singular, tol});
      needs_gap |= z.singular > 0;
    }
    for (int i = 0; i < v.size(); ++i)
      if (v[i] > tol) {
        if (!out.first_positive || v[i] < out.first_positive) out.first_positive = v[i];
        break;
      }
  }
  if (out.unstable) {
    out.reason = "Negative harmonic stiffness. Check the order before choosing pinning.";
    return out;
  }
  if (out.points.empty() || !needs_gap) return out;
  if (!out.first_positive || int(out.points.size()) == sw.nk) {
    out.reason = "No resolved grid spacing for a pinning estimate. Check for a flat zero band or increase the grid.";
    return out;
  }
  // Pinning adds S*eta to every eigenvalue of H. Limit the change
  // of the softest resolved stiffness to five percent.
  const double shift = .05 * out.first_positive;
  out.suggested = shift / sw.S;
  out.trial_density.resize(sw.ns);
  for (const auto &point : out.points) {
    if (shift <= 2 * point.tolerance || !std::isfinite(out.suggested)) {
      out.reason = "No resolvable pinning within five percent of the first positive stiffness.";
      return out;
    }
    mat h = sw.tM[bare.index(point.index)];
    h.diagonal().array() += shift;
    if (h.llt().info() != Eigen::Success)
      throw std::domain_error("Pinning trial has nonpositive stiffness.");
    auto &trial = sw.eigensolver;
    trial.compute(sw.eta, h, Eigen::ABx_lx | Eigen::ComputeEigenvectors);
    if (trial.info() != Eigen::Success)
      throw std::runtime_error("Cannot verify pinning estimate.");
    for (int j = 0; j < sw.ns; ++j) {
      const double e = trial.eigenvalues()[sw.ns+j];
      if (!(e > 0. && std::isfinite(e)))
        throw std::domain_error("Invalid mode in pinning trial.");
      if (!out.trial_gap || e < out.trial_gap) out.trial_gap = e;
      const double n = options.temperature > 0. ?
          bubbles::population(e, options.temperature, sw.classical) : 0.;
      const auto v = trial.eigenvectors().col(sw.ns+j);
      for (int i = 0; i < sw.ns; ++i)
        out.trial_density[i] += e/sw.nk * (std::norm(v[i])*n +
            std::norm(v[i+sw.ns])*(n + (sw.classical ? 0. : 1.)));
    }
  }
  return out;
}

solver::~solver() = default;

#ifdef SWIM_STUDIO
spin_waves &solver::prepared_modes() {
  if (!data->grid_ready) throw std::logic_error("Prepare the grid first.");
  return data->sw;
}
#endif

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
  if (data->sw.directional_dipoles() && data->direction.isZero())
    throw std::invalid_argument("Call prepare_harmonic with a dipolar approach direction.");
  prepare_harmonic(data->direction);
  return data->sw;
}

spin_waves &solver::raman_modes(bool perturbative) {
  if (perturbative && data->linear)
    throw std::invalid_argument("Perturbative Raman requires linear=false.");
  if (data->quartic())
    throw std::invalid_argument("Raman requires a calculation without quartic iteration.");
  return transport_modes();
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

bool solver::preserves_quartic(const Eigen::Matrix3i &action, const vector<int> &sites,
                                const vector<Eigen::Vector3i> &offsets, const vector<mat3> &spin,
                                double tolerance) {
  auto &sw=data->sw;
  const int n=sw.ns;
  if(!data->quartic() || sw.ew_dipolar || sites.size()!=size_t(n) ||
     offsets.size()!=size_t(n) || spin.size()!=size_t(n) || !(tolerance>0 && tolerance<1))
    throw std::invalid_argument("Invalid quartic symmetry check");
  vector<int> p(2*n);
  vector<complex> gauge(n),phase(2*n);
  vector<bool> seen(n);
  for(int i=0;i<n;++i) {
    const int j=sites[i];
    if(j<0 || j>=n || seen[j] || !spin[i].allFinite())
      throw std::invalid_argument("Invalid site action");
    seen[j]=true;
    p[i]=j; p[i+n]=j+n;
    // In spin coordinates the annihilation amplitude multiplies e_minus.
    // Both Nambu components carry the same cell phase and opposite gauges.
    gauge[i]=sw.em[j].dot(spin[i]*sw.em[i]);
    if(std::abs(std::abs(gauge[i])-1.)>tolerance) return false;
  }
  prepare();
  const auto &l=data->size;
  for(int x=0;x<l[0];++x) for(int y=0;y<l[1];++y) for(int z=0;z<l[2];++z) {
    const grid k{x,y,z};
    grid target{};
    for(int j=0;j<3;++j) {
      std::int64_t sum=0;
      for(int i=0;i<3;++i) sum+=std::int64_t(k[i])*action(i,j);
      target[j]=int(sum%l[j]);
      if(target[j]<0) target[j]+=l[j];
    }
    for(int i=0;i<n;++i) {
      double turns=0;
      for(int j=0;j<3;++j)
        turns+=double(std::int64_t(offsets[i][j])*target[j]%l[j])/l[j];
      const complex translation=std::polar(1.,-2*pi*turns);
      phase[i]=translation*gauge[i];
      phase[i+n]=translation*std::conj(gauge[i]);
    }
    const int source=data->index(k);
    const auto &a=sw.tdM[source], &b=sw.tdM[data->index(target)];
    // A vanishing matrix element can be a cancellation. Measure its
    // absolute error against the energy scale at k, independent of units.
    const double bound=tolerance*std::max(sw.tM[source].cwiseAbs().maxCoeff(),
                                          a.cwiseAbs().maxCoeff());
    for(int j=0;j<2*n;++j) for(int i=0;i<2*n;++i)
      if(!(std::abs(b(p[i],p[j])-phase[i]*a(i,j)*std::conj(phase[j]))<=bound)) return false;
  }
  return true;
}

void solver::prepare_harmonic(vec3 approach) {
  prepare_grid(approach, false);
}

void solver::prepare_grid(vec3 approach, bool quartic) {
  if (!approach.allFinite())
    throw std::invalid_argument("The approach direction must be finite.");
  auto &sw = data->sw;
  if (data->grid_ready && data->prepared_quartic == quartic && (!sw.directional_dipoles() || approach == data->direction))
    return;
  thread_scope scope(sw.num_threads);
  data->batch.reset();
  data->grid_ready = false;
  data->prepared_quartic = quartic;
  sw.no_decay = quartic && !data->loop();
  if (sw.tK.empty()) data->tabulate();
  if (sw.directional_dipoles())
    sw.tabulate_zone_center(approach);
  sw.tabulate_ham0(approach);
  // Corrected quartic references solve for the classical and fluctuation
  // forces together. An unshifted expansion has no such torque term.
  if (sw.mori && !(quartic && data->use_source())) {
    for (int i=0; i<sw.ns; ++i) {
      const auto field=sw.local_fields[i][iP];
      const auto bonds=sw.tJ_PZ_true_0.row(i);
      const double torque=sw.S*std::abs(field-bonds.sum());
      const double scale=std::max(sw.stiffness_scale,
          sw.S*(std::abs(field)+bonds.cwiseAbs().sum()+sw.tM[0].row(i).norm()/sw.S));
      if (torque>1.e-8*scale)
        throw std::domain_error("Mori requires a stationary classical order. Check the field and order at site "
                                +std::to_string(i)+".");
    }
  }
  if (quartic) {
    data->iterate_quartic();
  } else {
    data->diagonalize(false);
    if (!data->linear)
      data->active = bubbles::select_diagrams(sw, data->temperature, data->diagrams);
  }
  data->direction = approach;
  data->grid_ready = true;
}

void solver::prepare(vec3 approach) {
  if (data->linear) {
    // Only grid observables (thermodynamics and transport) need the tables.
    if (!approach.allFinite())
      throw std::invalid_argument("The approach direction must be finite.");
    if (data->sw.directional_dipoles() && approach != data->direction)
      data->grid_ready = false;
    data->direction = approach;
    return;
  }
  prepare_grid(approach, data->quartic());
  if (!data->batch) {
    thread_scope scope(data->sw.num_threads);
    data->batch = std::make_unique<bubbles::Batch>(data->sw, data->temperature, data->active);
  }
}

const char *solver::diagram_path() {
  if (data->linear) return "linear";
  if (data->quartic()) return data->loop() ? "quartic_one_loop" : "quartic";
  prepare_harmonic(data->direction);
  return bubbles::diagram_name(data->active);
}

convergence_data solver::convergence() {
  if (!data->quartic())
    throw std::invalid_argument("Convergence requires quartic self-consistency.");
  prepare(data->direction);
  return data->history;
}

// On the centred branch the covariance and auxiliary shift are stationary.
// Differentiate the original Gaussian Wick expectation at fixed local
// contractions. Parallel transport gives de+ = -p z, dz = p e- + p* e+
// with p = e+ . dz. Both endpoints of every directed bond contribute.
matd solver::order_gradient(vec3 approach) {
  if (!data->quartic() || data->iterate_source())
    throw std::invalid_argument("Order gradients require a centred quartic reference.");
  prepare(approach);
  auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  auto &b = *data->batch;
  const int n=sw.ns, count=sw.nk;
  const double s=sw.S;
  const auto &d=b.density;
  const auto &p=b.pair;
  // Store the coefficient of 2 Re[(e+ . dz)* g].
  vec g=vec::Zero(n);
  for (int a=0;a<n;++a) {
    g[a] = -(s-d[a])*s*sw.local_fields[a][iP];
    for (int j=0;j<n;++j) {
      g[a] += (s*s-s*(d[a]+d[j]))*sw.tJ_PZ_true_0(a,j);
      g[a] += d[a]*d[j]*sw.tJ_PZ[0](a,j);
    }
  }
  // A normal-ordering contact requires a physical single ion, not a
  // finite-grid alias. Differentiate its constant and both quadratic terms.
  if (!sw.classical)
    for (int i=0;i<sw.nt;++i) if (is_single_ion(sw.model.exchanges[i])) {
      int a=sw.local_exchanges[i].site1;
      const complex j=sw.local_exchanges[i].t(iP,iZ);
      g[a] += (.5*(3*d[a]-s))*j + .25*p[a]*conj(j);
    }

  // Two normal-ordered cross contractions of n_a n_j. The disconnected
  // contraction is already included above. Reuse one FFT work area.
  bubbles::quartic_fft fft(sw.l1,sw.l2,sw.l3,1,sw.num_threads);
  vector<complex> y(count), x(count), ll(count);
  for (int a=0;a<n;++a) for (int j=0;j<n;++j) {
    for (int t=0;t<2;++t) {
      const auto &table=t ? b.yx : b.yy;
      for (int k=0;k<count;++k) {
        y[k]=table[k](a,j);
        x[k]=conj(table[sw.ineg(k)](a,j));
      }
      fft.prepare(0,y.data());
      fft.convolve(0,x.data());
      for (int k=0;k<count;++k) ll[k]=t ? ll[k]+x[k] : x[k];
    }
    complex sum{};
    for (int k=0;k<count;++k) {
      const int mk=sw.ineg(k);
      const auto &N=b.yy[mk], &P=b.yx[mk];
      const double length=s-.5*(d[a]+d[j]);
      const complex normal=length*N(a,j) -
          .25*(p[a]*conj(P(j,a))+P(a,j)*conj(p[j]));
      const complex pair=length*P(a,j) -
          .25*(p[a]*b.yy[k](j,a)+N(a,j)*p[j]);
      sum += sw.tJ_PZ[k](a,j)*ll[k] - sw.tJ_PZ[k](j,a)*normal
             - conj(sw.tJ_PZ[mk](j,a))*pair;
    }
    g[a] += sum/double(count);
  }
  matd result(n,3);
  for (int a=0;a<n;++a) result.row(a)=2.*(sw.em[a]*g[a]).real().transpose();
  if (!result.allFinite()) throw std::runtime_error("Nonfinite Gaussian gradient.");
  return result;
}

order_solution solver::relax_order(vec3 approach, double tol, int max_iter) const {
  if (!data->quartic() || !(tol>0 && std::isfinite(tol)) || max_iter<1)
    throw std::invalid_argument("Use a quartic reference, positive angular tolerance and iteration limit.");
  auto options = data->options;
  options.resummation="dyson";
  options.corrections="none";
  options.tadpole="off";
  options.auto_pinning=false;
  options.mf_tol=std::min({options.mf_tol,.01*tol,1.e-10});
#ifdef SWIM_STUDIO
  options.initial_shifts=nullptr;
#endif
  const auto &model=data->sw.model;
  const int n=data->sw.ns;
  order_solution result;
  auto current=std::make_unique<solver>(model,data->sw.order,options);
  current->prepare(approach);
  auto energy=[](solver &s) {return s.quartic_free_energy();};
  auto record=[&]() {
    result.order=current->order();
    result.gradient=current->order_gradient(approach);
    result.energies.push_back(energy(*current));
    result.residuals.push_back(current->data->history.residual());
  };
  record();
  // Inverse BFGS on the embedding space, projected onto each tangent
  // plane. The line search uses a new solver for every retracted trial.
  const double scale=std::max(1.e-12, data->sw.stiffness_scale*options.spin);
  matd h=matd::Identity(3*n,3*n)/scale;
  auto flat=[&](const matd &a)->vecd { return Eigen::Map<const vecd>(a.data(),3*n); };
  auto solve_trial=[&](const matd &move) {
    vector<vec3> directions(n);
    for (int a=0;a<n;++a)
      directions[a]=(result.order.row(a)+move.row(a)).normalized().transpose();
    auto trial=std::make_unique<solver>(model,directions,options);
    // Parallel transport the accepted shift. The native frame at the
    // trial direction can have an arbitrary additional phase.
    const auto &old=current->data->sw;
    vec phase(2*n);
    for (int a=0;a<n;++a) {
      const auto &z=directions[a];
      const vec3 previous=old.ez[a].real();
      const vec3c transported=old.em[a]-(previous+z)*
          (z.transpose()*old.em[a]).value()/(1.+previous.dot(z));
      phase[a]=(trial->data->sw.ep[a].transpose()*transported).value();
      phase[n+a]=conj(phase[a]);
    }
    auto &seed=trial->data->seed;
    seed.reserve(old.nk);
    for (auto &x:old.tdM) seed.push_back(phase.asDiagonal()*x*phase.conjugate().asDiagonal());
    trial->prepare(approach);
    return trial;
  };
  for (int iter=0;iter<=max_iter;++iter) {
    const vecd g=flat(result.gradient);
    vecd step=-h*g;
    Eigen::Map<matd> tangent(step.data(),n,3);
    if (result.gradient.rowwise().norm().maxCoeff()<=tol) {
      // A repelling covariance branch may not persist into neighbouring
      // angles. Diagnose it before attempting the angular differences.
      {
        bubbles::quartic_response probe(*current->data->batch,options.quartic_sum);
        result.covariance_probe=probe.curvature_probe();
        if (result.covariance_probe < -1.e-7)
          throw std::runtime_error("Unstable covariance branch at stationary Gaussian order.");
      }
      // A zero torque can be a collective saddle even if each one-site
      // rotation is uphill. Re-solve the covariance on both sides of
      // every tangent and test the entire constrained angular Hessian.
      const auto &sw=current->data->sw;
      matd basis=matd::Zero(3*n,2*n), curvature(2*n,2*n);
      for (int a=0;a<n;++a) for (int d=0;d<3;++d) {
        basis(a+d*n,2*a)=std::sqrt(2.)*sw.ep[a][d].real();
        basis(a+d*n,2*a+1)=std::sqrt(2.)*sw.ep[a][d].imag();
      }
      for (int j=0;j<2*n;++j) {
        const Eigen::Map<const matd> axis(basis.col(j).data(),n,3);
        double eps=1.e-4;
        for (;;) {
          try {
            const vecd plus=flat(solve_trial(eps*axis)->order_gradient(approach));
            const vecd minus=flat(solve_trial(-eps*axis)->order_gradient(approach));
            curvature.col(j)=basis.transpose()*(plus-minus)/(2*eps);
            break;
          } catch (const std::runtime_error &) {
            if (eps<2.e-6) throw std::runtime_error("Cannot resolve angular curvature on this branch.");
            eps*=.25;
          }
        }
      }
      const double limit=std::max(1.e-7*scale,8.*options.mf_tol/1.e-4);
      if ((curvature-curvature.transpose()).cwiseAbs().maxCoeff()>32.*limit)
        throw std::runtime_error("Nonreciprocal angular curvature. Check branch and inner tolerance.");
      Eigen::SelfAdjointEigenSolver<matd> eig(.5*(curvature+curvature.transpose()));
      if (eig.info()!=Eigen::Success)
        throw std::runtime_error("Failed angular curvature check.");
      result.angular_minimum=eig.eigenvalues()[0];
      if (result.angular_minimum>=-limit) {
#ifdef SWIM_STUDIO
        if (options.accepted_order)
          options.accepted_order(current->data->sw.tdM, current->data->history.residuals);
#endif
        return result;
      }
      step=.2*basis*eig.eigenvectors().col(0);
      if (step.dot(g)>0) step=-step;
      h=matd::Identity(3*n,3*n)/scale;
    } else {
      for (int a=0;a<n;++a)
        tangent.row(a)-=tangent.row(a).dot(result.order.row(a))*result.order.row(a);
      if (!(g.dot(step)<0.)) step=-g/scale;
    }
    if (iter==max_iter) break;
    const double radius=tangent.rowwise().norm().maxCoeff();
    if (radius>.4) step*=.4/radius;
    bool accepted=false;
    for (int back=0;back<26;++back) {
      const double fraction=std::ldexp(1.,-back);
      std::unique_ptr<solver> trial;
      double proposed;
      try {
        trial=solve_trial(fraction*tangent);
        proposed=energy(*trial);
      } catch (const std::runtime_error &) {
        ++result.rejected;
        continue;
      }
      const double f=result.energies.back();
      const double noise=32*std::numeric_limits<double>::epsilon()*std::max(scale,std::abs(f));
      if (proposed>f+1.e-4*fraction*g.dot(step)+noise ||
          (proposed>=f && trial->order_gradient(approach).norm()>=g.norm())) {
        ++result.rejected;
        continue;
      }
      vecd change=flat(trial->order()-result.order);
      current=std::move(trial);
      record();
      vecd y=flat(result.gradient)-g;
      const double sy=change.dot(y);
      if (sy>1.e-9*change.norm()*y.norm()) {
        const vecd hy=h*y;
        h += ((1.+y.dot(hy)/sy)*change*change.transpose()-
               change*hy.transpose()-hy*change.transpose())/sy;
      } else h=matd::Identity(3*n,3*n)/scale;
      accepted=true;
      break;
    }
    if (!accepted)
      throw std::runtime_error("No stable descending quartic order step. Check branch, tolerance and pinning.");
  }
  throw std::runtime_error("Quartic order did not converge within the angular iteration limit.");
}

reference_data solver::reference() {
  if (!data->quartic()) throw std::invalid_argument("A quartic reference is required.");
  prepare(data->direction);
  if (!data->loop() && !data->iterate_source()) {
    // Diagnostics are lazy for old pure Gaussian runs.
    bubbles::Batch full(data->sw,data->temperature,bubbles::diagram_set::full,false);
    data->displacement(full);
  }
  return data->forces;
}

mat solver::reference_shift(grid indices) {
  if (!data->quartic()) throw std::invalid_argument("A quartic reference is required.");
  prepare(data->direction);
  return data->sw.tdM[data->index(indices)];
}

std::unique_ptr<solver> solver::with_corrections(string corrections, string tadpole) {
  if (!data->quartic()) throw std::invalid_argument("A quartic reference is required.");
  auto options=data->options;
  options.corrections=corrections;
  options.tadpole=tadpole;
  options.auto_pinning=false;
  auto out=std::make_unique<solver>(data->sw.model,data->sw.order,options);
  if (out->data->iterate_source()!=data->iterate_source())
    throw std::invalid_argument("Changing the fixed point requires a new calculation.");
  prepare(data->direction);
  auto &d=*out->data;
  // No shared scratch buffers, eigensolve or model mutation.
  d.sw=data->sw;
  d.direction=data->direction;
  d.history=data->history;
  d.counterterm=data->counterterm;
  d.sw.no_decay=!d.loop();
  d.batch=std::make_unique<bubbles::Batch>(d.sw,d.temperature,
      d.loop() || d.iterate_source() || d.diagrams=="full" ?
      bubbles::diagram_set::full : bubbles::diagram_set::longitudinal,false);
  d.batch->dressed=!d.loop();
  if (d.loop() || d.iterate_source()) d.displacement(*d.batch);
  d.forces.residual=d.history.residual();
  d.grid_ready=d.prepared_quartic=true;
  return out;
}

site_data solver::site_averages() {
  auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  if (data->linear) {
    prepare_harmonic(data->direction);
    if (!data->batch)
      data->batch = std::make_unique<bubbles::Batch>(sw, data->temperature,
                                                    bubbles::diagram_set::full, false);
  } else {
    prepare(data->direction);
  }
  const auto &batch = *data->batch;
  site_data out;
  out.density = batch.density;
  out.one = batch.one;
  out.pair = batch.pair;
  out.spin.resize(sw.ns, 3);
  out.moment.resize(sw.ns, 3);
  for (int a = 0; a < sw.ns; ++a) {
    const double l = sw.S - batch.density[a];
    out.longitudinal.push_back(l);
    out.fraction.push_back(l / sw.S);
    const vec3 spin = l * sw.ez[a].real() +
                      2 * std::sqrt(sw.S) * (sw.em[a] * batch.one[a]).real();
    out.spin.row(a) = spin.transpose();
    out.moment.row(a) = (sw.model.cell.frames[a] * spin).transpose();
  }
  return out;
}

perturbative_data solver::perturbative_averages(bool matrices) {
  if (data->linear || data->gaussian_only())
    throw std::invalid_argument("Perturbative averages require nonlinear spin waves without self-consistency or a quartic reference with corrections='one_loop'.");
  prepare(data->direction);
  thread_scope scope(data->sw.num_threads);
  return bubbles::perturbative_averages(*data->batch, matrices);
}

int solver::prepare_correlation(grid indices, bool covariance) {
  auto &sw = data->sw;
  if (data->linear) {
    prepare_harmonic(data->direction);
    if (covariance && !data->batch)
      data->batch = std::make_unique<bubbles::Batch>(sw, data->temperature,
                                                     bubbles::diagram_set::full, false);
  } else prepare(data->direction);
  const int k = data->index(indices);
  if (sw.directional_dipoles() && k == 0 && data->direction.isZero())
    throw std::invalid_argument("A dipolar zone center needs an approach direction.");
  return k;
}

#ifdef SWIM_STUDIO
int solver::bragg_size() {
  if (data->linear || data->gaussian_only()) return 0;
  thread_scope scope(data->sw.num_threads);
  prepare_correlation({0,0,0}, true);
  return bubbles::bragg_size(*data->batch);
}

matd solver::bragg_block(int first, int count) {
  if (data->linear || data->gaussian_only()) throw std::logic_error("No pending cubic Bragg sum.");
  thread_scope scope(data->sw.num_threads);
  prepare_correlation({0,0,0}, true);
  return bubbles::bragg_block(*data->batch, first, count);
}

void solver::finish_bragg(const Eigen::Ref<const matd> &columns) {
  if (data->linear || data->gaussian_only()) throw std::logic_error("No pending cubic Bragg sum.");
  thread_scope scope(data->sw.num_threads);
  prepare_correlation({0,0,0}, true);
  bubbles::finish_bragg(*data->batch, columns);
}
#endif

static_data solver::static_structure_factor(grid indices, bool include_bragg,
                                             bool sites, bool moments) {
  thread_scope scope(data->sw.num_threads);
  const int k = prepare_correlation(indices, true);
  return bubbles::static_response(*data->batch,k,data->momentum(indices,false),
                                  data->linear,include_bragg,sites,moments);
}

first_moment_data solver::first_moment(grid indices, bool sites, bool moments, bool symmetrized) {
  if (data->gaussian_only())
    throw std::invalid_argument("First moment requires a calculation without self-consistency or a quartic reference with corrections='one_loop'.");
  thread_scope scope(data->sw.num_threads);
  const int k = prepare_correlation(indices, true);
  return bubbles::first_moment(*data->batch, k, data->momentum(indices, false),
                               data->linear, sites, moments, symmetrized);
}

susceptibility_data solver::static_susceptibility(grid indices, bool sites, bool moments) {
  if (data->gaussian_only())
    throw std::invalid_argument("Static susceptibility requires a calculation without self-consistency or a quartic reference with corrections='one_loop'.");
  thread_scope scope(data->sw.num_threads);
  const int k = prepare_correlation(indices, false);
  auto &sw = data->sw;
  const mat h = sw.tM[k]+sw.tdM[k];
  if (sw.soft_pair(h, std::min(sw.tE[k].front(), sw.tE[sw.ineg(k)].front())) &&
      sw.check_kernel(h, sw.stiffness_tolerance(h)).nullity)
    throw std::domain_error("Static susceptibility at a zero mode requires pinning.");
  return bubbles::susceptibility(data->sw, data->linear ? nullptr : data->batch.get(), k,
                                 data->momentum(indices,false), sites, moments);
}

susceptibility_data solver::mori_static_susceptibility(grid indices, bool sites, bool moments) {
  if (!data->sw.mori)
    throw std::invalid_argument("Choose mori or mori_angular for the Mori metric.");
  thread_scope scope(data->sw.num_threads);
  const int k = prepare_correlation(indices, false);
  return data->batch->mori_static(k, data->momentum(indices, false), sites, moments);
}

polarized_response dynamic_susceptibility_data::project(vec3c polarization) const {
  if (sites) throw std::invalid_argument("Use sites=false to project the summed response.");
  const double scale = std::max(polarization.real().cwiseAbs().maxCoeff(),
                                polarization.imag().cwiseAbs().maxCoeff());
  if (!polarization.allFinite() || scale == 0.)
    throw std::invalid_argument("Supply a finite nonzero polarization.");
  polarization /= scale;
  polarization.normalize();
  polarized_response out{energy, polarization, {}, {}, {}};
  for (size_t i = 0; i < energy.size(); ++i) {
    out.tt.push_back(polarization.dot(tt[i] * polarization));
    out.ll.push_back(polarization.dot(ll[i] * polarization));
    out.tl.push_back(polarization.dot(tl[i] * polarization));
  }
  return out;
}

dynamic_susceptibility_data solver::susceptibility(grid indices, const vector<double> &energy,
                                                   double delta, bool sites, bool moments) {
  if (!(delta > 0. && std::isfinite(delta)) || energy.empty() ||
      energy.size() > size_t(std::numeric_limits<int>::max()) ||
      !std::all_of(energy.begin(), energy.end(), [](double e) { return std::isfinite(e); }))
    throw std::invalid_argument("Supply finite frequencies and positive finite broadening.");
  auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  const vec3 k = data->momentum(indices, true);
  if (sw.directional_dipoles() && k.isZero() && data->direction.isZero())
    throw std::invalid_argument("A dipolar zone center needs an approach direction.");
  dynamic_susceptibility_data out{data->momentum(indices, false), energy, {}, {}, {}, sites, moments};
  if (data->linear) {
    out.tt = sw.linear_spectrum(k, data->direction, energy, delta, data->temperature,
                                true, moments).second;
  } else {
    prepare(data->direction);
    const int ik = data->index(indices);
    if (!sw.mori) data->batch->prepare_sweep(ik, energy.size(), delta);
    // The internal G(z) has the convention (z eta - H)^-1. For the
    // perturbation -b.M the response is -G, including both mixed legs.
    tie(out.tt, out.ll, out.tl) = data->batch->retarded(ik, energy, delta, moments);
  }
  vec phase(sw.ns);
  if (!sites)
    for (int a = 0; a < sw.ns; ++a)
      phase[a] = std::exp(-I * out.q.dot(sw.model.cell.sites[a]));
  for (auto channel : {&out.tt, &out.ll, &out.tl}) {
    for (mat &value : *channel) {
      if (!sites) {
        mat3c summed = mat3c::Zero();
        for (int a = 0; a < sw.ns; ++a)
          for (int b = 0; b < sw.ns; ++b)
            summed += phase[a] * std::conj(phase[b]) * value.block<3,3>(3*a, 3*b);
        value = summed;
      }
      if (!data->linear) value *= -1.;
      if (!value.allFinite())
        throw std::domain_error("Nonfinite retarded susceptibility. Check order and broadening.");
    }
  }
  if (data->linear) {
    const int size = sites ? 3 * sw.ns : 3;
    out.ll.assign(energy.size(), mat::Zero(size, size));
    out.tl = out.ll;
  }
  return out;
}

mode_data solver::modes(vec3 q, vec3 approach) {
  return projected_modes(q, approach, mat{});
}

mode_data solver::projected_modes(vec3 q, vec3 approach, const mat &vertex) {
  if (!q.allFinite() || !approach.allFinite())
    throw std::invalid_argument("Momentum and approach must be finite.");
  auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  const auto &cell = sw.model.cell;
  vec3 k = q;
  if (sw.directional_dipoles()) {
    // Use the same primitive cell as tabulate_ks for the finite Ewald sum.
    k.setZero();
    for (const auto &axis : {std::make_pair(cell.a1,cell.b1), std::make_pair(cell.a2,cell.b2),
                             std::make_pair(cell.a3,cell.b3)}) {
      const double f = axis.first.dot(q) / (2*pi);
      if (std::abs(f - std::round(f)) > 1e-12) k += (f - std::floor(f)) * axis.second;
    }
    if (k.isZero() && approach.isZero())
      throw std::invalid_argument("A dipolar zone center needs an approach direction.");
    if (!approach.isZero()) approach.normalize();
  }
  const mat h = sw.M(k, approach);
  if (!h.allFinite() || !h.isApprox(h.adjoint(), 1e-10) || h.llt().info() != Eigen::Success)
    throw std::domain_error("Normalized modes require a positive definite Hamiltonian. Check order and pinning.");
  auto &eig = sw.eigensolver;
  eig.compute(sw.eta, h, Eigen::ABx_lx | Eigen::ComputeEigenvectors);
  if (eig.info() != Eigen::Success)
    throw std::runtime_error("Could not determine the spin-wave modes.");
  const int n = sw.ns;
  if (sw.soft_pair(h, std::min(-eig.eigenvalues()[n-1], eig.eigenvalues()[n]))) {
    auto z = sw.check_kernel(h, sw.stiffness_tolerance(h));
    if (z.negative || z.singular || (data->temperature > 0. && z.nullity))
      throw std::domain_error("Unregulated zero mode. Normalized modes need positive stiffness. Check pinning.");
  }
  mode_data out;
  out.x.resize(n, n);
  out.y.resize(n, n);
  out.amplitudes.resize(n, 3);
  mat projection(3, 2*n);
  if (vertex.size() && (vertex.rows()!=3 || vertex.cols()!=3*n || !vertex.allFinite()))
    throw std::invalid_argument("Expected a finite 3 by 3N site vertex.");
  for (int a = 0; a < n; ++a) {
    if (vertex.size()) {
      const auto block = vertex.middleCols<3>(3*a);
      projection.col(a) = std::sqrt(sw.S) * (block * sw.em[a]);
      projection.col(a+n) = std::sqrt(sw.S) * (block * sw.ep[a]);
      continue;
    }
    const complex phase = std::sqrt(sw.S) * std::exp(-I * q.dot(cell.sites[a]));
    projection.col(a) = phase * (cell.frames[a] * sw.em[a]);
    projection.col(a+n) = phase * (cell.frames[a] * sw.ep[a]);
  }
  for (int i = 0; i < n; ++i) {
    // Negative poles at Q describe removal at -Q. Reversing only the sign
    // of a positive pole would give the wrong answer for nonreciprocal bands.
    for (bool gain : {false, true}) {
      const int j = gain ? n-1-i : n+i;
      const double e = eig.eigenvalues()[j];
      if (!std::isfinite(e) || !(gain ? e < 0. : e > 0.))
        throw std::domain_error("Invalid harmonic mode. Check order and pinning.");
      const vec leg = std::sqrt(std::abs(e)) * eig.eigenvectors().col(j);
      const vec3c a = projection * leg;
      const double f = data->temperature > 0.
          ? bubbles::population(std::abs(e), data->temperature, sw.classical) : 0.;
      const mat3c weight = (f + (!gain && !sw.classical)) * (a * a.adjoint());
      if (!weight.allFinite())
        throw std::domain_error("Nonfinite harmonic weight. Check temperature and pinning.");
      if (gain) {
        out.gain_energies.push_back(e);
        out.gain_weights.push_back(weight);
      } else {
        out.energies.push_back(e);
        out.weights.push_back(weight);
        out.x.row(i) = leg.head(n).transpose();
        out.y.row(i) = leg.tail(n).transpose();
        out.amplitudes.row(i) = a.transpose();
      }
      out.equal_time += weight;
    }
  }
  return out;
}

double solver::zero_point_energy() {
  prepare_harmonic(data->direction);
  return data->sw.zero_point_energy();
}

namespace {
double grid_thermal_energy(spin_waves &sw, double temperature) {
  if (temperature == 0.) return 0.;
  for (const auto &bands : sw.tE)
    if (bands.front() <= 0.)
      throw std::runtime_error("A thermal zero mode needs explicit regularization. Check pinning.");
  return sw.free_energy(temperature);
}

// Read the prepared state in place. A quartic calculation can be stable
// even if the bare Hamiltonian cannot be diagonalized.
energy_terms grid_energy(spin_waves &sw, double temperature, bool dressed) {
  // The field, including any pinning, is stored in units of S.
  double classical = .5 * sw.tJ_ZZ_true_0.sum().real();
  for (const auto &h : sw.local_fields) classical -= h[iZ].real();
  const double thermal = grid_thermal_energy(sw,temperature);
  if (sw.classical)
    return {sw.S * sw.S * classical, 0., 0., thermal};
  double trace = 0.;
  for (int k = 0; k < sw.nk; ++k) {
    trace += sw.tM[k].topLeftCorner(sw.ns, sw.ns).trace().real();
    if (dressed) trace += sw.tdM[k].topLeftCorner(sw.ns, sw.ns).trace().real();
  }
  // Normal ordering a single-ion term also contracts a_i a_i^dagger.
  // Only a genuine on-site term contributes, even on a one-cell grid.
  double onsite = 0.;
  for (int t = 0; t < sw.nt; ++t)
    if (is_single_ion(sw.model.exchanges[t]))
      onsite += sw.local_exchanges[t].t(iM, iP).real();
  return {sw.S * sw.S * classical, .5 * (sw.S * onsite - trace / sw.nk),
          sw.zero_point_energy(), thermal};
}
// These sums hold the quadratic Hamiltonian fixed, either bare or dressed.
thermal_values oscillator_properties(const spin_waves &sw, double tau, const energy_terms &f) {
  thermal_values h{};
  h.free_energy = f.total();
  h.internal_energy = f.classical + (f.normal_ordering + f.zero_point);
  // The full thermal free energy may be far below the last bit of the
  // ground-state energy. Sum oscillator observables before adding constants.
  if (sw.classical) {
    h.internal_energy += sw.ns*tau;
    h.entropy = sw.ns - f.thermal/tau;
    h.heat_capacity = sw.ns;
  } else if (tau > 0.) {
    long double u = 0., c = 0.;
    for (const auto &bands : sw.tE)
      for (double energy : bands) {
        const double n = bubbles::population(energy,tau,false);
        if (!n) continue;
        const double x = energy/tau;
        u += energy*n;
        c += (x*n)*(x*(1.+n));
      }
    h.internal_energy += double(u/sw.nk);
    h.entropy = double((u/sw.nk - f.thermal)/tau);
    h.heat_capacity = double(c/sw.nk);
  }
  return h;
}
} // namespace

double solver::thermal_free_energy() {
  prepare_harmonic(data->direction);
  return grid_thermal_energy(data->sw,data->temperature);
}

energy_terms solver::thermodynamics() {
  prepare_harmonic(data->direction);
  return grid_energy(data->sw,data->temperature,false);
}

quartic_energy_terms solver::quartic_thermodynamics() {
  if (!data->quartic())
    throw std::invalid_argument("Quartic free energy requires quartic self-consistency.");
  prepare(data->direction);
  if (data->iterate_source())
    throw std::invalid_argument("Iterated tadpole has no centred Gaussian free energy.");
  quartic_energy_terms out{grid_energy(data->sw,data->temperature,true), data->counterterm};
  if (!std::isfinite(out.total()))
    throw std::domain_error("Nonfinite quartic free energy. Check order and pinning.");
  return out;
}

double solver::quartic_internal_energy() {
  const auto f = quartic_thermodynamics();
  const auto h = oscillator_properties(data->sw,data->temperature,f.gaussian);
  return h.internal_energy + f.counterterm;
}

double solver::quartic_entropy() {
  const auto f = quartic_thermodynamics();
  return oscillator_properties(data->sw,data->temperature,f.gaussian).entropy;
}

quartic_thermal_data solver::quartic_thermal_properties(double tol, int max_iter) {
  if (!(tol > 0. && tol < 1.) || max_iter < 1)
    throw std::invalid_argument("Use 0 < response_tol < 1 and positive response_max_iter.");
  quartic_thermal_data result{};
  result.energy = quartic_thermodynamics();
  auto &sw = data->sw;
  const double tau = data->temperature;
  const auto h = oscillator_properties(sw,tau,result.energy.gaussian);
  result.internal_energy = h.internal_energy + result.energy.counterterm;
  result.entropy = h.entropy;
  result.heat_capacity = result.fixed_heat_capacity = h.heat_capacity;
  if (tau > 0.) {
    thread_scope scope(sw.num_threads);
    const auto &b = *data->batch;
    // Source G1 = tau (partial G/partial tau)_X. Solve for Y = tau dX/dtau.
    // Stationarity leaves just the dressed oscillator entropy. Its change
    // with the Hamiltonian is minus the explicit temperature derivative of G.
    bubbles::Batch source(sw,tau,b.diagrams,false,1);
    bubbles::quartic_response response(b,data->options.quartic_sum);
    const auto y = response.solve(response.contract(source),tol,max_iter);
    result.response_iterations = y.iterations;
    result.response_residual = y.residual;
    result.response_gain = y.gain;
    result.response_heat_capacity = -response.pair(y.shift,source)/tau;
    result.heat_capacity += result.response_heat_capacity;
  }
  if (!(std::isfinite(result.internal_energy) && std::isfinite(result.entropy) &&
        std::isfinite(result.heat_capacity) && std::isfinite(result.response_gain)))
    throw std::domain_error("Nonfinite quartic thermodynamic derivatives.");
  return result;
}

interacting_energy_terms solver::interacting_thermodynamics() {
  if (data->linear || data->gaussian_only() || data->iterate_source())
    throw std::invalid_argument("Interacting free energy requires a nonlinear calculation without self-consistency or a centred one-loop reference.");
  prepare(data->direction);
  thread_scope scope(data->sw.num_threads);
  interacting_energy_terms out{grid_energy(data->sw,data->temperature,data->quartic()), 0., 0., 0.};
  bubbles::free_energy_correction(*data->batch, out);
  return out;
}

thermodynamic_data solver::thermal_properties(bool interacting) {
  if (interacting && (data->linear || data->quartic()))
    throw std::invalid_argument("Interacting thermodynamics requires a nonlinear calculation without self-consistency.");
  auto &sw = data->sw;
  const auto f = thermodynamics();
  const double tau = data->temperature;
  thermodynamic_data result;
  auto &h = result.harmonic;
  h = oscillator_properties(sw,tau,f);
  if (interacting) {
    prepare(data->direction);
    thread_scope scope(sw.num_threads);
    bubbles::thermal_correction(*data->batch,result);
  }
  const auto total = result.total();
  if (!(std::isfinite(total.free_energy) && std::isfinite(total.internal_energy) &&
        std::isfinite(total.entropy) && std::isfinite(total.heat_capacity)))
    throw std::domain_error("Nonfinite thermodynamic derivatives. Check order and temperature.");
  return result;
}

stiffness_data solver::stability(grid indices, stability_level level, vec3 approach) {
  auto &sw=data->sw;
  thread_scope scope(sw.num_threads);
  if(!approach.allFinite()) throw std::invalid_argument("Invalid approach direction");
  for(int i=0;i<3;++i) indices[i]=sh(indices[i],data->size[i]);
  if(sw.directional_dipoles() && indices==grid{} && approach.isZero())
    throw std::invalid_argument("A dipolar zone center needs an approach direction");
  if(!approach.isZero()) approach.normalize();
  if(level==stability_level::automatic)
    level=data->linear ? stability_level::harmonic :
          data->gaussian_only() ? stability_level::quartic : stability_level::dressed;
  const int n=sw.ns;
  stiffness_data out;
  mat &h=out.nambu;
  if(level==stability_level::harmonic) {
    // This must work for a saddle, an unpinned Goldstone mode and before
    // the first iteration of a stabilized quartic calculation.
    const vec3 q=data->momentum(indices,false);
    h=sw.M(q,approach);
    if(sw.directional_dipoles() && indices!=grid{}) {
      grid minus=indices;
      for(int &x:minus) x=-x;
      // Use the same reciprocal lift for -k as the finite Ewald table.
      const vec3 mq=data->momentum(minus,true);
      for(int i=0;i<n;++i) for(int j=0;j<n;++j)
        h(n+i,n+j)=sw.A(j,i,mq,mq.normalized());
    }
  } else {
    if(data->linear) throw std::invalid_argument("Linear calculations only have harmonic stiffness");
    prepare(approach);
    auto &batch=*data->batch;
    const int k=data->index(indices);
    h=sw.tM[k]+sw.tdM[k];
    if(!batch.dressed && !(data->quartic() && level==stability_level::quartic)) {
      // Assemble the inverse directly, including when the static Green
      // function itself is singular. The thermal difference pole at zero
      // transfer uses the exact static derivative in the CPU/CUDA sums.
      h+=batch.static_self_energy(k,level==stability_level::quartic);
    }
  }
  if(!h.allFinite() || !h.isApprox(h.adjoint(),1.e-9))
    throw std::domain_error("Nonfinite or non-Hermitian static stiffness");
  h=((h+h.adjoint())*.5).eval();
  // (a_k, a^dagger_-k) = U (x_k,y_k). Unlike a bosonic mode problem
  // this is an ordinary Hermitian eigenproblem, without the Nambu metric.
  mat u=mat::Zero(2*n,2*n);
  out.axes.resize(2*n,3);
  for(int i=0;i<n;++i) {
    u(i,i)=u(i+n,i)=1.;
    u(i,n+i)=I;
    u(n+i,n+i)=-I;
    out.axes.row(i)=std::sqrt(2.)*sw.ep[i].real().transpose();
    out.axes.row(n+i)=std::sqrt(2.)*sw.ep[i].imag().transpose();
  }
  out.matrix=.5*u.adjoint()*h*u;
  // Remove roundoff imaginary parts only at self-inverse wavevectors,
  // where real transverse eigenvectors fix the physical phase convention.
  if(indices==grid{} && out.matrix.imag().norm()<=1.e-11*h.norm())
    out.matrix.imag().setZero();
  Eigen::SelfAdjointEigenSolver<mat> eig(out.matrix);
  if(eig.info()!=Eigen::Success) throw std::runtime_error("Stiffness diagonalization failed");
  out.eigenvalues=eig.eigenvalues();
  out.eigenvectors=eig.eigenvectors().transpose();
  out.distortions.resize(2*n,3*n);
  out.moments.resize(2*n,3*n);
  for(int i=0;i<n;++i) {
    auto spin=out.distortions.middleCols(3*i,3);
    spin=out.eigenvectors.col(i)*out.axes.row(i)+out.eigenvectors.col(i+n)*out.axes.row(i+n);
    out.moments.middleCols(3*i,3)=spin*sw.model.cell.frames[i].transpose();
  }
  return out;
}

mode_shifts solver::quasiparticles(grid indices, double delta) {
  if (!(delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Broadening must be finite and positive.");
  if (data->linear) {
    auto &sw = data->sw;
    thread_scope scope(sw.num_threads);
    auto bare = sw.linear_spectrum(data->momentum(indices, true), data->direction,
                                   {}, delta, data->temperature).first;
    return {bare, bare, vector<double>(sw.ns), vector<complex>(sw.ns)};
  }
  prepare(data->direction);
  const auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  const int k = data->index(indices);
  mode_shifts out;
  out.bare = sw.tE[k];
  // The on-shell shifts are incremental relative to the reference bands.
  if (data->gaussian_only())
    return {out.bare, out.bare, vector<double>(sw.ns), vector<complex>(sw.ns)};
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
  if (data->linear) {
    const int n = data->sw.ns;
    vector<mat> zero(frequencies.size(), mat::Zero(n,n));
    return {zero, std::move(zero)};
  }
  prepare(data->direction);
  thread_scope scope(data->sw.num_threads);
  const int k = data->index(indices);
  if (data->gaussian_only()) {
    const int n = data->sw.ns;
    const mat &shift = data->sw.tdM[k];
    return {vector<mat>(z.size(), shift.topLeftCorner(n,n)),
            vector<mat>(z.size(), shift.topRightCorner(n,n))};
  }
  auto &batch = *data->batch;
  if (!bubbles::ll_only(batch.diagrams)) batch.prepare_sweep(k, z.size(), delta);
  self_energies out{batch.mp(k, z), batch.mm(k, z)};
  // This API is relative to the physical bare matrix. The Dyson inverse
  // already starts at M+X, so only this public readout adds X back.
  if (data->loop()) {
    const int n = data->sw.ns;
    const auto &x = data->sw.tdM[k];
    for (auto &a : out.normal) a += x.topLeftCorner(n,n);
    for (auto &b : out.anomalous) b += x.topRightCorner(n,n);
  }
  return out;
}

energy_selection::energy_selection(double lo, double hi, int total, int nraw,
                                   const vector<int> &take, const matd &fractions)
    : bins(int(take.size())), outputs(int(fractions.rows())) {
  if (total < 2 || nraw < total || !(hi > lo && std::isfinite(hi-lo)) ||
      take.empty() || take.size() > size_t(total) ||
      fractions.rows() > std::numeric_limits<int>::max() ||
      (outputs && (fractions.cols() != bins || !fractions.allFinite())))
    throw std::invalid_argument("Invalid energy selection or band fractions.");
  // Sample i belongs to floor(i * total / nraw). Use the exact integer
  // inverse even for isolated bins and nonintegral supersampling ratios.
  const double step = (hi-lo)/nraw;
  auto first = [&](std::int64_t b) { return (b*nraw + total-1)/total; };
  if (outputs) weights.resize(bins);
  for (int j = 0; j < bins; ++j) {
    const int b = take[j];
    if (b < 0 || b >= total || (j && b <= take[j-1]))
      throw std::invalid_argument("Select distinct increasing bin indices.");
    for (auto i = first(b); i < first(b+1); ++i) {
      samples.push_back(lo + step*double(i));
      targets.push_back(j);
    }
    for (int r = 0; r < outputs; ++r)
      if (fractions(r,j) != 0.) weights[j].emplace_back(r, step*fractions(r,j));
  }
}

vector<mat> energy_selection::integrate(const vector<mat> &values) const {
  if (!outputs || values.size() != samples.size())
    throw std::invalid_argument("Missing weights or mismatched frequency count.");
  const auto &first = values.front();
  vector<mat> out(outputs, mat::Zero(first.rows(),first.cols()));
  mat sum(first.rows(),first.cols());
  for (size_t i = 0; i < samples.size();) {
    const int j = targets[i];
    sum.setZero();
    // Preserve the original within-bin addition order.
    do {
      if (values[i].rows() != first.rows() || values[i].cols() != first.cols())
        throw std::invalid_argument("Inconsistent matrix dimensions in band integral.");
      sum += values[i++];
    } while (i < samples.size() && targets[i] == j);
    for (const auto &[band, scale] : weights[j])
      out[band] += scale * sum;
  }
  return out;
}

band_response solver::bands(grid indices, const energy_selection &cut, double delta) {
  if (!cut.bands() || !(delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Supply band fractions and positive broadening.");
  auto &sw = data->sw;
  if (!data->linear && !sw.mori && data->temperature == 0. && !sw.observation_window) {
    if (!data->batch) prepare(data->direction);
    auto &batch = *data->batch;
    if (!batch.mixed()) {
      thread_scope scope(sw.num_threads);
      const int k = data->index(indices);
      batch.prepare_cut(k, cut.frequencies(), delta);
      auto [tt,ll,tl] = batch.integrated(k, cut, delta);
      return {std::move(tt), std::move(ll), std::move(tl)};
    }
  }
  // Keep the thermal and window projections and both ordered mixed
  // products at their original frequencies before taking weighted sums.
  const auto s = sample(indices, cut.frequencies(), delta);
  return {cut.integrate(s.tt), cut.integrate(s.ll), cut.integrate(s.tl)};
}

spectrum solver::point(grid indices, double lo, double hi, int samples, double delta,
                       int diagnostic_bins) {
  if (samples < 2 || !(hi > lo && std::isfinite(hi - lo)) ||
      !(delta > 0 && std::isfinite(delta)) || diagnostic_bins < 0 ||
      diagnostic_bins == 1 || diagnostic_bins > samples)
    throw std::invalid_argument("Invalid frequency grid or broadening.");
  return evaluate(indices, linspace(lo, hi, samples), delta, false, diagnostic_bins, lo, hi);
}

spectrum solver::sample(grid indices, vector<double> frequencies, double delta) {
  if (!(delta > 0 && std::isfinite(delta)) || frequencies.empty() ||
      frequencies.size() > size_t(std::numeric_limits<int>::max()) / 2 ||
      !std::all_of(frequencies.begin(), frequencies.end(), [](double w) { return std::isfinite(w); }))
    throw std::invalid_argument("Supply finite frequencies and positive broadening.");
  return evaluate(indices, std::move(frequencies), delta, true, 0, 0., 0.);
}

spectrum solver::evaluate(grid indices, vector<double> frequencies, double delta,
                          bool selected, int diagnostic_bins, double lo, double hi) {
  const int samples = int(frequencies.size());
  auto &sw = data->sw;
  thread_scope scope(sw.num_threads);
  spectrum result;
  result.q = data->momentum(indices, false);
  result.frequencies = std::move(frequencies);
  if (data->linear) {
    tie(result.energies, result.tt) = sw.linear_spectrum(
        data->momentum(indices, true), data->direction, result.frequencies, delta, data->temperature);
    result.ll.assign(samples, mat::Zero(3*sw.ns, 3*sw.ns));
    result.tl = result.ll;
    // Preserve the native -linear output layout without a two-magnon sum.
    result.edges = {0., 0.};
    if (diagnostic_bins) {
      result.dos.resize(diagnostic_bins);
      result.shifts.resize(sw.ns);
    }
    return result;
  }
  if (!data->batch) prepare(data->direction);
  auto &batch = *data->batch;
  const int k = data->index(indices);
  result.energies = sw.tE[k];
  if (selected) {
    batch.prepare_cut(k, result.frequencies, delta);
  } else {
    if (!sw.mori) batch.prepare_sweep(k, samples, delta);
    result.edges = sw.two_magnon_edges(k);
  }
  if (diagnostic_bins) {
    result.dos = sw.two_magnon_dos(k, linspace(lo, hi, diagnostic_bins));
    if (data->gaussian_only()) result.shifts.resize(sw.ns);
    else result.shifts = batch.shifts(k, delta);
  }
  tie(result.tt, result.ll, result.tl) = batch.parts(k, result.frequencies, delta, true);
  return result;
}
} // namespace swim
