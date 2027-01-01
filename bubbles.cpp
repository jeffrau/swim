#include "spectral_poles.hpp"
#include "bubbles.hpp"
#include <swim/solver.hpp>
#include "thermal.hpp"
#ifndef SW_CUDA
#include "bubbles_cpu.hpp"
#endif
#include "solver_profile.hpp"
#include <cstdint>
#include <numeric>
#include <stdexcept>

void bubbles::apply_bond_identities(spin_waves &sw, const string &mode) {
  if (mode == "full") return;
  if (mode != "auto" && mode != "number_conserving")
    throw std::invalid_argument("Use auto, full or number_conserving diagrams.");
  auto coordinate_axis = [](const vec3 &z) {
    for (int i = 0; i < 3; ++i)
      if (z[i] != 0. && z[(i+1)%3] == 0. && z[(i+2)%3] == 0.) return i;
    return -1;
  };
  // Parallel spins have proportional circular vectors e+. For an isotropic
  // symmetric part, e+^T J e+ vanishes by nullity and antisymmetry. Form
  // that exact zero before the Fourier sum, even for tilted spin axes.
  for (int i = 0; i < sw.nt; ++i) {
    const auto &bond = sw.model.exchanges[i];
    const auto &j = bond.t;
    const auto &axis = sw.order[bond.site1];
    const auto &other = sw.order[bond.site2];
    const bool collinear = axis == other || axis == -other;
    const bool isotropic = j(0,0) == j(1,1) && j(0,0) == j(2,2) &&
        j(0,1) == -j(1,0) && j(0,2) == -j(2,0) && j(1,2) == -j(2,1);
    auto &local = sw.local_exchanges[i].t;
    if (isotropic && axis == other) local(iP,iP) = local(iM,iM) = 0.;
    // Both parallel and antiparallel bonds can forbid the cubic vertex.
    // In particular sin(pi) in a reversed spin frame must not generate
    // a spurious double momentum sum. Never threshold a small coupling.
    const vec3 dm(j(1,2), j(2,0), j(0,1));
    // The two sites may use different spin axes. Check the longitudinal
    // row and column in their input frames before any trigonometric rotation.
    const int a = coordinate_axis(axis), b = coordinate_axis(other);
    bool axial = a >= 0 && b >= 0;
    for (int u = 0; axial && u < 3; ++u)
      axial = (u == a || j(u,b) == 0.) && (u == b || j(a,u) == 0.);
    if (axial || (collinear && isotropic && dm.cross(axis) == vec3::Zero())) {
      local(iP,iZ) = local(iM,iZ) = 0.;
      local(iZ,iP) = local(iZ,iM) = 0.;
    }
  }
}

bubbles::single_ion_terms::single_ion_terms(const spin_waves &sw) {
  if (sw.classical) return;
  for (int t = 0; t < sw.nt; ++t) {
    const auto &bond = sw.model.exchanges[t];
    // Use the original translation, before folding onto a periodic grid.
    if (!swim::is_single_ion(bond)) continue;
    if (!normal.size()) {
      normal = pairing = vec::Zero(sw.ns);
      source = vec::Zero(2 * sw.ns);
    }
    // H = S^T J S / 2. Commuting the two factors in {n,a†}, n²
    // and (S^-)² leaves a linear term in H3 and a bilinear in H4.
    const auto &j = sw.local_exchanges[t].t;
    const int a = bond.site1;
    source[a] += .5 * std::sqrt(sw.S) * j(iP,iZ);
    normal[a] += .5 * (j(iZ,iZ) - j(iP,iM)).real();
    pairing[a] -= .25 * j(iP,iP);
  }
  if (source.size()) source.tail(sw.ns) = source.head(sw.ns).conjugate();
}

bubbles::diagram_set bubbles::select_diagrams(const spin_waves &sw, double tau,
                                             const string &mode) {
  if (mode == "full") return diagram_set::full;
  // Check the entire internal grid, including any dipolar limit and
  // counterterms. Never silently round a small physical matrix element away.
  bool cubic = false, paired = false;
  for (int q = 0; q < sw.nk; ++q) {
    paired = paired || (sw.tJ_PP[q].array() != complex{}).any() ||
             (sw.tY[q].array() != complex{}).any() ||
             (sw.tdM[q].array() != complex{}).any();
    if (paired && mode == "number_conserving")
      throw std::invalid_argument("Number-conserving diagrams require zero harmonic pairing, hole amplitudes and counterterms.");
    cubic = cubic || (sw.tJ_PZ[q].array() != complex{}).any();
    if (paired && cubic) return diagram_set::full;
  }
  // Even an unpaired harmonic vacuum can be displaced by a local
  // one-boson source. A local anomalous insertion can also survive
  // cancellation of the harmonic pairing on the sampled grid.
  const single_ion_terms ion(sw);
  if (ion.normal.size()) {
    if (!ion.source.isZero(0.)) return diagram_set::full;
    if (!ion.pairing.isZero(0.)) return cubic ? diagram_set::full : diagram_set::longitudinal;
  }
  if (paired) return diagram_set::longitudinal;
  if (tau == 0.) return cubic ? diagram_set::decay : diagram_set::vacuum;
  return cubic ? diagram_set::thermal : diagram_set::density;
}

const char *bubbles::diagram_name(diagram_set diagrams) {
  switch (diagrams) {
  case diagram_set::vacuum: return "harmonic";
  case diagram_set::decay: return "decay";
  case diagram_set::density: return "density";
  case diagram_set::thermal: return "decay_and_scattering";
  case diagram_set::longitudinal: return "longitudinal";
  default: return "full";
  }
}

struct bubbles::Batch::Backend {
#ifdef SW_CUDA
  std::unique_ptr<Device> gpu;
#else
  explicit Backend(const EqualTime &eq) : sums(eq.sw, eq.temperature, eq.occupation, eq.diagrams) {}
  CpuSums sums;
#endif
};

bubbles::Batch::~Batch() = default;

#ifdef SW_CUDA
bubbles::Device &bubbles::Batch::device(int k) {
  if (!backend) {
    const int n = sw.ns;
    vector<double> energy(size_t(sw.nk) * n);
    vector<complex> x(energy.size() * n), y(diagrams == diagram_set::density ? 0 : x.size()),
                    j(ll_only(diagrams) ? 0 : x.size());
    for (int q = 0; q < sw.nk; ++q) {
      std::copy_n(sw.tE[q].data(), n, energy.data() + size_t(q) * n);
      // Eigen stores each matrix column-major.
      const size_t off = size_t(q) * n * n;
      std::copy_n(sw.tX[q].data(), n * n, x.data() + off);
      if (!y.empty()) std::copy_n(sw.tY[q].data(), n * n, y.data() + off);
      if (!j.empty()) std::copy_n(sw.tJ_PZ[q].data(), n * n, j.data() + off);
    }
    auto gpu = std::make_unique<Device>(n, sw.nk, sw.S, energy.data(), x.data(),
                                        y.data(), j.data(), temperature, occupation.data(), diagrams, sw.classical);
    backend = std::make_unique<Backend>();
    backend->gpu = std::move(gpu);
  }
  Device &gpu = *backend->gpu;
  if (!gpu.contains(k)) {
    vector<int> pairs;
    pairs.reserve(2 * size_t(sw.nk) + 16);
    for (int q = 0; q < sw.nk; ++q) {
      const int mq = sw.ineg(q), p = sw.iadd(k, mq);
      if (q <= p)
        pairs.insert(pairs.end(), {q, p, mq, sw.ineg(p)});
    }
    gpu.select(k, sw.ineg(k), pairs);
  }
  return gpu;
}
#else
bubbles::CpuSums &bubbles::Batch::cpu() {
  if (!backend)
    backend = std::make_unique<Backend>(*this);
  return backend->sums;
}
#endif

void bubbles::Batch::prepare_cut(int k, const vector<double> &ws, double delta) {
  if (sw.mori) return; // One common divided-difference pole table for all channels.
  if (diagrams == diagram_set::vacuum ||
      (sw.no_decay && diagrams != diagram_set::longitudinal)) return;
  // Thermal and observation-window responses also make auxiliary sweeps.
  // Share their moment table, including any static zero-frequency residue.
  if (temperature == 0. && !sw.observation_window &&
      delta >= 1e-100 && delta <= 1e100 &&
      std::all_of(ws.begin(), ws.end(), [](double w) { return std::abs(w) <= 1e100; })) {
#ifdef SW_CUDA
    if (device(k).prepare_cut(k, ws, delta)) return;
#else
    if (cpu().prepare_cut(k, ws, delta)) return;
#endif
  }
  // A short real-frequency list alone should not trigger separate direct
  // sums for all the channels. Request the usual shared preparation.
  prepare_sweep(k, std::max<size_t>(32, ws.size()), delta);
}

void bubbles::Batch::prepare_sweep(int k, size_t count, double delta) {
  if (diagrams == diagram_set::vacuum) return;
#ifdef SW_CUDA
  device(k).prepare_sweep(count, delta);
#else
  if (!sw.no_decay || diagrams == diagram_set::longitudinal)
    cpu().prepare(k, count, delta);
#endif
}

bubbles::EqualTime::EqualTime(spin_waves &solver, double tau, tangent)
    : sw(solver), yy(sw.nk), yx(sw.nk), temperature(tau), diagrams(diagram_set::longitudinal),
      variation(true) {}

bubbles::EqualTime::EqualTime(spin_waves &solver, double tau, diagram_set active, int derivative)
    : sw(solver), temperature(tau), diagrams(active),
      ion(derivative ? single_ion_terms{} : single_ion_terms(solver)), variation(derivative != 0) {
  // All normal-ordering contacts and the vacuum contractions are constant.
  if (derivative && (tau <= 0. || derivative < 1 || derivative > 2))
    throw std::invalid_argument("Occupation derivatives require a positive temperature and order 1 or 2.");
  if (!(tau >= 0. && std::isfinite(tau)))
    throw std::invalid_argument("Temperature must be finite and nonnegative.");
  if (vacuum()) return;
  yy.resize(sw.nk);
  yx.resize(sw.nk);
  if (tau > 0.) {
    occupation.reserve(size_t(sw.nk) * sw.ns);
    for (const auto &bands : sw.tE)
      for (double energy : bands) {
        if (!(energy > 0. && std::isfinite(energy)))
          throw std::domain_error("Finite temperature needs positive mode energies. Check order and pinning.");
        const double f = bubbles::population(energy, tau, sw.classical);
        if (!std::isfinite(f))
          throw std::domain_error("Divergent thermal occupation.");
        if (derivative && !sw.classical)
          occupation.push_back(population_derivative(energy/tau, f, derivative));
        else
          occupation.push_back(derivative == 2 ? 0. : f);
      }
  }
#pragma omp parallel for num_threads(                                          \
        sw.num_threads) if (sw.num_threads > 1 && !omp_in_parallel())
  for (int q = 0; q < sw.nk; ++q) {
    if (diagrams == diagram_set::density || diagrams == diagram_set::thermal) {
      const int mq = sw.ineg(q);
      const Eigen::Map<const vecd> g(occupation.data() + size_t(mq)*sw.ns, sw.ns);
      yy[q].noalias() = sw.tX[mq].transpose() * g.asDiagonal() * sw.tX[mq].conjugate();
      yx[q] = mat::Zero(sw.ns, sw.ns);
      continue;
    }
    if (sw.classical || derivative) {
      yy[q] = mat::Zero(sw.ns, sw.ns);
      yx[q] = mat::Zero(sw.ns, sw.ns);
    } else {
      yy[q].noalias() = sw.tY[q].adjoint() * sw.tY[q];
      yx[q].noalias() = sw.tY[q].adjoint() * sw.tX[q];
    }
    if (tau > 0.) {
      // yy_ab(q) = <a^dagger_{-q,b} a_{-q,a}>, yx_ab(q) = <a_{q,b} a_{-q,a}>.
      // The two sets of modes need not have the same dispersion or gauge.
      const int mq = sw.ineg(q);
      const Eigen::Map<const vecd> f(occupation.data() + size_t(q) * sw.ns, sw.ns);
      const Eigen::Map<const vecd> g(occupation.data() + size_t(mq) * sw.ns, sw.ns);
      const mat a = sw.tY[q].adjoint() * f.asDiagonal();
      const mat b = sw.tX[mq].transpose() * g.asDiagonal();
      yy[q].noalias() += a * sw.tY[q] + b * sw.tX[mq].conjugate();
      yx[q].noalias() += a * sw.tX[q] + b * sw.tY[mq].conjugate();
    }
  }
}

vec bubbles::EqualTime::contraction_source() const {
  if (block_diagonal() || diagrams == diagram_set::longitudinal) return vec::Zero(2*sw.ns);
  solver_profile::Timer profile;
  const int n = sw.ns;
  // Sum the source before applying the static susceptibility. Near a soft
  // mode G0 can be very large, even for a nearly cancelling source.
  // Independent, fixed-size momentum blocks keep the reduction independent
  // of thread count and require only two complex numbers per site per block.
  // Form the products in the accumulator type too. Compensating the
  // sum alone cannot recover cancellation lost inside a single vertex.
  using source_scalar = std::complex<long double>;
  struct accumulator {
    source_scalar value{}, error{};
    void add(source_scalar z) {
      const source_scalar y = z - error;
      const source_scalar next = value + y;
      error = (next - value) - y;
      value = next;
    }
  };
  constexpr int block_size = 64;
  const int blocks = 1 + (sw.nk - 1) / block_size;
  vector<accumulator> source(2*n);
  const int threads = std::max(1, sw.num_threads);
  const int tile = std::min(blocks, 4*threads);
  vector<source_scalar> partial(size_t(tile)*2*n);
  for (int start = 0; start < blocks; start += tile) {
    const int count = std::min(tile, blocks-start);
#pragma omp parallel for num_threads(threads) if (threads > 1 && count > 1 && !omp_in_parallel())
    for (int i = 0; i < count; ++i) {
      const int first = (start+i)*block_size;
      const int last = first + std::min(block_size, sw.nk-first);
      for (int b = 0; b < n; ++b) {
        accumulator particle, hole;
        for (int k = first; k < last; ++k) {
          const int mk = sw.ineg(k);
          for (int m = 0; m < n; ++m) {
            auto term = [&](int v) {
              const source_scalar density = yy[mk](m, v);
              const source_scalar pair = yx[mk](m, v), reverse = yx[mk](v, m);
              particle.add(source_scalar(sw.tT(b, v, m, 0, k)) * density +
                           .5L * conj(source_scalar(sw.tT(m, v, b, k, mk))) * pair);
              hole.add(conj(source_scalar(sw.tT(b, m, v, 0, k))) * density +
                       .5L * source_scalar(sw.tT(m, v, b, mk, k)) * conj(reverse));
            };
            // A cubic vertex requires at least two equal site indices.
            if (m == b) {
              for (int v = 0; v < n; ++v) term(v);
            } else {
              term(std::min(b,m));
              term(std::max(b,m));
            }
          }
        }
        partial[2*n*i+b] = particle.value;
        partial[2*n*i+n+b] = hole.value;
      }
    }
    for (int i = 0; i < count; ++i)
      for (int j = 0; j < 2*n; ++j)
        source[j].add(partial[2*n*i+j]);
  }
  vec rhs(2*n);
  for (int j = 0; j < 2*n; ++j) {
    auto value = -source[j].value / static_cast<long double>(sw.nk);
    if (ion.source.size()) value += source_scalar(ion.source[j]);
    rhs[j] = value;
  }
  return rhs;
}

vector<complex> bubbles::EqualTime::expectations() const {
  if (block_diagonal() || diagrams == diagram_set::longitudinal) return vector<complex>(sw.ns);
  solver_profile::Timer profile;
  const int n = sw.ns;
  const vec solution = (sw.tM[0] + sw.tdM[0]).partialPivLu().solve(contraction_source());
  profile.split("setup.expectations");
  return vector<complex>(solution.data(), solution.data()+n);
}

namespace {
// Collapse the four permutations in tV before looping over site indices.
// For incoming k,h and transfer t the ZZ terms use k+t-h and t, while
// the PM terms use k+t, h-t, k and h. Keep both signs of ZZ explicitly.
struct Quartic {
  const mat &z1, &mz1, &z2, &mz2, &out1, &out2, &in1, &in2;
  complex operator()(int a, int b, int m, int v) const {
    complex sum = 0.;
    if (a == m && b == v)
      sum += z1(a, b) + mz1(b, a);
    if (a == v && b == m)
      sum += z2(a, b) + mz2(b, a);
    if (m == v) {
      if (b == m)
        sum -= out1(a, v);
      if (a == m)
        sum -= out2(b, v);
    }
    if (a == b) {
      if (a == m)
        sum -= in1(a, v);
      if (a == v)
        sum -= in2(a, m);
    }
    return 0.5 * sum;
  }
};

// In tD each term occurs twice for each of the three possible triples
// of equal sites that include v.
inline complex quartic_D(const spin_waves &sw, int a, int b, int m, int v,
                         int k, int h, int t) {
  complex sum = 0.;
  if (a == m && a == v)
    sum += sw.tJ_PP[h](b, a);
  if (b == m && b == v)
    sum += sw.tJ_PP[k](a, b);
  if (a == b && a == v)
    sum += sw.tJ_PP[t](m, a);
  return -0.5 * sum;
}
// The only nonzero (m,v) pairs in a diagonal entry lie on m=a, v=a
// or m=v. Off the diagonal they lie in {a,b} x {a,b}. Visit that union
// in the original lexicographic order, including intersections only once.
// Keeping the three sums separate matters near sharp transverse resonances.
struct StaticBlock {
  int k;
  bool anomalous;
  mat &result;
};

struct StaticColumns {
  StaticBlock block;
  int begin, end;
  mat d1, d2, d3;

  StaticColumns(StaticBlock block, int n, int first, int last)
      : block(block), begin(first), end(last), d1(mat::Zero(n, last - first)),
        d2(mat::Zero(n, last - first)), d3(mat::Zero(n, last - first)) {}

  template <bool anomalous>
  void add(const bubbles::EqualTime &eq, int first, int last) {
    auto &sw = eq.sw;
    const int n = sw.ns, k = block.k, mk = sw.ineg(k);
    const auto &zz = sw.tJ_ZZ, &pm = sw.tJ_PM;
    for (int q = first; q < last; ++q) {
      const int mq = sw.ineg(q), diff = sw.iadd(k, mq);
      const int r = anomalous ? sw.iadd(k, q) : diff;
      const int t = anomalous ? diff : 0;
      const Quartic V{zz[r],
                      zz[sw.ineg(r)],
                      zz[t],
                      zz[sw.ineg(t)],
                      pm[k],
                      pm[anomalous ? mk : q],
                      pm[anomalous ? q : k],
                      pm[anomalous ? mq : q]};
      const mat &y = eq.yy[mq], &x = eq.yx[mq];
      for (int b = begin; b < end; ++b) {
        for (int a = 0; a < n; ++a) {
          complex &u = d1(a, b - begin), &v = d2(a, b - begin),
                  &w = d3(a, b - begin);
          if (a != b) {
            // The two equal-site terms contain PM and PP. The other
            // terms contain only ZZ and retain both signs of momentum.
            if constexpr (anomalous) {
              const complex aa = -0.25 * pm[mk](b, a) * x(a, a);
              const complex ab = 0.25 * (V.z2(a, b) + V.mz2(b, a)) * x(a, b);
              const complex ba = 0.25 * (V.z1(a, b) + V.mz1(b, a)) * x(b, a);
              const complex bb = -0.25 * pm[k](a, b) * x(b, b);
              const complex da = -0.5 * sw.tJ_PP[mk](b, a) * y(a, a);
              const complex db = -0.5 * sw.tJ_PP[k](a, b) * y(b, b);
              if (a < b) {
                u -= aa;
                u -= ab;
                u -= ba;
                u -= bb;
                v -= da;
                v -= db;
              } else {
                u -= bb;
                u -= ba;
                u -= ab;
                u -= aa;
                v -= db;
                v -= da;
              }
            } else {
              const complex aa = -0.5 * pm[k](a, b) * y(a, a);
              const complex ab = 0.5 * (V.z1(a, b) + V.mz1(b, a)) * y(a, b);
              const complex bb = -0.5 * pm[k](a, b) * y(b, b);
              if (a < b) {
                u -= aa;
                u -= ab;
                u -= bb;
              } else {
                u -= bb;
                u -= ab;
                u -= aa;
              }
              v -= -0.25 * conj(sw.tJ_PP[k](b, a)) * x(a, a);
              w -= -0.25 * sw.tJ_PP[k](a, b) * conj(x(b, b));
            }
            continue;
          }
          // The three lines of the diagonal stencil meet at (a,a).
          // Outside the intersection each line has just one term per
          // diagram. Keep the order m first, then v, even at the crossing.
          const mat &d = sw.tJ_PP[q], &md = sw.tJ_PP[mq];
          auto column = [&](int i) { // (i,a), i != a
            if constexpr (anomalous) {
              u -= -0.25 * pm[q](a, i) * x(i, a);
            } else {
              u -= -0.5 * pm[q](a, i) * y(i, a);
              v -= -0.25 * conj(d(i, a)) * x(i, a);
              w -= -0.25 * md(i, a) * conj(x(a, i));
            }
          };
          auto row = [&](int j) { // (a,j), j != a
            if constexpr (anomalous) {
              u -= -0.25 * pm[mq](a, j) * x(a, j);
              v -= -0.5 * d(j, a) * y(a, j);
            } else {
              u -= -0.5 * pm[q](j, a) * y(a, j);
              v -= -0.25 * conj(md(j, a)) * x(a, j);
              w -= -0.25 * d(j, a) * conj(x(j, a));
            }
          };
          auto diagonal = [&](int i) { // (i,i), i != a
            if constexpr (!anomalous)
              u -= 0.5 * (zz[0](a, i) + zz[0](i, a)) * y(i, i);
          };
          for (int i = 0; i < a; ++i) {
            diagonal(i);
            column(i);
          }
          for (int j = 0; j < a; ++j)
            row(j);
          // Combine coincident exchanges before multiplying the vertex.
          const complex same = V(a, a, a, a);
          if constexpr (anomalous) {
            u -= 0.5 * same * x(a, a);
            v -= quartic_D(sw, a, a, a, a, k, mk, q) * y(a, a);
          } else {
            u -= same * y(a, a);
            v -= 0.5 * conj(quartic_D(sw, a, a, a, a, k, q, mq)) * x(a, a);
            w -= 0.5 * quartic_D(sw, a, a, a, a, mq, q, k) * conj(x(a, a));
          }
          for (int j = a + 1; j < n; ++j)
            row(j);
          for (int i = a + 1; i < n; ++i) {
            column(i);
            diagonal(i);
          }
        }
      }
    }
  }

  void finish(const bubbles::EqualTime &eq, const vector<complex> &one) const {
    auto &sw = eq.sw;
    const int n = sw.ns, k = block.k, mk = sw.ineg(k);
    const bool anomalous = block.anomalous;
    for (int a = 0; a < n; ++a)
      for (int b = begin; b < end; ++b) {
        complex tad = 0.;
        for (int m = 0; m < n; ++m) {
          if (anomalous)
            tad -= sw.tT(a, b, m, k, mk) * one[m];
          else
            tad -= conj(sw.tT(b, m, a, k, 0)) * one[m] +
                   sw.tT(m, a, b, 0, k) * conj(one[m]);
        }
        block.result(a, b) =
            -(tad + (d1(a, b - begin) + d2(a, b - begin) + d3(a, b - begin)) /
                        double(sw.nk)) -
            (eq.variation ? complex{} : sw.tdM[k](a, b + (anomalous ? n : 0)));
      }
  }
};

// A full spectrum needs the normal blocks at both signs of k and one
// anomalous block. Process a small, common range of q for all three while
// its covariance and exchange matrices are still in cache. Threads own
// disjoint output columns, never partial reductions of the same entry.
void ordered_corrections(const bubbles::EqualTime &eq, const vector<complex> &one,
                         const vector<StaticBlock> &requested) {
  auto &sw = eq.sw;
  vector<StaticBlock> blocks;
  for (const auto &block : requested) {
    if (eq.vacuum() || (eq.diagrams == bubbles::diagram_set::density && block.anomalous)) {
      block.result = mat::Zero(sw.ns, sw.ns);
      eq.ion.add(block.result, block.anomalous);
    } else
      blocks.push_back(block);
  }
  if (blocks.empty()) return;
  const int n = sw.ns, columns = n * int(blocks.size());
  for (auto block : blocks)
    block.result.resize(n, n);
  const int threads = std::min(columns, std::max(1, sw.num_threads));
#pragma omp parallel num_threads(threads) if (threads > 1 && !omp_in_parallel())
  {
    const int begin = columns * omp_get_thread_num() / omp_get_num_threads();
    const int end = columns * (omp_get_thread_num() + 1) / omp_get_num_threads();
    vector<StaticColumns> local;
    local.reserve(blocks.size());
    for (int i = begin / n; i * n < end; ++i)
      local.emplace_back(blocks[i], n, std::max(0, begin - i * n),
                         std::min(n, end - i * n));
    // Allow about 256 KiB for ten n-by-n matrices per momentum.
    const int tile = std::max(1, int((256 * 1024) / sizeof(complex) / 10 / n / n));
    for (int first = 0, step = 0; first < sw.nk; ++step) {
      // Readers of different columns reuse the same matrices. Bound
      // thread drift to a few MiB of inputs to keep that reuse in cache.
      if (threads > 1 && step && step % 16 == 0) {
#pragma omp barrier
      }
      const int last = first + std::min(tile, sw.nk - first);
      for (auto &part : local) {
        if (part.block.anomalous)
          part.add<true>(eq, first, last);
        else
          part.add<false>(eq, first, last);
      }
      first = last;
    }
    for (const auto &part : local)
      part.finish(eq, one);
  }
  for (const auto &block : blocks)
    eq.ion.add(block.result, block.anomalous);
}
} // namespace

mat bubbles::EqualTime::correction(int k, const vector<complex> &one,
                                   bool anomalous) const {
  mat result;
  ordered_corrections(*this, one, {{k, anomalous, result}});
  return result;
}

vector<mat> bubbles::Batch::corrections(bool anomalous) const {
  vector<mat> result(sw.nk);
#pragma omp parallel for
  for (int k = 0; k < sw.nk; ++k)
    result[k] = correction(k, one, anomalous);
  return result;
}

bubbles::quartic_grid::quartic_grid(spin_waves &sw, const string &method) {
  if (method == "direct") return;
  if (method == "fft" || (method == "auto" && sw.ew_dipolar)) {
    const int n = sw.ns;
    fft = std::make_unique<quartic_fft>(sw.l1,sw.l2,sw.l3,size_t(n)*n,sw.num_threads);
    y.resize(sw.nk);
    x.resize(sw.nk);
    // Only the ZZ exchange occurs at a momentum transfer. Keep the two
    // directed terms and the actual directional Ewald value at k = 0.
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        for (int k = 0; k < sw.nk; ++k)
          y[k] = .5 * (sw.tJ_ZZ[k](a,b) + sw.tJ_ZZ[sw.ineg(k)](b,a));
        fft->prepare(size_t(a)*n+b, y.data());
      }
    return;
  }
  if (method != "auto") throw std::invalid_argument("Unknown quartic sum.");
  const int lengths[] = {sw.l1, sw.l2, sw.l3};
  const int period = std::lcm(std::lcm(sw.l1, sw.l2), sw.l3);
  using key = std::array<int,5>;
  auto reverse = [period](const key &r) -> key {
    return {r[1],r[0],sh(-r[2],period),sh(-r[3],period),sh(-r[4],period)};
  };
  struct exchange { complex zz, pm, pp; };
  map<key,exchange> sums;
  for (int i = 0; i < sw.nt; ++i) {
    const auto &ex = sw.local_exchanges[i];
    key r{ex.site1, ex.site2};
    for (int d = 0; d < 3; ++d) {
      const double offset = sw.model.exchanges[i].index[d];
      if (std::trunc(offset) != offset) return;
      const int reduced = sh(int(std::fmod(offset, lengths[d])), lengths[d]);
      r[d+2] = reduced * (period / lengths[d]);
    }
    // Coincident bonds, including different translations aliased by a
    // short grid, multiply exactly the same character.
    auto &s = sums[r];
    s.zz += ex.t(iZ,iZ);
    s.pm += ex.t(iP,iM);
    s.pp += ex.t(iP,iP);
    sums.try_emplace(reverse(r));
  }
  for (const auto &[r, f] : sums) {
    const auto &g = sums.at(reverse(r));
    links.push_back({r[0],r[1],{r[2],r[3],r[4]},.5*(f.zz+g.zz),f.pm,f.pp,g.pm,g.pp,
                     {},{},{},{}});
  }
  // One table of roots, at most nk entries. No momenta-by-bonds array.
  roots.resize(period);
  roots[0] = 1.;
  for (int i = 1; i <= (period-1)/2; ++i) {
    roots[i] = std::polar(1., 2*pi*i/period);
    roots[period-i] = conj(roots[i]);
  }
  if (period % 2 == 0) roots[period/2] = -1.;
}

complex bubbles::quartic_grid::phase(const link &bond, int i, int j, int k) const {
  const auto &s = bond.step;
  const auto index = std::uint64_t(i)*s[0] + std::uint64_t(j)*s[1] + std::uint64_t(k)*s[2];
  return roots[index % roots.size()];
}

void bubbles::quartic_grid::fft_residual(const Batch &state, vector<mat> &normal,
                                         vector<mat> &anomalous) {
  auto &sw = state.sw;
  const int n = sw.ns, nk = sw.nk, threads = sw.num_threads;
  const auto &pm = sw.tJ_PM, &pp = sw.tJ_PP;
  const auto &density = state.density;
  const auto &pair = state.pair;
  normal.resize(nk);
  anomalous.resize(nk);
  // The terms with both external legs at the same site are independent
  // of k. Sum in fixed blocks so changing thread count preserves rounding.
  constexpr int width = 1024;
  const int blocks = 1 + (nk-1)/width;
  vector<std::array<complex,2>> partial(blocks);
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int k = 0; k < nk; ++k) {
    normal[k].resize(n,n);
    anomalous[k].resize(n,n);
  }
  for (int a = 0; a < n; ++a) {
    complex onsite = 0., onsite_pair = 0.;
    for (int b = 0; b < n; ++b) {
      // Write both transfers k-q and k+q as a single circular convolution
      // by reversing q in the second term. No reciprocity of the bands
      // or choice of eigenvector gauge is assumed.
#pragma omp parallel for num_threads(threads) if (threads > 1 && blocks > 1)
      for (int i = 0; i < blocks; ++i) {
        complex u = 0., v = 0.;
        const int start = i*width, end = start + std::min(width,nk-start);
        for (int q = start; q < end; ++q) {
          const int mq = sw.ineg(q);
          y[q] = state.yy[mq](a,b);
          x[q] = .5 * (state.yx[mq](a,b) + state.yx[q](b,a));
          u -= .5 * (pm[q](a,b)*state.yy[mq](b,a) + pm[q](b,a)*y[q])
             + std::real(conj(pp[mq](b,a))*x[q]);
          v -= .5 * (pm[mq](a,b)*x[q] + pp[q](b,a)*y[q]);
        }
        partial[i] = {u,v};
      }
      onsite += .5 * (sw.tJ_ZZ[0](a,b) + sw.tJ_ZZ[0](b,a)) * density[b];
      for (const auto &p : partial) {
        onsite += p[0] / double(nk);
        onsite_pair += p[1] / double(nk);
      }
      const size_t index = size_t(a)*n+b;
      fft->convolve(index,y.data());
      fft->convolve(index,x.data());
#pragma omp parallel for num_threads(threads) if (threads > 1)
      for (int k = 0; k < nk; ++k) {
        const int mk = sw.ineg(k);
        normal[k](a,b) = y[k] - .5 * pm[k](a,b) * (density[a] + density[b])
            - .25 * (conj(pp[k](b,a))*pair[a] + pp[k](a,b)*conj(pair[b]))
            - (state.variation ? complex{} : sw.tdM[k](a,b));
        anomalous[k](a,b) = x[k] - .25 * (pm[mk](b,a)*pair[a] + pm[k](a,b)*pair[b])
            - .5 * (pp[mk](b,a)*density[a] + pp[k](a,b)*density[b])
            - (state.variation ? complex{} : sw.tdM[k](a,n+b));
      }
    }
    if (state.ion.normal.size()) {
      onsite += state.ion.normal[a];
      onsite_pair += state.ion.pairing[a];
    }
    for (int k = 0; k < nk; ++k) {
      normal[k](a,a) += onsite;
      anomalous[k](a,a) += onsite_pair;
    }
  }
}

void bubbles::quartic_grid::residual(const Batch &state, vector<mat> &normal,
                                     vector<mat> &anomalous) {
  if (uses_fft()) {
    fft_residual(state,normal,anomalous);
    return;
  }
  if (!uses_bonds()) {
    normal = state.corrections(false);
    anomalous = state.corrections(true);
    return;
  }
  const auto &sw = state.sw;
  const int n = sw.ns, count = int(links.size());
  const double scale = 1. / sw.nk;
  const auto &density = state.density;
  const auto &pair = state.pair;
  // J(k-q) = sum_R J(R) exp(ikR) exp(-iqR). The tables yy and yx in
  // StaticColumns are indexed by -q, hence the positive phase below.
  // Retain both orientations of every contraction, even at k = -k.
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1)
  for (int t = 0; t < count; ++t) {
    auto &e = links[t];
    const int a = e.a, b = e.b;
    complex ab = 0., ba = 0., p = 0.;
    for (int q = 0; q < sw.nk; ++q) {
      const int ij = q / sw.l3;
      const complex z = phase(e, ij / sw.l2, ij % sw.l2, q % sw.l3);
      ab += z * state.yy[q](a,b);
      ba += conj(z) * state.yy[q](b,a);
      p += z * state.yx[q](a,b) + conj(z) * state.yx[q](b,a);
    }
    ab *= scale;
    ba *= scale;
    p *= .5 * scale;
    // Two external legs on different endpoints carry exp(ikR).
    e.normal = e.zz * ab - .5 * e.pm * (density[a] + density[b])
             - .25 * (conj(e.reverse_pp) * pair[a] + e.pp * conj(pair[b]));
    e.anomalous = e.zz * p - .25 * (e.reverse_pm * pair[a] + e.pm * pair[b])
                - .5 * (e.reverse_pp * density[a] + e.pp * density[b]);
    // Legs on the same endpoint give the constant diagonal terms. Both
    // parts contribute for single-ion terms and translated same-site bonds.
    e.onsite_normal = e.zz * density[b] - .5 * (e.pm * ba + e.reverse_pm * ab)
                    - std::real(conj(e.reverse_pp) * p);
    e.onsite_anomalous = -.5 * (e.pm * p + e.reverse_pp * ab);
  }
  onsite.setZero(n);
  onsite_pair.setZero(n);
  if (state.ion.normal.size()) {
    onsite = state.ion.normal;
    onsite_pair = state.ion.pairing;
  }
  for (const auto &e : links) {
    onsite[e.a] += e.onsite_normal;
    onsite_pair[e.a] += e.onsite_anomalous;
  }
  normal.resize(sw.nk);
  anomalous.resize(sw.nk);
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1)
  for (int k = 0; k < sw.nk; ++k) {
    const int ij = k / sw.l3;
    mat &a = normal[k], &b = anomalous[k];
    a = onsite.asDiagonal();
    b = onsite_pair.asDiagonal();
    for (const auto &e : links) {
      const complex z = phase(e, ij / sw.l2, ij % sw.l2, k % sw.l3);
      a(e.a,e.b) += z * e.normal;
      b(e.a,e.b) += z * e.anomalous;
    }
    if (!state.variation) {
      a -= sw.tdM[k].topLeftCorner(n,n);
      b -= sw.tdM[k].topRightCorner(n,n);
    }
  }
}

// One normal and one anomalous coefficient per directed Fourier character.
// The two lower Nambu blocks are determined by the upper ones. For compact
// iterates this is an isometry up to sqrt(nk) by discrete Parseval.
vec bubbles::quartic_grid::initial_shift(const spin_waves &sw, double mu) const {
  const Eigen::Index n = sw.ns;
  if (uses_bonds()) {
    vec x = vec::Zero(2*(n+links.size()));
    x.head(n).setConstant(mu);
    return x;
  }
  vec x = vec::Zero(2*n*n*sw.nk);
  for (int k = 0; k < sw.nk; ++k)
    Eigen::Map<mat>(x.data()+2*n*n*k,n,n).diagonal().setConstant(mu);
  return x;
}

vec bubbles::quartic_grid::pack_residual(const vec &shift, const vector<mat> &normal,
                                         const vector<mat> &anomalous) const {
  vec r(shift.size());
  const Eigen::Index n = normal.front().rows();
  if (!uses_bonds()) {
    for (size_t k = 0; k < normal.size(); ++k) {
      auto *p = r.data()+2*k*n*n;
      Eigen::Map<mat>(p,n,n) = normal[k];
      Eigen::Map<mat>(p+n*n,n,n) = anomalous[k];
    }
    return r;
  }
  r.head(n) = onsite;
  r.segment(n,n) = onsite_pair;
  Eigen::Index i = 2*n;
  for (const auto &e : links) {
    // An onsite interaction (or an aliased bond) shares its constant
    // character with the diagonal terms. Do not fit a null direction.
    if (e.a == e.b && e.step == std::array<int,3>{}) {
      r[e.a] += e.normal;
      r[n+e.a] += e.anomalous;
      r[i] = r[i+1] = 0.;
    } else {
      r[i] = e.normal;
      r[i+1] = e.anomalous;
    }
    i += 2;
  }
  r -= shift;
  return r;
}

void bubbles::quartic_grid::expand(const spin_waves &sw, const vec &x, int k,
                                    Eigen::Ref<mat> a, Eigen::Ref<mat> b) const {
  const Eigen::Index n = sw.ns;
  if (uses_bonds()) {
    a = x.head(n).asDiagonal();
    b = x.segment(n,n).asDiagonal();
    const int ij = k / sw.l3;
    Eigen::Index i = 2*n;
    for (const auto &e : links) {
      const auto z = phase(e, ij / sw.l2, ij % sw.l2, k % sw.l3);
      a(e.a,e.b) += z * x[i++];
      b(e.a,e.b) += z * x[i++];
    }
  } else {
    const auto *p = x.data()+2*n*n*k;
    a = Eigen::Map<const mat>(p,n,n);
    b = Eigen::Map<const mat>(p+n*n,n,n);
  }
}

void bubbles::quartic_grid::install(spin_waves &sw, const vec &x) const {
  const Eigen::Index n = sw.ns;
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1)
  for (int k = 0; k < sw.nk; ++k) {
    auto a = sw.tdM[k].topLeftCorner(n,n);
    auto b = sw.tdM[k].topRightCorner(n,n);
    expand(sw,x,k,a,b);
    // Each block has one writer, including at self-inverse momenta.
    sw.tdM[sw.ineg(k)].bottomRightCorner(n,n) = a.transpose();
    sw.tdM[k].bottomLeftCorner(n,n) = b.adjoint();
  }
}

bubbles::Batch::Batch(spin_waves &solver, double temperature, diagram_set active, bool cubic,
                      int derivative)
    : EqualTime(solver, temperature, active, derivative),
      one(cubic ? expectations() : vector<complex>(sw.ns)), pair(sw.ns), density(sw.ns) {
  if (!vacuum()) update_onsite();
}

bubbles::Batch::Batch(const Batch &state, tangent t)
    : EqualTime(state.sw,state.temperature,t), one(sw.ns), pair(sw.ns), density(sw.ns) {}

void bubbles::Batch::update_onsite() {
  std::fill(pair.begin(),pair.end(),complex{});
  std::fill(density.begin(),density.end(),0.);
  for (int q = 0; q < sw.nk; ++q)
    for (int a = 0; a < sw.ns; ++a) {
      pair[a] += yx[q](a, a);
      density[a] += yy[q](a, a).real();
    }
  for (int a = 0; a < sw.ns; ++a) {
    pair[a] /= sw.nk;
    density[a] /= sw.nk;
  }
}

bubbles::Batch::Entry &bubbles::Batch::entry(int k) {
  if (current.k != k && opposite.k != k) {
    current = Entry{};
    opposite = Entry{};
    current.k = k;
    opposite.k = sw.ineg(k);
  }
  return current.k == k ? current : opposite;
}

const mat &bubbles::Batch::base(int k, bool anomalous) {
  auto &e = entry(k);
  mat &value = anomalous ? e.anomalous : e.normal;
  if (!value.size()) {
    solver_profile::Timer profile;
    value = correction(k, one, anomalous);
    profile.split(anomalous ? "static.anomalous" : "static.normal");
  }
  return value;
}

// Populate all three cached blocks before the first synchronous download.
// In a full sweep this work overlaps the queued CUDA moment construction.
void bubbles::Batch::prepare_static(int k) {
  auto &e = entry(k);
  auto &other = entry(sw.ineg(k));
  vector<StaticBlock> missing;
  if (!e.normal.size())
    missing.push_back({k, false, e.normal});
  if (!e.anomalous.size())
    missing.push_back({k, true, e.anomalous});
  if (other.k != k && !other.normal.size())
    missing.push_back({other.k, false, other.normal});
  if (!missing.empty()) {
    solver_profile::Timer profile;
    ordered_corrections(*this, one, missing);
    profile.split("static.combined");
  }
}

namespace {
using bubbles::Channel;
struct Poles {
  int capacity;
  int count = 0;
  vector<double> energy;
  vector<complex> residue; // [row * ns + col][pole], contiguous along the sum

  Poles(int n, size_t max_count)
      : capacity(
            int(std::min({max_count, size_t(16384),
                          std::max(size_t(1), (size_t(1) << 20) / n / n)}))),
        energy(capacity), residue(size_t(capacity) * n * n) {}
};

void accumulate_cpu(const Poles &p, const vector<complex> &ws, vector<mat> &out,
                    int threads) {
  const int n = out.front().rows();
  const int nw = ws.size();
// Invert each denominator once per frequency and share across all site pairs.
#pragma omp parallel num_threads(threads) if (threads > 1 && !omp_in_parallel())
  {
    vector<complex> inv(p.count);
#pragma omp for schedule(static)
    for (int iw = 0; iw < nw; ++iw) {
      const complex z = I * ws[iw];
      for (int j = 0; j < p.count; ++j)
        inv[j] = 1.0 / (p.energy[j] - z);
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
          const auto *r = &p.residue[(a * n + b) * p.capacity];
          // A full tile has 16,384 poles. Limit both the SIMD sums and
          // the sum of partials to 128 terms. Near a soft mode the Green
          // function inversion amplifies roundoff in the self-energy.
          constexpr int block = 128;
          complex sum = 0., lost = 0.;
          for (int first = 0; first < p.count; first += block) {
            const int end = std::min(first + block, p.count);
            double re = 0, im = 0;
#pragma omp simd reduction(+ : re, im)
            for (int j = first; j < end; ++j) {
              re += r[j].real() * inv[j].real() - r[j].imag() * inv[j].imag();
              im += r[j].imag() * inv[j].real() + r[j].real() * inv[j].imag();
            }
            // Compensate only the block totals, outside the vectorized loop.
            const complex y = complex(re, im) - lost;
            const complex next = sum + y;
            lost = (next - sum) - y;
            sum = next;
          }
          out[iw](a, b) += sum;
        }
    }
  }
}

using bubbles::poles::amplitude;

// Equal signs have two interchangeable legs. For a difference pole
// enumerate the incoming/outgoing pair once, with full weight.
template <int code, class F>
void each_pair(spin_waves &sw, int k, F consume, int begin, int end) {
  const int mk = sw.ineg(k);
  for (int q = begin; q < end; ++q) {
    const int p = code == 2 ? sw.iadd(q, mk) : sw.iadd(code == 1 ? mk : k, sw.ineg(q));
    if (code != 2 && p < q) continue;
    const bool same = code != 2 && p == q;
    for (int r = 0; r < sw.ns; ++r)
      for (int s = same ? r : 0; s < sw.ns; ++s)
        consume(q, p, r, s, (same && r == s) ? .5 : 1.);
  }
}

template <Channel channel>
vector<mat> evaluate(bubbles::Batch &batch, int k, const vector<complex> &ws) {
  auto &sw = batch.sw;
  if (ws.empty())
    return {};
  const int n = sw.ns, mk = sw.ineg(k);
  mat base = mat::Zero(n, n);
  constexpr bool sigma =
      channel == Channel::Normal || channel == Channel::Anomalous;
  if (sigma && batch.dressed)
    return vector<mat>(ws.size(), base);
  if constexpr (sigma)
    base = batch.base(k, channel == Channel::Anomalous);
  vector<mat> out(ws.size(), base);
  if (batch.diagrams == bubbles::diagram_set::vacuum ||
      (bubbles::ll_only(batch.diagrams) && channel != Channel::LL) ||
      (batch.diagrams == bubbles::diagram_set::decay && channel != Channel::Normal))
    return out;
  if (sigma && sw.no_decay)
    return out;

#ifdef SW_CUDA
  const auto sum = batch.device(k).sum(channel, k, ws);
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b)
      for (size_t w = 0; w < ws.size(); ++w)
        out[w](a, b) += sum[(a * n + b) * ws.size() + w];
#else
  if (batch.cpu().add(channel, k, ws, out))
    return out;
  Poles poles(n, 2 * size_t(sw.nk) * n * n);
  auto flush = [&]() {
    if (!poles.count)
      return;
    accumulate_cpu(poles, ws, out, std::max(1, sw.num_threads));
    poles.count = 0;
  };

  const bool is_static = batch.temperature > 0. &&
      std::all_of(ws.begin(), ws.end(), [](complex w) { return w == complex{}; });
  vector<complex> left(n), right(n);
  auto add = [&](auto branch) {
    constexpr int code = decltype(branch)::value;
    constexpr bool hq = code == 1, hp = code != 0;
    const bubbles::signed_pair signs(code);
    each_pair<code>(sw, k, [&](int q, int p, int r, int s, double symmetry) {
      if constexpr (!sigma) {
        for (int a = 0; a < n; ++a) {
          const complex x = hq ? conj(sw.tY[q](r,a)) : sw.tX[q](r,a);
          const complex y = hq ? conj(sw.tX[q](r,a)) : sw.tY[q](r,a);
          const complex u = hp ? conj(sw.tY[p](s,a)) : sw.tX[p](s,a);
          const complex v = hp ? conj(sw.tX[p](s,a)) : sw.tY[p](s,a);
          right[a] = conj(y * u + x * v);
        }
      }
      if constexpr (channel == Channel::LL) {
        for (int a = 0; a < n; ++a)
          left[a] = conj(right[a]);
      } else if constexpr (channel == Channel::PM) {
        amplitude<!hq,!hp>(sw, mk, q, p, r, s, left);
        for (auto &v : left)
          v = conj(v);
      } else {
        amplitude<hq,hp>(sw, k, q, p, r, s, left);
      }
      if constexpr (channel == Channel::Normal) {
        for (int b = 0; b < n; ++b)
          right[b] = conj(left[b]);
      } else if constexpr (channel == Channel::Anomalous) {
        amplitude<!hq,!hp>(sw, mk, q, p, r, s, right);
      }
      const int j = poles.count++;
      const double e = signs.energy(sw.tE[q][r], sw.tE[p][s]);
      poles.energy[j] = is_static && e == 0. ? 1. : e;
      const double weight = batch.temperature == 0. ? (hq ? 1. : -1.) :
          signs.weight(e, batch.occupation[size_t(q)*n+r],
                       batch.occupation[size_t(p)*n+s], batch.temperature, is_static, sw.classical);
      const double scale = weight * (channel == Channel::LL ? 1. : sw.S) /
                           sw.nk * symmetry;
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
          poles.residue[(a * n + b) * poles.capacity + j] =
              scale * left[a] * right[b];
      if (poles.count == poles.capacity)
        flush();
    }, 0, sw.nk);
  };
  // Y=0 leaves an XX creation vertex in the normal self-energy only.
  // Every other surviving residue is a difference pole.
  const bool paired = batch.diagrams == bubbles::diagram_set::full ||
                      batch.diagrams == bubbles::diagram_set::longitudinal;
  if (paired || channel == Channel::Normal)
    add(std::integral_constant<int, 0>{});
  if (paired)
    add(std::integral_constant<int, 1>{});
  if (batch.temperature > 0.)
    add(std::integral_constant<int, 2>{});
  flush();
#endif
  return out;
}
} // namespace

// The pole residues of the complete Nambu self-energy are rank-one
// Hermitian matrices. Re-sum both blocks together before inversion when
// the inverse Green matrix has lost too many significant digits.
void bubbles::Batch::refine(int k, const vector<complex> &z,
                            const vector<int> &indices, vector<mat> &ret,
                            vector<mat> *advanced) {
  using scalar = std::complex<long double>;
  using matrix = Eigen::Matrix<scalar, Eigen::Dynamic, Eigen::Dynamic>;
  const int n = sw.ns, mk = sw.ineg(k), count = indices.size();
  matrix h = sw.tM[k].cast<scalar>() + sw.tdM[k].cast<scalar>();
  h.topLeftCorner(n, n) += base(k, false).cast<scalar>();
  h.bottomRightCorner(n, n) += base(mk, false).transpose().cast<scalar>();
  h.topRightCorner(n, n) += base(k, true).cast<scalar>();
  h.bottomLeftCorner(n, n) += base(k, true).adjoint().cast<scalar>();
  // Both backends use these same host-side precision corrections. Bound the
  // extra frequency workspace and integrate in fixed momentum order even
  // if the number of OpenMP workers changes.
  // Several independent chunks even on small two-dimensional grids.
  constexpr int block = 64;
  const int blocks = 1 + (sw.nk - 1) / block;
  const int threads = std::min(blocks, std::max(1, sw.num_threads));
  const size_t bytes = size_t(2 * n) * (2 * n) * sizeof(scalar);
  const int tile = int(std::max<size_t>(1, (8u << 20) / bytes / 2));
  for (int start = 0; start < count;) {
    const int length = std::min(count - start, tile);
    vector<matrix> total(length, matrix::Zero(2 * n, 2 * n)), carry(total);
#pragma omp parallel for ordered schedule(static, 1)                           \
    num_threads(threads) if (threads > 1 && !omp_in_parallel())
    for (int part = 0; part < blocks; ++part) {
      const int first_q = part * block,
                last_q = first_q + std::min(block, sw.nk - first_q);
      vector<matrix> partial(length, matrix::Zero(2 * n, 2 * n)), loss(partial);
      vector<scalar> l(n), r(n);
      vector<scalar> factors(length);
      auto branch = [&](auto tag) {
        constexpr int code = decltype(tag)::value;
        constexpr bool first = code == 1, second = code != 0;
        const signed_pair signs(code);
        each_pair<code>(
            sw, k,
            [&](int q, int p, int a, int b, double symmetry) {
              const double energy = signs.energy(sw.tE[q][a], sw.tE[p][b]);
              const bool stat = temperature > 0. && energy == 0.;
              const double w =
                  temperature == 0.
                      ? (first ? 1. : -1.)
                      : signs.weight(energy, occupation[size_t(q) * n + a],
                                     occupation[size_t(p) * n + b], temperature,
                                     stat, sw.classical);
              if (w == 0.)
                return;
              const long double scale =
                  (long double)w * sw.S * symmetry / sw.nk;
              for (int j = 0; j < length; ++j) {
                const complex point = I * z[indices[start + j]];
                factors[j] = stat ? (point == complex{} ? scale : 0.L)
                                  : scale / (scalar(energy) - scalar(point));
              }
              amplitude<first, second>(sw, k, q, p, a, b, l);
              amplitude<!first, !second>(sw, mk, q, p, a, b, r);
              for (int i = 0; i < 2 * n; ++i) {
                const scalar x = i < n ? l[i] : conj(r[i - n]);
                for (int j = 0; j < 2 * n; ++j) {
                  const scalar residue = x * (j < n ? conj(l[j]) : r[j - n]);
                  for (int t = 0; t < length; ++t) {
                    scalar &s = partial[t](i, j), &c = loss[t](i, j);
                    const scalar y = residue * factors[t] - c;
                    const scalar next = s + y;
                    c = (next - s) - y;
                    s = next;
                  }
                }
              }
            },
            first_q, last_q);
      };
      branch(std::integral_constant<int, 0>{});
      branch(std::integral_constant<int, 1>{});
      if (temperature > 0.)
        branch(std::integral_constant<int, 2>{});
#pragma omp ordered
      {
        for (int t = 0; t < length; ++t) {
          partial[t] -= carry[t];
          carry[t] = total[t];
          total[t] += partial[t];
          carry[t] = (total[t] - carry[t]) - partial[t];
        }
      }
    }
    for (int t = 0; t < length; ++t) {
      int j = indices[start + t];
      matrix a = h + total[t];
      a.diagonal().head(n).array() -= scalar(I * z[j]);
      a.diagonal().tail(n).array() += scalar(I * z[j]);
      ret[j] = (-a.inverse()).cast<complex>();
      if (advanced)
        (*advanced)[j] =
            (-(a.adjoint() + (h - h.adjoint())).inverse()).cast<complex>();
    }
    start += length;
  }
}

namespace {
using bubbles::poles::bose_node;
using bubbles::poles::bose_first;
using bubbles::poles::pair_pole;

double mode_population(const bubbles::Batch &b, int k, int a) {
  return b.temperature == 0. ? 0. : b.occupation[size_t(k)*b.sw.ns+a];
}

using bubbles::spectral_sum;

// Ordered first moment: g(e) = e/(1-exp(-e/T)). Its divided differences
// are regular at zero, unlike those of the occupation. For small nodes
// evaluate the Bernoulli expansion directly as complete homogeneous
// polynomials, including confluent nodes. All arguments here are in T units.
double small_slope(double a, double b, double c, int order) {
  constexpr double coeff[] = {1., .5, 1./12, 0., -1./720, 0., 1./30240, 0.,
                              -1./1209600, 0., 1./47900160, 0., -691./1307674368000.};
  double ha = 1., hab = 1., habc = 1., result = coeff[order];
  for (int j = order + 1; j <= 12; ++j) {
    ha *= a;
    hab = ha + b*hab;
    habc = hab + c*habc;
    result += coeff[j]*habc;
  }
  return result;
}

double slope(bose_node a, bose_node b, double tau) {
  if (std::abs(a.energy) > std::abs(b.energy)) std::swap(a,b);
  if (std::abs(b.energy) < .25*tau)
    return small_slope(a.energy/tau,b.energy/tau,0.,1);
  // g[a,b] = 1 + n(b) + a n[a,b]. Use the smaller node as the
  // multiplier to keep the two terms bounded near a soft mode.
  const double fb = b.energy > 0. ? 1. + b.population : -b.population;
  if (tau == 0. && (a.energy < 0.) != (b.energy < 0.))
    return std::max(a.energy,b.energy)/std::abs(a.energy-b.energy);
  return fb + a.energy*bose_first(a,b,tau);
}

double weighted_curvature(bose_node a, bose_node b, const pair_pole &p, double tau) {
  // At zero temperature g(x)=max(x,0). Only a pole of the opposite
  // sign to the other two contributes, including repeated nodes.
  if (tau == 0.) {
    double x = a.energy, y = b.energy, z = p.energy;
    if ((x < 0.) != (y < 0.)) {
      if ((x < 0.) == (z < 0.)) std::swap(y,z);
      else std::swap(x,z);
    }
    if ((x < 0.) == (z < 0.)) return 0.;
    return p.weight*std::abs(z)/(x-z)/(y-z);
  }
  // w g[a,b,E]. Use ordinary differences across separated nodes and
  // analytic Bose derivatives if the three nodes approach one another.
  const double largest = std::max({std::abs(a.energy),std::abs(b.energy),std::abs(p.energy)});
  if (largest < .25*tau)
    return p.weight*small_slope(a.energy/tau,b.energy/tau,p.energy/tau,2)/tau;
  const double spread = std::max({a.energy,b.energy,p.energy}) -
                        std::min({a.energy,b.energy,p.energy});
  if (spread < .25*largest)
    return p.energy*p.second(a,b,tau) + p.weight*bose_first(a,b,tau);
  bose_node c{p.energy,p.weighted_population/std::abs(p.weight)};
  if (a.energy > b.energy) std::swap(a,b);
  if (b.energy > c.energy) std::swap(b,c);
  if (a.energy > b.energy) std::swap(a,b);
  return p.weight*(slope(b,c,tau)-slope(a,b,tau))/(c.energy-a.energy);
}

void add_pairs(const bubbles::Batch &b, int k, const mat &v, const vector<bose_node> &poles,
               mat &modes, mat *mixed, bool cubic, spectral_sum rule, mat *ll) {
  auto &sw = b.sw;
  const int n = sw.ns, mk = sw.ineg(k);
  vector<complex> left(n), right(n);
  vec residue(2*n), projected(2*n);
  auto add = [&](auto branch) {
    constexpr int code = decltype(branch)::value;
    constexpr bool hq = code == 1, hp = code != 0;
    const bubbles::signed_pair signs(code);
    each_pair<code>(sw, k, [&](int q, int p, int r, int s, double symmetry) {
      const double x = mode_population(b,q,r), y = mode_population(b,p,s);
      const double e = signs.energy(sw.tE[q][r],sw.tE[p][s]);
      // In the classical limit only the zero Matsubara mode survives.
      // For any signed pair E, the product weight * T/E equals x*y,
      // including at E=0. Use the analytic limit without forming T/E.
      const pair_pole pole{e, -signs.weight(e,x,y,b.temperature,false,sw.classical),
                           code == 2 && !sw.classical ? std::min(x,y)*(1. + std::max(x,y)) : x*y};
      if (pole.weight == 0. && pole.weighted_population == 0.) return;
      if (rule != spectral_sum::equal_time && pole.weight == 0.) return;
      if (cubic) {
        amplitude<hq,hp>(sw,k,q,p,r,s,left);
        amplitude<!hq,!hp>(sw,mk,q,p,r,s,right);
        for (int a = 0; a < n; ++a) {
          residue[a] = left[a];
          residue[n+a] = conj(right[a]);
        }
        if (rule == spectral_sum::symmetrized) projected = residue;
        else projected.noalias() = v.adjoint()*residue;
        projected.tail(n) *= -1.;
      }
      const double scale = symmetry * sw.S / sw.nk;
      if (mixed || ll) {
        // Replace one cubic vertex by the two legs of the number operator.
        // The other vertex is projected onto a signed external mode.
        for (int a = 0; a < n; ++a) {
          const complex xq = hq ? conj(sw.tY[q](r,a)) : sw.tX[q](r,a);
          const complex yq = hq ? conj(sw.tX[q](r,a)) : sw.tY[q](r,a);
          const complex xp = hp ? conj(sw.tY[p](s,a)) : sw.tX[p](s,a);
          const complex yp = hp ? conj(sw.tX[p](s,a)) : sw.tY[p](s,a);
          left[a] = conj(yq*xp + xq*yp);
        }
        if (ll) {
          const double weight = rule == spectral_sum::symmetrized
              ? .5*pole.weight : pole.weighted_population + std::max(0.,pole.weight);
          const Eigen::Map<const vec> d(left.data(),n);
          ll->noalias() += (symmetry*e*weight/sw.nk) * d.conjugate()*d.transpose();
        }
        if (!cubic || !mixed) return;
        for (int i = 0; i < 2*n; ++i) {
          double kernel;
          if (rule == spectral_sum::symmetrized) kernel = .5*pole.weight;
          else if (rule == spectral_sum::first)
            kernel = pole.weight*slope(poles[i],{e,pole.weighted_population/std::abs(pole.weight)},
                                       b.temperature);
          else kernel = sw.classical ? -pole.weighted_population / poles[i].energy
                                     : pole.first(poles[i],b.temperature);
          const complex z = scale * kernel * projected[i];
          for (int a = 0; a < n; ++a) (*mixed)(i,a) += z * left[a];
        }
      }
      if (rule == spectral_sum::symmetrized) return; // g is linear, g[a,b,E] = 0
      for (int j = 0; j < 2*n; ++j) {
        if (projected[j] == complex{}) continue;
        for (int i = j; i < 2*n; ++i) {
          if (projected[i] == complex{}) continue;
          const double kernel = rule == spectral_sum::first
              ? weighted_curvature(poles[i],poles[j],pole,b.temperature)
              : sw.classical ? pole.weighted_population / poles[i].energy / poles[j].energy
                             : pole.second(poles[i],poles[j],b.temperature);
          const complex z = scale * kernel * projected[i] * conj(projected[j]);
          modes(i,j) += z;
          if (i != j) modes(j,i) += conj(z);
        }
      }
    }, 0, sw.nk);
  };
  add(std::integral_constant<int,0>{});
  add(std::integral_constant<int,1>{});
  if (b.temperature > 0.) add(std::integral_constant<int,2>{});
}

} // namespace

mat bubbles::connected_correction(const Batch &b, int k, bool cubic, const mat &normal,
                                  const mat &anomalous, const mat &reverse, mat *mixed,
                                  spectral_sum rule, mat *ll) {
  auto &sw = b.sw;
  const int n = sw.ns, mk = sw.ineg(k);
  mat sigma(2*n,2*n);
  sigma << normal, anomalous, anomalous.adjoint(), reverse.transpose();
  if (rule == spectral_sum::symmetrized) {
    // The 1/z^2 coefficient of G0 Sigma G0 only sees the static
    // insertion. Sum signed external residues to eta analytically.
    sigma.topRightCorner(n,n) *= -1.;
    sigma.bottomLeftCorner(n,n) *= -1.;
    if (cubic || ll) add_pairs(b,k,{}, {},sigma,mixed,cubic,rule,ll);
    return .5*sigma;
  }
  mat v(2*n,2*n);
  v << sw.tX[k].transpose(), sw.tY[mk].adjoint(),
       sw.tY[k].transpose(), sw.tX[mk].adjoint();
  vector<bose_node> poles(2*n);
  for (int a = 0; a < n; ++a) {
    poles[a] = {sw.tE[k][a], mode_population(b,k,a)};
    poles[n+a] = {-sw.tE[mk][a], mode_population(b,mk,a)};
  }
  mat modes = v.adjoint() * sigma * v;
  for (int j = 0; j < 2*n; ++j)
    for (int i = 0; i < 2*n; ++i)
      if (rule == spectral_sum::equal_time && sw.classical)
        modes(i,j) *= -b.temperature / std::abs(poles[i].energy) / std::abs(poles[j].energy);
      else {
        const double kernel = rule == spectral_sum::first
            ? slope(poles[i],poles[j],b.temperature)
            : bose_first(poles[i],poles[j],b.temperature);
        modes(i,j) *= ((i < n) == (j < n) ? 1. : -1.) * kernel;
      }
  if (cubic || ll) {
    add_pairs(b,k,v,poles,modes,mixed,cubic,rule,ll);
    if (mixed && cubic) *mixed = (v * *mixed).eval();
  }
  return v * modes * v.adjoint();
}

swim::perturbative_data bubbles::perturbative_averages(const Batch &b, bool matrices) {
  auto &sw = b.sw;
  const int n = sw.ns;
  swim::perturbative_data out;
  out.one = b.one;
  out.density = b.density;
  out.pair = b.pair;
  out.magnitude.assign(n,sw.S);
  out.density_correction.resize(n);
  out.pair_correction.resize(n);
  out.magnitude_correction.resize(n);
  if (matrices) {
    out.normal.resize(sw.nk);
    out.anomalous.resize(sw.nk);
    out.normal_correction.resize(sw.nk);
    out.anomalous_correction.resize(sw.nk);
  }
  if (b.vacuum()) {
    if (matrices)
      for (int k = 0; k < sw.nk; ++k)
        out.normal[k] = out.anomalous[k] = out.normal_correction[k] =
            out.anomalous_correction[k] = mat::Zero(n,n);
    return out;
  }
  for (const auto &bands : sw.tE)
    for (double energy : bands)
      if (!(energy > 0. && std::isfinite(energy)))
        throw std::domain_error("Perturbative averages need positive mode energies. Check order and pinning.");
  const bool cubic = std::any_of(sw.tJ_PZ.begin(),sw.tJ_PZ.end(),[](const mat &j) {
    return (j.array() != complex{}).any();
  });
  vector<mat> normal, anomalous;
  if (cubic) {
    // Includes the static cubic tadpole evaluated with the leading <a>.
    normal = b.corrections(false);
    anomalous = b.corrections(true);
  } else {
    quartic_grid(sw).residual(b,normal,anomalous);
  }
  const Eigen::Map<const vec> one(b.one.data(),n);
  matd dn(n,sw.nk);
  mat dp(n,sw.nk);
  int invalid = 0;
#pragma omp parallel for num_threads(sw.num_threads) reduction(|:invalid) if(sw.num_threads > 1)
  for (int k = 0; k < sw.nk; ++k) {
    const mat c = connected_correction(b,k,cubic,normal[k],anomalous[k],normal[sw.ineg(k)]);
    invalid |= !c.allFinite();
    dn.col(k) = c.topLeftCorner(n,n).diagonal().real();
    dp.col(k) = c.topRightCorner(n,n).diagonal();
    if (matrices) {
      const int mk = sw.ineg(k);
      auto &d = out.normal_correction[k], &p = out.anomalous_correction[k];
      d = c.topLeftCorner(n,n).transpose();
      p = c.topRightCorner(n,n);
      if (k == 0) {
        d += sw.nk * one.conjugate() * one.transpose();
        p += sw.nk * one * one.transpose();
      }
      out.normal[k] = b.yy[mk].transpose() + d;
      out.anomalous[k] = b.yx[mk] + p;
    }
  }
  if (invalid) throw std::domain_error("Non-finite perturbative covariance.");
  for (int a = 0; a < n; ++a) {
    // |<S_perp>|^2/(2S) = |<a>|^2 cancels the disconnected density.
    const double connected = dn.row(a).mean();
    out.magnitude_correction[a] = -connected;
    out.magnitude[a] = sw.S - b.density[a] - connected;
    out.density_correction[a] = connected + std::norm(one[a]);
    out.pair_correction[a] = dp.row(a).mean() + one[a]*one[a];
    out.density[a] += out.density_correction[a];
    out.pair[a] += out.pair_correction[a];
  }
  return out;
}

vector<mat> spin_waves::Sigma_mp(int ik, vector<complex> ws) {
  return ws.empty() ? vector<mat>{} : bubbles::Batch(*this).mp(ik, ws);
}

vector<mat> bubbles::Batch::mp(int ik, const vector<complex> &ws) {
  return evaluate<Channel::Normal>(*this, ik, ws);
}

vector<mat> spin_waves::Sigma_mm(int ik, vector<complex> ws) {
  return ws.empty() ? vector<mat>{} : bubbles::Batch(*this).mm(ik, ws);
}

vector<mat> bubbles::Batch::mm(int ik, const vector<complex> &ws) {
  return evaluate<Channel::Anomalous>(*this, ik, ws);
}

// Irreducible insertion at Matsubara index zero. Keep both normal blocks
// for nonreciprocal models. The quartic diagnostic omits the cubic source.
mat bubbles::Batch::static_self_energy(int k, bool quartic_only) {
  const int n = sw.ns, mk = sw.ineg(k);
  const vector<complex> zero{complex{}};
  auto block = [&](int p, bool pair) -> mat {
    if (quartic_only) return correction(p, vector<complex>(n), pair);
    return (pair ? mm(p, zero) : mp(p, zero)).front();
  };
  mat sigma = mat::Zero(2*n, 2*n);
  const mat normal = block(k, false);
  sigma.topLeftCorner(n,n) = normal;
  sigma.bottomRightCorner(n,n) = (mk == k ? normal : block(mk, false)).transpose();
  if (!block_diagonal()) {
    const mat pair = block(k, true);
    sigma.topRightCorner(n,n) = pair;
    sigma.bottomLeftCorner(n,n) = pair.adjoint();
  }
  return sigma;
}

bubbles::Response bubbles::Batch::response(int k, const vector<double> &ws,
                                           double delta, const vector<double> *widths) {
  // Library callers can request a full response without a preceding shift.
  if (!ws.empty() && (!sw.no_decay || diagrams == diagram_set::longitudinal)) {
    prepare_sweep(k, ws.size(), delta);
    if (!sw.no_decay) prepare_static(k);
  }
  vector<complex> z;
  z.reserve(2 * ws.size());
  for (size_t i = 0; i < ws.size(); ++i)
    z.push_back(-I * ws[i] + (widths ? (*widths)[i] : delta));
  Response result;
  result.ll = evaluate<Channel::LL>(*this, k, z);
  if (mixed()) {
    for (size_t i = 0; i < ws.size(); ++i)
      z.push_back(-conj(z[i]));
    result.pm = evaluate<Channel::PM>(*this, k, z);
    result.pp = evaluate<Channel::PP>(*this, k, z);
  }
  return result;
}

// This step also runs on the host in a CUDA build.
mat bubbles::mori_poles(Batch &b, int k, const vector<complex> &z, vector<mat> &divided,
                        const mat *drive, mat *elastic) {
  auto &sw = b.sw;
  const int n = sw.ns, dim = 3*n, mk = sw.ineg(k);
  mat gram = mat::Zero(dim, dim), lost = gram;
  mat elastic_lost;
  if (elastic) *elastic = elastic_lost = gram;
  double max_energy = 0.;
  if (b.temperature > 0.)
    for (const auto &band : sw.tE)
      for (double e : band) max_energy = std::max(max_energy,e);
  const double zero_tol = 32*n*std::numeric_limits<double>::epsilon()*max_energy;
  divided.assign(z.size(), gram);
  if (b.diagrams == diagram_set::vacuum) return gram;
  vector<complex> ws;
  for (complex w : z) ws.push_back(-I*w);
  Poles poles(dim, 2 * size_t(sw.nk) * n * n);
  auto flush = [&] {
    if (!ws.empty() && poles.count)
      accumulate_cpu(poles, ws, divided, std::max(1,sw.num_threads));
    poles.count = 0;
  };

  vector<complex> l(n), r(n), force(dim);
  auto add = [&](auto branch) {
    constexpr int code = decltype(branch)::value;
    constexpr bool hq = code == 1, hp = code != 0;
    const signed_pair signs(code);
    each_pair<code>(sw,k,[&](int q,int p,int a,int c,double symmetry) {
      const double eq = sw.tE[q][a], ep = sw.tE[p][c];
      if (!(eq > 0. && ep > 0. && std::isfinite(eq+ep)))
        throw std::domain_error("Mori requires positive reference energies. Check the order and pinning.");
      const double energy = signs.energy(eq,ep);
      const bool degenerate = code == 2 && std::abs(energy) <= zero_tol;
      if (degenerate && !elastic) return;
      double scale = symmetry / sw.nk;
      if (b.temperature > 0.) {
        const double nq = b.occupation[size_t(q)*n+a], np = b.occupation[size_t(p)*n+c];
        // A conserved fluctuation has covariance, but no commutator pole.
        scale *= degenerate ? np*(1.+nq) :
            -signs.weight(energy,nq,np,b.temperature)/energy;
        if (scale == 0.) return;
      } else scale /= std::abs(energy);
      if (b.diagrams != diagram_set::longitudinal && b.diagrams != diagram_set::density) {
        amplitude<hq,hp>(sw,k,q,p,a,c,l);
        amplitude<!hq,!hp>(sw,mk,q,p,a,c,r);
      }
      for (int i=0;i<n;++i) {
        // Use real spin quadratures for the transverse rows. At k=-k
        // the two branches then have exactly opposite time parity for
        // the time derivative of the spin and the spin density.
        const complex x = (sw.S/std::sqrt(2.))*l[i], y = (sw.S/std::sqrt(2.))*conj(r[i]);
        force[i] = x-y;
        force[n+i] = -I*(x+y);
        const complex xq = hq ? conj(sw.tY[q](a,i)) : sw.tX[q](a,i);
        const complex yq = hq ? conj(sw.tX[q](a,i)) : sw.tY[q](a,i);
        const complex xp = hp ? conj(sw.tY[p](c,i)) : sw.tX[p](c,i);
        const complex yp = hp ? conj(sw.tX[p](c,i)) : sw.tY[p](c,i);
        force[2*n+i] = yq*xp + xq*yp;
      }
      // In the dynamic pass, remove the density overlap before forming
      // any outer products. Soft pairs can overwhelm the residual force.
      if (drive) {
        Eigen::Map<Eigen::VectorXcd> row(force.data(),dim);
        row.head(2*n).noalias() += (*drive)*row.tail(n);
      }
      const int j = poles.count;
      if (!degenerate) poles.energy[poles.count++] = energy;
      auto &sum = degenerate ? *elastic : gram;
      auto &error = degenerate ? elastic_lost : lost;
      for (int u=0;u<dim;++u) {
        const complex x = scale*force[u];
        for (int v=0;v<dim;++v) {
          const complex value = x*conj(force[v]);
          if (!degenerate && !ws.empty()) poles.residue[size_t(u*dim+v)*poles.capacity+j] = value;
          if (drive) continue;
          const complex y = value - error(u,v), next = sum(u,v) + y;
          error(u,v) = (next - sum(u,v)) - y;
          sum(u,v) = next;
        }
      }
      if (poles.count == poles.capacity) flush();
    },0,sw.nk);
  };
  add(std::integral_constant<int,0>{});
  add(std::integral_constant<int,1>{});
  if (b.temperature > 0.) add(std::integral_constant<int,2>{});
  flush();
  if (k==mk) {
    // Pair every +lambda with -lambda algebraically at self-inverse
    // momenta. F has one extra minus sign from the divided difference.
    for (int u=0;u<dim;++u) for (int v=0;v<dim;++v) {
      const bool mixed=(u<2*n)!=(v<2*n);
      if (mixed) gram(u,v).real(0.); else gram(u,v).imag(0.);
      if (elastic) {
        if (mixed) (*elastic)(u,v).real(0.); else (*elastic)(u,v).imag(0.);
      }
      for (size_t j=0;j<z.size();++j) if (z[j].real()==0.) {
        auto &x=divided[j](u,v);
        if (mixed) x.imag(0.); else x.real(0.);
      }
    }
  }
  return .5*(gram+gram.adjoint());
}
