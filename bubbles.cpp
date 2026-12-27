#include "bubbles.hpp"
#include "thermal.hpp"
#ifndef SW_CUDA
#include "bubbles_cpu.hpp"
#endif
#include "solver_profile.hpp"
#include <stdexcept>

void bubbles::apply_bond_identities(spin_waves &sw, const string &mode) {
  if (mode == "full") return;
  if (mode != "auto" && mode != "number_conserving")
    throw std::invalid_argument("Use auto, full or number_conserving diagrams.");
  // Parallel spins have proportional circular vectors e+. For an isotropic
  // symmetric part, e+^T J e+ vanishes by nullity and antisymmetry. Form
  // that exact zero before the Fourier sum, even for tilted spin axes.
  for (int i = 0; i < sw.nt; ++i) {
    const auto &bond = sw.model.exchanges[i];
    const auto &j = bond.t;
    const auto &axis = sw.order[bond.site1];
    if (axis != sw.order[bond.site2] ||
        j(0,0) != j(1,1) || j(0,0) != j(2,2) ||
        j(0,1) != -j(1,0) || j(0,2) != -j(2,0) || j(1,2) != -j(2,1))
      continue;
    auto &local = sw.local_exchanges[i].t;
    local(iP,iP) = local(iM,iM) = 0.;
    const vec3 dm(j(1,2), j(2,0), j(0,1));
    if (dm.cross(axis) == vec3::Zero()) {
      local(iP,iZ) = local(iM,iZ) = 0.;
      local(iZ,iP) = local(iZ,iM) = 0.;
    }
  }
}

bubbles::diagram_set bubbles::select_diagrams(const spin_waves &sw, double tau,
                                             const string &mode) {
  if (mode == "full") return diagram_set::full;
  // Check the entire internal grid, including any dipolar limit and
  // counterterms. Never silently round a small physical matrix element away.
  bool cubic = false;
  for (int q = 0; q < sw.nk; ++q) {
    if ((sw.tJ_PP[q].array() != complex{}).any() ||
        (sw.tY[q].array() != complex{}).any() ||
        (sw.tdM[q].array() != complex{}).any()) {
      if (mode == "number_conserving")
        throw std::invalid_argument("Number-conserving diagrams require zero harmonic pairing, hole amplitudes and counterterms.");
      return diagram_set::full;
    }
    cubic = cubic || (sw.tJ_PZ[q].array() != complex{}).any();
  }
  if (tau == 0.) return cubic ? diagram_set::decay : diagram_set::vacuum;
  return cubic ? diagram_set::thermal : diagram_set::density;
}

const char *bubbles::diagram_name(diagram_set diagrams) {
  switch (diagrams) {
  case diagram_set::vacuum: return "harmonic";
  case diagram_set::decay: return "decay";
  case diagram_set::density: return "density";
  case diagram_set::thermal: return "decay_and_scattering";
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
    vector<complex> x(energy.size() * n), y(x.size()), j(x.size());
    for (int q = 0; q < sw.nk; ++q) {
      std::copy_n(sw.tE[q].data(), n, energy.data() + size_t(q) * n);
      // Eigen stores each matrix column-major.
      const size_t off = size_t(q) * n * n;
      std::copy_n(sw.tX[q].data(), n * n, x.data() + off);
      std::copy_n(sw.tY[q].data(), n * n, y.data() + off);
      std::copy_n(sw.tJ_PZ[q].data(), n * n, j.data() + off);
    }
    auto gpu = std::make_unique<Device>(n, sw.nk, sw.S, energy.data(), x.data(),
                                        y.data(), j.data(), temperature, occupation.data(), diagrams);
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

void bubbles::Batch::prepare_sweep(int k, size_t count, double delta) {
  if (diagrams == diagram_set::vacuum) return;
#ifdef SW_CUDA
  device(k).prepare_sweep(count, delta);
#else
  if (!sw.no_decay)
    cpu().prepare(k, count, delta);
#endif
}

bubbles::EqualTime::EqualTime(spin_waves &solver, double tau, diagram_set active)
    : sw(solver), temperature(tau), diagrams(active) {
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
        const double x = energy / tau;
        const double f = x > 40. ? std::exp(-x) : 1. / std::expm1(x);
        if (!std::isfinite(f))
          throw std::domain_error("Divergent thermal occupation.");
        occupation.push_back(f);
      }
  }
#pragma omp parallel for num_threads(                                          \
        sw.num_threads) if (sw.num_threads > 1 && !omp_in_parallel())
  for (int q = 0; q < sw.nk; ++q) {
    if (diagrams != diagram_set::full) {
      const int mq = sw.ineg(q);
      const Eigen::Map<const vecd> g(occupation.data() + size_t(mq)*sw.ns, sw.ns);
      yy[q].noalias() = sw.tX[mq].transpose() * g.asDiagonal() * sw.tX[mq].conjugate();
      yx[q] = mat::Zero(sw.ns, sw.ns);
      continue;
    }
    yy[q].noalias() = sw.tY[q].adjoint() * sw.tY[q];
    yx[q].noalias() = sw.tY[q].adjoint() * sw.tX[q];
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

vector<complex> bubbles::EqualTime::expectations() const {
  if (block_diagonal()) return vector<complex>(sw.ns);
  solver_profile::Timer profile;
  const int n = sw.ns;
  const mat Q = sw.tG0(0, 0.);
  vector<complex> result(n);
  auto terms = [&](int k, auto consume) {
    const int mk = sw.ineg(k);
    for (int b = 0; b < n; ++b)
      for (int m = 0; m < n; ++m)
        for (int v = 0; v < n; ++v) {
          if (b != m && b != v && m != v)
            continue; // All four cubic vertices vanish.
          const complex p = sw.tT(b, v, m, 0, k) * yy[mk](m, v) +
                            0.5 * conj(sw.tT(m, v, b, k, mk)) * yx[mk](m, v);
          const complex h = conj(sw.tT(b, m, v, 0, k)) * yy[mk](m, v) +
                            0.5 * sw.tT(m, v, b, mk, k) * conj(yx[mk](v, m));
          consume(b, p, h);
        }
  };
  // Compute products in parallel, then subtract them in their original
  // order for each site. A parallel reduction here changes sharp peaks.
  // There are 3*n-2 allowed (m,v) pairs for each b.
  const size_t per_k = 2 * size_t(n) * (3 * n - 2);
  const int threads = std::max(1, sw.num_threads);
  const int tile = std::min(size_t(sw.nk), (size_t(8) << 20) /
                                           sizeof(complex) / n / per_k);
  if (threads == 1 || omp_in_parallel() || tile < 4 * threads) {
    for (int k = 0; k < sw.nk; ++k)
      terms(k, [&](int b, complex p, complex h) {
        for (int a = 0; a < n; ++a) {
          result[a] -= Q(a, b) * p;
          result[a] -= Q(a, n + b) * h;
        }
      });
  } else {
    const size_t stride = tile * per_k;
    vector<complex> products(n * stride);
#pragma omp parallel num_threads(threads)
    {
      for (int start = 0; start < sw.nk; start += tile) {
        const int count = std::min(sw.nk - start, tile);
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i) {
          size_t pos = i * per_k;
          terms(start + i, [&](int b, complex p, complex h) {
            for (int a = 0; a < n; ++a) {
              products[a * stride + pos] = Q(a, b) * p;
              products[a * stride + pos + 1] = Q(a, n + b) * h;
            }
            pos += 2;
          });
        }
#pragma omp for schedule(static)
        for (int a = 0; a < n; ++a) {
          complex total = result[a];
          const auto *row = products.data() + a * stride;
          for (size_t j = 0; j < count * per_k; ++j)
            total -= row[j];
          result[a] = total;
        }
      }
    }
  }
  for (auto &x : result)
    x /= sw.nk;
  profile.split("setup.expectations");
  return result;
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

  void finish(spin_waves &sw, const vector<complex> &one) const {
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
            sw.tdM[k](a, b + (anomalous ? n : 0));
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
    if (eq.vacuum() || (eq.diagrams == bubbles::diagram_set::density && block.anomalous))
      block.result = mat::Zero(sw.ns, sw.ns);
    else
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
      part.finish(sw, one);
  }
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

bubbles::Batch::Batch(spin_waves &solver, double temperature, diagram_set active)
    : EqualTime(solver, temperature, active), one(expectations()), pair(sw.ns), density(sw.ns) {
  if (vacuum()) return;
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
#ifndef SW_CUDA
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

// L = A + B + C, omitting the common -sqrt(S). A is the XX contraction
// with conj(T), B and C the two XY contractions with T. The deltas in
// tT collapse each double site sum to a single sum. For the hole branch
// use (conj(Y),conj(X)) at the opposite momentum.
template <bool hq, bool hp>
void amplitude(spin_waves &sw, int k, int q, int p, int r, int s,
               vector<complex> &result) {
  const int mq = sw.ineg(q), mp = sw.ineg(p);
  const auto &Xq = sw.tX[q], &Yq = sw.tY[q], &Xp = sw.tX[p], &Yp = sw.tY[p];
  const auto &K = sw.tJ_PZ[k];
  const auto &Q = sw.tJ_PZ[hq ? mq : q], &mQ = sw.tJ_PZ[hq ? q : mq];
  const auto &P = sw.tJ_PZ[hp ? mp : p], &mP = sw.tJ_PZ[hp ? p : mp];
  for (int a = 0; a < sw.ns; ++a) {
    const complex xa = hq ? conj(Yq(r, a)) : Xq(r, a);
    const complex ua = hp ? conj(Yp(s, a)) : Xp(s, a);
    complex sum = 0;
    for (int m = 0; m < sw.ns; ++m) {
      const complex x = hq ? conj(Yq(r, m)) : Xq(r, m);
      const complex y = hq ? conj(Xq(r, m)) : Yq(r, m);
      const complex u = hp ? conj(Yp(s, m)) : Xp(s, m);
      const complex v = hp ? conj(Xp(s, m)) : Yp(s, m);
      sum += xa * (conj(P(m, a)) * u + mP(m, a) * v) +
             ua * (conj(Q(m, a)) * x + mQ(m, a) * y) +
             K(a, m) * (x * v + y * u);
    }
    result[a] = sum;
  }
}

#endif

template <Channel channel>
vector<mat> evaluate(bubbles::Batch &batch, int k, const vector<complex> &ws) {
  auto &sw = batch.sw;
  if (ws.empty())
    return {};
  const int n = sw.ns, mk = sw.ineg(k);
  mat base = mat::Zero(n, n);
  constexpr bool sigma =
      channel == Channel::Normal || channel == Channel::Anomalous;
  if constexpr (sigma)
    base = batch.base(k, channel == Channel::Anomalous);
  vector<mat> out(ws.size(), base);
  if (batch.diagrams == bubbles::diagram_set::vacuum ||
      (batch.diagrams == bubbles::diagram_set::density && channel != Channel::LL) ||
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

  // Equal signs have two interchangeable legs. For the difference
  // continuum enumerate the incoming/outgoing pair once with full weight.
  const bool is_static = batch.temperature > 0. &&
      std::all_of(ws.begin(), ws.end(), [](complex w) { return w == complex{}; });
  vector<complex> left(n), right(n);
  auto add = [&](auto branch) {
    constexpr int code = decltype(branch)::value;
    constexpr bool hq = code == 1, hp = code != 0;
    const bubbles::signed_pair signs(code);
    for (int q = 0; q < sw.nk; ++q) {
      const int total = hq ? mk : k;
      const int p = code == 2 ? sw.iadd(q, mk) : sw.iadd(total, sw.ineg(q));
      if (code != 2 && p < q)
        continue;
      const bool same = code != 2 && p == q;
      for (int r = 0; r < n; ++r)
        for (int s = same ? r : 0; s < n; ++s) {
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
                           batch.occupation[size_t(p)*n+s], batch.temperature, is_static);
          const double scale = weight * (channel == Channel::LL ? 1. : sw.S) /
                               sw.nk * ((same && r == s) ? 0.5 : 1.);
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
              poles.residue[(a * n + b) * poles.capacity + j] =
                  scale * left[a] * right[b];
          if (poles.count == poles.capacity)
            flush();
        }
    }
  };
  // Y=0 leaves an XX creation vertex in the normal self-energy only.
  // Every other surviving residue is a difference pole.
  if (batch.diagrams == bubbles::diagram_set::full || channel == Channel::Normal)
    add(std::integral_constant<int, 0>{});
  if (batch.diagrams == bubbles::diagram_set::full)
    add(std::integral_constant<int, 1>{});
  if (batch.temperature > 0.)
    add(std::integral_constant<int, 2>{});
  flush();
#endif
  return out;
}
} // namespace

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

bubbles::Response bubbles::Batch::response(int k, const vector<double> &ws,
                                           double delta, const vector<double> *widths) {
  // Library callers can request a full response without a preceding shift.
  if (!sw.no_decay && !ws.empty()) {
    prepare_sweep(k, ws.size(), delta);
    prepare_static(k);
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
