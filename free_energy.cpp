#include "free_energy.hpp"
#include "bubbles.hpp"
#include <swim/solver.hpp>

namespace bubbles {
// For the trial shift X = tdM and residual R = C + Sigma_4 - X, the
// difference <H4 - H_X>/N is (R - X + C):G/2. Only the Wick part
// Sigma_4 is counted twice. The fixed single-ion contact C enters once.
// X=0 gives the strict first-order expectation on the bare grid.
double gaussian_counterterm(const Batch &b, const vector<mat> &normal,
                            const vector<mat> &anomalous) {
  auto &sw = b.sw;
  long double sum = 0.;
  for (int k=0; k<sw.nk; ++k) {
    const int mk = sw.ineg(k);
    const auto &x = sw.tdM[k];
    for (int a=0; a<sw.ns; ++a)
      for (int j=0; j<sw.ns; ++j) {
        complex u = normal[k](a,j) - x(a,j);
        complex v = anomalous[k](a,j) - x(a,sw.ns+j);
        if (a == j && b.ion.normal.size()) {
          u += b.ion.normal[a];
          v += b.ion.pairing[a];
        }
        sum += (u*b.yy[mk](j,a)).real();
        sum += (v*conj(b.yx[mk](a,j))).real();
      }
  }
  return double(sum/(2.L*sw.nk));
}

namespace {
double quartic_energy(const Batch &b) {
  auto &sw = b.sw;
  vector<mat> normal, anomalous;
  quartic_grid grid(sw);
  if (grid.uses_bonds() || grid.uses_fft()) {
    grid.residual(b, normal, anomalous);
  } else {
    // Noninteger translations have no finite-bond shortcut. Exclude the
    // displacement from the direct self-energy as well.
    const vector<complex> zero(sw.ns);
    normal.resize(sw.nk);
    anomalous.resize(sw.nk);
#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1)
    for (int k=0; k<sw.nk; ++k) {
      normal[k] = b.correction(k, zero, false);
      anomalous[k] = b.correction(k, zero, true);
    }
  }
  return gaussian_counterterm(b,normal,anomalous);
}

// Each transverse leg couples to a density on site a. Transform that
// leg once instead of performing the exchange contraction per triplet.
double three_magnon_energy(const Batch &b) {
  auto &sw = b.sw;
  const int n = sw.ns;
  const size_t count = size_t(sw.nk)*n;
  vector<free_sum::mode> modes(count);
  vector<free_sum::leg> legs(count*n);
  auto pack = [](complex z) { return free_sum::scalar{z.real(),z.imag()}; };
#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (int k=0; k<sw.nk; ++k) {
    const int mk = sw.ineg(k);
    for (int r=0; r<n; ++r) {
      const size_t i = size_t(k)*n+r;
      modes[i] = {sw.tE[k][r], b.temperature > 0. ? b.occupation[i] : 0.};
      for (int a=0; a<n; ++a) {
        complex u = 0.;
        for (int m=0; m<n; ++m)
          u += conj(sw.tJ_PZ[k](m,a))*sw.tX[k](r,m) + sw.tJ_PZ[mk](m,a)*sw.tY[k](r,m);
        legs[i*n+a] = {pack(sw.tX[k](r,a)),pack(sw.tY[k](r,a)),pack(u)};
      }
    }
  }
  const free_sum::tables data{n, sw.l1,sw.l2,sw.l3, b.temperature, sw.classical,
                              modes.data(),legs.data()};
#ifdef SW_CUDA
  const double total = free_sum::cuda_sum(data,count);
#else
  vector<long double> rows(count);
#pragma omp parallel for schedule(dynamic) num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (size_t i=0; i<count; ++i) {
    long double row = 0.;
    for (size_t j=0; j<=i; ++j) row += data.pair(i,j);
    rows[i] = row;
  }
  long double total = 0.;
  for (auto row : rows) total += row;
#endif
  return -sw.S*total/sw.nk/sw.nk;
}
} // namespace

void free_energy_correction(const Batch &b, swim::interacting_energy_terms &out) {
  auto &sw = b.sw;
  for (const auto &bands : sw.tE)
    for (double e : bands)
      if (!(e > 0. && std::isfinite(e)))
        throw std::domain_error("Interacting free energy requires positive modes. Check order and pinning.");
  if (b.vacuum()) return;
  out.quartic = quartic_energy(b);
  // The thermally Wick-ordered H3 leaves a linear source, including
  // the single-ion commutator. Completing the square lowers the energy.
  const Eigen::Map<const vec> one(b.one.data(),sw.ns);
  vec displacement(2*sw.ns);
  displacement << one, one.conjugate();
  out.tadpole = -.5*displacement.dot(sw.tM[0]*displacement).real();
  const bool cubic = std::any_of(sw.tJ_PZ.begin(),sw.tJ_PZ.end(),[](const mat &j) {
    return (j.array() != complex{}).any();
  });
  if (cubic && (b.temperature > 0. || std::any_of(sw.tY.begin(),sw.tY.end(),
        [](const mat &y) { return (y.array() != complex{}).any(); })))
    out.three_magnon = three_magnon_energy(b);
  if (!std::isfinite(out.total()))
    throw std::domain_error("Nonfinite interacting free energy. Check order and pinning.");
}
} // namespace bubbles
