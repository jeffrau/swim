#include "free_energy.hpp"
#include "bubbles.hpp"
#include "thermal.hpp"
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
void quartic_blocks(const Batch &b, quartic_grid &grid,
                    vector<mat> &normal, vector<mat> &anomalous) {
  auto &sw = b.sw;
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
}

bool cubic_terms(const Batch &b) {
  const auto &sw = b.sw;
  return std::any_of(sw.tJ_PZ.begin(),sw.tJ_PZ.end(),[](const mat &j) {
    return (j.array() != complex{}).any();
  }) && (b.temperature > 0. || std::any_of(sw.tY.begin(),sw.tY.end(),
        [](const mat &y) { return (y.array() != complex{}).any(); }));
}

void require_positive_modes(const spin_waves &sw) {
  for (const auto &bands : sw.tE)
    for (double e : bands)
      if (!(e > 0. && std::isfinite(e)))
        throw std::domain_error("Interacting free energy requires positive modes. Check order and pinning.");
}

vec displacement(const Batch &b) {
  const Eigen::Map<const vec> one(b.one.data(),b.sw.ns);
  vec v(2*b.sw.ns);
  v << one, one.conjugate();
  return v;
}

// Each transverse leg couples to a density on site a. Transform that
// leg once instead of performing the exchange contraction per triplet.
template<class T> T three_magnon_energy(const Batch &b) {
  auto &sw = b.sw;
  const int n = sw.ns;
  const size_t count = size_t(sw.nk)*n;
  vector<free_sum::mode<T>> modes(count);
  vector<free_sum::leg> legs(count*n);
  auto pack = [](complex z) { return free_sum::scalar{z.real(),z.imag()}; };
#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (int k=0; k<sw.nk; ++k) {
    const int mk = sw.ineg(k);
    for (int r=0; r<n; ++r) {
      const size_t i = size_t(k)*n+r;
      const double e = sw.tE[k][r], f = b.temperature > 0. ? b.occupation[i] : 0.;
      if constexpr (std::is_same_v<T,double>) {
        modes[i] = {e,f};
      } else {
        const double x = e/b.temperature;
        modes[i] = {e,{f,population_derivative(x,f,1),population_derivative(x,f,2)}};
      }
      for (int a=0; a<n; ++a) {
        complex u = 0.;
        for (int m=0; m<n; ++m)
          u += conj(sw.tJ_PZ[k](m,a))*sw.tX[k](r,m) + sw.tJ_PZ[mk](m,a)*sw.tY[k](r,m);
        legs[i*n+a] = {pack(sw.tX[k](r,a)),pack(sw.tY[k](r,a)),pack(u)};
      }
    }
  }
  const free_sum::tables<T> data{n, sw.l1,sw.l2,sw.l3, b.temperature, sw.classical,
                              modes.data(),legs.data()};
#ifdef SW_CUDA
  const T total = free_sum::cuda_sum(data,count);
#else
  vector<free_sum::accumulator<T>> rows(count);
#pragma omp parallel for schedule(dynamic) num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (size_t i=0; i<count; ++i) {
    free_sum::accumulator<T> row;
    for (size_t j=0; j<=i; ++j) row.add(data.pair(i,j));
    rows[i] = row;
  }
  free_sum::accumulator<T> sum;
  for (const auto &row : rows) sum.merge(row);
  if constexpr (std::is_same_v<T,double>) return double(-sw.S*sum.sum/sw.nk/sw.nk);
  const T total = sum.value();
#endif
  return -sw.S*total/sw.nk/sw.nk;
}
} // namespace

void free_energy_correction(const Batch &b, swim::interacting_energy_terms &out) {
  auto &sw = b.sw;
  require_positive_modes(sw);
  if (b.vacuum()) return;
  {
    vector<mat> normal, anomalous;
    quartic_grid grid(sw);
    quartic_blocks(b,grid,normal,anomalous);
    out.quartic = gaussian_counterterm(b,normal,anomalous);
  }
  // Completing the square includes the single-ion commutator.
  const vec v = displacement(b);
  out.tadpole = -.5*v.dot((sw.tM[0]+sw.tdM[0])*v).real();
  if (cubic_terms(b)) out.three_magnon = three_magnon_energy<double>(b);
  if (!std::isfinite(out.total()))
    throw std::domain_error("Nonfinite interacting free energy. Check order and pinning.");
}

void thermal_correction(const Batch &b, swim::thermodynamic_data &out) {
  auto &sw = b.sw;
  const double tau = b.temperature;
  if (sw.classical || !tau) {
    // At fixed bare modes every classical interaction diagram scales as
    // tau^2. For a positive quantum spectrum all derivatives vanish at T=0.
    swim::interacting_energy_terms f{};
    free_energy_correction(b,f);
    auto values = [tau](double v) -> swim::thermal_values {
      if (!tau) return {v,v,0.,0.};
      return {v,-v,-2.*v/tau,-2.*v/tau};
    };
    out.quartic = values(f.quartic);
    out.tadpole = values(f.tadpole);
    out.three_magnon = values(f.three_magnon);
    return;
  }

  require_positive_modes(sw);
  using free_sum::jet;
  auto values = [tau](jet v) -> swim::thermal_values {
    return {v.f,v.f-v.d,-v.d/tau,-v.dd/tau};
  };
  const bool cubic = cubic_terms(b);
  {
    quartic_grid grid(sw);
    vector<mat> normal, anomalous;
    quartic_blocks(b,grid,normal,anomalous);
    jet phi{gaussian_counterterm(b,normal,anomalous),0.,0.};
    const vec v = displacement(b), mv = sw.tM[0]*v;
    jet tad{-.5*v.dot(mv).real(),0.,0.};

    // With G_r = tau^r d^rG/dtau^r and Y = C + Sigma[G], the two
    // derivatives of <H4> are Y:G_1 and Y:G_2 + Sigma[G_1]:G_1.
    // The derivative batches have no constant contacts. Thus contracting
    // with gaussian_counterterm on this bare grid gives half the pairing.
    // Process G_2 first so only one extra covariance grid is ever live.
    {
      const Batch second(sw,tau,b.diagrams,cubic,2);
      phi.dd = 2.*gaussian_counterterm(second,normal,anomalous);
      if (cubic) tad.dd = -displacement(second).dot(mv).real();
    }
    const Batch first(sw,tau,b.diagrams,cubic,1);
    phi.d = 2.*gaussian_counterterm(first,normal,anomalous);
    quartic_blocks(first,grid,normal,anomalous);
    phi.dd += 2.*gaussian_counterterm(first,normal,anomalous);
    if (cubic) {
      const vec dv = displacement(first);
      tad.d = -dv.dot(mv).real();
      tad.dd -= dv.dot(sw.tM[0]*dv).real();
    }
    out.quartic = values(phi);
    out.tadpole = values(tad);
  }
  if (cubic) out.three_magnon = values(three_magnon_energy<jet>(b));
}
} // namespace bubbles
