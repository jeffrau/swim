#include "raman_internal.hpp"

namespace swim {
using namespace raman_detail;

vector<double> raman_spectrum::total() const {
  return combine(one_magnon,magnon_pair,thermal_scattering);
}

vector<optical_matrix> raman_data::total() const {
  return combine(one_magnon,magnon_pair,thermal_scattering);
}

raman_spectrum raman_data::contract(const optical_vector &c) const {
  if (!c.allFinite()) throw std::invalid_argument("Nonfinite Raman coefficients.");
  auto scalar = [&](const optical_matrix &m) { return c.dot(m*c).real(); };
  auto spectrum = [&](const vector<optical_matrix> &channel) {
    vector<double> result(channel.size());
    std::transform(channel.begin(),channel.end(),result.begin(),scalar);
    return result;
  };
  return {energy,edges,spectrum(one_magnon),spectrum(magnon_pair),spectrum(thermal_scattering),
          mean.transpose()*c, scalar(zero_energy_weight),scalar(zeroth_moment),scalar(first_moment)};
}

raman_spectrum raman_data::project(const vec3c &incoming, const vec3c &outgoing) const {
  return contract(coefficients(incoming,outgoing));
}

raman_data solver::harmonic_raman(double lo, double hi, int bins, double delta) {
  auto r = energy_grid<raman_data>(lo,hi,bins,delta);
  auto &sw = raman_modes();
  const int n = sw.ns;
  const double tau = temperature(), vacuum = sw.classical ? 0. : 1.;
  auto occupations = [&](int k, vector<double> &out) {
    for (int i=0; i<n; ++i) {
      const double e = sw.tE[k][i];
      if (!(e>0.)) throw std::domain_error("Raman requires positive modes. Check order and pinning.");
      out[i] = tau ? bubbles::population(e,tau,sw.classical) : 0.;
    }
  };

  const probe light(sw);
  r.mean = light.constant;
  lines single(r,r.one_magnon,delta,sw.num_threads);
  lines pair(r,r.magnon_pair,delta,sw.num_threads);
  lines transfer(r,r.thermal_scattering,delta,sw.num_threads);
  mat uniform(2*n,n);
  uniform << sw.tX[0].transpose(),sw.tY[0].transpose();
  const mat ell = uniform.adjoint()*light.torque;
  vector<double> forward(n), reverse(n);
  occupations(0,forward);
  for (int a=0; a<n; ++a) {
    const double e = sw.tE[0][a], p = forward[a];
    const optical_vector l = ell.row(a).transpose();
    single.deposit(e,l,vacuum+p);
    single.deposit(-e,l.conjugate(),p);
  }
  single.flush();

  // Full ordered pair grid including k=-k. Thermal transfers already
  // contain both directions and have no 1/2. Mean subtraction removes
  // the disconnected piece, leaving degenerate connected fluctuations.
  std::array<mat,6> blocks;
  optical_vector mean = optical_vector::Zero();
  for (int k=0; k<sw.nk; ++k) {
    const int mk = sw.ineg(k);
    if (k) occupations(k,forward);
    occupations(mk,reverse);
    optical_vector normal_trace;
    light.transform(sw,k,mk,blocks,normal_trace);
    mean -= .5*vacuum*normal_trace;
    for (int i=0; i<n; ++i) {
      const double ei = sw.tE[k][i], ni = forward[i];
      for (int a=0; a<6; ++a)
        mean[a] += (ni+.5*vacuum)*blocks[a](i,i);
      for (int j=0; j<n; ++j) {
        const double ej = sw.tE[mk][j], nj = reverse[j];
        optical_vector p;
        for (int a=0; a<6; ++a) p[a] = blocks[a](i,n+j);
        pair.deposit(ei+ej,p,(vacuum+ni)*(vacuum+nj)/(2.*sw.nk));
        pair.deposit(-ei-ej,p.conjugate(),ni*nj/(2.*sw.nk));
        if (!tau) continue;
        const double el = sw.tE[k][j], nl = forward[j];
        optical_vector d;
        for (int a=0; a<6; ++a) d[a] = blocks[a](i,j);
        // Roundoff in repeated eigenvalues must not broaden a degenerate
        // block into a line. This threshold is independent of delta.
        const double eps = 32*std::numeric_limits<double>::epsilon()*max(ei,el);
        transfer.deposit(abs(ei-el)<=eps ? 0. : ei-el,d,(vacuum+ni)*nl/sw.nk);
      }
    }
  }
  pair.flush();
  transfer.flush();
  r.mean += mean.real()/double(sw.nk);
  if (!r.mean.allFinite() || !r.zeroth_moment.allFinite() || !r.first_moment.allFinite())
    throw std::runtime_error("Nonfinite Raman response. Check mode gaps and temperature.");
  return r;
}
} // namespace swim
