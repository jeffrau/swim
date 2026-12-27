#include "bubbles.hpp"
#include <stdexcept>

namespace {
using nodes = vector<pair<double, double>>;

// Approximate 1/(1-exp(-x/tau)) by
// 1/2 + tau/x + sum_j a_j [1/(x-i v_j) + 1/(x+i v_j)].
// The continued fraction of coth gives a symmetric tridiagonal matrix.
// Its positive eigenvalues and first-row weights determine the pole pairs.
nodes bose_quadrature(double tau, double bandwidth) {
  nodes result;
  const double range = bandwidth / tau;
  if (range <= 2048.) {
    // Truncate at an even depth. At fixed x the lower convergents increase
    // to coth. Check the positive endpoint before accepting this expansion.
    for (int n = 12; n <= 384; n *= 2) {
      vecd off(n - 1);
      for (int j = 0; j < n - 1; ++j)
        off[j] = .5 / std::sqrt((2.*j+3.) * (2.*j+5.));
      Eigen::SelfAdjointEigenSolver<matd> eig;
      eig.computeFromTridiagonal(vecd::Zero(n), off);
      if (eig.info() != Eigen::Success) break;
      result.clear();
      double value = .5 + 1. / range;
      for (int j = n-1; j >= n/2; --j) {
        const double x = 1. / eig.eigenvalues()[j];
        const double a = x * eig.eigenvectors()(0,j);
        const double w = a * a / 12.;
        value += 2. * w * range / (range * range + x * x);
        result.emplace_back(x * tau, w * tau);
      }
      if (std::abs(value * -std::expm1(-range) - 1.) < 2e-13)
        return result;
    }
  }

  // Cold limit. Compress the positive Matsubara integers [m,2m) using
  // Gaussian quadrature for the uniform discrete measure on that block.
  // For the final half-infinite block use midpoint integration, mapping
  // [m-1/2,infinity) to (0,1]. Its relative tail error is O(m^-2).
  result.clear();
  constexpr int order = 12;
  const double step = 2. * pi * tau;
  for (int i = 1; i < 16; ++i)
    result.emplace_back(i * step, tau);
  for (double m = 16.; ; m *= 2.) {
    if (!std::isfinite(m))
      throw std::domain_error("Temperature is outside the representable range.");
    const bool tail = m >= 16777216. && m * step >= 2. * bandwidth;
    vecd off(order-1);
    for (int j = 1; j < order; ++j)
      off[j-1] = .5 * j * std::sqrt((tail ? 1. : 1. - j*j/(m*m)) / (4.*j*j - 1.));
    Eigen::SelfAdjointEigenSolver<matd> eig;
    eig.computeFromTridiagonal(vecd::Constant(order, .5), off);
    if (eig.info() != Eigen::Success)
      throw std::runtime_error("Could not construct thermal quadrature.");
    for (int j = 0; j < order; ++j) {
      const double x = eig.eigenvalues()[j], v = eig.eigenvectors()(0,j);
      const double freq = tail ? (m-.5)/x : m*(1.+x)-.5;
      const double mass = tail ? (m-.5)/(x*x) : m;
      result.emplace_back(step*freq, tau*mass*v*v);
    }
    if (tail) break;
  }
  return result;
}

// A coincident imaginary-axis probe gives a removable divided difference.
// Interpolate the smooth probe contribution at four nearby frequencies.
nodes separate(const nodes &input, double delta) {
  nodes out;
  constexpr double h = 0.0004;
  for (auto [v, w] : input) {
    if (std::abs(delta - v) > h * v / 2.) {
      out.emplace_back(v, w);
      continue;
    }
    for (int j : {-2,-1,1,2})
      out.emplace_back(v*(1. + h*j), w*(std::abs(j) == 1 ? 2./3. : -1./6.));
  }
  return out;
}
} // namespace

// For C(z) = integral rho(x)/(z-x), each thermal pole at u contributes
// [C(z)-C(u)]/(z-u). This applies detailed balance to the spectral measure
// BEFORE resolution, including the connected static term from C(0).
bubbles::Parts bubbles::Batch::thermal_parts(int k, const vector<double> &ws,
                                             double delta) {
  if (!(delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Thermal spectra require positive broadening.");
  if (bose_nodes.empty()) {
    double maximum = 0.;
    for (const auto &bands : sw.tE)
      for (double energy : bands)
        maximum = std::max(maximum, energy);
    bose_nodes = bose_quadrature(temperature, 4. * maximum);
  }
  const auto probes = separate(bose_nodes, delta);
  auto ret = assemble(k, ws, delta, false);
  const auto zero = assemble(k, {0.}, 0., false);
  auto weighted = ret;
  auto each = [&](auto update) {
    update(std::get<0>(ret), std::get<0>(weighted), std::get<0>(zero), 0);
    update(std::get<1>(ret), std::get<1>(weighted), std::get<1>(zero), 1);
    update(std::get<2>(ret), std::get<2>(weighted), std::get<2>(zero), 2);
  };
  each([&](const auto &r, auto &dst, const auto &stat, int) {
    for (size_t i = 0; i < ws.size(); ++i)
      dst[i] = .5 * r[i] + (temperature / complex(ws[i], delta)) * (r[i] - stat[0]);
  });
  // Bound auxiliary storage independently of temperature.
  for (size_t start = 0; start < probes.size(); start += 64) {
    const size_t count = std::min(size_t(64), probes.size()-start);
    vector<double> widths(count);
    for (size_t j = 0; j < count; ++j)
      widths[j] = probes[start+j].first;
    const auto imag = assemble(k, vector<double>(count), widths.front(), false, &widths);
    const vector<mat> *blocks[] = {&std::get<0>(imag), &std::get<1>(imag), &std::get<2>(imag)};
    each([&](const auto &r, auto &dst, const auto &, int channel) {
      const auto &c = *blocks[channel];
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1 && !omp_in_parallel())
      for (int i = 0; i < int(ws.size()); ++i) {
        const complex z(ws[i],delta);
        for (size_t j = 0; j < count; ++j) {
          const auto [v,w] = probes[start+j];
          // Combine conjugate poles before summing for distant nodes.
          const complex u(0.,v), scale = w / ((z-u)*(z+u));
          dst[i] += scale * (z * (2. * r[i] - c[j] - c[j].adjoint())
                            - u * (c[j] - c[j].adjoint()));
        }
      }
    });
  }
  each([&](const auto &, auto &dst, const auto &, int) {
    for (mat &x : dst) {
      x = ((x.adjoint() - x) / (2.*pi)).eval();
      if (!x.allFinite())
        throw std::runtime_error("Nonfinite thermal response. Check stability and pinning.");
    }
  });
  return weighted;
}
