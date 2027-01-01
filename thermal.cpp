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
  // Classical FDT contains just the T/x term. Integrate before
  // broadening so the connected zero-frequency weight is preserved.
  if (!sw.classical && bose_nodes.empty()) {
    for (const auto &bands : sw.tE)
      for (double energy : bands)
        bose_bandwidth = std::max(bose_bandwidth, 4. * energy);
  }
  auto ret = assemble(k, ws, delta, false);
  const auto zero = assemble(k, {0.}, 0., false);
  return thermal_project(ret, zero, ws, delta, mixed(), bose_bandwidth,
      [&](const vector<double> &widths) {
        return assemble(k, vector<double>(widths.size()), widths.front(), false, &widths);
      });
}

bubbles::Parts bubbles::Batch::thermal_project(
    const Parts &ret, const Parts &zero, const vector<double> &ws, double delta,
    bool mix, double bandwidth, const std::function<Parts(const vector<double> &)> &probe) {
  if (!sw.classical && (bose_nodes.empty() || bandwidth != bose_bandwidth)) {
    if (!(bandwidth > 0. && std::isfinite(bandwidth)))
      throw std::domain_error("Thermal projection requires a finite positive bandwidth.");
    bose_nodes = bose_quadrature(temperature, bandwidth);
    bose_bandwidth = bandwidth;
  }
  const auto probes = separate(bose_nodes, delta);
  auto weighted = ret;
  auto each = [&](auto update) {
    update(std::get<0>(ret), std::get<0>(weighted), std::get<0>(zero), 0);
    update(std::get<1>(ret), std::get<1>(weighted), std::get<1>(zero), 1);
    if (mix) update(std::get<2>(ret), std::get<2>(weighted), std::get<2>(zero), 2);
  };
  each([&](const auto &r, auto &dst, const auto &stat, int) {
    for (size_t i = 0; i < ws.size(); ++i) {
      const auto factor = temperature / complex(ws[i], delta);
      if (sw.classical) dst[i] = factor * (r[i] - stat[0]);
      else dst[i] = .5 * r[i] + factor * (r[i] - stat[0]);
    }
  });
  // Bound auxiliary storage independently of temperature.
  for (size_t start = 0; start < probes.size(); start += 64) {
    const size_t count = std::min(size_t(64), probes.size()-start);
    vector<double> widths(count);
    for (size_t j = 0; j < count; ++j)
      widths[j] = probes[start+j].first;
    const auto imag = probe(widths);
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

namespace {
// For every nonzero transition, theta(x) = 1/2 + integral_0^infty
// [1/(x-iv) + 1/(x+iv)] dv/(2 pi). Use the elliptic midpoint rule
// with dt = dv / sqrt((v^2+a^2)(v^2+b^2)) for a <= |x| <= b.
// The Landen substitution u=(v-ab/v)/2 maps the two halves to the
// same problem with the geometric and arithmetic means as endpoints.
// Once the endpoints coincide the inverse is just a tangent.
nodes projector(double a, double b, double delta) {
  if (!(a > 0. && b >= a && std::isfinite(b)))
    throw std::domain_error("Cannot separate the two frequency signs. Check order and pinning.");
  vector<double> means;
  double lo = a, hi = b;
  while (hi - lo > 1e-15 * hi) {
    const double g = std::sqrt(lo) * std::sqrt(hi);
    hi = .5 * lo + .5 * hi;
    lo = g;
    means.push_back(g);
  }

  // The error falls as exp(-pi^2 n/log(4b/a)). Avoid coincident
  // divided differences at z = i delta by changing the node count.
  const int count = int(std::ceil(3.5 * (std::log(4.) + std::log(b) - std::log(a))));
  for (int n = count; ; ++n) {
    nodes out;
    for (int j = 0; j < n; ++j) {
      double t = (j + .5) / n;
      unsigned int sides = 0;
      for (size_t level = 0; level < means.size(); ++level) {
        sides = 2 * sides + (t > .5);
        t = std::abs(2. * t - 1.);
      }
      double v = lo * std::tan(.5 * pi * t);
      for (auto it = means.rbegin(); it != means.rend(); ++it) {
        const double y = v + std::hypot(*it, v);
        v = sides & 1 ? y : *it * (*it / y);
        sides >>= 1;
      }
      if (std::abs(v - delta) < .01 * v && n < count + 8) break;
      const double w = (std::hypot(a,v) / lo) * std::hypot(b,v) / (4. * n);
      out.emplace_back(v, w);
    }
    if (int(out.size()) == n) return separate(out, delta);
  }
}

// At zero temperature the cubic self-energy is a Schur complement of
// positive pair energies D in H = [A V; V* D]. For a stable expansion
// 0 <= V D^-1 V* <= A. This bounds both ||H|| and ||H^-1||, hence
// both signs of the spectrum of eta H, including soft dressed poles.
nodes window_nodes(bubbles::Batch &batch, int k, double delta) {
  auto &sw = batch.sw;
  const int mk = sw.ineg(k), n = sw.ns;
  const auto plus = sw.two_magnon_edges(k);
  const auto minus = mk == k ? plus : sw.two_magnon_edges(mk);
  const double d = std::min(plus.first, minus.first);
  const double high = std::max(plus.second, minus.second);
  // Use the existing tree when possible. widths overrides delta in
  // the resolvent, so the following calculation is strictly static.
  const vector<double> zero{0.};
  const mat g = -batch.green(k, zero, delta, nullptr, &zero).front();
  if (!(d > 0.) || !g.allFinite() || g.llt().info() != Eigen::Success) {
    std::ostringstream msg;
    msg << "Window spectra need a stable dressed response at grid index ("
        << k / sw.l3 / sw.l2 << ", " << (k / sw.l3) % sw.l2 << ", " << k % sw.l3 << "). ";
    if (!(d > 0.)) {
      msg << "Minimum pair energy = " << d << ". ";
    } else if (g.allFinite()) {
      // Only pay for the static stiffness diagnostic on a rejected point.
      const mat stiffness = g.inverse();
      if (stiffness.allFinite()) {
        Eigen::SelfAdjointEigenSolver<mat> eig(stiffness, Eigen::EigenvaluesOnly);
        if (eig.info() == Eigen::Success)
          msg << "Minimum static stiffness = " << eig.eigenvalues()[0] << ". ";
      }
    } else {
      msg << "Nonfinite static Green function. ";
    }
    throw std::domain_error(msg.str() + "Check order and pinning.");
  }
  mat h = sw.tM[k] + sw.tdM[k];
  if (!batch.dressed) {
    h.topLeftCorner(n,n) += batch.base(k, false);
    h.bottomRightCorner(n,n) += batch.base(mk, false).transpose();
    h.topRightCorner(n,n) += batch.base(k, true);
    h.bottomLeftCorner(n,n) += batch.base(k, true).adjoint();
  }
  const double size = h.norm();
  const double low = d / (1. + (d + size) * g.norm());
  return projector(low, high + size, delta);
}

// Only the anti-Hermitian part of the weighted resolvent is observed.
// Pack the two Hermitian numerators C(iv)+C(iv)* and i[C(iv)-C(iv)*]
// in real columns. This makes all frequency sums real matrix products.
void pack_probe(matd &values, int j, const mat &c) {
  const int n = c.rows();
  for (int a = 0; a < n; ++a)
    for (int b = 0; b <= a; ++b) {
      const complex plus = c(a,b) + conj(c(b,a));
      const complex minus = I * (c(a,b) - conj(c(b,a)));
      values(a*n+b,2*j) = plus.real();
      values(a*n+b,2*j+1) = minus.real();
      if (a == b) continue;
      values(b*n+a,2*j) = plus.imag();
      values(b*n+a,2*j+1) = minus.imag();
    }
}

} // namespace

bubbles::window_rule bubbles::window_projector(double low, double high, double delta) {
  return projector(low, high, delta);
}

void bubbles::project_window(bubbles::Parts &real_axis, const bubbles::Parts &imag_axis,
                    const vector<double> &ws, double delta, const nodes &probes, int threads,
                    bool mixed) {
  vector<mat> *r[] = {&std::get<0>(real_axis), &std::get<1>(real_axis), &std::get<2>(real_axis)};
  const vector<mat> *c[] = {&std::get<0>(imag_axis), &std::get<1>(imag_axis), &std::get<2>(imag_axis)};
  const int n = r[0]->front().rows(), count = probes.size();
  const int channels = mixed ? 3 : 2;
  matd basis[3];
  for (int channel = 0; channel < channels; ++channel) {
    basis[channel].resize(n*n, 2*count);
    for (int j = 0; j < count; ++j)
      pack_probe(basis[channel], j, (*c[channel])[j]);
  }

  constexpr int tile = 64;
  const int nw = ws.size();
#pragma omp parallel for num_threads(threads) if (threads > 1 && nw > tile && !omp_in_parallel())
  for (int start = 0; start < nw; start += tile) {
    const int length = std::min(tile, nw-start);
    matd coefficients(2*count, length), correction(n*n, length);
    vec factor = vec::Constant(length, .5);
    for (int i = 0; i < length; ++i) {
      const complex z(ws[start+i], delta);
      for (int j = 0; j < count; ++j) {
        const auto [v,w] = probes[j];
        const complex scale = w / ((z - I*v)*(z + I*v));
        factor[i] += 2. * z * scale;
        coefficients(2*j,i) = (z*scale).imag();
        coefficients(2*j+1,i) = v*scale.imag();
      }
    }
    for (int channel = 0; channel < channels; ++channel) {
      correction.noalias() = basis[channel] * coefficients;
      for (int i = 0; i < length; ++i) {
        mat &x = (*r[channel])[start+i];
        for (int a = 0; a < n; ++a)
          for (int b = 0; b <= a; ++b) {
            const complex weight(correction(a*n+b,i), a == b ? 0. : correction(b*n+a,i));
            const complex result = (.5 * (conj(factor[i]*x(b,a)) - factor[i]*x(a,b))
                                    + I*weight) / pi;
            x(a,b) = result;
            x(b,a) = -conj(result);
          }
      }
    }
  }
  for (auto channel : r)
    for (const mat &x : *channel)
      if (!x.allFinite())
        throw std::runtime_error("Nonfinite window spectrum. Check stability and pinning.");
}

bubbles::Parts bubbles::Batch::window_parts(int k, const vector<double> &ws, double delta) {
  if (!(delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Window spectra require positive broadening.");
  auto ret = assemble(k, ws, delta, false);
  const auto probes = window_nodes(*this, k, delta);
  vector<double> widths;
  for (const auto &node : probes) widths.push_back(node.first);
  const auto imag = assemble(k, vector<double>(widths.size()), delta, false, &widths);
  project_window(ret, imag, ws, delta, probes, sw.num_threads, mixed());
  return ret;
}
