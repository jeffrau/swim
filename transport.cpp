#include <swim/solver.hpp>
#include "spin-waves.hpp"
#include <limits>
#include <numeric>
#include <stdexcept>

namespace swim {
namespace {
using axes = std::array<int, 2>;

struct selection {
  // group[i] is the output row within each k, or -1 for an unselected band.
  vector<int> group;
  int count;

  selection(const spin_waves &sw, const vector<int> &bands)
      : group(sw.ns, -1), count(bands.empty() ? sw.ns : 1) {
    if (sw.model.cell.dim < 2)
      throw std::invalid_argument("Curvature requires a two- or three-dimensional cell.");
    if (bands.empty()) std::iota(group.begin(), group.end(), 0);
    for (int i : bands) {
      if (i < 0 || i >= sw.ns || group[i] >= 0)
        throw std::invalid_argument("Supply distinct, zero-based band indices.");
      group[i] = 0;
    }
  }

  static double tolerance(const vector<double> &e) {
    return 128 * std::numeric_limits<double>::epsilon() * e.back();
  }

  void check(const vector<double> &e) const {
    for (size_t i = 1; i < e.size(); ++i)
      if (group[i] != group[i-1] && e[i] - e[i-1] <= tolerance(e))
        throw std::domain_error("Band selection splits a degeneracy. Include the touching bands together.");
  }
};

// Li_2(y) on [0,1/2]. Reflection confines both branches of c2 to this interval.
double dilog(double y) {
  double sum = 0., power = y;
  for (int i = 1; i <= 54; ++i) {
    const double next = sum + power / (i*i);
    if (next == sum) break;
    sum = next;
    power *= y;
  }
  return sum;
}

// c2[n_B(x)] = integral_x^infinity t^2 exp(t)/(exp(t)-1)^2 dt, x = E/(k_B T).
double c2(double x) {
  if (x == 0.) return pi*pi/3;
  if (x < std::log(2.))
    return pi*pi/3 + x * (x/std::expm1(x)) - 2*dilog(-std::expm1(-x));
  const double y = std::exp(-x);
  if (y == 0.) return 0.;
  return x*x*y/(1-y) - 2*x*std::log1p(-y) + 2*dilog(y);
}

// Work in the cell gauge of tX and tY. Differentiating in the physical
// position gauge and transforming back replaces R by R + r_j - r_i.
std::array<mat,3> velocities(spin_waves &sw, int k) {
  const int n = sw.ns, mk = sw.ineg(k);
  const auto &cell = sw.model.cell;
  mat modes(2*n,2*n);
  modes << sw.tX[k].transpose(), sw.tY[mk].adjoint(),
           sw.tY[k].transpose(), sw.tX[mk].adjoint();
  std::array<mat,3> v;
  for (auto &a : v) a = mat::Zero(2*n,2*n);
  // Only the component tangent to the layer contributes to a derivative.
  // For a tilted layer all three laboratory components can be nonzero.
  const bool tilted = cell.dim == 2 && (cell.a1.z()!=0. || cell.a2.z()!=0.);
  const int components = tilted ? 3 : cell.dim;
  const vec3 normal = cell.a1.cross(cell.a2).normalized();
  for (const auto &ex : sw.local_exchanges) {
    const int i = ex.site1, j = ex.site2;
    vec3 d = ex.index + cell.sites[j] - cell.sites[i];
    if (tilted) d -= normal * normal.dot(d);
    const complex phase = I * sw.S * std::polar(1., sw.tK[k].dot(ex.index));
    for (int a = 0; a < components; ++a) {
      const complex p = phase * d[a];
      v[a](i, j)     += p * ex.t(iP,iM);
      v[a](i, j+n)   += p * ex.t(iP,iP);
      v[a](i+n, j)   += p * ex.t(iM,iM);
      v[a](i+n, j+n) += p * ex.t(iM,iP);
    }
  }
  for (int a = 0; a < components; ++a)
    v[a] = modes.adjoint() * v[a] * modes;
  return v;
}

double hall_scale(const spin_waves &sw, double tau) {
  const auto &cell = sw.model.cell;
  const double measure = cell.dim == 2 ? cell.a1.cross(cell.a2).norm()
                                      : std::abs(cell.a1.dot(cell.a2.cross(cell.a3)));
  return -tau / (sw.nk * measure);
}

// Each positive-positive pair contributes opposite curvatures. Combine its
// weights first when taking a trace. The negative partners at -k have the
// opposite metric sign and must be retained even in a full positive trace.
matd velocity_field(spin_waves &sw, const selection &bands, bool hall, double tau) {
  if (sw.ew_dipolar)
    throw std::invalid_argument(sw.directional_dipoles()
        ? "The dipolar zone center has no unique velocity. Use the plaquette method with an explicit approach."
        : "Dipolar velocities are unavailable. Use the plaquette method.");
  const int n = sw.ns;
  const double scale = hall ? hall_scale(sw, tau) : 1.;
  matd out = matd::Zero(Eigen::Index(sw.nk)*bands.count, 3);
  for (const auto &e : sw.tE) bands.check(e);
  if (hall && tau == 0.) return out;

#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1 && !omp_in_parallel())
  for (int k = 0; k < sw.nk; ++k) {
    const auto &e = sw.tE[k], &minus = sw.tE[sw.ineg(k)];
    const auto v = velocities(sw, k);
    vector<double> weight(n, 1.);
    if (hall)
      for (int i = 0; i < n; ++i) weight[i] = c2(e[i]/tau);
    auto rows = out.middleRows(Eigen::Index(k)*bands.count, bands.count);
    for (int i = 0; i < n; ++i) {
      const int u = bands.group[i];
      for (int j = i+1; j < 2*n; ++j) {
        const int w = j < n ? bands.group[j] : -1;
        if (u == w && (u < 0 || !hall)) continue;
        const double gap = j < n ? e[i]-e[j] : e[i]+minus[j-n];
        if (j < n && std::abs(gap) <= selection::tolerance(e)) continue;
        const double factor = (j < n ? -2. : 2.) * scale / (gap*gap);
        for (int a = 0; a < 3; ++a) {
          const double value = factor * std::imag(v[(a+1)%3](i,j) * v[(a+2)%3](j,i));
          if (u == w) {
            rows(u,a) += (weight[i] - weight[j]) * value;
          } else {
            if (u >= 0) rows(u,a) += weight[i] * value;
            if (w >= 0) rows(w,a) -= weight[j] * value;
          }
        }
      }
    }
  }
  if (!out.allFinite()) throw std::runtime_error("Nonfinite curvature. Check the mode gaps.");
  return out;
}

// A link uses the physical step even across a reciprocal seam. The two
// Nambu components carry the same embedding phase in this convention.
struct mesh {
  const spin_waves &sw;
  grid lengths;
  std::array<vec3,3> step;
  std::array<vec,3> phase;

  explicit mesh(const spin_waves &s) : sw(s), lengths{s.l1,s.l2,s.l3},
      step{s.model.cell.b1/s.l1, s.model.cell.b2/s.l2, s.model.cell.b3/s.l3} {
    for (int a = 0; a < 3; ++a) {
      phase[a].resize(s.ns);
      for (int i = 0; i < s.ns; ++i)
        phase[a][i] = std::polar(1., -step[a].dot(s.model.cell.sites[i]));
    }
  }

  void check(axes plane, int slice) const {
    const auto [a,b] = plane;
    const int dim = sw.model.cell.dim;
    if (a < 0 || a >= dim || b < 0 || b >= dim || a == b ||
        lengths[a] < 2 || lengths[b] < 2 || slice < 0 || slice >= lengths[3-a-b])
      throw std::invalid_argument("Use distinct active axes with at least two points each and a valid slice.");
  }

  int index(grid p) const {
    return indr(p[0], p[1], p[2], sw.l1, sw.l2, sw.l3);
  }

  double link(int k, int l, int a, const vector<int> &bands) const {
    const auto &x = sw.tX, &y = sw.tY;
    const int d = int(bands.size());
    mat overlap(d,d);
    for (int r = 0; r < d; ++r)
      for (int c = 0; c < d; ++c) {
        const int i = bands[r], j = bands[c];
        overlap(r,c) = (phase[a].array() *
            (x[k].row(i).adjoint().array() * x[l].row(j).transpose().array()
           - y[k].row(i).adjoint().array() * y[l].row(j).transpose().array())).sum();
      }
    if (d == 1 && std::abs(overlap(0,0)) > 1.e-12) return std::arg(overlap(0,0));
    // Accumulate the phase of the determinant without multiplying its moduli.
    const auto lu = overlap.partialPivLu();
    double angle = lu.permutationP().determinant() < 0 ? pi : 0.;
    for (complex pivot : lu.matrixLU().diagonal()) {
      if (!(std::abs(pivot) > 1.e-12))
        throw std::domain_error("Singular band overlap. Refine the mesh or group touching bands.");
      angle += std::arg(pivot);
    }
    return angle;
  }

  // Return oriented flux, anchored at the lower corner of each plaquette.
  // A = i <u|eta grad u> fixes the minus sign of the forward link product.
  matd flux(axes plane, int slice, const vector<int> &bands) const {
    check(plane, slice);
    const auto [a,b] = plane;
    const selection chosen(sw, bands);
    const int m = lengths[a], n = lengths[b], count = chosen.count;
    matd u(Eigen::Index(m)*n, count), v(u.rows(), count), result(u.rows(), count);
    grid p{};
    p[3-a-b] = slice;
    vector<int> one(1);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        p[a] = i;
        p[b] = j;
        const int k = index(p);
        chosen.check(sw.tE[k]);
        grid pa = p, pb = p;
        ++pa[a];
        ++pb[b];
        for (int c = 0; c < count; ++c) {
          one[0] = c;
          const auto &group = bands.empty() ? one : bands;
          u(i*n+j,c) = link(k, index(pa), a, group);
          v(i*n+j,c) = link(k, index(pb), b, group);
        }
      }
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        for (int c = 0; c < count; ++c) {
          const int k = i*n+j;
          const double loop = u(k,c) + v(((i+1)%m)*n+j,c)
                            - u(i*n+(j+1)%n,c) - v(k,c);
          result(k,c) = -std::remainder(loop, 2*pi);
        }
    return result;
  }
};

matd plaquette_field(const spin_waves &sw, const vector<int> &bands, bool centered = false) {
  const selection chosen(sw, bands);
  const mesh g(sw);
  matd result = matd::Zero(Eigen::Index(sw.nk)*chosen.count, 3);
  // The three fluxes are projections on reciprocal parallelograms.
  // In 2D the single flux fixes the component along the layer normal.
  mat3 area = mat3::Identity();
  for (int c = sw.model.cell.dim == 2 ? 2 : 0; c < 3; ++c) {
    const int a = (c+1)%3, b = (c+2)%3;
    area.row(c) = g.step[a].cross(g.step[b]).transpose();
    grid p{};
    for (p[c] = 0; p[c] < g.lengths[c]; ++p[c]) {
      matd flux = g.flux({a,b}, p[c], bands);
      const int m = g.lengths[a], n = g.lengths[b];
      for (p[a] = 0; p[a] < m; ++p[a])
        for (p[b] = 0; p[b] < n; ++p[b]) {
          auto block = result.col(c).segment(Eigen::Index(g.index(p))*chosen.count, chosen.count);
          block = flux.row(p[a]*n+p[b]).transpose();
          if (centered) {
            // Share each oriented flux equally among its four Bose weights.
            const int i = sh(p[a]-1,m), j = sh(p[b]-1,n);
            block += (flux.row(i*n+p[b]) + flux.row(p[a]*n+j) + flux.row(i*n+j)).transpose();
            block *= .25;
          }
        }
    }
  }
  if (sw.model.cell.dim == 2)
    return result.col(2) * (area.row(2) / area.row(2).squaredNorm());
  return result * area.inverse().transpose();
}

matd plaquette_hall(const spin_waves &sw, const vector<int> &bands, double tau) {
  const selection chosen(sw, bands);
  matd out = matd::Zero(Eigen::Index(sw.nk)*chosen.count, 3);
  if (tau == 0.) return out;
  const double scale = hall_scale(sw, tau);
  // A determinant link gives the trace, losing the unequal energy weights.
  // Compute the selected single-band fluxes separately for this quadrature.
  for (int i = 0; i < sw.ns; ++i) {
    const int group = chosen.group[i];
    if (group < 0) continue;
    const matd omega = plaquette_field(sw, {i}, true);
    for (int k = 0; k < sw.nk; ++k)
      out.row(Eigen::Index(k)*chosen.count+group) += scale * c2(sw.tE[k][i]/tau) * omega.row(k);
  }
  return out;
}
} // namespace

matd solver::berry_curvature(const vector<int> &bands, curvature_method method) {
  auto &sw = transport_modes();
  if (method == curvature_method::plaquette) return plaquette_field(sw, bands);
  return velocity_field(sw, selection(sw, bands), false, 0.);
}

double solver::chern_number(const vector<int> &bands, axes plane, int slice) {
  if (bands.empty()) throw std::invalid_argument("Select a band or a group of bands.");
  return mesh(transport_modes()).flux(plane, slice, bands).sum() / (2*pi);
}

matd solver::thermal_hall_spectrum(const vector<int> &bands, curvature_method method) {
  auto &sw = transport_modes();
  if (sw.classical)
    throw std::invalid_argument("Thermal Hall conductivity currently requires quantum statistics.");
  if (method == curvature_method::plaquette) return plaquette_hall(sw, bands, temperature());
  return velocity_field(sw, selection(sw, bands), true, temperature());
}

vec3 solver::thermal_hall(curvature_method method) {
  vector<int> all(sites().size());
  std::iota(all.begin(), all.end(), 0);
  return thermal_hall_spectrum(all, method).colwise().sum().transpose();
}
} // namespace swim
