#include "bubbles.hpp"
#include <limits>
#include <swim/solver.hpp>

// The basis is (e_minus, e_plus, z), with all sites of each component
// contiguous. C(k) = <X_k X_k^dagger> has the annihilator on the left.
namespace {
using bubbles::Batch;

mat harmonic(const Batch &b, int k) {
  const int n = b.sw.ns, mk = b.sw.ineg(k);
  mat c = mat::Zero(2 * n, 2 * n);
  if (!b.vacuum())
    c << b.yy[mk], b.yx[mk], b.yx[mk].adjoint(), b.yy[k].transpose();
  if (!b.sw.classical)
    c.topLeftCorner(n, n).diagonal().array() += 1.;
  return c;
}

// Wick-contract the connected density operators at equal time. Both
// factors are ordered, including the unit commutator on the second leg.
mat longitudinal(const Batch &b, int k) {
  auto &sw = b.sw;
  const int n = sw.ns;
  mat ll = mat::Zero(n, n);
  for (int q = 0; q < sw.nk; ++q) {
    const int a = sw.ineg(q), p = sw.ineg(sw.iadd(k, q));
    ll.array() += b.yy[a].transpose().array() * b.yy[p].array() +
                  b.yx[a].conjugate().array() * b.yx[p].array();
    if (!sw.classical)
      ll.diagonal() += b.yy[a].diagonal();
  }
  return ll / double(sw.nk);
}

struct contraction {
  mat tt, ll, tl; // just the order-one pieces, tl is only the upper block
  vecd dn;        // connected density correction
};

// The same local vertices multiply the bare external line for every sum rule.
void external_legs(const Batch &b, const mat &c, mat &tt, mat &tl) {
  const auto &sw = b.sw;
  const int n = sw.ns;
  // Wick contract the normal-ordered HP cubic on ONE external leg at a
  // time. The displaced longitudinal operator contains -alpha a^dagger
  // - conj(alpha) a in addition to the irreducible density vertex.
  mat vertex = mat::Zero(2 * n, 2 * n);
  for (int i = 0; i < n; ++i) {
    vertex(i, i) = vertex(i + n, i + n) = -.5 * b.density[i];
    vertex(i, i + n) = -.25 * b.pair[i];
    vertex(i + n, i) = conj(vertex(i, i + n));
    const complex tad = -std::sqrt(sw.S) * b.one[i];
    tl.col(i) += tad * c.col(i) + conj(tad) * c.col(i + n);
  }
  tt += vertex * c + c * vertex.adjoint();
}

contraction correction(const Batch &b, int k, bool cubic, const mat &c, const mat &normal,
                       const mat &pairing, const mat &reverse) {
  auto &sw = b.sw;
  const int n = sw.ns;
  contraction out{mat::Zero(2 * n, 2 * n), longitudinal(b, k), mat::Zero(2 * n, n), vecd::Zero(n)};
  if (!b.dressed) {
    const mat dg = bubbles::connected_correction(b, k, cubic, normal, pairing, reverse, &out.tl);
    out.dn = dg.diagonal().head(n).real();
    out.tt = sw.S * dg;
  }

  external_legs(b, c, out.tt, out.tl);
  return out;
}

// z cross the equilibrium torque, in circular coordinates. D is the
// covariance between a site spin and its exchange field. For an on-site
// coupling the torque contains the symmetrized product. Averaging the
// particle and hole equations below takes its real Cartesian part.
vec torque(spin_waves &sw, int k, const mat &c) {
  const int n = sw.ns, mk = sw.ineg(k);
  mat j(3 * n, 3 * n);
  j << sw.tJ_PM[k], sw.tJ_PP[k], sw.tJ_PZ[k], sw.tJ_PP[mk].conjugate(), sw.tJ_PM[mk].conjugate(),
      sw.tJ_PZ[mk].conjugate(), sw.tJ_PZ[k].adjoint(), sw.tJ_PZ[mk].transpose(), sw.tJ_ZZ[k];
  const mat d = c * j.adjoint();
  vec rhs(2 * n);
  for (int a = 0; a < n; ++a)
    for (int i : {a, a + n})
      rhs[i] = d(i, a + 2 * n) - conj(d(a + 2 * n, i));
  return rhs;
}

bool cubic_response(const Batch &b, bool linear) {
  return !linear && !b.dressed && !b.vacuum() &&
         std::any_of(b.sw.tJ_PZ.begin(), b.sw.tJ_PZ.end(),
                     [](const mat &j) { return (j.array() != complex{}).any(); });
}

// Each column belongs to exactly one outer momentum. Keep the original
// inner sum intact. The first n reals are density, followed by 2*n complex
// torques, interleaved real/imaginary, in the solver's circular basis.
matd bragg_columns(const Batch &b, bool cubic, int first, int count, const contraction *zero) {
  auto &sw = b.sw;
  const int n = sw.ns;
  if (first < 0 || count <= 0 || first > sw.nk - count)
    throw std::out_of_range("Invalid Bragg momentum block.");
  const Eigen::Index width = cubic ? 5 : 1;
  if (n > std::numeric_limits<Eigen::Index>::max() / width / count ||
      size_t(n) > std::numeric_limits<size_t>::max() / sizeof(double) / width / count)
    throw std::length_error("Bragg table exceeds the addressable size.");
  matd columns(width*n, count);
  // The non-cubic path is only used as a single full-grid call. Keep
  // the finite-support or FFT quartic contraction outside the k loop.
  vector<mat> normal, anomalous;
  if (!cubic)
    bubbles::quartic_grid(sw).residual(b, normal, anomalous);
#pragma omp parallel for num_threads(sw.num_threads) if (sw.num_threads > 1)
  for (int j = 0; j < count; ++j) {
    const int k = first + j;
    if (!cubic) {
      const mat dg =
          bubbles::connected_correction(b, k, false, normal[k], anomalous[k], normal[sw.ineg(k)]);
      columns.col(j) = dg.diagonal().head(n).real();
      continue;
    }
    const int mk = sw.ineg(k);
    const auto part =
        k == 0 && zero ? *zero
                       : correction(b, k, true, harmonic(b, k), b.correction(k, b.one, false),
                                    b.correction(k, b.one, true), b.correction(mk, b.one, false));
    columns.col(j).head(n) = part.dn;
    mat sub(3 * n, 3 * n);
    sub << part.tt, part.tl, part.tl.adjoint(), part.ll;
    const vec source = torque(sw, k, sub);
    for (int i = 0; i < 2*n; ++i) {
      columns(n+2*i, j) = source[i].real();
      columns(n+2*i+1, j) = source[i].imag();
    }
  }
  return columns;
}

// Expand <S> = S z + u + v. The Bragg dyad through S^0 needs both the
// longitudinal and transverse components of v (order 1/S). Determine the
// latter from <S x (J S - h)> = 0 instead of assuming an unrenormalized
// direction. The only unknown multiplies the classical uniform Hessian.
mat bragg_tensor(const Batch &b, bool linear, bool cubic,
                 const Eigen::Ref<const matd> &columns) {
  auto &sw = b.sw;
  const int n = sw.ns;
  vec classical = vec::Zero(3 * n), u = classical, v = classical;
  classical.tail(n).setConstant(sw.S);
  for (int a = 0; a < n; ++a) {
    u[a] = std::sqrt(sw.S) * b.one[a];
    u[a + n] = conj(u[a]);
    u[a + 2 * n] = -b.density[a];
  }
  mat result = classical * classical.adjoint() + classical * u.adjoint() + u * classical.adjoint();
  if (linear || b.vacuum())
    return result * double(sw.nk);
  const mat uu = u * u.adjoint();
  result += uu;
  if (!b.dressed) {
    for (int a = 0; a < n; ++a)
      v[2 * n + a] = -columns.row(a).mean() - std::norm(b.one[a]);
    if (cubic) {
      // Sum before the uniform solve. A small residual source may be
      // amplified substantially by a soft uniform mode.
      vec rhs = torque(sw, 0, uu);
      for (int i = 0; i < 2 * n; ++i) {
        std::complex<long double> sum{};
        for (int k = 0; k < sw.nk; ++k)
          sum += std::complex<long double>(columns(n+2*i, k), columns(n+2*i+1, k));
        rhs[i] += complex(sum / static_cast<long double>(sw.nk));
      }
      rhs.head(n) -= sw.S * sw.tJ_PZ[0] * v.tail(n);
      rhs.tail(n) -= sw.S * sw.tJ_PZ[0].conjugate() * v.tail(n);
      rhs.head(n) = (.5 * (rhs.head(n) + rhs.tail(n).conjugate())).eval();
      rhs.tail(n) = rhs.head(n).conjugate();
      v.head(2 * n) = (sw.tM[0]+sw.tdM[0]).partialPivLu().solve(rhs);
      v.head(n) = (.5 * (v.head(n) + v.segment(n, n).conjugate())).eval();
      v.segment(n, n) = v.head(n).conjugate();
    }
    result += classical * v.adjoint() + v * classical.adjoint();
  }
  return result * double(sw.nk);
}

mat projection(const spin_waves &sw, const vec3 &q, bool sites, bool moments) {
  const int n = sw.ns, rows = sites ? 3 * n : 3;
  mat rotate = mat::Zero(rows, 3 * n);
  const auto &cell = sw.model.cell;
  for (int a = 0; a < n; ++a) {
    const complex phase = sites ? complex(1.) : std::exp(-I * q.dot(cell.sites[a]));
    const mat3 frame = moments ? cell.frames[a] : mat3::Identity();
    const int i = sites ? 3 * a : 0;
    rotate.block<3, 1>(i, a) = phase * (frame * sw.em[a]);
    rotate.block<3, 1>(i, a + n) = phase * (frame * sw.ep[a]);
    rotate.block<3, 1>(i, a + 2 * n) = phase * (frame * sw.ez[a]);
  }
  return rotate;
}

void project(const mat &rotate, const mat &tt, const mat &ll, const mat &tl,
             mat &out_tt, mat &out_ll, mat &out_tl) {
  const int n = ll.rows();
  const auto t = rotate.leftCols(2 * n), z = rotate.rightCols(n);
  out_tt = t * tt * t.adjoint();
  out_ll = z * ll * z.adjoint();
  const mat mixed = t * tl * z.adjoint();
  out_tl = mixed + mixed.adjoint();
}
} // namespace

// Integral of the connected imaginary-time correlation. In the convention
// G0(z) = (z eta - M)^-1, -G0(0) = M^-1. Expand the inverse once, including
// the shift of the transverse vertices and of the density operator.
swim::susceptibility_data bubbles::susceptibility(spin_waves &sw, Batch *b, int k, vec3 q,
                                                   bool sites, bool moments) {
  const int n = sw.ns;
  const mat c = (sw.tM[k]+sw.tdM[k]).llt().solve(mat::Identity(2*n, 2*n));
  mat tt = sw.S * c, ll = mat::Zero(n, n), tl = mat::Zero(2*n, n);
  if (b) {
    // Zero width and zero transfer select the thermal derivative for
    // coincident levels, including off-diagonal degenerate transitions.
    const auto r = b->response(k, {0.}, 0.);
    ll = -r.ll.front();
    if (b->mixed()) {
      mat f(2*n, n);
      f << r.pp.front(), r.pm.front();
      tl.noalias() = c * f;
    }
    // Even an empty unpaired vacuum can have a nonzero static insertion
    // from a decay vertex or a single-ion normal-ordering contact.
    tt -= sw.S * c * b->static_self_energy(k) * c;
    external_legs(*b, c, tt, tl);
  }
  swim::susceptibility_data out;
  out.q = q;
  project(projection(sw, q, sites, moments), tt, ll, tl, out.tt, out.ll, out.tl);
  if (!out.tt.allFinite() || !out.ll.allFinite() || !out.tl.allFinite())
    throw std::domain_error("Nonfinite susceptibility. Check the order and pinning.");
  return out;
}

// First moment of the unbroadened spectrum. For the ordered quantum
// tensor multiply each signed pole weight by its energy. In the classical
// limit E*T/E is constant and only the equal-time bracket survives.
swim::first_moment_data bubbles::first_moment(Batch &b, int k, vec3 q, bool linear,
                                              bool sites, bool moments, bool symmetrized) {
  auto &sw = b.sw;
  const int n = sw.ns, mk = sw.ineg(k);
  mat c(2*n,2*n);
  if (sw.classical) {
    c.setZero();
    if (!symmetrized) {
      c.diagonal().head(n).setConstant(b.temperature);
      c.diagonal().tail(n).setConstant(-b.temperature);
    }
  } else if (symmetrized) {
    c = .5*(sw.tM[k]+sw.tdM[k]);
    c.topRightCorner(n,n) *= -1.;
    c.bottomLeftCorner(n,n) *= -1.;
  } else {
    mat v(2*n,2*n);
    v << sw.tX[k].transpose(), sw.tY[mk].adjoint(),
         sw.tY[k].transpose(), sw.tX[mk].adjoint();
    vecd weights(2*n);
    for (int a = 0; a < n; ++a) {
      const double x = b.temperature ? b.occupation[size_t(k)*n+a] : 0.;
      const double y = b.temperature ? b.occupation[size_t(mk)*n+a] : 0.;
      weights[a] = sw.tE[k][a]*(1.+x);
      weights[n+a] = -sw.tE[mk][a]*y;
    }
    c.noalias() = v * weights.asDiagonal() * v.adjoint();
  }
  mat tt = sw.S*c, ll = mat::Zero(n,n), tl = mat::Zero(2*n,n);
  if (!linear) {
    if (!sw.classical) {
      const auto rule = symmetrized ? spectral_sum::symmetrized : spectral_sum::first;
      tt += sw.S*connected_correction(b,k,b.mixed(),b.base(k,false),b.base(k,true),
                                      b.base(mk,false),&tl,rule,b.vacuum() ? nullptr : &ll);
    }
    external_legs(b,c,tt,tl);
  }
  swim::first_moment_data out;
  out.q = q;
  project(projection(sw,q,sites,moments),tt,ll,tl,out.tt,out.ll,out.tl);
  if (!out.tt.allFinite() || !out.ll.allFinite() || !out.tl.allFinite())
    throw std::domain_error("Nonfinite first moment. Check the order and pinning.");
  return out;
}

#ifdef SWIM_STUDIO
int bubbles::bragg_size(const Batch &b) {
  return !b.bragg.size() && cubic_response(b, false) ? b.sw.nk : 0;
}

matd bubbles::bragg_block(const Batch &b, int first, int count) {
  if (!bragg_size(b)) throw std::logic_error("No pending cubic Bragg sum.");
  return bragg_columns(b, true, first, count, nullptr);
}

void bubbles::finish_bragg(Batch &b, const Eigen::Ref<const matd> &columns) {
  if (!bragg_size(b)) throw std::logic_error("No pending cubic Bragg sum.");
  if (columns.rows() != 5LL*b.sw.ns || columns.cols() != b.sw.nk || !columns.allFinite())
    throw std::invalid_argument("Expected a complete finite Bragg table.");
  mat value = bragg_tensor(b, false, true, columns);
  if (!value.allFinite())
    throw std::domain_error("Nonfinite Bragg tensor. Check the order and pinning.");
  b.bragg = std::move(value);
}
#endif

swim::static_data bubbles::static_response(Batch &b, int k, vec3 q, bool linear, bool include_bragg,
                                           bool sites, bool moments) {
  auto &sw = b.sw;
  const int n = sw.ns, rows = sites ? 3 * n : 3;
  const mat c = harmonic(b, k);
  mat tt = sw.S * c, ll = mat::Zero(n, n), tl = mat::Zero(2 * n, n);
  const bool cubic = cubic_response(b, linear);
  contraction part;
  if (!linear && !b.vacuum()) {
    if (b.dressed)
      part = correction(b, k, false, c, {}, {}, {});
    else
      part =
          correction(b, k, cubic, c, b.base(k, false), b.base(k, true), b.base(sw.ineg(k), false));
    tt += part.tt;
    ll = part.ll;
    tl = part.tl;
  }
  const mat rotate = projection(sw, q, sites, moments);
  swim::static_data out;
  out.q = q;
  project(rotate, tt, ll, tl, out.tt, out.ll, out.tl);
  if (include_bragg) {
    if (k == 0) {
      if (!b.bragg.size()) {
        matd columns;
        if (!linear && !b.vacuum() && !b.dressed)
          columns = bragg_columns(b, cubic, 0, sw.nk, &part);
        b.bragg = bragg_tensor(b, linear, cubic, columns);
      }
      out.bragg = rotate * b.bragg * rotate.adjoint();
    } else
      out.bragg = mat::Zero(rows, rows);
  }
  if (!out.tt.allFinite() || !out.ll.allFinite() || !out.tl.allFinite() || !out.bragg.allFinite())
    throw std::domain_error("Nonfinite equal-time correlation. Check the order and pinning.");
  return out;
}
