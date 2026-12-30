#include "raman_internal.hpp"
#include "spectral_poles.hpp"
#include "bubbles.hpp"

namespace swim {
namespace {
using namespace raman_detail;
using bubbles::poles::amplitude;
using bubbles::poles::bose_node;
using bubbles::poles::pair_pole;
using result = perturbative_raman_data;
using row = Eigen::Matrix<complex, 1, 6>;

optical_matrix cross(const row &left, const row &right) {
  const optical_matrix m = left.adjoint() * right;
  return m + m.adjoint();
}

// A positive or negative uniform pole. Index -1 is reserved for the
// single moving two-particle pole in a diagram.
struct node {
  double e;
  int index;
};

// Test a retarded product against a smooth bin profile p. Separate the
// thermal factor h first (see below), so p need only be differentiated
// at the uniform poles. Accumulate every occurrence of each uniform
// pole before evaluating profiles. Only one moving line per signed pair
// is left for the usual streamed CPU / CUDA sum.
struct profiles {
  // Coefficients of delta^m p^(m)(x)/m!. A bin average has its nearest
  // complex singularity at least delta away. At radius delta/16, the
  // first omitted second difference is bounded by 17*16^-16 / delta^2
  // in units of the peak profile.
  static constexpr int degree = 17;
  using series = std::array<optical_matrix, degree + 1>;
  result &r;
  const double delta;
  vector<series> fixed;
  lines<result> moving;
  optical_matrix area = optical_matrix::Zero();

  profiles(result &r, double delta, int threads, int size)
      : r(r), delta(delta), fixed(size), moving(r, r.order_s2, delta, threads) {
    for (auto &s : fixed)
      for (auto &m : s)
        m.setZero();
  }

  void simple(node a, const optical_matrix &m) {
    if (a.index < 0)
      area += m;
    else
      fixed[a.index][0] += m;
  }

  void first(node a, node b, const optical_matrix &m) {
    if (a.index < 0)
      std::swap(a, b);
    const double d = b.e - a.e;
    if (std::abs(d) > delta / 16.) {
      const optical_matrix c = m / d;
      simple(b, c);
      simple(a, -c);
      return;
    }
    double coefficient = 1. / delta;
    for (int j = 1; j <= degree && coefficient; ++j) {
      fixed[a.index][j] += coefficient * m;
      coefficient *= d / delta;
    }
  }

  void second(node a, node b, node c, const optical_matrix &m) {
    if (a.e > b.e)
      std::swap(a, b);
    if (b.e > c.e)
      std::swap(b, c);
    if (a.e > b.e)
      std::swap(a, b);
    if (c.e - a.e > delta / 16.) {
      const optical_matrix v = m / (c.e - a.e);
      first(b, c, v);
      first(a, b, -v);
      return;
    }
    if (a.index < 0)
      std::swap(a, b);
    const double u = (b.e - a.e) / delta, v = (c.e - a.e) / delta;
    double power = 1. / delta / delta, term = power;
    for (int j = 2; j <= degree; ++j) {
      fixed[a.index][j] += term * m;
      if (!u && !v)
        break;
      power *= u;
      term = term * v + power;
    }
  }

  void finish(const vector<bose_node> &poles) {
    moving.flush();
    for (size_t i = 0; i < poles.size(); ++i) {
      const auto &s = fixed[i];
      const double e = poles[i].energy;
      // Average derivatives analytically using the resolvents at the
      // two bin edges. Factor their difference before taking powers.
      for (size_t j = 0; j < r.energy.size(); ++j) {
        const double lo = r.edges[j], hi = r.edges[j + 1];
        auto &out = r.order_s2[j];
        out += profile(lo, hi, e, delta) * s[0];
        const complex x = delta / complex(lo - e, -delta), y = delta / complex(hi - e, -delta);
        complex power = x * y / delta, difference = power;
        for (int k = 1; k <= degree; ++k) {
          out += (difference.imag() / (pi * k)) * s[k];
          power *= x;
          difference = y * difference + power;
        }
      }
    }
  }
};

// Wick-contracted cubic optical operator plus the displacement of its
// quadratic part. The torque of a weighted bond does not generally cancel
// against the field, so the local HP length correction is required too.
mat external_leg(const bubbles::Batch &b, const probe &light) {
  auto &sw = b.sw;
  const int n = sw.ns;
  const double root = std::sqrt(sw.S);
  mat t = mat::Zero(2 * n, 6);
  for (int i = 0; i < n; ++i) {
    t.row(i) =
        -(2 * b.density[i] * light.torque.row(i) + b.pair[i] * light.torque.row(i).conjugate()) /
        (4 * sw.S);
    t.row(i) += b.one[i] * light.diagonal.row(i);
  }
  for (const auto &bond : light.bonds) {
    const auto &ex = sw.local_exchanges[bond.index];
    const int i = ex.site1, j = ex.site2;
    const complex jz = ex.t(iP, iZ);
    t.row(i) += (sw.S * (ex.t(iP, iM) * b.one[j] + ex.t(iP, iP) * conj(b.one[j])) -
                 root * jz * b.density[j]) *
                bond.weights.transpose();
    if (jz == complex{})
      continue;
    complex normal{}, pair{};
    for (int k = 0; k < sw.nk; ++k) {
      const complex phase = bond.periodic
                                ? spin_waves::grid_phase(k, sw.nk, sw.l1, sw.l2, sw.l3, bond.shift)
                                : std::polar(1., sw.tK[k].dot(ex.index));
      normal += phase * b.yy[sw.ineg(k)](j, i);
      pair += phase * b.yx[k](i, j);
    }
    t.row(j) -= (root / sw.nk * (jz * normal + conj(jz) * pair)) * bond.weights.transpose();
  }
  t.bottomRows(n) = t.topRows(n).conjugate();
  return t;
}

struct expansion {
  const bubbles::Batch &b;
  spin_waves &sw;
  const int n;
  const double tau;
  result &r;
  profiles bins;
  vector<bose_node> poles;
  mat v, ell;
  vector<complex> left, right;
  vector<row> leg;
  vector<double> slope;
  bool cubic;

  double pop(int k, int i) const { return tau ? b.occupation[size_t(k) * n + i] : 0.; }
  node mode(int i) const { return {poles[i].energy, i}; }
  double sign(int i) const { return i < n ? 1. : -1.; }
  double h(int i) const {
    return sign(i) * poles[i].population + (i < n && !sw.classical ? 1. : 0.);
  }

  expansion(const bubbles::Batch &batch, const probe &light, result &out, double delta)
      : b(batch), sw(b.sw), n(sw.ns), tau(b.temperature), r(out),
        bins(out, delta, sw.num_threads, 2 * n), poles(2 * n), v(2 * n, 2 * n), left(n), right(n),
        leg(2 * n), slope(2 * n) {
    v << sw.tX[0].transpose(), sw.tY[0].adjoint(), sw.tY[0].transpose(), sw.tX[0].adjoint();
    ell.noalias() = v.adjoint() * light.torque;
    cubic = !ell.isZero(0.) && std::any_of(sw.tJ_PZ.begin(), sw.tJ_PZ.end(), [](const mat &j) {
      return (j.array() != complex{}).any();
    });
    for (int i = 0; i < 2 * n; ++i)
      poles[i] = {sign(i) * sw.tE[0][i % n], pop(0, i % n)};
    lines leading(r, r.order_s3, delta, sw.num_threads);
    for (int i = 0; i < 2 * n; ++i)
      leading.deposit(mode(i).e, ell.row(i).transpose(), sign(i) * h(i));
    leading.flush();
    if (ell.isZero(0.))
      return;

    const mat dt = v.adjoint() * external_leg(b, light);
    const mat a = b.correction(0, b.one, false), p = b.correction(0, b.one, true);
    mat sigma(2 * n, 2 * n);
    sigma << a, p, p.adjoint(), a.transpose();
    sigma = (v.adjoint() * sigma * v).eval();
    for (int i = 0; i < 2 * n; ++i) {
      const node x = mode(i);
      add(x, (sign(i) * h(i)) * cross(ell.row(i), dt.row(i)));
      for (int j = 0; j <= i; ++j) {
        const node y = mode(j);
        const double f =
            sw.classical ? -tau / x.e / y.e : bubbles::poles::bose_first(poles[i], poles[j], tau);
        const optical_matrix m =
            ((i == j ? .5 : 1.) * sign(i) * sign(j)) * cross(ell.row(i), sigma(i, j) * ell.row(j));
        // (h p)[x,y] = h[x,y] p(x) + h(y) p[x,y].
        add(x, f * m);
        difference(x, y, h(j) * m);
      }
    }
  }

  void add(node x, const optical_matrix &m) {
    r.zeroth_moment += m;
    r.first_moment += x.e * m;
    bins.simple(x, m);
  }
  void difference(node x, node y, const optical_matrix &m) {
    r.first_moment += m;
    bins.first(x, y, m);
  }

  // One signed two-mode pole. g is the derivative of H3 with respect
  // to the uniform field. The two ends of the susceptibility carry the
  // same analytic frequency, even though the residues are adjoints.
  template <int code> void transition(int q, int p, int a, int s, const row &d) {
    constexpr bool hq = code == 1, hp = code != 0;
    const bubbles::signed_pair signs(code);
    const double na = pop(q, a), nb = pop(p, s), nu = sw.classical ? 0. : 1.;
    const double ea = sw.tE[q][a], eb = sw.tE[p][s];
    double e = signs.energy(ea, eb);
    const double scale = (code == 2 ? 1. : .5) / sw.nk;
    const double w = (hq ? na : nu + na) * (hp ? nb : nu + nb);
    if (code == 2 && std::abs(e) <= 32 * std::numeric_limits<double>::epsilon() * std::max(ea, eb))
      e = 0.;
    const pair_pole pole{e, -signs.weight(e, na, nb, tau, false, sw.classical),
                         code == 2 && nu ? std::min(na, nb) * (1. + std::max(na, nb)) : na * nb};
    if (!w && (!cubic || !pole.weight))
      return;
    if (cubic) {
      amplitude<hq, hp>(sw, 0, q, p, a, s, left);
      amplitude<!hq, !hp>(sw, 0, q, p, a, s, right);
      vec g(2 * n);
      for (int i = 0; i < n; ++i) {
        g[i] = left[i];
        g[n + i] = conj(right[i]);
      }
      const vec z = -std::sqrt(sw.S) * (v.adjoint() * g);
      for (int i = 0; i < 2 * n; ++i)
        leg[i] = (sign(i) * conj(z[i])) * ell.row(i);
    }
    if (!e) {
      row effective = d;
      if (cubic)
        for (int i = 0; i < 2 * n; ++i)
          effective -= leg[i] / mode(i).e;
      const optical_matrix area = (scale * w) * (effective.adjoint() * effective);
      r.zero_energy_weight += area;
      r.zeroth_moment += area;
      return;
    }

    const node pair{e, -1};
    bins.area.setZero();
    add(pair, (scale * w) * (d.adjoint() * d));
    if (cubic) {
      // Apply the divided-difference product rule to h(E) p(E),
      // multiplying each thermal kernel by the pair residue first.
      for (int i = 0; i < 2 * n; ++i) {
        const node x = mode(i);
        slope[i] = sw.classical ? -w / x.e : pole.first(poles[i], tau);
        if (leg[i].isZero(0.))
          continue;
        const optical_matrix mixed = scale * cross(leg[i], d);
        add(x, slope[i] * mixed);
        difference(x, pair, w * mixed);
        for (int j = 0; j <= i; ++j) {
          if (leg[j].isZero(0.))
            continue;
          const node y = mode(j);
          const double f = sw.classical ? w / x.e / y.e : pole.second(poles[i], poles[j], tau);
          const optical_matrix self = (scale * (i == j ? .5 : 1.)) * cross(leg[i], leg[j]);
          add(x, f * self);
          difference(x, y, slope[j] * self);
          if (w)
            bins.second(x, y, pair, w * self);
        }
      }
    }
    if (!bins.area.isZero(0.))
      bins.moving.broaden(e, bins.area);
  }
};
} // namespace

perturbative_raman_data solver::perturbative_raman(double lo, double hi, int count, double delta) {
  auto r = energy_grid<perturbative_raman_data>(lo, hi, count, delta);
  auto &sw = raman_modes(true);
  const int n = sw.ns;
  for (const auto &bands : sw.tE)
    for (double e : bands)
      if (!(e > 0.))
        throw std::domain_error("Raman requires positive modes.");
  const bubbles::Batch b(sw, temperature());
  const probe light(sw);
  expansion loop(b, light, r, delta);
  const Eigen::Map<const vec> alpha(b.one.data(), n);
  vec shift(2 * n);
  shift << alpha, alpha.conjugate();
  r.mean = light.constant + light.torque.adjoint() * shift;
  optical_vector mean = optical_vector::Zero();
  const double vacuum = sw.classical ? 0. : 1.;
  std::array<mat, 6> blocks;
  for (int k = 0; k < sw.nk; ++k) {
    const int mk = sw.ineg(k);
    optical_vector trace;
    light.transform(sw, k, mk, blocks, trace);
    mean -= .5 * vacuum * trace;
    for (int a = 0; a < n; ++a) {
      for (int i = 0; i < 6; ++i)
        mean[i] += (loop.pop(k, a) + .5 * vacuum) * blocks[i](a, a);
      for (int j = 0; j < n; ++j) {
        row d;
        for (int i = 0; i < 6; ++i)
          d[i] = blocks[i](a, n + j);
        loop.transition<0>(k, mk, a, j, d);
        loop.transition<1>(k, mk, a, j, d.conjugate());
        if (temperature()) {
          for (int i = 0; i < 6; ++i)
            d[i] = blocks[i](a, j);
          loop.transition<2>(k, k, a, j, d);
        }
      }
    }
  }
  loop.bins.finish(loop.poles);
  r.mean += mean.real() / double(sw.nk);
  const auto bad = [](const optical_matrix &m) { return !m.allFinite(); };
  if (!r.mean.allFinite() || bad(r.zeroth_moment) || bad(r.first_moment) ||
      bad(r.zero_energy_weight) || std::any_of(r.order_s3.begin(), r.order_s3.end(), bad) ||
      std::any_of(r.order_s2.begin(), r.order_s2.end(), bad))
    throw std::runtime_error("Nonfinite Raman response. Check mode gaps and temperature.");
  return r;
}

vector<optical_matrix> perturbative_raman_data::total() const {
  auto all = order_s3;
  for (size_t i = 0; i < all.size(); ++i)
    all[i] += order_s2[i];
  return all;
}

vector<double> perturbative_raman_spectrum::total() const {
  auto all = order_s3;
  for (size_t i = 0; i < all.size(); ++i)
    all[i] += order_s2[i];
  return all;
}

perturbative_raman_spectrum perturbative_raman_data::contract(const optical_vector &c) const {
  if (!c.allFinite())
    throw std::invalid_argument("Nonfinite Raman coefficients.");
  auto scalar = [&](const optical_matrix &m) { return c.dot(m * c).real(); };
  auto spectrum = [&](const vector<optical_matrix> &channel) {
    vector<double> out(channel.size());
    std::transform(channel.begin(), channel.end(), out.begin(), scalar);
    return out;
  };
  return {energy,
          edges,
          spectrum(order_s3),
          spectrum(order_s2),
          mean.transpose() * c,
          scalar(zero_energy_weight),
          scalar(zeroth_moment),
          scalar(first_moment)};
}

perturbative_raman_spectrum perturbative_raman_data::project(const vec3c &a, const vec3c &b) const {
  return contract(coefficients(a, b));
}
} // namespace swim
