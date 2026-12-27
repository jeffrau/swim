// In-memory interface to the native, unbinned nonlinear response.
#include <vertex/solver.hpp>
#include "pyrochlore.hpp"
#include <emscripten.h>
#include <array>

namespace {
struct system_input {
  heisenberg_model model;
  vector<vec3> order;
};

system_input kitaev(double coupling, double field) {
  system_input s;
  auto &m = s.model;
  m.cell = unit_cell(vec3(1.5, sqrt(3.) / 2, 0), vec3(1.5, -sqrt(3.) / 2, 0));
  m.cell.add_site(vec3::Zero());
  m.cell.add_site(vec3(1, 0, 0));
  for (const auto &bond : neighbours(m.cell, 1)) {
    const vec3 r = delta(m.cell, bond);
    const int axis = eq(std::abs(r.x()), 1.) ? 2 :
                     eq(std::abs(r.dot(vec3(-.5, sqrt(3.) / 2, 0))), 1.) ? 0 : 1;
    mat3 exchange = mat3::Zero();
    exchange(axis, axis) = coupling;
    auto t = bond_to_term<mat3>(bond, exchange);
    m.exchanges.push_back(t);
    m.exchanges.push_back(conjugate(t));
  }
  const vec3 z = vec3(1, 1, 1).normalized();
  m.fields.assign(2, field * z);
  s.order.assign(2, z);
  return s;
}

system_input pyrochlore(double zz, double pm, double pp, double pz) {
  system_input s;
  auto &m = s.model;
  m.cell = unit_cell(a1, a2, a3);
  m.cell.units = 10.026;
  const mat3 g = vec3(4.17, 4.17, 2.14).asDiagonal();
  m.cell.add_site(vec3(1, 1, 1) / 8, R[0] * g);
  m.cell.add_site(vec3(1, -1, -1) / 8, R[1] * g);
  m.cell.add_site(vec3(-1, 1, -1) / 8, R[2] * g);
  m.cell.add_site(vec3(-1, -1, 1) / 8, R[3] * g);
  for (const auto &bond : neighbours(m.cell, 1)) {
    const int i = bond.site1, j = bond.site2;
    const auto ex = exchange_matrix(zz, pm, pp * Gamma(i, j), pz * Zeta(i, j));
    auto t = bond_to_term<mat3>(bond, ex);
    m.exchanges.push_back(t);
    m.exchanges.push_back(conjugate(t));
  }
  m.fields.assign(4, vec3::Zero());
  s.order = splayed_fm({zz, pm, pp, pz});
  return s;
}

std::unique_ptr<vertex::solver> solver;
vector<double> result, info;
string error;

void check(bool ok, const char *why) {
  if (!ok)
    throw std::invalid_argument(why);
}

// Same whitespace-separated format as main-model. Validate before passing
// any site or cell indices to the release build (Eigen assertions are off).
system_input read_model(const char *text, double spin) {
  system_input s;
  auto &m = s.model;
  std::istringstream in(text);
  auto number = [&]() {
    double value;
    check((in >> value) && std::isfinite(value) && std::abs(value) < 1e12,
          "Expected a finite number in the model file.");
    return value;
  };
  auto integer = [&](int low, int high) {
    const double v = number();
    check(v == std::floor(v) && v >= low && v <= high, "Invalid model size or index.");
    return static_cast<int>(v);
  };
  auto xyz = [&]() { return vec3{number(), number(), number()}; };
  auto matrix = [&]() {
    mat3 a;
    for (int i = 0; i < 3; ++i)
      a.row(i) = xyz().transpose();
    return a;
  };
  const int dim = integer(1, 3);
  const double units = number();
  const int n = integer(1, 8), nt = integer(0, 4096);
  const vec3 a = xyz();
  if (dim == 1)
    m.cell = unit_cell(a);
  else {
    const vec3 b = xyz();
    m.cell = dim == 2 ? unit_cell(a, b) : unit_cell(a, b, xyz());
  }
  check(units > 0 && std::abs(m.cell.volume()) > 0 &&
            m.cell.b1.allFinite() && m.cell.b2.allFinite() && m.cell.b3.allFinite(),
        "Invalid cell or length scale.");
  m.cell.units = units;
  for (int i = 0; i < n; ++i) {
    const vec3 position = xyz();
    m.cell.add_site(position, matrix());
    m.fields.push_back(xyz());
    s.order.push_back(xyz());
    check(std::abs(s.order.back().norm() - 1) < 1e-8, "Order vectors must have unit length.");
  }
  using bond_index = std::array<int, 5>;
  std::map<bond_index, mat3> bonds;
  for (int t = 0; t < nt; ++t) {
    const int i = integer(0, n - 1), j = integer(0, n - 1);
    bond_index key{i, j};
    for (int d = 0; d < 3; ++d)
      key[d+2] = d < dim ? integer(-1000000, 1000000) : integer(0, 0);
    const mat3 exchange = matrix();
    m.exchanges.emplace_back(i, j, vec3(key[2], key[3], key[4]), exchange);
    bonds.try_emplace(key, mat3::Zero()).first->second += exchange;
  }
  in >> std::ws;
  check(in.eof(), "Unexpected trailing model data.");
  for (const auto &[key, exchange] : bonds) {
    auto reverse = bonds.find({key[1], key[0], -key[2], -key[3], -key[4]});
    check(reverse != bonds.end() && exchange.isApprox(reverse->second.transpose(), 1e-10),
          "Include the reverse of every exchange with the transposed matrix.");
  }
  for (int i = 0; i < n; ++i) {
    vec3 h = m.cell.frames[i].transpose() * m.fields[i] / spin;
    for (const auto &t : m.exchanges)
      if (t.site1 == i)
        h -= t.t * s.order[t.site2];
    check(h.cross(s.order[i]).norm() <= 1e-8 * std::max(1., h.norm()),
          "The supplied order is not stationary for these exchanges, fields and spin.");
  }
  return s;
}

int setup(system_input s, int length, double spin, double temperature) {
  check(spin > 0 && std::isfinite(spin), "Spin must be positive.");
  const int dim = s.model.cell.dim, n = s.order.size();
  // Bound both the grid tables (~nk*n^2) and residues (~nk*n^4) in wasm32.
  const double cells = std::pow(length, dim);
  check(length >= 1 && length <= 256 && cells * n * n <= 262144 &&
            cells * std::pow(n, 4) <= 2000000,
        "This grid is too large for the browser. Reduce length.");
  vertex::settings options;
  options.spin = spin;
  options.temperature = temperature;
  options.size = {length, dim >= 2 ? length : 1, dim == 3 ? length : 1};
  auto next = std::make_unique<vertex::solver>(s.model, s.order, options);
  next->prepare();
  solver = std::move(next);
  return n;
}
} // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE const char *last_error() { return error.c_str(); }

EMSCRIPTEN_KEEPALIVE int prepare_custom_thermal(int length, double spin, const char *text, double temperature) try {
  error.clear();
  solver.reset();
  check(spin > 0 && std::isfinite(spin) && text, "Check the model file and spin.");
  return setup(read_model(text, spin), length, spin, temperature);
} catch (const std::exception &e) {
  error = e.what();
  return 0;
}

EMSCRIPTEN_KEEPALIVE int prepare_custom(int length, double spin, const char *text) {
  return prepare_custom_thermal(length, spin, text, 0.);
}

EMSCRIPTEN_KEEPALIVE int prepare_thermal(int model, int length, double spin, double a, double b,
                                 double c, double d, double temperature) try {
  error.clear();
  solver.reset();
  check(model == 0 || model == 1, "Unknown model.");
  return setup(model == 0 ? kitaev(a, b) : pyrochlore(a, b, c, d), length, spin, temperature);
} catch (const std::exception &e) {
  error = e.what();
  return 0;
}

EMSCRIPTEN_KEEPALIVE int prepare(int model, int length, double spin, double a, double b,
                                 double c, double d) {
  return prepare_thermal(model, length, spin, a, b, c, d, 0.);
}

EMSCRIPTEN_KEEPALIVE const double *metadata() { return info.data(); }

EMSCRIPTEN_KEEPALIVE const double *solve(int i, int j, int l, int nw,
                                         double lo, double hi, double delta) try {
  error.clear();
  check(bool(solver), "Prepare a model first.");
  check(nw > 1 && nw <= 2048 && hi > lo && delta > 0 &&
            std::isfinite(hi - lo) && std::isfinite(delta),
        "Check the frequency range, sample count and broadening.");
  const auto point = solver->point({i, j, l}, lo, hi, nw, delta);

  // Retain the native write_sf order in each of TT, LL and TL.
  const int width = 3 * solver->sites().size();
  result.resize(3 * nw * width * width * 2);
  auto out = result.begin();
  for (const auto *channel : {&point.tt, &point.ll, &point.tl})
    for (const auto &x : *channel) {
      check(x.allFinite(), "Non-finite spectrum. Check the order and broadening.");
      for (int r = 0; r < width; ++r)
        for (int c = 0; c < width; ++c) {
          *out++ = x(r, c).real();
          *out++ = x(r, c).imag();
        }
    }
  info = {point.q.x(), point.q.y(), point.q.z(), point.edges.first, point.edges.second};
  for (const auto &site : solver->sites())
    info.insert(info.end(), site.data(), site.data() + 3);
  info.insert(info.end(), point.energies.begin(), point.energies.end());
  info.insert(info.end(), point.frequencies.begin(), point.frequencies.end());
  return result.data();
} catch (const std::exception &e) {
  error = e.what();
  return nullptr;
}
}
