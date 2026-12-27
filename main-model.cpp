// Read a unit cell and directed exchange terms in the same order as model.hpp.
// Standalone text interface for command-line and web clients.
#include "spin-waves.hpp"
#include <fstream>

namespace {
vec3 vector3(std::istream &in) {
  vec3 v;
  in >> v[0] >> v[1] >> v[2];
  return v;
}

mat3 matrix3(std::istream &in) {
  mat3 m;
  for (int i = 0; i < 3; ++i)
    m.row(i) = vector3(in).transpose();
  return m;
}
} // namespace

int main(int argc, char **argv) try {
  cout.precision(16);
  const auto args = parse_args(argc, argv);
  std::ifstream in(args.at("model"));
  in.exceptions(std::ios::failbit | std::ios::badbit);
  int dim, ns, nt;
  double units;
  in >> dim >> units >> ns >> nt;
  if (dim < 1 || dim > 3 || ns < 1 || nt < 0 || !(units > 0))
    throw std::invalid_argument("Invalid model header");
  heisenberg_model model;
  const auto a = vector3(in);
  if (dim == 1)
    model.cell = unit_cell(a);
  else {
    const auto b = vector3(in);
    model.cell = dim == 2 ? unit_cell(a, b) : unit_cell(a, b, vector3(in));
  }
  if (!(std::abs(model.cell.volume()) > 0))
    throw std::invalid_argument("Singular cell");
  model.cell.units = units;
  vector<vec3> order;
  for (int i = 0; i < ns; ++i) {
    const auto r = vector3(in);
    model.cell.add_site(r, matrix3(in));
    model.fields.push_back(vector3(in));
    order.push_back(vector3(in));
  }
  for (int n = 0; n < nt; ++n) {
    int i, j;
    in >> i >> j;
    if (i < 0 || j < 0 || i >= ns || j >= ns)
      throw std::invalid_argument("Invalid site index");
    const auto index = vector3(in);
    model.exchanges.emplace_back(i, j, index, matrix3(in));
  }
  in >> std::ws;
  if (!in.eof())
    throw std::invalid_argument("Trailing model data");
  const int length = parse_arg<int>(args, "L", 1);
  standard_run(model, order, length, dim >= 2 ? length : 1,
               dim == 3 ? length : 1, args);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "Cannot run model: " << e.what() << '\n';
  return 1;
}
