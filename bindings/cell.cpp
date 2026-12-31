#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "input.hpp"
#include "simulation.hpp"
#include <swim/solver.hpp>

namespace py = pybind11;
namespace {
struct cell_input {
  unit_cell data;
  std::optional<double> angstrom;
  std::optional<mat3> hkl;
};

void require(bool ok, const char *why) {
  if (!ok) throw py::value_error(why);
}

mat3 matrix(const py::object &v) {
  auto a = py::array::ensure(v);
  require(a && a.dtype().kind() != 'c', "Expected a real exchange or frame");
  mat3 m;
  if (a.ndim() == 0) {
    m = v.cast<double>() * mat3::Identity();
  } else {
    require(a.ndim() == 2 && a.shape(0) == 3 && a.shape(1) == 3,
            "Expected a scalar or 3 by 3 matrix");
    m = a.cast<mat3>();
  }
  require(m.allFinite(), "Expected a finite scalar or 3 by 3 matrix");
  return m;
}

void check_site(const unit_cell &c, int i) {
  if (i < 0 || size_t(i) >= c.sites.size()) throw py::index_error("Invalid site index");
}

matd rows(const vector<vec3> &v) {
  matd result(v.size(), 3);
  for (size_t i = 0; i < v.size(); ++i) result.row(i) = v[i].transpose();
  return result;
}

vector<vec3> vectors(const matd &x, int n, bool normalize = false) {
  require(x.rows() == n && x.cols() == 3 && x.allFinite(), "Expected one finite 3-vector per site");
  vector<vec3> result(n);
  for (int i = 0; i < n; ++i) {
    result[i] = x.row(i).transpose();
    if (normalize) {
      require(std::abs(result[i].norm()-1) < 1e-9, "Order must contain unit vectors");
      // Avoid moving an already rounded unit direction by another ulp
      // when the norm itself rounds just above or below one.
      result[i] = result[i].cast<long double>().normalized().cast<double>();
    }
  }
  return result;
}

cell_input make_cell(const matd &axes, const py::object &sites, const py::object &frames,
                     std::optional<double> length, std::optional<mat3> hkl) {
  const int dim = axes.rows();
  require(dim >= 1 && dim <= 3 && axes.cols() == 3 && axes.allFinite(),
          "Use one to three Cartesian lattice vectors as rows");
  require(dim == 3 || axes.rightCols(3-dim).isZero(), "Use x for 1D and xy for 2D");
  require(axes.fullPivLu().rank() == dim, "Dependent lattice vectors");
  require(!length || (*length > 0 && std::isfinite(*length)), "Invalid angstrom scale");
  require(!hkl || (hkl->allFinite() && hkl->fullPivLu().rank() == 3),
          "Use three independent reciprocal vectors for hkl_basis");
  const vec3 a = axes.row(0).transpose();
  cell_input c;
  if (dim == 1) c.data = unit_cell(a);
  if (dim == 2) c.data = unit_cell(a, axes.row(1).transpose());
  if (dim == 3) c.data = unit_cell(a, axes.row(1).transpose(), axes.row(2).transpose());
  require(std::isfinite(c.data.volume()) && c.data.volume() != 0 &&
          c.data.b1.allFinite() && c.data.b2.allFinite() && c.data.b3.allFinite(), "Invalid cell volume");
  c.angstrom = length;
  c.hkl = hkl;
  c.data.units = length.value_or(1.);
  if (!sites.is_none()) {
    const matd points = sites.cast<matd>();
    const auto positions = vectors(points, points.rows());
    require(frames.is_none() || py::len(frames) == positions.size(), "One frame per site required");
    for (size_t i = 0; i < positions.size(); ++i)
      c.data.add_site(positions[i], frames.is_none() ? mat3::Identity().eval() : matrix(frames[py::int_(i)]));
  } else require(frames.is_none(), "Specify sites with frames");
  return c;
}

cell_input cell_from_axes(vec3 a1, std::optional<vec3> a2, std::optional<vec3> a3,
                          const py::object &sites, const py::object &frames,
                          std::optional<double> length, std::optional<mat3> hkl) {
  require(!a3 || a2, "Specify a2 before a3");
  vector<vec3> axes{a1};
  if (a2) axes.push_back(*a2);
  if (a3) axes.push_back(*a3);
  return make_cell(rows(axes), sites, frames, length, hkl);
}

model_input make_model(const cell_input &c, const py::object &fields, const py::object &order) {
  model_input m;
  m.h.cell = c.data;
  m.angstrom = c.angstrom;
  m.hkl = c.hkl;
  const int n = c.data.sites.size();
  m.h.fields = fields.is_none() ? vector<vec3>(n, vec3::Zero()) : vectors(fields.cast<matd>(), n);
  if (!order.is_none()) m.order = vectors(order.cast<matd>(), n, true);
  return m;
}

void set_order(model_input &m, const py::object &order) {
  if (!order.is_none()) m.order = vectors(order.cast<matd>(), m.h.cell.sites.size(), true);
}

simulation classical(model_input &m, double spin, int64 seed) {
  require(!m.h.cell.sites.empty(), "Minimization needs a nonempty model");
  require(std::isfinite(spin) && spin > 0, "Use a finite positive spin");
  validate_exchanges(m.h);
  return simulation(m.h, spin, 1, 1, 1, seed);
}

void enable_dipolar(simulation &sim, std::optional<double> lambda, int cutoff) {
  const double scale = lambda.value_or(std::sqrt(pi / std::abs(sim.base_model.cell.volume())));
  require(std::isfinite(scale) && scale > 0 && cutoff > 0, "Invalid Ewald parameters");
  sim.enable_dipolar(scale, cutoff);
}

double energy(model_input m, const py::object &order, std::optional<double> spin, bool dipolar,
              std::optional<double> lambda, int cutoff) {
  set_order(m, order);
  require(!m.order.empty(), "Supply an order or set model.order");
  py::gil_scoped_release release;
  auto sim = classical(m, spin.value_or(m.spin.value_or(.5)), 0);
  if (dipolar) enable_dipolar(sim, lambda, cutoff);
  std::copy(m.order.begin(), m.order.end(), sim.s);
  return sim.naive_energy();
}

py::object minimize(model_input m, const py::object &order, std::optional<double> spin, int starts, int64 seed,
                    double tolerance, int max_iter, bool dipolar, std::optional<double> lambda,
                    int cutoff, bool full_output) {
  set_order(m, order);
  require(starts > 0 && max_iter > 0 && std::isfinite(tolerance) && tolerance > 0,
          "Use positive starts, max_iter and tol");
  classical_minimum best{};
  {
    py::gil_scoped_release release;
    auto sim = classical(m, spin.value_or(m.spin.value_or(.5)), seed);
    if (dipolar) enable_dipolar(sim, lambda, cutoff);
    if (m.order.empty()) sim.initialize();
    else std::copy(m.order.begin(), m.order.end(), sim.s);
    best = sim.minimize_order(tolerance, max_iter, starts);
  }
  if (full_output) return py::cast(std::move(best));
  if (!best.converged && PyErr_WarnEx(PyExc_RuntimeWarning,
      best.unstable ? "Unresolved instability in spin order. Use full_output=True to inspect the result." :
      best.iterations == max_iter ? "Spin minimization reached max_iter. Use full_output=True to inspect the residual." :
      "Spin minimization stalled. Use full_output=True to inspect the residual.", 1) < 0)
    throw py::error_already_set();
  return py::cast(std::move(best.order));
}

vector<bond> neighbour_shell(const cell_input &c, int shell, std::optional<double> tolerance) {
  require(!c.data.sites.empty(), "Add at least one site before generating neighbours");
  require(shell > 0 && shell <= 100, "Use a positive shell number up to 100");
  return tolerance ? neighbours(c.data, shell, *tolerance) : neighbours(c.data, shell);
}

void append_exchange(vector<term<mat3>> &terms, const unit_cell &c, int i, int j, vec3 d,
                     const mat3 &exchange, bool reverse) {
  check_site(c, i);
  check_site(c, j);
  require(d.allFinite() && (d.array() == d.array().round()).all() &&
          d.cwiseAbs().maxCoeff() < double(std::numeric_limits<int>::max()) &&
          d.tail(3-c.dim).isZero(), "Use integer translations along active lattice vectors");
  terms.emplace_back(i, j, d, exchange);
  if (reverse && (i != j || !d.isZero()))
    terms.emplace_back(j, i, -d, exchange.transpose());
}

void add_exchange(model_input &m, int i, int j, vec3 d, const py::object &value, bool reverse) {
  append_exchange(m.h.exchanges, m.h.cell, i, j, d, matrix(value), reverse);
}

void add_bonds(model_input &m, py::iterable bonds, const py::object &value, bool reverse) {
  const auto a = py::array::ensure(value);
  require(a && a.ndim() == 0 && a.dtype().kind() != 'c',
          "Use a real scalar for a collection of bonds. Supply tensors on explicit directed bonds.");
  const auto exchange = matrix(value);
  // A generator may fail after yielding valid bonds. Commit only after the last one.
  vector<term<mat3>> pending;
  for (const auto &item : bonds) {
    if (!py::isinstance<bond>(item)) throw py::type_error("Expected an iterable of Swim bonds");
    const auto &b = py::cast<const bond &>(item);
    append_exchange(pending, m.h.cell, b.site1, b.site2, b.index, exchange, reverse);
  }
  m.h.exchanges.insert(m.h.exchanges.end(), pending.begin(), pending.end());
}
} // namespace

PYBIND11_MODULE(_spinwaves_model, m) {
  using namespace pybind11::literals;
  py::class_<bond>(m, "bond")
    .def_readonly("i", &bond::site1)
    .def_readonly("j", &bond::site2)
    .def_property_readonly("shift", [](const bond &b){ return b.index.cast<int>().eval(); })
    .def_property_readonly("index", [](const bond &b){ return b.index.cast<int>().eval(); });

  py::class_<cell_input> unit(m, "unit_cell");
  py::class_<model_input> model(m, "spin_model", py::dynamic_attr());
  model.def(py::init(&make_model), "cell"_a, py::kw_only(), "fields"_a=py::none(), "order"_a=py::none());
  model.def_static("from_glc", [](const py::object &source, py::object order,
                                   py::object length, py::object hkl) {
    return py::module_::import("spinwaves.interop").attr("from_glc")(
        source, "order"_a=order, "angstrom_per_unit"_a=length, "hkl_basis"_a=hkl);
  }, "model"_a, py::kw_only(), "order"_a=py::none(), "angstrom_per_unit"_a=py::none(),
     "hkl_basis"_a=py::none(), "Copy a uniform-spin bilinear GLC model. Supply the order separately.");
  model.def_property("spin", [](const model_input &m){ return m.spin; },
    [](model_input &m, std::optional<double> value) {
      require(!value || (std::isfinite(*value) && *value > 0), "Use a finite positive spin");
      m.spin = value;
    }, "Optional default spin length. An explicit spin on a calculation takes precedence.");

  // Register each spelling independently so callers can migrate one keyword at a time.
  for (auto length : {"angstrom_per_unit", "angstrom"})
    for (auto basis : {"hkl_basis", "hkl"}) {
      unit.def(py::init(&cell_from_axes), "a1"_a, "a2"_a=py::none(), "a3"_a=py::none(),
               py::kw_only(), "sites"_a=py::none(), "frames"_a=py::none(),
               py::arg(length)=py::none(), py::arg(basis)=py::none())
          .def(py::init(&make_cell), "vectors"_a, "sites"_a=py::none(), "frames"_a=py::none(),
               py::kw_only(), py::arg(length)=py::none(), py::arg(basis)=py::none());
      model.def(py::init([](const matd &a, std::optional<double> scale, std::optional<mat3> hkl) {
        return make_model(make_cell(a,py::none(),py::none(),scale,hkl),py::none(),py::none());
      }), "vectors"_a, py::kw_only(), py::arg(length)=py::none(), py::arg(basis)=py::none());
    }
#ifdef swim_legacy_names
  unit.def(py::init(&cell_from_axes), "A1"_a, "A2"_a=py::none(), "A3"_a=py::none(),
           py::kw_only(), "sites"_a=py::none(), "frames"_a=py::none(), "angstrom"_a=py::none(), "hkl"_a=py::none());
#endif
  unit
    .def_property_readonly("dim", [](const cell_input &c){ return c.data.dim; })
    .def_readonly("angstrom", &cell_input::angstrom)
    .def_property_readonly("a1", [](const cell_input &c){ return c.data.a1; })
    .def_property_readonly("a2", [](const cell_input &c) -> std::optional<vec3> {
      if (c.data.dim < 2) return std::nullopt;
      return c.data.a2;
    })
    .def_property_readonly("a3", [](const cell_input &c) -> std::optional<vec3> {
      if (c.data.dim < 3) return std::nullopt;
      return c.data.a3;
    })
    .def_property_readonly("vectors", [](const cell_input &c) {
      return rows({c.data.a1, c.data.a2, c.data.a3}).topRows(c.data.dim).eval();
    })
    .def_property_readonly("reciprocal", [](const cell_input &c) {
      return rows({c.data.b1, c.data.b2, c.data.b3});
    })
    .def_property_readonly("sites", [](const cell_input &c){ return rows(c.data.sites); })
    .def_property_readonly("frames", [](const cell_input &c) {
      py::array_t<double> result({int(c.data.frames.size()), 3, 3});
      auto data = result.mutable_unchecked<3>();
      for (size_t n = 0; n < c.data.frames.size(); ++n)
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) data(n,i,j) = c.data.frames[n](i,j);
      return result;
    })
    .def_property_readonly("volume", [](cell_input &c){ return c.data.volume(); })
    .def_readonly("hkl", &cell_input::hkl)
    .def("add_site", [](cell_input &c, vec3 r, py::object frame) {
      require(r.allFinite(), "Invalid site");
      c.data.add_site(r, matrix(frame));
      return c.data.sites.size()-1;
    }, "position"_a, "frame"_a=1.)
    .def("neighbours", &neighbour_shell, "shell"_a=1, py::kw_only(), "tolerance"_a=py::none(),
         "Return each bond once in the requested distance shell, starting at 1.")
    .def("delta", [](const cell_input &c, const bond &b) {
      check_site(c.data,b.site1);
      check_site(c.data,b.site2);
      return delta(c.data, b);
    });

  auto cell = m.attr("unit_cell");
  cell.attr("cartesian_positions") = cell.attr("sites");
  cell.attr("angstrom_per_unit") = cell.attr("angstrom");
  cell.attr("hkl_basis") = cell.attr("hkl");
#ifdef swim_legacy_names
  cell.attr("A1") = cell.attr("a1");
  cell.attr("A2") = cell.attr("a2");
  cell.attr("A3") = cell.attr("a3");
#endif
  cell.attr("neighbors") = cell.attr("neighbours");
  m.def("neighbours", &neighbour_shell, "cell"_a, "shell"_a=1, py::kw_only(), "tolerance"_a=py::none(),
        "Return cell.neighbours(shell), with one representative per reverse pair.");

  py::class_<classical_minimum>(m, "minimum")
    .def_readonly("order", &classical_minimum::order)
    .def_readonly("energy", &classical_minimum::energy)
    .def_readonly("initial_energy", &classical_minimum::initial_energy)
    .def_readonly("iterations", &classical_minimum::iterations)
    .def_readonly("start", &classical_minimum::start)
    .def_readonly("residual", &classical_minimum::residual)
    .def_readonly("max_torque", &classical_minimum::max_torque)
    .def_readonly("escapes", &classical_minimum::escapes)
    .def_readonly("unstable", &classical_minimum::unstable)
    .def_readonly("converged", &classical_minimum::converged);

  for (auto lambda : {"ewald_lambda", "ew_lambda"})
    for (auto cutoff : {"ewald_cutoff", "ew_cutoff"}) {
      model.def("energy", &energy, "order"_a=py::none(), py::kw_only(), "spin"_a=py::none(),
                "dipolar"_a=false, py::arg(lambda)=py::none(), py::arg(cutoff)=8,
                "Classical energy per supplied cell, using local unit spin directions.")
           .def("minimize", &minimize, "order"_a=py::none(), py::kw_only(), "spin"_a=py::none(),
                "starts"_a=1, "seed"_a=0, "tol"_a=1e-14, "max_iter"_a=10000,
                "dipolar"_a=false, py::arg(lambda)=py::none(), py::arg(cutoff)=8, "full_output"_a=false,
                "Relax order (default model.order or a random start) without changing the model. "
                "Prefer converged orders, choosing the lowest energy. Use full_output=True for diagnostics.");
    }
  m.def("order_spectrum", [](model_input m,bool lt,swim::grid size,double spin,int threads,
                             bool dipolar,double lambda,int cutoff,bool vectors,vec3 approach,
                             const std::optional<matd> &q) {
    swim::order_spectrum result;
    {
      py::gil_scoped_release release;
      validate_exchanges(m.h);
      swim::settings opts{size,spin,threads,0.,dipolar,lambda,cutoff};
      if(q) result=lt ? swim::luttinger_tisza(m.h,opts,*q,vectors,approach)
                      : swim::classical_stability(m.h,m.order,opts,*q,vectors,approach);
      else result=lt ? swim::luttinger_tisza(m.h,opts,vectors,approach)
                     : swim::classical_stability(m.h,m.order,opts,vectors,approach);
    }
    return py::make_tuple(std::move(result.q),std::move(result.eigenvalues),
                          std::move(result.eigenvectors),std::move(result.axes),std::move(result.torque));
  });
  model
    .def("rotating_frame", [](const py::object &self, py::object q, py::object axis, string frame) {
      return py::module_::import("spinwaves._rotation").attr("rotate")(self,q,axis,frame);
    }, py::kw_only(),"q"_a,"axis"_a,"frame"_a="hkl",
       "Specify a common spin rotation per translation. model.order gives the cell at the origin.")
    .def("luttinger_tisza", [](const py::object &self,py::object q,py::kwargs options) {
      return py::module_::import("spinwaves.ordering").attr("luttinger_tisza")(self,q,**options);
    }, "q"_a=py::none(), "Diagonalize the zero-field exchange kernel at q or on a periodic grid.")
    .def("luttinger_tisza_minimum", [](const py::object &self,py::kwargs options) {
      return py::module_::import("spinwaves.ordering").attr("luttinger_tisza_minimum")(self,**options);
    }, "Refine sampled minima of the finite-range exchange over continuous momentum.")
    .def("stability", [](const py::object &self,py::object order,py::kwargs options) {
      return py::module_::import("spinwaves.ordering").attr("stability")(self,order,**options);
    }, "order"_a=py::none(), "Constrained classical angular Hessian and site torques.")
    .def("supercell", [](const py::object &self, py::object t, py::object q, py::object axis, bool full) {
      return py::module_::import("spinwaves.symmetry").attr("_supercell")(self,t,q,axis,full);
    }, "transform"_a=py::none(),py::kw_only(),"q"_a=py::none(),"axis"_a=py::none(),"full_output"_a=false,
       "Repeat a cell. With one q and axis, rotate the existing order in solver spin coordinates.")
    .def("copy", [](const py::object &self){
      auto result=py::cast(model_input(self.cast<const model_input &>()));
      if(py::hasattr(self,"_symmetry")) result.attr("_symmetry")=self.attr("_symmetry");
      return result;
    })
    .def_property_readonly("cell", [](const model_input &m) {
      return cell_input{m.h.cell, m.angstrom, m.hkl};
    })
    .def_readonly("angstrom_per_unit", &model_input::angstrom)
    .def_readonly("hkl_basis", &model_input::hkl)
    .def_readonly("angstrom", &model_input::angstrom)
    .def_readonly("hkl", &model_input::hkl)
    .def_property("fields", [](const model_input &m){ return rows(m.h.fields); },
        [](model_input &m, const matd &x){ m.h.fields = vectors(x,m.h.cell.sites.size()); })
    .def_property("order", [](const model_input &m){ return rows(m.order); },
        [](model_input &m, const matd &x){ m.order = vectors(x,m.h.cell.sites.size(),true); })
    .def("add_site", [](model_input &m, vec3 r, std::optional<vec3> order, py::object frame, vec3 field) {
      require(order ? m.h.cell.sites.size()==m.order.size() : m.order.empty(),
              "Set order for every site or supply the entire array separately");
      require((!order || std::abs(order->norm()-1) < 1e-9) && field.allFinite() && r.allFinite(),
              "Invalid site or order");
      m.h.cell.add_site(r, matrix(frame));
      m.h.fields.push_back(field);
      if (order) m.order.push_back(*order);
      return m.h.cell.sites.size()-1;
    }, "position"_a, py::kw_only(), "order"_a=py::none(), "frame"_a=1., "field"_a=vec3::Zero().eval())
    .def("add_single_ion", [](model_input &m, int i, py::object tensor) {
      const auto a = py::array::ensure(tensor);
      require(a && a.ndim() == 2,
              "Expected a real symmetric 3 by 3 single-ion tensor");
      swim::add_single_ion(m.h, i, matrix(tensor));
    }, "i"_a, "tensor"_a, "Add S_i^T tensor S_i in spin coordinates, with no factor of one half.")
    .def("add_exchange", &add_exchange, "i"_a, "j"_a, "shift"_a, "exchange"_a,
         py::kw_only(), "reverse"_a=true)
    .def("add_exchange", &add_exchange, "i"_a, "j"_a, "index"_a, "exchange"_a,
         py::kw_only(), "reverse"_a=true)
    .def("add_exchange", [](model_input &m, const bond &b, py::object value, bool reverse) {
      add_exchange(m,b.site1,b.site2,b.index,value,reverse);
    }, "bond"_a, "exchange"_a, py::kw_only(), "reverse"_a=true)
    .def("add_exchange", &add_bonds, "bonds"_a, "exchange"_a, py::kw_only(), "reverse"_a=true,
         "Add one scalar exchange per bond in an iterable, in input order.")
    .def_property_readonly("exchanges", [](const model_input &m) {
      py::list terms;
      for (const auto &e : m.h.exchanges)
        terms.append(py::make_tuple(e.site1,e.site2,e.index.cast<int>().eval(),e.t));
      return terms;
    });
}
