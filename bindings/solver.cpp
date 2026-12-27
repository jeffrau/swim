#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <mutex>
#include "input.hpp"
#include <vertex/solver.hpp>

namespace py = pybind11;
namespace {
using vertex::grid;
using vertex::curvature_method;
using row_matrix = Eigen::Matrix<complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

curvature_method method(bool plaquette) {
  return plaquette ? curvature_method::plaquette : curvature_method::velocity;
}

struct state {
  std::unique_ptr<vertex::solver> solver;
  std::mutex mutex;

  state(model_input model, double spin, grid l, int threads, double pinning,
        bool dipolar, double ew_lambda, int ew_cutoff, double temperature = 0.,
        string diagrams = "auto") {
    py::gil_scoped_release release;
    validate_exchanges(model.h);
    vertex::settings options{l, spin, threads, pinning, dipolar, ew_lambda, ew_cutoff, temperature, diagrams};
    solver = std::make_unique<vertex::solver>(model.h, model.order, options);
  }

  template<class operation>
  auto locked(operation run) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    return run(*solver);
  }

  auto thermodynamics(vec3 approach) {
    auto e = locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.thermodynamics();
    });
    return py::make_tuple(e.classical, e.normal_ordering, e.zero_point, e.thermal, e.total());
  }

  auto quasiparticles(grid q, vec3 approach, double delta) {
    auto m = locked([&](auto &s) {
      s.prepare(approach);
      return s.quasiparticles(q, delta);
    });
    return py::make_tuple(m.bare, m.energies, m.linewidths, m.shifts);
  }

  auto self_energy(grid q, vec3 approach, const vector<double> &frequencies, double delta) {
    auto m = locked([&](auto &s) {
      s.prepare(approach);
      return s.self_energy(q, frequencies, delta);
    });
    return py::make_tuple(std::move(m.normal), std::move(m.anomalous));
  }

  matd berry_curvature(const vector<int> &bands, bool plaquette, vec3 approach) {
    return locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.berry_curvature(bands, method(plaquette));
    });
  }

  double chern_number(const vector<int> &bands, std::array<int,2> axes, int slice,
                      vec3 approach) {
    return locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.chern_number(bands, axes, slice);
    });
  }

  matd thermal_hall_spectrum(const vector<int> &bands, bool plaquette, vec3 approach) {
    return locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.thermal_hall_spectrum(bands, method(plaquette));
    });
  }

  vec3 thermal_hall(bool plaquette, vec3 approach) {
    return locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.thermal_hall(method(plaquette));
    });
  }

  py::tuple solve(grid q, vec3 approach, double lo, double hi, int nw, int nraw,
                  double delta, bool diagnostics) {
    if (nw < 2 || nraw < nw || !(lo < hi && delta > 0) || !approach.allFinite())
      throw std::invalid_argument("Invalid spectrum request");
    const int width = 3*solver->sites().size();
    py::array_t<complex> raw({3,nw,width,width});
    auto data = raw.mutable_data();
    vertex::spectrum response;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex);
      solver->prepare(approach);
      response = solver->point(q, lo, hi, nraw, delta, diagnostics ? nw : 0);
      // Match the solver's half-open bin rule, keeping row and column order.
      const size_t stride = size_t(width)*width;
      std::fill_n(data, 3*size_t(nw)*stride, complex{});
      const vector<mat> *channels[] = {&response.tt, &response.ll, &response.tl};
      for (int i = 0; i < nraw; ++i) {
        const int w = nw * (response.frequencies[i] - lo) / (hi - lo);
        if (w < 0 || w >= nw) continue;
        for (size_t c = 0; c < 3; ++c) {
          Eigen::Map<row_matrix> out(data+(c*nw+w)*stride,width,width);
          out += (*channels[c])[i];
        }
      }
    }
    py::dict modes;
    if (diagnostics) {
      vector<double> re, im;
      for (const auto &v : response.shifts) {
        re.push_back(v.real());
        im.push_back(v.imag());
      }
      modes["en0"] = response.energies;
      modes["sigma_re"] = re;
      modes["sigma_im"] = im;
      modes["en2_min"] = response.edges.first;
      modes["en2_max"] = response.edges.second;
    }
    return py::make_tuple(raw, response.dos, modes);
  }
};
} // namespace

PYBIND11_MODULE(SW_MODULE, m) {
  py::class_<state>(m,"state",py::module_local())
    .def(py::init<model_input,double,grid,int,double,bool,double,int>())
    .def(py::init<model_input,double,grid,int,double,bool,double,int,double>())
    .def(py::init<model_input,double,grid,int,double,bool,double,int,double,string>())
    .def_property_readonly("diagram_path", [](state &s) {
      return s.locked([](auto &solver) { return solver.diagram_path(); });
    })
    .def_property_readonly("order", [](const state &s) { return s.solver->order(); })
    .def_property_readonly("ep", [](const state &s) { return s.solver->ep(); })
    .def_property_readonly("backend", [](const state &) { return vertex::solver::backend(); })
    .def("thermodynamics", &state::thermodynamics)
    .def("quasiparticles", &state::quasiparticles)
    .def("self_energy", &state::self_energy)
    .def("berry_curvature", &state::berry_curvature)
    .def("chern_number", &state::chern_number)
    .def("thermal_hall_spectrum", &state::thermal_hall_spectrum)
    .def("thermal_hall", &state::thermal_hall)
    .def("solve", &state::solve);
}
