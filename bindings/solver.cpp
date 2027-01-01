#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <mutex>
#include "input.hpp"
#include <swim/solver.hpp>

namespace py = pybind11;
namespace {
using swim::grid;
using swim::curvature_method;
using row_matrix = Eigen::Matrix<complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

curvature_method method(bool plaquette) {
  return plaquette ? curvature_method::plaquette : curvature_method::velocity;
}

using swim::energy_selection;

struct state {
  std::unique_ptr<swim::solver> solver;
  std::mutex mutex;

  explicit state(std::unique_ptr<swim::solver> s) : solver(std::move(s)) {}

  state(model_input model, double spin, grid l, int threads, double pinning,
        bool dipolar, double ew_lambda, int ew_cutoff, double temperature = 0.,
        string diagrams = "auto", bool linear = false, string self_consistent = "",
        double mu = 0., double mixing = .5, double mf_tol = 1.e-8, int mf_iter = 1000,
        string quartic_sum = "auto", string statistics = "quantum",
        string broadening = "legacy", bool refine_green = false, string quartic_solver = "auto",
        bool auto_pinning = false, bool vertex_product = false,
        string corrections = "auto", string tadpole = "auto", string resummation = "dyson") {
    py::gil_scoped_release release;
    validate_exchanges(model.h);
    swim::settings options{l, spin, threads, pinning, dipolar, ew_lambda, ew_cutoff,
                             temperature, diagrams, linear, self_consistent, mu, mixing, mf_tol,
                             mf_iter, quartic_sum, statistics, broadening, refine_green, quartic_solver};
    options.auto_pinning = auto_pinning;
    options.vertex_product = vertex_product;
    options.corrections = corrections;
    options.tadpole = tadpole;
    options.resummation = resummation;
    solver = std::make_unique<swim::solver>(model.h, model.order, options);
  }

  template<class operation>
  auto locked(operation run) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    return run(*solver);
  }

  auto zero_modes(vec3 approach, bool require_gap) {
    auto r = locked([&](auto &s) { return s.zero_modes(approach, require_gap); });
    py::list points;
    for (const auto &p : r.points)
      points.append(py::make_tuple(p.index, p.nullity, p.singular, p.tolerance));
    return py::make_tuple(points, r.minimum_index, r.minimum, r.first_positive,
                          r.unstable, r.suggested, r.trial_gap, r.trial_density, r.reason);
  }

  auto thermodynamics(vec3 approach) {
    auto e = locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.thermodynamics();
    });
    return py::make_tuple(e.classical, e.normal_ordering, e.zero_point, e.thermal, e.total());
  }

  auto interacting_thermodynamics(vec3 approach) {
    auto e = locked([&](auto &s) {
      s.prepare(approach);
      return s.interacting_thermodynamics();
    });
    const auto &h = e.harmonic;
    return py::make_tuple(h.classical, h.normal_ordering, h.zero_point, h.thermal,
                          e.quartic, e.tadpole, e.three_magnon);
  }

  auto thermal_properties(vec3 approach, bool interacting) {
    auto e = locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.thermal_properties(interacting);
    });
    auto values = [](const swim::thermal_values &t) {
      return py::make_tuple(t.free_energy, t.internal_energy, t.entropy, t.heat_capacity);
    };
    return py::make_tuple(values(e.harmonic), values(e.quartic),
                          values(e.tadpole), values(e.three_magnon));
  }

  auto quartic_thermodynamics(vec3 approach) {
    auto e = locked([&](auto &s) {
      s.prepare(approach);
      return s.quartic_thermodynamics();
    });
    const auto &g = e.gaussian;
    return py::make_tuple(g.classical, g.normal_ordering, g.zero_point, g.thermal, e.counterterm);
  }

  auto quartic_thermal_properties(vec3 approach, double tol, int max_iter) {
    auto t = locked([&](auto &s) {
      s.prepare(approach);
      return s.quartic_thermal_properties(tol,max_iter);
    });
    const auto &g = t.energy.gaussian;
    return py::make_tuple(py::make_tuple(g.classical,g.normal_ordering,g.zero_point,
                                         g.thermal,t.energy.counterterm),
                          t.internal_energy,t.entropy,t.heat_capacity,t.fixed_heat_capacity,
                          t.response_heat_capacity,t.response_iterations,
                          t.response_residual,t.response_gain);
  }

  auto quartic_internal_energy(vec3 approach) {
    return locked([&](auto &s) { s.prepare(approach); return s.quartic_internal_energy(); });
  }

  auto quartic_entropy(vec3 approach) {
    return locked([&](auto &s) { s.prepare(approach); return s.quartic_entropy(); });
  }

  auto convergence(vec3 approach) {
    const auto h = locked([&](auto &s) {
      s.prepare(approach);
      return s.convergence();
    });
    return py::make_tuple(h.residuals, h.rejected, h.backtracks, h.restarts);
  }

  auto site_averages(vec3 approach) {
    auto m = locked([&](auto &s) {
      s.prepare(approach);
      return s.site_averages();
    });
    return py::make_tuple(m.density, m.longitudinal, m.fraction, m.one, m.pair, m.spin, m.moment);
  }

  auto perturbative_averages(vec3 approach, bool matrices) {
    auto m = locked([&](auto &s) {
      s.prepare(approach);
      return s.perturbative_averages(matrices);
    });
    return py::make_tuple(m.magnitude, m.density, m.pair, m.one, m.magnitude_correction,
                          m.density_correction, m.pair_correction, std::move(m.normal),
                          std::move(m.anomalous), std::move(m.normal_correction),
                          std::move(m.anomalous_correction));
  }

  auto modes(vec3 q, vec3 approach, const mat &vertex) {
    auto m = locked([&](auto &s) { return s.projected_modes(q, approach, vertex); });
    return py::make_tuple(m.energies, m.gain_energies, m.x, m.y, m.amplitudes,
                          m.weights, m.gain_weights, m.equal_time);
  }

  static auto channel(const vector<swim::optical_matrix> &values) {
    const int bins = int(values.size());
    py::array_t<complex> array({bins,6,6});
    auto out = array.mutable_unchecked<3>();
    for (int b=0; b<bins; ++b)
      for (int i=0; i<6; ++i)
        for (int j=0; j<6; ++j)
          out(b,i,j) = values[b](i,j);
    return array;
  }

  auto perturbative_raman(vec3 approach, double lo, double hi, int bins, double delta) {
    auto r = locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.perturbative_raman(lo,hi,bins,delta);
    });
    return py::make_tuple(r.energy, r.edges, channel(r.order_s3), channel(r.order_s2),
                          r.mean, r.zero_energy_weight, r.zeroth_moment, r.first_moment);
  }

  auto harmonic_raman(vec3 approach, double lo, double hi, int bins, double delta) {
    auto r = locked([&](auto &s) {
      s.prepare_harmonic(approach);
      return s.harmonic_raman(lo,hi,bins,delta);
    });
    return py::make_tuple(r.energy, r.edges, channel(r.one_magnon), channel(r.magnon_pair),
                          channel(r.thermal_scattering), r.mean, r.zero_energy_weight,
                          r.zeroth_moment, r.first_moment);
  }

  mat3c harmonic_structure_factor(vec3 q, vec3 approach) {
    return locked([&](auto &s) { return s.harmonic_structure_factor(q, approach); });
  }

  auto static_structure_factor(grid q, vec3 approach, bool include_bragg, bool sites, bool moments) {
    auto r = locked([&](auto &s) {
      s.prepare(approach);
      return s.static_structure_factor(q,include_bragg,sites,moments);
    });
    return py::make_tuple(std::move(r.tt),std::move(r.ll),std::move(r.tl),std::move(r.bragg));
  }

  auto first_moment(grid q, vec3 approach, bool sites, bool moments, bool symmetrized) {
    auto r = locked([&](auto &s) {
      s.prepare(approach);
      return s.first_moment(q, sites, moments, symmetrized);
    });
    return py::make_tuple(std::move(r.tt), std::move(r.ll), std::move(r.tl));
  }

  auto mori_static_susceptibility(grid q, vec3 approach, bool sites, bool moments) {
    auto r = locked([&](auto &s) {
      s.prepare(approach);
      return s.mori_static_susceptibility(q, sites, moments);
    });
    return py::make_tuple(std::move(r.tt), std::move(r.ll), std::move(r.tl));
  }

  auto static_susceptibility(grid q, vec3 approach, bool sites, bool moments) {
    auto r = locked([&](auto &s) {
      s.prepare(approach);
      return s.static_susceptibility(q, sites, moments);
    });
    return py::make_tuple(std::move(r.tt), std::move(r.ll), std::move(r.tl));
  }

  auto susceptibility(grid q, vec3 approach, const vector<double> &energy, double delta,
                      bool sites, bool moments) {
    auto r = locked([&](auto &s) {
      s.prepare(approach);
      return s.susceptibility(q, energy, delta, sites, moments);
    });
    auto tensor = [](const vector<mat> &values) {
      const auto width = values.front().rows();
      py::array_t<complex> out({py::ssize_t(values.size()), width, width});
      for (size_t i = 0; i < values.size(); ++i)
        Eigen::Map<row_matrix>(out.mutable_data(i), width, width) = values[i];
      return out;
    };
    return py::make_tuple(tensor(r.tt), tensor(r.ll), tensor(r.tl));
  }

  auto stability(grid q, vec3 approach, const string &name) {
    swim::stability_level level;
    if(name=="harmonic") level=swim::stability_level::harmonic;
    else if(name=="quartic") level=swim::stability_level::quartic;
    else if(name=="dressed") level=swim::stability_level::dressed;
    else throw std::invalid_argument("Choose harmonic, quartic or dressed stiffness");
    auto r=locked([&](auto &s){return s.stability(q,level,approach);});
    return py::make_tuple(std::move(r.eigenvalues),std::move(r.eigenvectors),std::move(r.nambu));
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
                  double delta, bool diagnostics, const energy_selection *selection) {
    if (selection && diagnostics)
      throw std::invalid_argument("Diagnostics need the full spectrum.");
    if (nw < 2 || nraw < nw || !(lo < hi && delta > 0) || !approach.allFinite())
      throw std::invalid_argument("Invalid spectrum request");
    const bool integrate = selection && selection->bands();
    if (selection) nw = integrate ? selection->bands() : selection->selected();
    const int width = 3*solver->sites().size();
    py::array_t<complex> raw({3,nw,width,width});
    auto data = raw.mutable_data();
    swim::spectrum response;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex);
      solver->prepare(approach);
      if (integrate) {
        auto bands = solver->bands(q, *selection, delta);
        response.tt = std::move(bands.tt);
        response.ll = std::move(bands.ll);
        response.tl = std::move(bands.tl);
      } else if (selection) {
        response = solver->sample(q, selection->frequencies(), delta);
      } else {
        response = solver->point(q, lo, hi, nraw, delta, diagnostics ? nw : 0);
      }
      // Both grids span [lo, hi). Map by index so roundoff at an exact
      // boundary cannot move a sample into the preceding bin.
      const size_t stride = size_t(width)*width;
      std::fill_n(data, 3*size_t(nw)*stride, complex{});
      const vector<mat> *channels[] = {&response.tt, &response.ll, &response.tl};
      for (size_t i = 0; i < response.tt.size(); ++i) {
        const int w = integrate ? int(i) : selection ? selection->bin(i) : std::int64_t(i) * nw / nraw;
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
  py::class_<energy_selection>(m,"energy_selection",py::module_local())
    .def(py::init<double,double,int,int,const vector<int>&>())
    .def(py::init<double,double,int,int,const vector<int>&,const matd&>())
    .def_property_readonly("frequencies", &energy_selection::frequencies);
  py::class_<state>(m,"state",py::module_local())
    .def(py::init<model_input,double,grid,int,double,bool,double,int,double,string,bool,
                  string,double,double,double,int,string,string,string,bool,string,bool,bool,string,string,string>(),
         py::arg("model"), py::arg("spin"), py::arg("grid"), py::arg("threads"),
         py::arg("pinning"), py::arg("dipolar"), py::arg("ew_lambda"), py::arg("ew_cutoff"),
         py::arg("temperature") = 0., py::arg("diagrams") = "auto", py::arg("linear") = false,
         py::arg("self_consistent") = "", py::arg("mu") = 0., py::arg("mixing") = .5,
         py::arg("mf_tol") = 1.e-8, py::arg("mf_iter") = 1000, py::arg("quartic_sum") = "auto",
         py::arg("statistics") = "quantum", py::arg("broadening") = "legacy", py::arg("refine_green") = false,
         py::arg("quartic_solver") = "auto", py::arg("auto_pinning") = false,
         py::arg("vertex_product") = false, py::arg("corrections") = "auto",
         py::arg("tadpole") = "auto", py::arg("resummation") = "dyson")
    .def("relax_order", [](state &s, vec3 a, double tol, int limit) {
      auto r=s.locked([&](auto &v) { return v.relax_order(a,tol,limit); });
      return py::make_tuple(r.order,r.gradient,r.energies,r.residuals,r.rejected,
                            r.angular_minimum,r.covariance_probe);
    })
    .def("order_gradient", [](state &s, vec3 a) {
      return s.locked([&](auto &v) { return v.order_gradient(a); });
    })
    .def("reference", [](state &s, vec3 a) {
      auto r=s.locked([&](auto &v) { v.prepare(a); return v.reference(); });
      return py::make_tuple(r.classical,r.fluctuation,r.remaining,r.displacement,r.residual);
    })
    .def("reference_shift", [](state &s, grid q, vec3 a) {
      return s.locked([&](auto &v) { v.prepare(a); return v.reference_shift(q); });
    })
    .def("with_corrections", [](state &s, vec3 a, string corrections, string tadpole) {
      return std::make_unique<state>(s.locked([&](auto &v) {
        v.prepare(a);
        return v.with_corrections(corrections,tadpole);
      }));
    })
    .def_property_readonly("pinning", [](const state &s) { return s.solver->pinning(); })
    .def("zero_modes", &state::zero_modes)
    .def_property_readonly("diagram_path", [](state &s) {
      return s.locked([](auto &solver) { return solver.diagram_path(); });
    })
    .def_property_readonly("order", [](const state &s) { return s.solver->order(); })
    .def_property_readonly("ep", [](const state &s) { return s.solver->ep(); })
    .def_property_readonly("backend", [](const state &) { return swim::solver::backend(); })
    .def("thermodynamics", &state::thermodynamics)
    .def("thermal_properties", &state::thermal_properties)
    .def("interacting_thermodynamics", &state::interacting_thermodynamics)
    .def("quartic_thermodynamics", &state::quartic_thermodynamics)
    .def("quartic_thermal_properties", &state::quartic_thermal_properties)
    .def("quartic_internal_energy", &state::quartic_internal_energy)
    .def("quartic_entropy", &state::quartic_entropy)
    .def("site_averages", &state::site_averages)
    .def("perturbative_averages", &state::perturbative_averages)
    .def("convergence", &state::convergence)
    .def("preserves_quartic", [](state &s,const Eigen::Matrix3i &action,const vector<int> &sites,
                                 const vector<Eigen::Vector3i> &offsets,const vector<mat3> &spin,double tolerance) {
      return s.locked([&](auto &solver) {
        return solver.preserves_quartic(action,sites,offsets,spin,tolerance);
      });
    })
    .def("modes", &state::modes, py::arg("q"), py::arg("approach"), py::arg("vertex")=mat{})
    .def("harmonic_raman", &state::harmonic_raman)
    .def("perturbative_raman", &state::perturbative_raman)
    .def("harmonic_structure_factor", &state::harmonic_structure_factor)
    .def("static_structure_factor", &state::static_structure_factor)
    .def("first_moment", &state::first_moment)
    .def("mori_static_susceptibility", &state::mori_static_susceptibility)
    .def("static_susceptibility", &state::static_susceptibility)
    .def("susceptibility", &state::susceptibility)
    .def("stability", &state::stability)
    .def("quasiparticles", &state::quasiparticles)
    .def("self_energy", &state::self_energy)
    .def("berry_curvature", &state::berry_curvature)
    .def("chern_number", &state::chern_number)
    .def("thermal_hall_spectrum", &state::thermal_hall_spectrum)
    .def("thermal_hall", &state::thermal_hall)
    .def("solve", &state::solve, py::arg("q"), py::arg("approach"), py::arg("lo"),
         py::arg("hi"), py::arg("nw"), py::arg("nraw"), py::arg("delta"),
         py::arg("diagnostics"), py::arg("selection") = nullptr);
}
