#pragma once
#include <swim/solver.hpp>
#include <cmath>
#include <limits>

// Small, restarted inverse-Jacobian updates for the quartic equation
// r(x) = F(x) - x = 0. Store the operator G mapping the residual to a
// step, so G starts at mixing*I and satisfies G dr = -dx. The map uses
// conjugation: it is real-linear, not complex-linear.
namespace swim::detail {
class quartic_steps {
  struct update { vec u, v; };
  vector<update> history;
  const bool anderson;
  const double mixing;
  vec base, residual;
  double error = 0.;
  int halvings = 0;

  static double dot(const vec &a, const vec &b) {
    return a.dot(b).real();
  }

  vec apply(const vec &r) const {
    vec step = mixing*r;
    for (const auto &h : history) step += dot(h.v,r)*h.u;
    return step;
  }

  void restart(convergence_data &log) {
    if (!history.empty()) ++log.restarts;
    history.clear();
  }

  void observe(const vec &r, convergence_data &log) {
    // Bound memory independently of the number of iterations, including
    // the long-range case where each vector spans the momentum grid.
    if (history.size() == 6) restart(log);
    vec y = r-residual;
    const double length = y.norm();
    if (!(length > 32*std::numeric_limits<double>::epsilon()*residual.norm())) {
      restart(log);
      return;
    }
    vec v = y;
    if (anderson) {
      // Type-II Anderson. Reorthogonalize the new residual difference
      // against the previous ones, preserving all independent secants.
      for (int pass = 0; pass < 2; ++pass)
        for (const auto &h : history) v -= dot(h.v,v)*h.v;
      if (v.norm() <= 1.e-7*length) {
        restart(log);
        v = y;
      }
    }
    // Without orthogonalization this is Broyden's second (inverse
    // least-change) update. Both forms impose the most recent secant.
    v.normalize();
    vec u = ((base-x)-apply(y))/dot(v,y);
    if (!u.allFinite() || !v.allFinite()) {
      restart(log);
      return;
    }
    history.push_back({std::move(u),std::move(v)});
  }

public:
  vec x;
  quartic_steps(const settings &s, vec initial)
      : anderson(s.quartic_solver == "anderson"), mixing(s.mixing), x(std::move(initial)) {}

  void next(vec r, double norm, convergence_data &log) {
    halvings = 0;
    if (base.size()) {
      if (!history.empty() && norm > error) {
        // A stable extrapolation can still be a poor nonlinear step.
        // Discard this trial entirely and retry from the last accepted x.
        ++log.rejected;
        restart(log);
        x = base + mixing*residual;
        return;
      }
      observe(r,log);
    }
    base = std::move(x);
    residual = std::move(r);
    error = norm;
    // In particular, the scalar secant step can head back to a repelling
    // fixed point even as mixing moves away from it. Require a component
    // along the mixed step. This does not prove uniqueness of the root.
    const vec step = apply(residual);
    x = base + step;
    if (!history.empty() &&
        (!(dot(step,residual) > 0.) || !x.allFinite() || x == base)) {
      restart(log);
      x = base + mixing*residual;
    }
  }

  // An inadmissible Hamiltonian never reaches the eigensolver. Return to
  // the mixed step first, then halve it while retaining the same target.
  bool backtrack(convergence_data &log) {
    if (!base.size()) return false;
    ++log.backtracks;
    if (!history.empty()) {
      restart(log);
      x = base + mixing*residual;
    } else {
      if (++halvings >= std::numeric_limits<double>::digits) return false;
      x = base + std::ldexp(mixing,-halvings)*residual;
    }
    return x != base;
  }
};
} // namespace swim::detail
