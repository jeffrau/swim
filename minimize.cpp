#include "minimize.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace swim {
namespace {
using vec = Eigen::Vector3d;
using spins = std::vector<vec>;
using axes = Eigen::Matrix<double, 3, 2>;
constexpr double eps = std::numeric_limits<double>::epsilon();

// Work with the energy itself, including both derivatives of every
// quadratic term. In particular an image bond can have a == b.
struct search {
  const classical_problem &p;
  const int n;
  std::vector<double> scale, radial;
  spins u, gradient, tangent, direction, trial, delta;
  double torque, residual, norm2, change, slope;

  explicit search(const classical_problem &problem)
    : p(problem), n(p.field.size()), scale(n), radial(n), u(n), gradient(n),
      tangent(n), direction(n), trial(n), delta(n) {
    for (int i = 0; i < n; ++i)
      scale[i] = p.field[i].norm();
    for (const auto &b : p.bonds) {
      if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n)
        throw std::invalid_argument("Invalid classical bond endpoint");
      const double w = b.j.norm();
      scale[b.a] += w;
      scale[b.b] += w;
    }
    for (double s : scale)
      if (!std::isfinite(s)) throw std::invalid_argument("Nonfinite classical coupling");
  }

  double energy() const {
    // Small bond contributions can otherwise disappear below a large
    // background field energy. Keep this portable to Wasm double precision.
    double value = 0, correction = 0;
    auto add = [&](double term) {
      const double next = value + term;
      correction += std::abs(value) >= std::abs(term)
                      ? (value-next)+term : (term-next)+value;
      value = next;
    };
    for (int i = 0; i < n; ++i) add(p.field[i].dot(u[i]));
    for (const auto &b : p.bonds) add(u[b.a].dot(b.j * u[b.b]));
    value += correction;
    if (!std::isfinite(value)) throw std::runtime_error("Nonfinite classical energy");
    return value;
  }

  void differentiate(const spins &at) {
    gradient = p.field;
    for (const auto &b : p.bonds) {
      gradient[b.a] += b.j * at[b.b];
      gradient[b.b] += b.j.transpose() * at[b.a];
    }
  }

  void evaluate() {
    differentiate(u);
    residual = torque = norm2 = change = slope = 0;
    for (int i = 0; i < n; ++i) {
      radial[i] = u[i].dot(gradient[i]);
      if (!scale[i]) continue;
      const vec t = u[i].cross(gradient[i]);
      if (!t.allFinite()) throw std::runtime_error("Nonfinite spin torque");
      torque = std::max(torque, t.norm());
      residual = std::max(residual, t.norm()/scale[i]);
      const vec g = t.cross(u[i]);
      // Transport the previous direction to the current tangent space.
      direction[i] -= direction[i].dot(u[i]) * u[i];
      slope += g.dot(direction[i]);
      change += g.dot(g - tangent[i])/scale[i];
      norm2 += g.squaredNorm()/scale[i];
      tangent[i] = g;
    }
  }

  // Ambient quadratic form minus the Lagrange multipliers for |u_i| = 1.
  double curvature(const spins &v) const {
    double q = 0;
    for (int i = 0; i < n; ++i) q -= radial[i] * v[i].squaredNorm();
    for (const auto &b : p.bonds) q += 2*v[b.a].dot(b.j * v[b.b]);
    return q;
  }

  // For a finite spin displacement d, u.d = -d.d/2. Hence the expression
  // below is the exact energy change, even for a large step. Avoid both
  // subtracting nearly equal total energies and losing small rotations.
  double step(double t) {
    double linear = 0;
    for (int i = 0; i < n; ++i) {
      const vec v = t * direction[i];
      const double r = std::sqrt(1 + v.squaredNorm());
      delta[i] = (v - (v.squaredNorm()/(1+r))*u[i])/r;
      trial[i] = (u[i]+v).normalized();
      linear += tangent[i].dot(delta[i]);
    }
    return linear + .5*curvature(delta);
  }

  double largest() const {
    double m = 0;
    for (const auto &v : direction) m = std::max(m, v.norm());
    return m;
  }

  bool advance(double derivative) {
    const double m = largest(), c = curvature(direction);
    if (!(m > 0 && derivative < 0)) return false;
    // Limit each rotation to 45 degrees. Backtrack until Armijo holds.
    for (double t = c > 0 ? std::min(-derivative/c, 1/m) : 1/m; t*m >= eps; t *= .5)
      if (step(t) <= 1.e-4*t*derivative) {
        u.swap(trial);
        return true;
      }
    return false;
  }

  enum class status { stable, escape, unresolved };

  // A displacement along a null vector can cost exactly zero while
  // inducing a torque on another spin. For instance x1*(z2-1) starts
  // at cubic order around two parallel +z spins. Let the transverse
  // directions respond, always comparing to the original stationary
  // state. A flat symmetry orbit alone cannot justify changing domains.
  bool probe_flat(double t) {
    step(t);
    for (int sweep = 0; sweep < 4; ++sweep) {
      differentiate(trial);
      double linear = 0, bound = 0;
      for (int i = 0; i < n; ++i) {
        if (!scale[i]) continue;
        const vec g = trial[i].cross(gradient[i]).cross(trial[i]);
        trial[i] = (trial[i] - g/scale[i]).normalized();
        delta[i] = trial[i]-u[i];
        linear += tangent[i].dot(delta[i]);
        bound += scale[i]*delta[i].squaredNorm();
      }
      if (linear + .5*curvature(delta) < -64*eps*bound) return true;
    }
    return false;
  }

  // Test the two senses of a collective rotation. A negative eigenvalue
  // proves instability. For a numerically flat direction, only move on
  // evidence of a resolved higher-order decrease (e.g. a spinodal).
  status probe(const std::vector<axes> &basis, const Eigen::VectorXd &mode, bool negative) {
    for (int i = 0; i < n; ++i)
      direction[i] = basis[i] * mode.segment<2>(2*i);
    const double m = largest();
    if (!(m > 0) || !std::isfinite(m)) return negative ? status::unresolved : status::stable;
    double bound = 0;
    for (int i = 0; i < n; ++i) {
      direction[i] /= m;
      bound += scale[i]*direction[i].squaredNorm();
    }
    if (!negative)
      return probe_flat(.0625) || probe_flat(-.0625) ? status::escape : status::stable;
    for (double t = 1.; t >= 8*eps; t *= .5) {
      const double plus = step(t), minus = step(-t);
      if (std::min(plus, minus) < -32*eps*bound*t*t) {
        if (plus < minus) step(t);
        return status::escape;
      }
    }
    return status::unresolved;
  }

  // A torque test alone accepts collinear maxima and collective saddles.
  // Check every tangent direction at fixed cell, including inter-site
  // terms. A positive diagonal rescaling preserves the count of unstable
  // modes and keeps the roundoff threshold independent of energy units.
  status stability() {
    std::vector<axes> basis(n);
    std::vector<Eigen::Triplet<double>> entries;
    for (int i = 0; i < n; ++i) {
      if (!scale[i]) {
        basis[i].setZero();
        for (int k = 0; k < 2; ++k) entries.emplace_back(2*i+k, 2*i+k, 1.);
        continue;
      }
      basis[i].col(0) = u[i].unitOrthogonal();
      basis[i].col(1) = u[i].cross(basis[i].col(0));
      basis[i] /= std::sqrt(scale[i]);
      for (int k = 0; k < 2; ++k) entries.emplace_back(2*i+k, 2*i+k, -radial[i]/scale[i]);
    }
    for (const auto &b : p.bonds) {
      const Eigen::Matrix2d block = basis[b.a].transpose()*b.j*basis[b.b];
      for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        entries.emplace_back(2*b.a+i, 2*b.b+j, block(i,j));
        entries.emplace_back(2*b.b+j, 2*b.a+i, block(i,j));
      }
    }
    Eigen::SparseMatrix<double> h(2*n, 2*n);
    h.setFromTriplets(entries.begin(), entries.end());
    constexpr double noise = 128*eps;
    if (n <= 64) {
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig{Eigen::MatrixXd(h)};
      if (eig.info() != Eigen::Success) return status::unresolved;
      for (int k = 0; k < 2*n && eig.eigenvalues()[k] <= noise; ++k) {
        const auto result = probe(basis, eig.eigenvectors().col(k), eig.eigenvalues()[k] < -noise);
        if (result != status::stable) return result;
      }
      return status::stable;
    }

    // Avoid a dense eigensystem for large cells. If P(H+eI)P^T = LDL^T
    // has a negative pivot k, P^T L^{-T} e_k is a downhill direction.
    // The tiny positive shift separates exact symmetry zeros from saddles.
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor;
    for (double shift : {noise, 2*noise, 4*noise}) {
      factor.setShift(shift);
      factor.compute(h);
      if (factor.info() != Eigen::Success || !factor.vectorD().allFinite()) continue;
      const auto pivots = factor.vectorD();
      Eigen::Index k;
      const bool negative = pivots.minCoeff(&k) < 0;
      // Also check nearly null directions for higher-order instabilities.
      // D_kk = x^T (H + shift I) x, so compare to the norm of x after
      // back substitution, not the magnitude of an individual pivot.
      for (int j = negative ? int(k) : 0; j < 2*n; ++j) {
        if (pivots[j] > 4*n*shift) continue;
        Eigen::VectorXd x = Eigen::VectorXd::Unit(2*n, j);
        factor.matrixU().solveInPlace(x);
        if (pivots[j] <= (shift+noise)*x.squaredNorm() &&
            probe(basis, factor.permutationPinv()*x, negative) == status::escape)
          return status::escape;
        if (negative) break;
      }
      if (!negative) return status::stable;
    }
    return status::unresolved;
  }

  classical_minimum relax(double tol, int limit) {
    classical_minimum result{};
    result.initial_energy = energy();
    std::fill(direction.begin(), direction.end(), vec::Zero());
    std::fill(tangent.begin(), tangent.end(), vec::Zero());
    double prev = 0;
    for (;;) {
      evaluate();
      if (residual <= tol) {
        const auto state = stability();
        if (state == status::stable) {
          result.converged = true;
          break;
        }
        if (state == status::unresolved || result.iterations == limit) {
          result.unstable = true;
          break;
        }
        u.swap(trial);
        ++result.escapes;
        prev = 0;
        std::fill(direction.begin(), direction.end(), vec::Zero());
      } else {
        if (result.iterations == limit) break;
        // Preconditioned Polak-Ribiere+, restarting on loss of descent.
        double beta = prev > 0 ? std::max(0., change/prev) : 0.;
        if (beta*slope >= norm2) beta = 0;
        for (int i = 0; i < n; ++i) if (scale[i])
          direction[i] = beta*direction[i] - tangent[i]/scale[i];
        if (!advance(beta*slope - norm2)) {
          for (int i = 0; i < n; ++i) if (scale[i]) direction[i] = -tangent[i]/scale[i];
          if (!advance(-norm2)) break;
        }
        prev = norm2;
      }
      ++result.iterations;
    }
    result.energy = energy();
    result.order.resize(n,3);
    for (int i = 0; i < n; ++i) result.order.row(i) = u[i].transpose();
    result.residual = residual;
    result.max_torque = torque;
    return result;
  }
};
} // namespace

classical_minimum minimize_order(const classical_problem &problem, const Eigen::MatrixXd &order,
    double tol, int max_iter, int starts, std::uint64_t seed, bool nearby,
    const std::function<void(int,int)> &progress) {
  if (problem.field.empty() || problem.field.size() > std::numeric_limits<int>::max()/2 ||
      starts < 1 || max_iter < 0 || !(tol > 0 && std::isfinite(tol)))
    throw std::invalid_argument("Invalid classical minimization settings");
  search solver(problem);
  const bool supplied = order.rows() != 0;
  if (supplied && (order.rows() != solver.n || order.cols() != 3))
    throw std::invalid_argument("Expected a direction for each spin");
  std::mt19937_64 rng(seed);
  auto uniform = [&]() { return (rng() >> 11)*0x1.0p-53; };
  double slack = 0;
  for (double scale : solver.scale) slack += 64*eps*scale;
  classical_minimum best{};
  for (int start = 0; start < starts; ++start) {
    if (progress) progress(start, starts);
    for (int i = 0; i < solver.n; ++i) {
      vec &v = solver.u[i];
      if (supplied) {
        v = order.row(i).transpose();
        const double norm = v.norm();
        if (!(norm > 0 && std::isfinite(norm))) throw std::invalid_argument("Invalid spin direction");
        v /= norm;
        if (!start || !solver.scale[i]) continue;
      }
      const double z = 2*uniform()-1, r = std::sqrt(1-z*z), phi = 2*std::acos(-1.)*uniform();
      const vec random(r*std::cos(phi), r*std::sin(phi), z);
      if (supplied && nearby && start == 1) v = (v + .08*random).normalized();
      else v = random;
    }
    auto trial = solver.relax(tol, max_iter);
    trial.start = start;
    if (start) trial.initial_energy = best.initial_energy;
    if (!start || (trial.converged && !best.converged) ||
        (trial.converged == best.converged && trial.energy < best.energy-slack))
      best = std::move(trial);
  }
  return best;
}
} // namespace swim
