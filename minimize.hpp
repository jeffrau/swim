#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <vector>

struct classical_minimum {
  Eigen::MatrixXd order;
  double energy, initial_energy, residual, max_torque;
  int iterations, start;
  bool converged;
  int escapes;
  bool unstable;
};

namespace swim {

// Energy = sum_i field[i].u[i] + sum_b u[b.a]^T b.j u[b.b].
// Each entry contributes once, including when a == b. Include spin
// lengths in these coefficients. All directions are local unit vectors.
struct classical_bond {
  int a, b;
  Eigen::Matrix3d j;
};

struct classical_problem {
  std::vector<Eigen::Vector3d> field;
  std::vector<classical_bond> bonds;
};

// Rows of order are spin directions. An empty order requests a random
// first start. Set nearby to perturb the given order for the second start.
classical_minimum minimize_order(const classical_problem &problem,
    const Eigen::MatrixXd &order, double tol = 1e-14, int max_iter = 10000,
    int starts = 1, std::uint64_t seed = 0, bool nearby = false,
    const std::function<void(int, int)> &progress = {});

} // namespace swim
