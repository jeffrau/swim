#pragma once
#include "bubbles.hpp"

namespace bubbles {
struct response_solution {
  vec shift;
  int iterations = 0;
  double residual = 0., gain = 0.;
};

// Static response on one centred Gaussian branch. Coordinates are those of
// quartic_grid. Conjugation makes this a REAL linear problem even when the
// coefficients are complex. No application changes the dressed state.
class quartic_response {
  const Batch &state;
  quartic_grid grid;
  Batch variation;
  vec zero;
  vector<mat> normal, anomalous;
public:
  explicit quartic_response(const Batch &b, const string &method);
  // A covariance source contributes contract(source) to the right hand
  // side. Independent changes of the self-energy can be added directly.
  vec contract(const Batch &source);
  // Return the covariance induced by a general quadratic perturbation.
  // References into this workspace last until the next response operation.
  const Batch &insert(const vector<mat> &a, const vector<mat> &p);
  // Lowest Ritz value sampled in the physical covariance metric.
  double curvature_probe();
  vec apply(const vec &shift);  // (I - Sigma_4 dG/dX) shift
  response_solution solve(const vec &rhs, double tol, int max_iter);
  // Real contraction per cell, with the same pairing convention as Q[X].
  double pair(const vec &shift, const Batch &source) const;
};
} // namespace bubbles
