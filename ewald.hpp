#pragma once
#include "common.hpp"
#include "model.hpp"
#include <memory>

constexpr double D0 = 0.05368151; // meV * A^3

double ewald_splitting(const unit_cell &cell);
mat3 ewald_S(double lambda, vec3 R);
mat3 ewald_K(double lambda, vec3 Q, vec3 approach);

struct ewald {
  spin_model<mat3,vec3> model;
  double lambda=0.;
  int cutoff=0;

  ewald() = default;
  ewald(spin_model<mat3,vec3> model, double lambda, int cutoff);

  mat3c eval(int alpha, int beta, vec3 q) const;
  mat3c eval(int alpha, int beta, vec3 q, vec3 approach) const;

  // One row per grid point, in Cartesian coordinates before applying
  // the moment maps. The origin here is the uniform, static tensor.
  size_t width() const { return 12 * pairs.size(); }
  void row(const vec3 &q, double *result) const;
  mat3c project(const double *row, int a, int b) const;
#ifndef SWIM_STUDIO
  std::shared_ptr<const vector<double>> grid_table(const vector<vec3> &q, int threads) const;
#endif

private:
  struct reduced;
  std::shared_ptr<const reduced> partial;
  struct image { vec3 R, G; };
  struct factor { double re, im, real_space[6]; };
  vector<image> images;
  vector<vec3> pairs;
  vector<factor> factors;
  double scale=0., prefactor=0., self=0.;
  size_t pair_index(int a,int b) const;
  void sum(const vec3 &q, const vec3 &approach, size_t first, size_t count, double *out) const;
  mat3c transform(const double *data, int a, int b) const;
};
