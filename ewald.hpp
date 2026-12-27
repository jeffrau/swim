#include "common.hpp"
#include "model.hpp"

constexpr double D0 = 0.05368151; // meV * A^3

mat3 ewald_S(double lambda, vec3 R);
mat3 ewald_K(double lambda,vec3 Q);

struct ewald {
  spin_model<mat3,vec3> model;
  double lambda; int cutoff;
  vector<vector<vector<vector<vector<mat3>>>>> table;

  ewald();
  ewald(spin_model<mat3,vec3> model,double lambda,int cutoff);

  mat3c eval(int alpha,int beta,vec3 q);
  mat3c eval(int alpha,int beta,vec3 q,vec3 approach);

};


#pragma once
