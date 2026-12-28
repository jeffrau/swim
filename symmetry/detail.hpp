#pragma once
#include <swim/symmetry.hpp>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>

namespace swim::symmetry::detail {
inline double clean(double x) {
  return std::abs(x-std::round(x)) < 1.e-10 ? std::round(x) : x;
}
inline vector wrap(vector v,int d) {
  for (int i=0;i<d;++i) { double x=clean(v[i]); v[i]=x-std::floor(x); }
  return v;
}
inline index shifts(const vector &v,int d) {
  if (!v.allFinite() || v.cwiseAbs().maxCoeff()>1.e9)
    throw error("shift","Position exceeds integer image range");
  index a=index::Zero();
  for(int i=0;i<d;++i) a[i]=int(std::round(v[i]));
  return a;
}
inline bool equivalent(const vector &a,const vector &b,int d) {
  return (a-b-shifts(a-b,d).cast<double>()).norm()<1.e-7;
}
inline bool rotation(const matrix &r) {
  return r.allFinite() && (r*r.transpose()-matrix::Identity()).norm()<1.e-8;
}
inline matrix axial(const matrix &r) { return r.determinant()<0 ? -r : r; }
inline matrix outer(const matrix &r,const matrix &x) { return r*x*r.transpose(); }
void assign_actions(crystal &c);
// Editor adapters share the same metric fit, candidate order and Hamiltonian
// checks as the public entry points. No editor state is stored in the library.
std::optional<crystal> fit_metric(const hamiltonian &,const group &,const matrix &,double,parameters &);
crystal recover_candidate(const hamiltonian &,const matrix &,double,int skip,parameters &);
bool preserves_cluster(const hamiltonian &,const matrix &,double);
std::vector<int> declared_operations(const hamiltonian &,double);
}
