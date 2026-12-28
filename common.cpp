#include "common.hpp"

double rnd() {
  return (double)rand()/(double)RAND_MAX*2.0-1.0;
}

std::ifstream::pos_type filesize(const char* filename) {
    std::ifstream in(filename, std::ifstream::ate | std::ifstream::binary);
    return in.tellg(); 
}

std::string chop_end(std::string s) {
  return s.substr(0,s.size()-1);
}

mat3 rot_to_z_axis (vec3 v) {
  // Spherical frame (e_theta, e_phi, e_r) without an angle round trip.
  const vec3 z = v.normalized();
  const double r = std::hypot(z.x(),z.y());
  const vec3 y = r == 0. ? vec3(0,1,0) : vec3(-z.y()/r,z.x()/r,0);
  mat3 rot;
  rot.row(0) = y.cross(z);
  rot.row(1) = y;
  rot.row(2) = z;
  return rot;
}


double eq(double x,double y,double tol) {
  return fabs(x-y) < tol;
}

mat chop(mat m,double tol) {
  for (int i = 0; i < m.rows(); i++) {
    for (int j = 0; j < m.cols(); j++) {
      complex z = m(i,j);
      double x = std::real(z);
      double y = std::imag(z);
      if (eq(x,0.0,tol)) {x = 0.0;}
      if (eq(y,0.0,tol)) {y = 0.0;}
      m(i,j) = x+I*y;
    }
  }
  return m;
}

mat chop(mat m) {
  return chop(m,1e-12);
}

double chop(double x) {
  return (eq(x,0.0,1e-12) ? 0.0 : x);
}

vec3 chop(vec3 v) {
  return vec3(chop(v.x()),chop(v.y()),chop(v.z()));
}
