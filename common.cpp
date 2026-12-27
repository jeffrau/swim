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
  vec3 nv = v.normalized();
  double theta = acos(nv.z());
  double phi  = atan2(nv.y(),nv.x());
  mat3 rot;
  rot = 
    Eigen::AngleAxisd(-theta,vec3(0,1,0))*
    Eigen::AngleAxisd(-phi,vec3(0,0,1));
  return rot;
}


double eq(double x,double y) {
  return fabs(x-y) < 1e-12;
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
