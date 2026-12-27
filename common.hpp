#pragma once

#include <cassert>
#include <cstdlib>
#include <vector>
#include <deque>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <algorithm>
#include <functional>
#include <utility>
#include <tuple>
#include <map>

#include <bitset>
#include <cmath>
#include <Eigen/Dense>

#include <complex>

#include <iostream>
#include <chrono>
#include <ctime>

#include <random>
#include "randutils.hpp"
#include "pcg_random.hpp"



#include <thread>
#include <omp.h>

typedef char int8;
typedef short int16;
typedef int int32;
typedef long int64;

typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef unsigned long uint64;

typedef float float32;
typedef double float64;

typedef int32 site_t;
typedef int8   index_t;
typedef int8   state_t;

typedef std::complex<float64> complex;

using std::abs; using std::conj; using std::arg;
typedef std::complex<double> complex;
using std::function; 
using std::map;

typedef Eigen::Vector3d vec3;
typedef Eigen::Matrix3d mat3;
typedef Eigen::MatrixXcd mat;
typedef Eigen::VectorXcd vec;

typedef Eigen::Vector3cd vec3c;
typedef Eigen::Matrix3cd mat3c;

typedef Eigen::MatrixXd matd;
typedef Eigen::VectorXd vecd;

const complex I = complex(0,1);

const float64 pi = 3.14159265358979323846264338327950288419L;

const float64 tol = 1e-12;

using std::cout; using std::string; using std::conj;
using std::endl; using std::to_string;
using std::real; using std::ifstream; using std::pair;

using std::vector; using std::deque;using std::fill; using std::max; using std::min;
using std::tie; using std::get; using std::tuple; using std::ignore;
using std::count_if; using std::find_if; using std::swap;

typedef randutils::random_generator<pcg32> rng_t;

template<typename T>
vector<T> linspace(T x1, T x2, int n) {
  T dx = (x2-x1)/(double)n;
  vector<T> xs(n);
  for (int i = 0; i < n; i++) {
    const T x = x1 + dx*(double)i;
    xs[i] = x;
  }
  return xs;
}
template<typename T>
vector<T> logspace(T x1, T x2, int n) {
  T f = pow(x2/x1,1.0/(double)n);
  vector<T> xs(n);
  xs[0] = x1;
  for (int i = 1; i < n; i++) {    
    xs[i] = xs[i-1]*f;
  }
  return xs;
}

mat3 rot_to_z_axis (vec3 v);

vec3 chop(vec3 m);
mat chop(mat m);
mat chop(mat m,double tol);

std::ifstream::pos_type filesize(const char* filename);
std::string chop_end(std::string s);
