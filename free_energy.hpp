#pragma once
#include <cmath>
#include <cstddef>
#include <type_traits>

#ifdef __CUDACC__
#define swim_hd __host__ __device__
#else
#define swim_hd
#endif

namespace bubbles::free_sum {
// The same signed legs, Bose factors and momentum addition on both devices.
// A mode annihilator contributes (x,y) to (a,a†) and u to the transverse
// exchange field at the site of the density operator.
struct scalar {
  double r, i;
  swim_hd scalar operator+(scalar b) const { return {r+b.r, i+b.i}; }
  swim_hd scalar operator*(scalar b) const { return {r*b.r-i*b.i, r*b.i+i*b.r}; }
  swim_hd scalar conj() const { return {r,-i}; }
  swim_hd double norm() const { return r*r+i*i; }
};

struct leg {
  scalar x, y, u;
  swim_hd leg creation() const { return {y.conj(),x.conj(),u.conj()}; }
};

// The components are f, tau f' and tau^2 f''. The coefficients for each
// mode are prepared once on the host. No differentiation of the vertex.
struct jet {
  double f, d, dd;
  swim_hd jet operator+(jet b) const { return {f+b.f,d+b.d,dd+b.dd}; }
  swim_hd jet operator-(jet b) const { return {f-b.f,d-b.d,dd-b.dd}; }
  swim_hd jet operator*(jet b) const {
    return {f*b.f,d*b.f+f*b.d,dd*b.f+2.*d*b.d+f*b.dd};
  }
  swim_hd jet operator*(double a) const { return {f*a,d*a,dd*a}; }
  swim_hd jet operator/(double a) const { return {f/a,d/a,dd/a}; }
  swim_hd jet &operator+=(jet b) { return *this = *this+b; }
};
swim_hd inline jet operator+(double a, jet b) { return {a+b.f,b.d,b.dd}; }
swim_hd inline jet operator*(double a, jet b) { return b*a; }

template<class T> struct mode {
  double e;
  T f;
};

template<class T> struct tables {
  int n, l1, l2, l3;
  double tau;
  bool classical;
  const mode<T> *modes;
  const leg *legs;

  // The imaginary-time integral for a+b -> c. Use the larger product
  // and detailed balance. The beta limit includes exact degeneracies.
  swim_hd T scattering(mode<T> a, mode<T> b, mode<T> c) const {
    if (classical) return a.f*b.f*(c.f/tau);
    const double d = a.e + b.e - c.e;
    const T w = d >= 0. ? (1.+a.f)*(1.+b.f)*c.f : a.f*b.f*(1.+c.f);
    if constexpr (std::is_same_v<T,double>) {
      if (w == 0.) return 0.;
      return d == 0. ? w/tau : w*(-expm1(-fabs(d)/tau)/fabs(d));
    } else {
      // (1-exp(-x))/|d| has a regular limit, including both derivatives.
      if (d == 0.) return w*jet{1.,-1.,2.}/tau;
      const double x = fabs(d)/tau;
      const double e = exp(-x);
      return w*jet{-expm1(-x)/fabs(d), -e/tau, e ? (2.-x)*e/tau : 0.};
    }
  }

  swim_hd T creation(mode<T> a, mode<T> b, mode<T> c) const {
    if (classical) return a.f*b.f*(c.f/tau);
    return (1.+a.f+b.f+c.f+a.f*b.f+a.f*c.f+b.f*c.f)/(a.e+b.e+c.e);
  }

  swim_hd static int add(int a, int b, int l) { return a >= l-b ? a-(l-b) : a+b; }
  swim_hd static int neg(int a, int l) { return a ? l-a : 0; }

  // Ordered modes i,j have momenta q,p. Third leg annihilates at -q-p
  // or creates at q+p. Summing one triangle with multiplicities leaves
  // the 1/3! and 1/2! symmetry factors valid also for identical modes.
  swim_hd T pair(size_t i, size_t j) const {
    int q = int(i/n), p = int(j/n);
    const int z = add(q%l3,p%l3,l3);
    q /= l3; p /= l3;
    const int y = add(q%l2,p%l2,l2), x = add(q/l2,p/l2,l1);
    const size_t k = size_t((x*l2+y)*l3+z)*n;
    const size_t mk = size_t((neg(x,l1)*l2+neg(y,l2))*l3+neg(z,l3))*n;
    T result{};
    for (int t=0; t<n; ++t) {
      scalar source{}, decay{};
      for (int s=0; s<n; ++s) {
        const leg a = legs[i*n+s], b = legs[j*n+s], c = legs[(mk+t)*n+s];
        const scalar xy = a.x*b.y+a.y*b.x;
        const scalar ux = a.u*b.x+a.x*b.u, uy = a.u*b.y+a.y*b.u;
        source = source + (xy*c.u + ux*c.y + uy*c.x);
        if (tau > 0.) {
          const leg d = legs[(k+t)*n+s].creation();
          decay = decay + (xy*d.u + ux*d.y + uy*d.x);
        }
      }
      result += source.norm()*creation(modes[i],modes[j],modes[mk+t])/6.;
      if (tau > 0.)
        result += decay.norm()*scattering(modes[i],modes[j],modes[k+t])/2.;
    }
    return (i == j ? 1. : 2.)*result;
  }
};

// Keep the original wide, ordered host reduction for each scalar.
template<class T> struct accumulator;
template<> struct accumulator<double> {
  long double sum = 0.;
  void add(double x) { sum += x; }
  void merge(const accumulator &x) { sum += x.sum; }
  double value() const { return double(sum); }
};
template<> struct accumulator<jet> {
  long double f = 0., d = 0., dd = 0.;
  void add(jet x) { f+=x.f; d+=x.d; dd+=x.dd; }
  void merge(const accumulator &x) { f+=x.f; d+=x.d; dd+=x.dd; }
  jet value() const { return {double(f),double(d),double(dd)}; }
};

#ifdef SW_CUDA
template<class T> T cuda_sum(tables<T> data, size_t count);
#endif
} // namespace bubbles::free_sum
#undef swim_hd
