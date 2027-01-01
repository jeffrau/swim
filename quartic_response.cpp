#include "quartic_response.hpp"
#include <cmath>
#include <limits>
#include <random>
#include <sstream>

namespace bubbles {
quartic_response::quartic_response(const Batch &b, const string &method)
    : state(b), grid(b.sw,method), variation(b,EqualTime::tangent{}),
      zero(grid.initial_shift(b.sw,0.)), normal(b.sw.nk), anomalous(b.sw.nk) {}

vec quartic_response::contract(const Batch &source) {
  if (!source.variation || &source.sw != &state.sw)
    throw std::invalid_argument("Expected a covariance variation on the response grid.");
  grid.residual(source,normal,anomalous);
  return grid.pack_residual(zero,normal,anomalous);
}

const Batch &quartic_response::insert(const vector<mat> &a, const vector<mat> &p) {
  auto &sw = state.sw;
  const int n = sw.ns;
  if (a.size() != size_t(sw.nk) || p.size() != size_t(sw.nk))
    throw std::invalid_argument("Invalid quadratic perturbation grid.");
  for (int k = 0; k < sw.nk; ++k)
    if (a[k].rows()!=n || a[k].cols()!=n || p[k].rows()!=n || p[k].cols()!=n)
      throw std::invalid_argument("Invalid quadratic perturbation blocks.");
  // The equal-time insertion differentiates the covariance in the original
  // site basis. It includes the eigenvector response and repeated poles.
#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (int k = 0; k < sw.nk; ++k) {
    const int mk = sw.ineg(k);
    const mat dg = connected_correction(state,k,false,a[k],p[k],a[mk]);
    variation.yy[mk] = dg.topLeftCorner(n,n);
    variation.yx[mk] = dg.topRightCorner(n,n);
  }
  variation.update_onsite();
  return variation;
}

vec quartic_response::apply(const vec &shift) {
  if (shift.size() != zero.size()) throw std::invalid_argument("Invalid response vector.");
  auto &sw = state.sw;
#pragma omp parallel for num_threads(sw.num_threads) if(sw.num_threads > 1)
  for (int k = 0; k < sw.nk; ++k) {
    normal[k].resize(sw.ns,sw.ns);
    anomalous[k].resize(sw.ns,sw.ns);
    grid.expand(sw,shift,k,normal[k],anomalous[k]);
  }
  const Batch &dg = insert(normal,anomalous);
  return shift - contract(dg);
}

double quartic_response::pair(const vec &shift, const Batch &source) const {
  if (shift.size() != zero.size() || &source.sw != &state.sw || !source.variation)
    throw std::invalid_argument("Invalid response contraction.");
  auto &sw = state.sw;
  const int n = sw.ns;
  mat a(n,n), p(n,n);
  long double sum = 0.;
  for (int k = 0; k < sw.nk; ++k) {
    grid.expand(sw,shift,k,a,p);
    const int mk = sw.ineg(k);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        sum += (a(i,j)*source.yy[mk](j,i) + p(i,j)*conj(source.yx[mk](i,j))).real();
  }
  return double(sum/sw.nk);
}

// The free-energy curvature in the auxiliary field is P A with
// P=-dG/dX and A=I+Sigma4 P. Lanczos uses the positive semidefinite
// P inner product. Starting in the range of Sigma4 respects the Nambu
// constraints and covers nontrivial curvature (the complement costs 1).
// A negative direction is conclusive. A short probe cannot certify all modes.
double quartic_response::curvature_probe() {
  auto &sw=state.sw;
  const int n=sw.ns;
  std::mt19937 engine(3981);
  auto draw=[&]() { return double(engine())/double(engine.max())-.5; };
  for (int k=0;k<sw.nk;++k) {
    normal[k].resize(n,n);
    anomalous[k].resize(n,n);
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
      normal[k](i,j)={draw(),draw()};
      anomalous[k](i,j)={draw(),draw()};
    }
    normal[k]=(.5*(normal[k]+normal[k].adjoint())).eval();
  }
  for (int k=0;k<sw.nk;++k) {
    const int m=sw.ineg(k);
    if (k>m) continue;
    anomalous[k]=(.5*(anomalous[k]+anomalous[m].transpose())).eval();
    if (k!=m) anomalous[m]=anomalous[k].transpose();
  }
  vec u=contract(insert(normal,anomalous)), previous=zero;
  constexpr int max_steps=12;
  matd tridiagonal=matd::Zero(max_steps,max_steps);
  int size=0;
  double length=0.;
  for (int i=0;i<max_steps;++i) {
    vec v=apply(u);  // variation holds L u until the next application
    const double weight=-pair(u,variation);
    if (!std::isfinite(weight)) throw std::domain_error("Nonfinite covariance curvature.");
    if (!(weight>0.)) break;
    const double beta=std::sqrt(weight);
    if (i && beta<1.e-9*std::max(1.,length)) break;
    const double alpha=-pair(v,variation)/weight;
    if (!std::isfinite(alpha)) throw std::domain_error("Nonfinite covariance projection.");
    tridiagonal(i,i)=alpha;
    if (i) tridiagonal(i-1,i)=tridiagonal(i,i-1)=beta;
    size=i+1;
    length=std::max(length,std::abs(alpha));
    u/=beta;
    v/=beta;
    v-=alpha*u;
    if (i) v-=beta*previous;
    previous.swap(u);
    u.swap(v);
  }
  if (!size) return 1.;
  Eigen::SelfAdjointEigenSolver<matd> eig(tridiagonal.topLeftCorner(size,size),
                                         Eigen::EigenvaluesOnly);
  if (eig.info()!=Eigen::Success) throw std::runtime_error("Failed covariance curvature probe.");
  return std::min(1.,eig.eigenvalues().minCoeff());
}

response_solution quartic_response::solve(const vec &rhs, double tol, int max_iter) {
  if (!(tol > 0. && tol < 1.) || max_iter < 1 || rhs.size() != zero.size())
    throw std::invalid_argument("Check quartic response tolerance, iteration limit and source.");
  response_solution out{zero};
  const double scale = rhs.stableNorm();
  if (!std::isfinite(scale)) throw std::runtime_error("Nonfinite quartic response source.");
  if (scale == 0.) return out;

  // Restarted GMRES in the real inner product. The operator need not be
  // positive definite. Only the Krylov basis grows with the restart length.
  const int restart = std::min(20,max_iter);
  vector<vec> basis(restart+1);
  matd h(restart+1,restart);
  vecd c(restart), s(restart), g(restart+1);
  vec r = rhs;
  out.residual = 1.;
  while (out.iterations < max_iter) {
    const double length = r.stableNorm();
    basis[0] = r/length;
    g.setZero();
    g[0] = length;
    h.setZero();
    int used = 0;
    while (used < restart && out.iterations < max_iter) {
      const int j = used++;
      ++out.iterations;
      vec v = apply(basis[j]);
      const double norm = v.stableNorm();
      if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite quartic response.");
      for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i <= j; ++i) {
          const double d = basis[i].dot(v).real();
          h(i,j) += d;
          v -= d*basis[i];
        }
      const double tail = v.stableNorm();
      h(j+1,j) = tail;
      for (int i = 0; i < j; ++i) {
        const double x = h(i,j), y = h(i+1,j);
        h(i,j) = c[i]*x+s[i]*y;
        h(i+1,j) = c[i]*y-s[i]*x;
      }
      const double pivot = std::hypot(h(j,j),tail);
      const double roundoff = 32.*std::numeric_limits<double>::epsilon()*std::max(1.,norm);
      if (!(pivot > roundoff))
        throw std::runtime_error("Singular quartic response. Check the mean-field branch.");
      c[j] = h(j,j)/pivot;
      s[j] = tail/pivot;
      h(j,j) = pivot;
      g[j+1] = -s[j]*g[j];
      g[j] *= c[j];
      if (std::abs(g[j+1]) <= tol*scale || tail <= roundoff) break;
      basis[j+1] = v/tail;
    }
    for (int i = used-1; i >= 0; --i) {
      for (int j = i+1; j < used; ++j) g[i] -= h(i,j)*g[j];
      g[i] /= h(i,i);
      out.shift += g[i]*basis[i];
    }
    // Do not rely on the projected residual near an instability.
    r = rhs - apply(out.shift);
    out.residual = r.stableNorm()/scale;
    if (out.residual <= tol) {
      out.gain = out.shift.stableNorm()/scale;
      return out;
    }
    if (!std::isfinite(out.residual)) throw std::runtime_error("Nonfinite quartic response residual.");
  }
  std::ostringstream msg;
  msg << "Quartic response did not converge after " << out.iterations
      << " iterations. Relative residual " << out.residual << " exceeds " << tol;
  throw std::runtime_error(msg.str());
}
} // namespace bubbles
