#include "ewald.hpp"

mat3 outer_product(const vec3 n,const vec3 m) {
  return (mat3() <<
	  n.x()*m.x(),n.x()*m.y(),n.x()*m.z(),
	  n.y()*m.x(),n.y()*m.y(),n.y()*m.z(),
	  n.z()*m.x(),n.z()*m.y(),n.z()*m.z()).finished();    
}

mat3 ewald_S(const double lambda,const vec3 R) {
  const double r = R.norm();
  const double r2 = pow(r,2);
  const double r3 = pow(r,3);
  const vec3 n = R/r;

  const double lambda2 = pow(lambda,2);
  
  const double erfc0 = erfc(lambda*r);
  const double exp0 = 2.0*lambda*exp(-lambda2*r2)/sqrt(pi);

  const double S1 = (exp0 + erfc0/r)/r2;    
  const double S2 = (2.0*lambda2 + 3.0/r2)*exp0 + 3.0*erfc0/r3;

  const mat3 nn = outer_product(n,n);
  
  return (S1*mat3::Identity() - S2*nn);
}

mat3 ewald_K(const double lambda,const vec3 Q,const vec3 approach) {
  const double q  = Q.norm();
  const double x  = q/(2.0*lambda);
  const vec3 n  = (q < tol ? approach.normalized() : Q/q);
  const mat3 nn = outer_product(n,n);  
  return nn*exp(-x*x);
}

namespace {
constexpr int u[] = {0,0,0,1,1,2}, v[] = {0,1,2,1,2,2};
}

ewald::ewald(spin_model<mat3,vec3> input, double lambda, int cutoff)
    : model(std::move(input)), lambda(lambda), cutoff(cutoff) {
  auto &cell = model.cell;
  scale = D0 / pow(cell.units, 3);
  prefactor = 4.*pi / std::abs(cell.volume());
  self = -4.*pow(lambda,3)/3./sqrt(pi);

  // One diagonal and the strict upper triangle. At fixed q, reversing
  // d conjugates the Cartesian sum by R -> -R in the real-space term.
  // The sphere is inversion symmetric even at finite cutoff.
  pairs.push_back(vec3::Zero());
  for (size_t a=0; a<cell.sites.size(); ++a)
    for (size_t b=a+1; b<cell.sites.size(); ++b)
      pairs.push_back(cell.sites[a] - cell.sites[b]);
  for (int i=1-cutoff; i<cutoff; ++i)
    for (int j=1-cutoff; j<cutoff; ++j)
      for (int k=1-cutoff; k<cutoff; ++k) {
        if (vec3(i,j,k).squaredNorm() >= double(cutoff)*cutoff) continue;
        images.push_back({i*cell.a1 + j*cell.a2 + k*cell.a3,
                          i*cell.b1 + j*cell.b2 + k*cell.b3});
      }
  factors.reserve(images.size()*pairs.size());
  for (const auto &t : images) {
    for (const vec3 &d : pairs) {
      const double p = -t.G.dot(d);
      factor f{cos(p),sin(p),{}};
      if ((t.R+d).norm() > tol) {
        const mat3 s = ewald_S(lambda,t.R+d);
        for (int h=0; h<6; ++h) f.real_space[h] = s(u[h],v[h]);
      }
      factors.push_back(f);
    }
  }
}

size_t ewald::pair_index(int a,int b) const {
  if (a==b) return 0;
  if (a>b) std::swap(a,b);
  return size_t(a)*(2*model.cell.sites.size()-a-1)/2 + (b-a);
}

// Six Cartesian entries per pair, real then imaginary. Retain the
// actual q-G (no folding at a finite reciprocal cutoff). Only its phase
// factors into a q-dependent part and a precomputed image coefficient.
void ewald::sum(const vec3 &q,const vec3 &approach,size_t first,size_t count,double *out) const {
  vector<complex> phase(count);
  std::fill_n(out,12*count,0.);
  if (!first) out[0]=out[3]=out[5]=self;
  for (size_t j=0; j<count; ++j) {
    const double p=q.dot(pairs[first+j]);
    phase[j]={cos(p),sin(p)};
  }
  for (size_t i=0; i<images.size(); ++i) {
    const auto &t=images[i];
    const mat3 K=prefactor*ewald_K(lambda,q-t.G,approach);
    const double z=-q.dot(t.R), x=cos(z), y=sin(z);
    const factor *f=factors.data()+i*pairs.size()+first;
    for (size_t j=0; j<count; ++j) {
      const double a=f[j].re*phase[j].real()-f[j].im*phase[j].imag();
      const double b=f[j].re*phase[j].imag()+f[j].im*phase[j].real();
      double *r=out+12*j;
      for (int h=0; h<6; ++h) {
        r[h] += K(u[h],v[h])*a;
        r[h+6] += K(u[h],v[h])*b;
        r[h] += f[j].real_space[h]*x;
        r[h+6] += f[j].real_space[h]*y;
      }
    }
  }
}

void ewald::row(const vec3 &q,double *out) const {
  vec3 direction=vec3::Zero();
  if (q.norm()>=tol) direction=q.normalized();
  sum(q,direction,0,pairs.size(),out);
}

mat3c ewald::transform(const double *data,int a,int b) const {
  mat3c d;
  for (int h=0; h<6; ++h)
    d(u[h],v[h])=d(v[h],u[h])=complex(data[h],a>b ? -data[h+6] : data[h+6]);
  const auto &g=model.cell.frames;
  return g[a].transpose()*d*g[b]*scale;
}

mat3c ewald::project(const double *row,int a,int b) const {
  return transform(row+12*pair_index(a,b),a,b);
}

mat3c ewald::eval(int a,int b,vec3 q) const {
  if (q.norm()<tol) return eval(a,b,q,vec3::Zero());
  return eval(a,b,q,q.normalized());
}

mat3c ewald::eval(int a,int b,vec3 q,vec3 approach) const {
  double data[12];
  sum(q,approach,pair_index(a,b),1,data);
  return transform(data,a,b);
}

#ifndef SWIM_STUDIO
#include <mutex>

// Keep one immutable, unprojected table across solver instances. A
// simultaneous miss can compute independently without serializing solves.
// Large jobs can stream rows without ever allocating a second full grid.
std::shared_ptr<const vector<double>> ewald::grid_table(const vector<vec3> &q,int threads) const {
  constexpr size_t limit=64*1024*1024/sizeof(double);
  if (q.size()>limit/(width()+3)) return {};
  const auto &c=model.cell;
  struct entry {
    double lambda,units;
    int cutoff;
    vector<vec3> axes,sites,points;
    std::shared_ptr<const vector<double>> rows;
  };
  static std::mutex lock;
  static entry last{};
  const vector<vec3> axes{c.a1,c.a2,c.a3,c.b1,c.b2,c.b3};
  {
    std::lock_guard<std::mutex> guard(lock);
    if (last.rows && last.lambda==lambda && last.cutoff==cutoff && last.units==c.units &&
        last.axes==axes && last.sites==c.sites && last.points==q) return last.rows;
  }
  auto rows=std::make_shared<vector<double>>(q.size()*width());
#pragma omp parallel for num_threads(threads) if(threads>1 && !omp_in_parallel())
  for (int k=0; k<int(q.size()); ++k)
    row(q[k],rows->data()+size_t(k)*width());
  entry ready{lambda,c.units,cutoff,axes,c.sites,q,rows};
  std::lock_guard<std::mutex> guard(lock);
  last=std::move(ready);
  return rows;
}
#endif
