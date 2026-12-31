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

// Partial Poisson summation in the physical translation lattice. See
// docs/ewald.md for the cell phase, self term and open coordinates.
double ewald_splitting(const unit_cell &c) {
  if (c.dim==1) return std::sqrt(pi)/c.a1.norm();
  if (c.dim==2) return std::sqrt(pi/c.a1.cross(c.a2).norm());
  return std::sqrt(pi/std::abs(c.a1.dot(c.a2.cross(c.a3))));
}

namespace {
// Products exp(±b z) erfc(b/(2 lambda) ± lambda z). For large positive
// arguments form erfcx by its asymptotic expansion to avoid inf * 0.
double layer_term(double x, double exponent, double gaussian) {
  if (x<20.) return std::exp(exponent)*std::erfc(x);
  double term=1., sum=1.;
  for (int j=1;j<=8;++j) {
    term*=-(2*j-1)/(2*x*x);
    sum+=term;
  }
  return gaussian*sum/(std::sqrt(pi)*x);
}

mat3c layer_tensor(const vec3 &k, const vec3 &n, double z, double lambda) {
  const double b=k.norm(), h=b/(2*lambda), r=lambda*z;
  const double gaussian=std::exp(-h*h-r*r);
  const mat3 nn=n*n.transpose();
  mat3c result=4*std::sqrt(pi)*lambda*gaussian*nn;
  if (b==0.) return result;
  const double plus=layer_term(h+r,b*z,gaussian);
  const double minus=layer_term(h-r,-b*z,gaussian);
  const vec3 t=k/b;
  result.real()+=pi*b*(plus+minus)*(t*t.transpose()-nn);
  result.imag()=-pi*(plus-minus)*(k*n.transpose()+n*k.transpose());
  return result;
}

// M_1 times the period. Integrate all three scalar moments together in
// log(lambda/t). Both omitted tails have Gaussian suppression exp(-81).
mat3c chain_tensor(const vec3 &k, const mat3 &normal, const vec3 &w, double lambda) {
  const double l2=lambda*lambda, rho=w.norm(), x=l2*rho*rho;
  const mat3 ww=w*w.transpose();
  const double b=k.norm();
  if (b==0.) {
    const double f=x<1.e-4 ? 1.-x/2+x*x/6-x*x*x/24 : -std::expm1(-x)/x;
    const double g=x<1.e-4 ? .5-x/3+x*x/8-x*x*x/30 : (f-std::exp(-x))/x;
    return 2*l2*(f*normal-2*l2*g*ww);
  }
  // Positive half of the 16-point Gauss-Legendre rule.
  constexpr double nodes[]={.09501250983763744,.2816035507792589,.4580167776572274,
    .6178762444026437,.7554044083550030,.8656312023878318,.9445750230732326,.9894009349916499};
  constexpr double weights[]={.1894506104550685,.1826034150449236,.16915651939500254,
    .14959598881657673,.12462897125553387,.09515851168249278,.06225352393864789,.027152459411754095};
  const double lo=std::log(std::max(1.,lambda*rho/9.));
  const double hi=std::log(18*lambda/b);
  if (hi<=lo) return mat3c::Zero();
  const int panels=int(std::ceil(2*(hi-lo)));
  const double half=(hi-lo)/(2*panels);
  double a0=0., a2=0., a4=0.;
  for (int j=0;j<panels;++j) {
    const double mid=lo+(2*j+1)*half;
    for (int i=0;i<8;++i) for (double sign:{-1.,1.}) {
      const double t2=l2*std::exp(-2*(mid+sign*half*nodes[i]));
      const double f=weights[i]*half*std::exp(-rho*rho*t2-b*b/(4*t2));
      a0+=f;
      a2+=t2*f;
      a4+=t2*t2*f;
    }
  }
  mat3c result=2*a0*(k*k.transpose())+4*a2*normal-8*a4*ww;
  result.imag()=4*a2*(k*w.transpose()+w*k.transpose());
  return result;
}
}

// Integer bounds follow from |(R+d).b_i| <= radius |b_i|. Reduce a
// sheared basis first, so a harmless change of cell cannot enlarge the
// bounding box arbitrarily. The actual cutoff uses Cartesian distances.
struct ewald::reduced {
  struct real_term { vec3 translation; double values[6]; };
  struct offset {
    vec3 parallel, transverse;
    vector<real_term> terms;
  };
  bool layer;
  vec3 a1,a2,b1,b2,axis;
  mat3 normal;
  double measure, kmax;
  vector<vec3> reciprocal;
  vector<offset> offsets;

  reduced(const unit_cell &c, const vector<vec3> &pairs, double lambda, int cutoff)
      : layer(c.dim==2), a1(c.a1), a2(vec3::Zero()), b2(vec3::Zero()) {
    if (layer) {
      a2=c.a2;
      for (;;) {
        if (a2.squaredNorm()<a1.squaredNorm()) a1.swap(a2);
        const double m=a1.dot(a2)/a1.squaredNorm();
        if (!std::isfinite(m)) throw std::invalid_argument("Invalid layer basis");
        // Rounding can alternate between equivalent half-integer bases.
        if (std::abs(m)<=.5+4*std::numeric_limits<double>::epsilon()) break;
        const vec3 next=a2-std::round(m)*a1;
        if (!(next.squaredNorm()<a2.squaredNorm())) break;
        a2=next;
      }
      axis=a1.cross(a2);
      measure=axis.norm();
      axis/=measure;
      normal=axis*axis.transpose();
      b1=(2*pi/measure)*a2.cross(axis);
      b2=(2*pi/measure)*axis.cross(a1);
    } else {
      measure=a1.norm();
      axis=a1/measure;
      normal=mat3::Identity()-axis*axis.transpose();
      b1=(2*pi/measure)*axis;
    }
    if (!(measure>0.) || !std::isfinite(measure) || !(lambda>0.) ||
        !std::isfinite(lambda) || cutoff<1)
      throw std::invalid_argument("Invalid reduced Ewald cell or parameters");
    const double radius=cutoff*std::sqrt(pi)*(1.+32*std::numeric_limits<double>::epsilon());
    const double rmax=radius/lambda;
    kmax=2*radius*lambda;
    // Recenter both sums so each reduced coordinate lies in [-1/2,1/2].
    auto bounds=[&](double radius,const vec3 &x,const vec3 &y) {
      const double i=std::ceil(.5+radius*x.norm()/(2*pi));
      const double j=layer ? std::ceil(.5+radius*y.norm()/(2*pi)) : 0.;
      if (!((2*i+1)*(2*j+1)<=std::numeric_limits<int>::max()))
        throw std::length_error("Ewald image range too large. Check splitting and cutoff.");
      return std::make_pair(int(i),int(j));
    };
    const auto [ng,mg]=bounds(kmax,a1,a2);
    const auto [nr,mr]=bounds(rmax,b1,b2);
    for (int i=-ng;i<=ng;++i) for (int j=-mg;j<=mg;++j)
      reciprocal.push_back(i*b1+j*b2);
    offsets.resize(pairs.size());
    for (size_t s=0;s<pairs.size();++s) {
      const vec3 &d=pairs[s];
      auto &pair=offsets[s];
      pair.transverse=normal*d;
      pair.parallel=d-pair.transverse;
      const vec3 lift=std::round(d.dot(b1)/(2*pi))*a1+std::round(d.dot(b2)/(2*pi))*a2;
      for (int i=-nr;i<=nr;++i) for (int j=-mr;j<=mr;++j) {
        if (!s && !i && !j) continue; // self is subtracted separately
        const vec3 R=i*a1+j*a2-lift, r=R+d;
        if (r.norm()<=32*std::numeric_limits<double>::epsilon()*std::max(d.norm(),a1.norm()))
          throw std::invalid_argument("Coincident dipole sites modulo periodic translations");
        if (r.squaredNorm()>rmax*rmax) continue;
        const mat3 m=ewald_S(lambda,r);
        real_term term{R,{}};
        for (int h=0;h<6;++h) term.values[h]=m(u[h],v[h]);
        pair.terms.push_back(term);
      }
    }
  }

  void sum(const vec3 &q, double lambda, double self, size_t first, size_t count,
           double *out) const {
    // Only the periodic projection affects the Hamiltonian. The full
    // physical wavevector is retained separately in the probe vertices.
    const vec3 p=(std::remainder(q.dot(a1),2*pi)*b1+
                  std::remainder(q.dot(a2),2*pi)*b2)/(2*pi);
    std::fill_n(out,12*count,0.);
    if (!first) out[0]=out[3]=out[5]=self;
    for (size_t j=0;j<count;++j) {
      double *r=out+12*j;
      for (const auto &term:offsets[first+j].terms) {
        const double phase=-p.dot(term.translation), x=std::cos(phase), y=std::sin(phase);
        for (int h=0;h<6;++h) {
          r[h]+=term.values[h]*x;
          r[6+h]+=term.values[h]*y;
        }
      }
    }
    for (const auto &G:reciprocal) {
      const vec3 k=p-G;
      if (k.squaredNorm()>kmax*kmax) continue;
      for (size_t j=0;j<count;++j) {
        const auto &pair=offsets[first+j];
        const vec3 &w=pair.transverse;
        const mat3c m=layer ? layer_tensor(k,axis,axis.dot(w),lambda)
                            : chain_tensor(k,normal,w,lambda);
        const complex factor=std::polar(1./measure,k.dot(pair.parallel));
        double *r=out+12*j;
        for (int h=0;h<6;++h) {
          const complex value=factor*m(u[h],v[h]);
          r[h]+=value.real();
          r[6+h]+=value.imag();
        }
      }
    }
  }
};

ewald::ewald(spin_model<mat3,vec3> input, double lambda, int cutoff)
    : model(std::move(input)), lambda(lambda), cutoff(cutoff) {
  auto &cell = model.cell;
  scale = D0 / pow(cell.units, 3);

  self = -4.*pow(lambda,3)/3./sqrt(pi);

  // One diagonal and the strict upper triangle. At fixed q, reversing
  // d conjugates the Cartesian sum by R -> -R in the real-space term.
  // The sphere is inversion symmetric even at finite cutoff.
  pairs.push_back(vec3::Zero());
  for (size_t a=0; a<cell.sites.size(); ++a)
    for (size_t b=a+1; b<cell.sites.size(); ++b)
      pairs.push_back(cell.sites[a] - cell.sites[b]);
  if (cell.dim<3) {
    partial=std::make_shared<reduced>(cell,pairs,lambda,cutoff);
    return;
  }
  prefactor = 4.*pi / std::abs(cell.volume());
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
  if (partial) return partial->sum(q,lambda,self,first,count,out);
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
    int cutoff,dim;
    vector<vec3> axes,sites,points;
    std::shared_ptr<const vector<double>> rows;
  };
  static std::mutex lock;
  static entry last{};
  const vector<vec3> axes{c.a1,c.a2,c.a3,c.b1,c.b2,c.b3};
  {
    std::lock_guard<std::mutex> guard(lock);
    if (last.rows && last.lambda==lambda && last.cutoff==cutoff && last.dim==c.dim && last.units==c.units &&
        last.axes==axes && last.sites==c.sites && last.points==q) return last.rows;
  }
  auto rows=std::make_shared<vector<double>>(q.size()*width());
#pragma omp parallel for num_threads(threads) if(threads>1 && !omp_in_parallel())
  for (int k=0; k<int(q.size()); ++k)
    row(q[k],rows->data()+size_t(k)*width());
  entry ready{lambda,c.units,cutoff,c.dim,axes,c.sites,q,rows};
  std::lock_guard<std::mutex> guard(lock);
  last=std::move(ready);
  return rows;
}
#endif
