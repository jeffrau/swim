// Keep the full site matrix until both ordered mixed blocks are assembled.
#include "bubbles.hpp"
#include <swim/solver.hpp>
#include <limits>

namespace {
using bubbles::Batch;
using bubbles::Parts;
mat herm(const mat &x) { return .5*(x+x.adjoint()); }

struct projection {
  spin_waves &sw;
  const int k, n, t;
  mat contact, metric, xb, ratio, drive, rotate;
  double upper = 0., lower = 0.;

  [[noreturn]] void fail(const char *reason, double value, double scale) const {
    std::ostringstream message;
    message << "Experimental Mori at grid index (" << k/sw.l3/sw.l2 << ", "
            << (k/sw.l3)%sw.l2 << ", " << k%sw.l3 << "): " << reason
            << " = " << value << " (scale " << scale << "). Check order and pinning.";
    throw std::domain_error(message.str());
  }

  void positive(const mat &a, const char *reason) const {
    Eigen::SelfAdjointEigenSolver<mat> e(a,Eigen::EigenvaluesOnly);
    if (e.info()!=Eigen::Success || !e.eigenvalues().allFinite())
      throw std::domain_error("Could not resolve the Mori static metric.");
    const double scale=e.eigenvalues().cwiseAbs().maxCoeff();
    if (e.eigenvalues()[0] <= 64*std::numeric_limits<double>::epsilon()*t*scale)
      fail(reason,e.eigenvalues()[0],scale);
  }

  // Density nulls are combinations of probes, never missing grid points.
  // A direction outside the Gram support must also be dark in the cross blocks.
  mat density_inverse(const mat &ell, const mat &cross, const mat &force) const {
    Eigen::SelfAdjointEigenSolver<mat> eig(ell);
    if (eig.info()!=Eigen::Success) throw std::domain_error("Mori density eigensolve failed.");
    const auto &e=eig.eigenvalues();
    const double amp_eps=64*std::numeric_limits<double>::epsilon();
    const double eps=n*amp_eps;
    const double scale=e.cwiseAbs().maxCoeff();
    // L is a Gram matrix. If every density annihilates the vacuum,
    // relative eigenvalue tests alone promote roundoff to full rank.
    // Square the amplitude floor, with the units of a susceptibility.
    double emax=0.;
    for (const auto &band : sw.tE)
      for (double energy : band) emax=std::max(emax,energy);
    if (!(emax>0.)) fail("maximum harmonic energy",emax,sw.stiffness_scale);
    const double cutoff=std::max(eps*scale,amp_eps*amp_eps*sw.S/emax);
    if (e[0] < -eps*scale) fail("negative density eigenvalue",e[0],scale);
    vecd weights=vecd::Zero(n);
    for (int i=0;i<n;++i) {
      if (e[i] > cutoff) {
        weights[i]=1./e[i];
      } else {
        const double norm=(cross*eig.eigenvectors().col(i)).norm();
        // For a collinear order both force and contact may vanish
        // together. The bare spin contact supplies their natural scale.
        const double bound=sw.S+cross.norm()+std::sqrt(force.norm()*scale);
        if (norm > 32*eps*bound)
          fail("mixed force outside density support",norm,bound);
      }
    }
    return eig.eigenvectors()*weights.asDiagonal()*eig.eigenvectors().adjoint();
  }

  projection(Batch &b,int index,const mat &gram,bool moments,bool sites,vec3 q,
             const mat *zero, mat *elastic=nullptr)
      : sw(b.sw), k(index), n(sw.ns), t(2*n) {
    const double s=sw.S;
    // Unitary map from local x,y spin quadratures to the Nambu basis.
    const mat id=mat::Identity(n,n);
    mat u(t,t);
    u << id,I*id,id,-I*id;
    u /= std::sqrt(2.);
    const bool self=k==sw.ineg(k);
    auto quadratures=[&](const mat &a) -> mat {
      mat x=u.adjoint()*a*u;
      if (self) x.imag().setZero();
      return herm(x);
    };
    // The static insertion returned by base() already subtracts tdM.
    const mat h=quadratures(sw.tM[k]+sw.tdM[k]);
    mat eta(t,t);
    eta << 0.*id,I*id,-I*id,0.*id;
    positive(h,"minimum harmonic stiffness");
    const auto inv=h.llt();
    const mat ell=gram.bottomRightCorner(n,n), gram_tt=gram.topLeftCorner(t,t);
    mat sigma(t,t);
    sigma.topLeftCorner(n,n)=b.base(k,false);
    sigma.bottomRightCorner(n,n)=b.base(sw.ineg(k),false).transpose();
    sigma.topRightCorner(n,n)=b.base(k,true);
    sigma.bottomLeftCorner(n,n)=sigma.topRightCorner(n,n).adjoint();
    sigma=quadratures(sigma);
    sigma -= eta*gram_tt*eta/s;
    mat length=mat::Zero(t,t), end=length, spin_contact=mat::Zero(t,n);
    mat axes=mat::Zero(3*n,sites ? 3*n : 3);
    for (int i=0;i<n;++i) {
      const double m=s-b.density[i];
      if (!(m>0.)) fail("nonpositive ordered moment",m,s);
      length(i,i)=length(n+i,n+i)=m;
      end(i,i)=end(n+i,n+i)=.5*b.density[i];
      end(i,n+i)=.25*b.pair[i];
      end(n+i,i)=conj(end(i,n+i));
      const vec3 z=sw.ez[i].real();
      mat3 rot=mat3::Identity();
      if (sw.mori_angular) {
        const vec3 turn=(2./std::sqrt(s))*(b.one[i]*sw.em[i]).real();
        const vec3 axis=z.cross(turn);
        if (axis.squaredNorm()>0.)
          rot=Eigen::AngleAxisd(std::atan(turn.norm()),axis.normalized()).toRotationMatrix();
      } else {
        spin_contact(i,i)=-std::sqrt(s)*b.one[i];
        spin_contact(n+i,i)=-conj(spin_contact(i,i));
      }
      const mat3 frame=moments ? sw.model.cell.frames[i] : mat3::Identity();
      const mat3 trans=rot.transpose()*frame.transpose();
      const complex phase=sites ? 1. : std::exp(I*q.dot(sw.model.cell.sites[i]));
      const int j=sites ? 3*i : 0;
      axes.block<1,3>(i,j)=phase*sw.ep[i].transpose()*trans;
      axes.block<1,3>(n+i,j)=phase*sw.em[i].transpose()*trans;
      axes.block<1,3>(t+i,j)=phase*z.transpose()*trans;
    }
    axes.topRows(t)=(u.adjoint()*axes.topRows(t)).eval();
    rotate=std::move(axes);
    spin_contact=(u.adjoint()*spin_contact).eval();
    end=quadratures(end);
    contact=length*eta;
    const mat cross=spin_contact-gram.topRightCorner(t,n);
    const mat pinv=density_inverse(ell,cross,gram_tt);
    const mat b0=inv.solve(eta*cross);
    ratio=b0*pinv;
    drive=cross*pinv;
    const mat overlap=herm(ratio*b0.adjoint());
    const mat subtraction=herm(eta*drive*cross.adjoint()*eta);
    const mat change=herm(end*h+h*end+s*sigma+subtraction);
    if (sw.mori_angular) {
      const mat curvature=herm(length*h+h*length-s*h+change);
      positive(curvature,"minimum angular stiffness");
      xb=herm(length*curvature.llt().solve(length));
    } else {
      const mat strict=herm(s*h-change);
      positive(strict,"minimum strict susceptibility in field coordinates");
      xb=herm(inv.solve(inv.solve(strict).adjoint()));
    }
    metric.resize(3*n,3*n);
    metric << xb+overlap,b0,b0.adjoint(),ell;
    if (!metric.allFinite()) throw std::domain_error("Nonfinite Mori susceptibility.");
    if (elastic) {
      // Equal-energy force rows solve the static transverse equation.
      // Keep these out of the regular metric and the memory kernel.
      mat transfer=mat::Identity(3*n,3*n);
      transfer.topLeftCorner(t,t)=-inv.solve(eta);
      *elastic=herm(transfer*(*elastic)*transfer.adjoint());
      double highest=0.;
      for (const auto &band : sw.tE)
        for (double energy : band) highest=std::max(highest,energy);
      // Difference transitions need no lower gap for thermal quadrature.
      bandwidth(2.*highest,ell,gram_tt,spin_contact);
    }
    if (zero) bounds(*zero, ell, gram_tt, spin_contact);
  }

  void bounds(const mat &f0,const mat &ell,const mat &force,const mat &ktl) {
    const auto pos=sw.two_magnon_edges(k), neg=sw.two_magnon_edges(sw.ineg(k));
    const double d=std::min(pos.first,neg.first), high=std::max(pos.second,neg.second);
    if (!(d>0.)) fail("minimum pair energy",d,high);
    mat left(t,3*n);
    left << mat::Identity(t,t),drive;
    const mat schur=herm(contact-left*f0*left.adjoint());
    Eigen::SelfAdjointEigenSolver<mat> eig(schur,Eigen::EigenvaluesOnly);
    if (eig.info()!=Eigen::Success) throw std::domain_error("Mori window eigensolve failed.");
    const double gap=eig.eigenvalues().cwiseAbs().minCoeff();
    if (!(gap>0.)) fail("singular projected generator",gap,schur.norm());
    const double coupling=bandwidth(high,ell,force,ktl);
    lower=1./(1./d+std::pow(std::sqrt(xb.norm())+coupling/d,2)/gap);
  }

  double bandwidth(double high,const mat &ell,const mat &force,const mat &ktl) {
    const auto norm=[&](const mat &a) { return std::sqrt((a*ell*a.adjoint()).norm()); };
    const double coupling=std::sqrt(force.norm())+norm(drive)+high*norm(ratio);
    const double inverse=xb.llt().solve(mat::Identity(t,t)).norm();
    const mat block=contact-ktl*ratio.adjoint()-ratio*ktl.adjoint();
    upper=high+inverse*block.norm()+std::sqrt(inverse)*coupling;
    return coupling;
  }

  mat response(const mat &f, complex z) const {
    if (z==complex{}) return metric;
    // Contract in this order to keep the 1/z tail when the static
    // susceptibility is large.
    const mat d=f.bottomRightCorner(n,n);
    const mat l=metric.bottomRightCorner(n,n)+z*d;
    const mat b=f.topRightCorner(t,n);
    const mat c=f.bottomLeftCorner(n,t);
    const mat h=contact-f.topLeftCorner(t,t);
    const mat y=ratio*l-b, v=l*ratio.adjoint()-c;
    const mat p=h+z*b*ratio.adjoint();
    const mat den=p-z*(xb+ratio*v);
    mat out(t+n,t+n), left(t+n,t), right(t,t+n);
    left.bottomRows(n)=v;
    right.rightCols(n)=y;
    out.bottomRightCorner(n,n)=l;
    if (std::abs(z)*metric.norm()<contact.norm()) {
      // No cancellation between O(1/z) terms at small z.
      left.topRows(t)=xb+ratio*v;
      right.leftCols(t)=xb+y*ratio.adjoint();
      out.topLeftCorner(t,t)=xb+ratio*l*ratio.adjoint();
      out.topRightCorner(t,n)=ratio*l;
      out.bottomLeftCorner(n,t)=l*ratio.adjoint();
      out.noalias()+=z*left*den.partialPivLu().solve(right);
    } else {
      left.topRows(t)=p/z;
      right.leftCols(t)=h/z+ratio*c;
      out.topLeftCorner(t,t)=-h/z;
      out.topRightCorner(t,n)=b;
      out.bottomLeftCorner(n,t)=c;
      out.noalias()+=z*left*den.partialPivLu().solve(right);
    }
    return out;
  }

  void project(const mat &c,mat &tt,mat &ll,mat &tl) const {
    const auto a=rotate.topRows(t), b=rotate.bottomRows(n);
    tt=a.adjoint()*c.topLeftCorner(t,t)*a;
    ll=b.adjoint()*c.bottomRightCorner(n,n)*b;
    tl=a.adjoint()*c.topRightCorner(t,n)*b + b.adjoint()*c.bottomLeftCorner(n,t)*a;
  }

  Parts sweep(const vector<complex> &z,const vector<mat> &f,bool loss) const {
    vector<mat> tt(z.size()),ll(z.size()),tl(z.size());
    const int count=int(z.size()), threads=std::max(1,sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads>1 && !omp_in_parallel())
    for (int i=0;i<count;++i) {
      mat c=-response(f[i],z[i]); // Batch convention: minus physical chi
      if (loss) {
        if (z[i].real()<0.) c.setZero();
        else c=((c.adjoint()-c)/(2.*pi)).eval();
      }
      project(c,tt[i],ll[i],tl[i]);
    }
    for (int i=0;i<count;++i)
      if (!tt[i].allFinite() || !ll[i].allFinite() || !tl[i].allFinite())
        fail("nonfinite response at energy",z[i].real(),std::abs(z[i]));
    return {std::move(tt),std::move(ll),std::move(tl)};
  }
};
} // namespace

swim::susceptibility_data bubbles::Batch::mori_static(int k,vec3 q,bool sites,bool moments) {
  vector<mat> f;
  const auto gram=mori_poles(*this,k,{},f);
  projection p(*this,k,gram,moments,sites,q,nullptr);
  swim::susceptibility_data out;
  out.q=q;
  p.project(p.metric,out.tt,out.ll,out.tl);
  return out;
}

bubbles::Parts bubbles::Batch::mori_parts(int k,const vector<double> &ws,double delta,
                                         bool spectral,bool moments) {
  const bool thermal=spectral && temperature>0.;
  const bool window=spectral && !thermal && sw.observation_window;
  if (thermal && !(delta>0. && std::isfinite(delta)))
    throw std::invalid_argument("Thermal spectra require positive broadening.");
  mat elastic;
  mat *cov=thermal ? &elastic : nullptr;
  vector<complex> z;
  for (double w:ws) z.emplace_back(w,delta);

  vector<mat> f;
  const auto gram=mori_poles(*this,k,window ? vector<complex>{0.} : vector<complex>{},f,nullptr,cov);
  projection p(*this,k,gram,moments,true,vec3::Zero(),window ? &f.back() : nullptr,cov);
  mori_poles(*this,k,z,f,&p.drive);
  auto result=p.sweep(z,f,spectral && !window && !thermal);
  if (thermal) {
    mat tt,ll,tl;
    p.project(-p.metric-elastic/temperature,tt,ll,tl);
    const Parts zero{{tt},{ll},{tl}};
    // Round up so momenta with comparable bounds share the same rule.
    const double range=std::exp2(std::ceil(std::log2(p.upper)));
    return thermal_project(result,zero,ws,delta,true,range,
        [&](const vector<double> &widths) {
          z.clear();
          for (double v:widths) z.emplace_back(0.,v);
          mori_poles(*this,k,z,f,&p.drive);
          return p.sweep(z,f,false);
        });
  }
  if (window) {
    const auto probes=window_projector(p.lower,p.upper,delta);
    z.clear();
    for (auto node:probes) z.emplace_back(0.,node.first);
    mori_poles(*this,k,z,f,&p.drive);
    auto imag=p.sweep(z,f,false);
    project_window(result,imag,ws,delta,probes,sw.num_threads,true);
  }
  return result;
}
