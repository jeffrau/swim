#include <swim/solver.hpp>
#include "ewald.hpp"
#include <Eigen/Eigenvalues>
#include <climits>
#include <optional>

namespace swim {
namespace {
// Cell Fourier convention S_{a,R} = u_a exp(i q.R). Basis-site phases
// enter scattering, never the strong constraint or the length multipliers.
order_spectrum analyze(const heisenberg_model &model, const vector<vec3> *order,
                       const settings &opt, bool vectors, vec3 approach,
                       const matd *momenta=nullptr) {
  const auto &cell=model.cell;
  if(cell.dim<1 || cell.dim>3 || cell.sites.empty() || cell.sites.size()>INT_MAX/3 ||
     cell.frames.size()!=cell.sites.size() || model.fields.size()!=cell.sites.size() ||
     (order && order->size()!=cell.sites.size()))
    throw std::invalid_argument("Check the sites, frames, fields and directions");
  const int n=cell.sites.size(), bands=(order ? 2 : 3)*n;
  int count=1;
  if(momenta) {
    if(momenta->cols()!=3 || !momenta->rows() || momenta->rows()>INT_MAX || !momenta->allFinite())
      throw std::invalid_argument("Expected finite Cartesian momentum rows");
    count=int(momenta->rows());
  } else for(int i=0;i<3;++i) {
    int size=opt.size[i];
    if(size<1 || size>INT_MAX/count || (i>=cell.dim && size!=1))
      throw std::invalid_argument("Invalid grid size");
    count*=size;
  }
  const double s=opt.spin;
  if(!std::isfinite(s) || s<=0 || opt.threads<1 || !approach.allFinite() || opt.pinning!=0)
    throw std::invalid_argument("Use positive spin and threads, finite approach and no classical pinning");
  std::optional<ewald> dipoles;
  if(opt.dipolar) {
    if(opt.ew_cutoff<1 || !std::isfinite(opt.ew_lambda) || opt.ew_lambda<0)
      throw std::invalid_argument("Supply a nonzero dipolar approach and valid Ewald parameters");
    if(!approach.isZero()) approach.normalize();
    const double volume=std::abs(cell.a1.dot(cell.a2.cross(cell.a3)));
    dipoles.emplace(model,opt.ew_lambda ? opt.ew_lambda : std::sqrt(pi/volume),opt.ew_cutoff);
  }
  order_spectrum out;
  matd tangent;
  vecd z, gradient;
  if(order) {
    z.resize(3*n);
    gradient.resize(3*n);
    tangent=matd::Zero(3*n,2*n);
    out.torque.resize(n,3);
    out.axes.resize(2*n,3);
  }
  for(int i=0;i<n;++i) {
    const vec3 field=cell.frames[i].transpose()*model.fields[i];
    if(!field.allFinite() || !cell.sites[i].allFinite())
      throw std::invalid_argument("Nonfinite field or site");
    if(!order) {
      if(!field.isZero(0.)) throw std::invalid_argument("Luttinger-Tisza requires zero effective fields");
      continue;
    }
    const auto &u=order->at(i);
    if(!u.allFinite() || std::abs(u.norm()-1)>1.e-9)
      throw std::invalid_argument("Supply one unit direction per site");
    z.segment<3>(3*i)=u;
    gradient.segment<3>(3*i)=-s*field;
    const mat3 r=rot_to_z_axis(u);
    for(int k=0;k<2;++k) {
      tangent.block<3,1>(3*i,i+k*n)=r.row(k).transpose();
      out.axes.row(i+k*n)=r.row(k);
    }
  }
  double norm_sum=0.;
  for(const auto &e:model.exchanges) {
    if(e.site1<0 || e.site1>=n || e.site2<0 || e.site2>=n || !e.index.allFinite() ||
       !e.t.allFinite() || e.index!=e.index.array().round().matrix() || !e.index.tail(3-cell.dim).isZero())
      throw std::invalid_argument("Invalid exchange or shift");
    norm_sum+=e.t.norm();
  }
  auto exchange=[&](vec3 q,vec3 limit,grid node) {
    mat j=mat::Zero(3*n,3*n);
    vec3 cycles=vec3::Zero();
    if(momenta)
      cycles=vec3(q.dot(cell.a1),q.dot(cell.a2),q.dot(cell.a3))/(2*pi);
    for(const auto &e:model.exchanges) {
      // Compute the phase on the finite translation group, including
      // long bonds. At self-inverse points the sign is exactly real.
      double phase_turns=0.;
      if(momenta) phase_turns=cycles.dot(e.index);
      else for(int i=0;i<3;++i)
        phase_turns+=std::remainder(e.index[i],opt.size[i])*node[i]/opt.size[i];
      const double x=std::remainder(phase_turns,1.);
      const complex phase=x==0. ? 1. : std::abs(x)==.5 ? -1. : std::polar(1.,2*pi*x);
      j.block<3,3>(3*e.site1,3*e.site2)+=phase*e.t;
    }
    if(dipoles)
      for(int i=0;i<n;++i) for(int b=0;b<n;++b)
        j.block<3,3>(3*i,3*b)+=dipoles->eval(i,b,q,limit);
    // Compare skew with the sum before cancellation at a structure-factor zero.
    if(!j.allFinite() || (j-j.adjoint()).norm()>1.e-11*(norm_sum+j.norm()))
      throw std::invalid_argument("Non-Hermitian exchange matrix. Check directed reverse bonds");
    return j;
  };
  vecd multiplier(n);
  if(order) {
    // The longitudinal derivative uses the uniform interaction even when
    // the fluctuation approaches Gamma along a specified direction.
    gradient+=s*s*exchange(vec3::Zero(),vec3::Zero(),{}).real()*z;
    for(int i=0;i<n;++i) {
      const vec3 g=gradient.segment<3>(3*i);
      multiplier[i]=order->at(i).dot(g);
      out.torque.row(i)=order->at(i).cross(g).transpose();
    }
  }

  out.q.resize(count,3);
  out.eigenvalues.resize(count,bands);
  if(vectors) out.eigenvectors.resize(Eigen::Index(count)*bands,bands);
  std::exception_ptr failed;
#pragma omp parallel for num_threads(opt.threads) if (opt.threads>1)
  for(int k=0;k<count;++k) {
    try {
      grid node{};
      vec3 q;
      if(momenta) q=momenta->row(k).transpose();
      else {
        const auto &[l1,l2,l3]=opt.size;
        node={k/l3/l2,k/l3%l2,k%l3};
        q=(double(node[0])/l1)*cell.b1+(double(node[1])/l2)*cell.b2+(double(node[2])/l3)*cell.b3;
      }
      out.q.row(k)=q.transpose();
      vec3 limit=approach;
      if(dipoles) {
        // At a reciprocal image of Gamma the G=q term needs the same
        // directional limit. Retain the supplied lift in the finite sum.
        const vec3 g=std::round(q.dot(cell.a1)/(2*pi))*cell.b1
                    +std::round(q.dot(cell.a2)/(2*pi))*cell.b2
                    +std::round(q.dot(cell.a3)/(2*pi))*cell.b3;
        if((q-g).norm()>=tol) limit=q.normalized();
        else if(approach.isZero())
          throw std::invalid_argument("Supply a nonzero dipolar approach at a zone center");
      }
      mat h=exchange(q,limit,node);
      if(order) {
        h=(s*s*tangent.transpose()*h*tangent).eval();
        h.diagonal().head(n)-=multiplier;
        h.diagonal().tail(n)-=multiplier;
      }
      if(!h.allFinite()) throw std::invalid_argument("Nonfinite stiffness");
      h=((h+h.adjoint())*.5).eval();
      Eigen::SelfAdjointEigenSolver<mat> eig(h,vectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
      if(eig.info()!=Eigen::Success) throw std::runtime_error("Stiffness diagonalization failed");
      out.eigenvalues.row(k)=eig.eigenvalues().transpose();
      if(vectors) out.eigenvectors.middleRows(Eigen::Index(k)*bands,bands)=eig.eigenvectors().transpose();
    } catch(...) {
#pragma omp critical(swim_order_failure)
      if(!failed) failed=std::current_exception();
    }
  }
  if(failed) std::rethrow_exception(failed);
  return out;
}
}
order_spectrum luttinger_tisza(const heisenberg_model &m,const settings &opt,bool vectors,vec3 approach) {
  return analyze(m,nullptr,opt,vectors,approach);
}
order_spectrum classical_stability(const heisenberg_model &m,const vector<vec3> &order,
                                   const settings &opt,bool vectors,vec3 approach) {
  return analyze(m,&order,opt,vectors,approach);
}
order_spectrum luttinger_tisza(const heisenberg_model &m,const settings &opt,const matd &q,
                               bool vectors,vec3 approach) {
  return analyze(m,nullptr,opt,vectors,approach,&q);
}
order_spectrum classical_stability(const heisenberg_model &m,const vector<vec3> &order,
                                   const settings &opt,const matd &q,bool vectors,vec3 approach) {
  return analyze(m,&order,opt,vectors,approach,&q);
}
} // namespace swim
