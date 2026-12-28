#include "detail.hpp"
#include <numeric>

namespace swim::symmetry {
using namespace detail;
// Fit conventional lengths, angles and orientation without changing the
// supplied primitive indexing. The third layer row is the height unit.
std::optional<crystal> detail::fit_metric(const hamiltonian &h,const group &g,const matrix &u,
                                          double tol,parameters &params) {
  setting f;
  matrix p=g.primitive;
  if(g.dimension==2 && g.system=="Hexagonal" && h.vectors.row(0).dot(h.vectors.row(1))>0) {
    p(1,0)=1;
    f.acute=true;
  }
  matrix raw=p.inverse()*h.vectors;
  vector x=raw.row(0),y=raw.row(1),z=raw.row(2),normal=x.cross(y).normalized();
  auto angle=[](const vector &a,const vector &b) {
    return std::acos(std::clamp(a.normalized().dot(b.normalized()),-1.,1.))*180/std::acos(-1.);
  };
  parameters all={{"a",x.norm()},{"b",y.norm()},{"c",z.norm()},
                  {"alpha",angle(y,z)},{"beta",angle(x,z)},{"gamma",angle(x,y)}};
  params.clear();
  f.orientation.row(0)=x.normalized();
  f.orientation.row(1)=normal.cross(x.normalized());
  f.orientation.row(2)=normal.dot(z)>0?normal:-normal;
  for(const auto &name:g.parameters) params[name]=all.at(name);
  crystal c(g.dimension,g.number,params,f,u);
  if(!c.vectors.isApprox(h.vectors,tol)) return {};
  return c;
}
namespace {
bool compatible(const crystal &c,const hamiltonian &h,double tol) {
  std::map<std::array<int,5>,matrix> exchange;
  auto key=[](int i,int j,index d){return std::array<int,5>{i,j,d.x(),d.y(),d.z()};};
  for(auto &[b,j]:h.exchanges)
    exchange.try_emplace(key(b.a,b.b,b.shift),matrix::Zero()).first->second+=j;
  for(const auto &op:c.operations) {
    for(int i=0;i<int(c.sites.size());++i) {
      int j=op.sites[i].site;
      if(!(axial(op.r)*h.frames[i]).isApprox(h.frames[j]*op.spin[i],tol)) return false;
    }
    for(auto &[k,tensor]:exchange) {
      if(tensor.isZero(0)) continue;
      auto [a,b,x,y,z]=k;
      const auto &i=op.sites[a],&j=op.sites[b];
      index delta=shifts(op.w*vector(x,y,z),c.dimension)+j.shift-i.shift;
      auto t=exchange.find(key(i.site,j.site,delta));
      if(t==exchange.end()||!t->second.isApprox(op.spin[a]*tensor*op.spin[b].transpose(),tol))
        return false;
    }
  }
  return true;
}
}
crystal recover(const hamiltonian &h,const matrix &u,double tol) {
  parameters params;
  if(h.positions.empty()) throw error("vectors","Invalid explicit model");
  return detail::recover_candidate(h,u,tol,0,params);
}
crystal detail::recover_candidate(const hamiltonian &h,const matrix &u,double tol,int skip,parameters &params) {
  const int d=h.dimension,n=int(h.positions.size());
  if((d!=2&&d!=3)||int(h.frames.size())!=n||!h.vectors.allFinite()||
     !h.vectors.fullPivLu().isInvertible()||!(tol>0&&tol<.1))
    throw error("vectors","Invalid explicit model");
  for(int i=0;i<n;++i) {
    matrix g=h.frames[i]*u.transpose();
    if(!h.positions[i].allFinite()||!g.allFinite()||!g.isApprox(g.transpose(),tol))
      throw error("frames","Ordinary moment tensors must be symmetric in the given spin axes",i);
  }
  for(auto &[b,j]:h.exchanges)
    if(b.a<0||b.a>=n||b.b<0||b.b>=n||!b.shift.tail(3-d).isZero()||!j.allFinite())
      throw error("exchanges","Invalid exchange");
  std::vector<crystal> trials;
  std::map<int,parameters> metrics;
  for(int number=1;number<=(d==2?80:230);++number) {
    try {
      auto c=fit_metric(h,catalogue(d,number),u,tol,metrics[number]);
      if(c) trials.push_back(std::move(*c));
    } catch(const error &) { continue; }
  }
  std::sort(trials.begin(),trials.end(),[](const auto &a,const auto &b){
    return std::make_pair(a.operations.size(),a.number)>std::make_pair(b.operations.size(),b.number);
  });
  for(const auto &base:trials) {
    std::vector<vector> origins{vector::Zero()};
    for(const auto &w:base.info().positions) if(w.linear.isZero()&&w.multiplicity<=n*base.info().centering_count)
      for(auto &v:base.expand(seed{w.letter})) {
        vector origin=wrap(h.positions[0]-v.position,d);
        if(std::none_of(origins.begin(),origins.end(),[&](auto &o){return equivalent(o,origin,d);}))
          origins.push_back(origin);
      }
    for(auto &origin:origins) {
      crystal c=base;
      c.frame.origin=origin;
      for(auto &op:c.operations) op.t=wrap(op.t+origin-op.w*origin,d);
      try {
        c.set_orbits(c.identify(h.positions));
        bool same=true;
        for(int i=0;i<n;++i) same &= (c.sites[i].position-h.positions[i]).norm()<=tol;
        if(same&&compatible(c,h,tol) && skip--==0) {
          params=metrics.at(c.number);
          return c;
        }
      } catch(const error &) { continue; }
    }
  }
  throw error("sites","No compatible standard setting in this primitive basis");
}
}
