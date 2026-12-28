#include "detail.hpp"
#include <array>

namespace swim::symmetry {
using namespace detail;
namespace {
using row = double[9];
struct group_record {
  int d,n,hall;
  const char *setting,*hm,*centering,*system;
  row primitive;
  int count, first, length, start, size;
};
struct operation_record { row w; double t[3]; };
struct site_record {
  int multiplicity;
  const char *letter,*coordinates,*symmetry;
  row linear;
  double constant[3];
  int frame;
};
struct frame_record { const char *name; row axes; int start,size; };
struct state_record { const char *key; bool kramers; double parity[3]; int start,size; };
struct action_record { row operation,rotation; };
#include "catalogue.inc"

matrix read(const row &r) { return Eigen::Map<const matrix>(r).transpose(); }
int entry(int d,int n) {
  if ((d!=2 && d!=3) || n<1 || n>(d==2?80:230))
    throw error("number","Use a layer group (1–80) or space group (1–230)");
  return (d==2?0:80)+n-1;
}
std::vector<std::string> fields(const std::string &system,int d) {
  std::vector<std::string> out={"a"};
  if (system=="Triclinic" || system=="Monoclinic" || system=="Orthorhombic" ||
      system=="Oblique" || system=="Rectangular") out.push_back("b");
  if (d==3 && system!="Cubic") out.push_back("c");
  if (system=="Triclinic") out.push_back("alpha");
  if (system=="Triclinic" || system=="Monoclinic") out.push_back("beta");
  if (system=="Triclinic" || system=="Oblique") out.push_back("gamma");
  return out;
}
group make_group(const group_record &r) {
  group g{r.d,r.n,r.hall,r.setting,r.hm,r.centering,r.system,read(r.primitive),r.count,
          fields(r.system,r.d),{}};
  for (int i=r.start;i<r.start+r.size;++i) {
    const auto &p=sites[i];
    const auto &f=frames[p.frame];
    wyckoff w{p.multiplicity,p.letter,p.coordinates,p.symmetry,f.name,
              Eigen::Map<const matrix>(p.linear),read(f.axes),Eigen::Map<const vector>(p.constant),{}};
    for (int j=f.start;j<f.start+f.size;++j) {
      const auto &s=states[j];
      doublet t{s.key,s.key,s.kramers,Eigen::Map<const vector>(s.parity),{},{}};
      for(int k=s.start;k<s.start+s.size;++k) {
        t.operations.push_back(read(actions[k].operation));
        t.rotations.push_back(read(actions[k].rotation));
      }
      w.doublets.push_back(std::move(t));
    }
    g.positions.push_back(std::move(w));
  }
  return g;
}
matrix metric(const group &g,const parameters &p) {
  for (const auto &[name,x]:p) {
    if (std::find(g.parameters.begin(),g.parameters.end(),name)==g.parameters.end())
      throw error(name,"Not an independent parameter of this lattice");
    if (!std::isfinite(x) || x<=0 || (name.size()>1 && x>=180))
      throw error(name,"Use positive lengths and angles strictly between 0 and 180 degrees");
  }
  auto get=[&](const std::string &name,double fallback) {
    return p.count(name)?p.at(name):fallback;
  };
  const double a=get("a",1),b=get("b",a),c=get("c",g.system=="Cubic"?a:1.);
  auto cosd=[](double x){ return clean(std::cos(x*std::acos(-1.)/180.)); };
  const double ca=cosd(get("alpha",90)), cb=cosd(get("beta",90));
  const double cg=cosd(get("gamma",g.system=="Hexagonal"||g.system=="Trigonal"?120:90));
  const double sg=std::sqrt(1-cg*cg), cy=(ca-cb*cg)/sg, cz=std::sqrt(1-cb*cb-cy*cy);
  if (!(sg>1.e-8 && cz>1.e-8)) throw error("angles","Degenerate lattice angles");
  matrix v;
  v << a,0,0,b*cg,b*sg,0,c*cb,c*cy,c*cz;
  return v;
}
const operation_record &raw(int i) { return operations[i]; }
}

const group &catalogue(int d,int n) {
  static const auto table=[] {
    std::vector<group> result;
    for(const auto &r:groups) result.push_back(make_group(r));
    return result;
  }();
  return table[entry(d,n)];
}
const wyckoff &group::position(const std::string &letter) const {
  for(const auto &w:positions) if(w.letter==letter) return w;
  throw error("letter","Unknown Wyckoff letter in this setting");
}

crystal::crystal(int d,int n,const parameters &p,const setting &f,const matrix &u)
  : dimension(d),number(n),spin_axes(u),frame(f) {
  const auto &g=info();
  const auto &r=groups[entry(d,n)];
  if(!rotation(f.orientation) || !f.origin.allFinite()) throw error("setting","Invalid orientation or origin");
  if(!rotation(u)||u.determinant()<0) throw error("spin_axes","Expected right-handed orthonormal spin axes");
  matrix primitive=g.primitive;
  if(f.acute) {
    if(d!=2||g.system!="Hexagonal"||g.centering!="P")
      throw error("acute","The acute setting requires a primitive hexagonal layer");
    primitive(1,0)=1;
  }
  conventional=metric(g,p)*f.orientation;
  vectors=primitive*conventional;
  from_conventional=primitive.transpose().inverse();
  const matrix a=vectors.transpose(),inv=a.inverse();
  for(int i=r.first;i<r.first+r.length;++i) {
    const auto &op=raw(i);
    matrix w=(from_conventional*read(op.w)*primitive.transpose()).unaryExpr(&clean);
    vector t=wrap(from_conventional*(Eigen::Map<const vector>(op.t)/12.)+f.origin-w*f.origin,d);
    if(std::any_of(operations.begin(),operations.end(),[&](const operation &o){
          return (w-o.w).norm()<1.e-8 && equivalent(t,o.t,d); })) continue;
    matrix rot=(a*w*inv).unaryExpr(&clean);
    if(!rotation(rot)) throw error("vectors","Metric incompatible with group");
    operations.push_back({w,rot,t,{},{}});
  }
}

// Recover Wyckoff parameters in this setting without moving or renumbering sites.
std::vector<seed> crystal::identify(const std::vector<vector> &positions) const {
  const auto &g=info();
  const auto &r=groups[entry(dimension,number)];
  std::vector<vector> cosets;
  for(int i=r.first;i<r.first+r.length;++i)
    if(read(raw(i).w)==matrix::Identity()) cosets.push_back(Eigen::Map<const vector>(raw(i).t)/12.);
  std::vector<bool> used(positions.size());
  std::vector<seed> result;
  for(int i=0;i<int(positions.size());++i) {
    if(used[i]) continue;
    auto fit=[&]() -> seed {
      for(const auto &w:g.positions) for(const auto &op:operations) for(const auto &t:cosets) {
        vector p=op.w*positions[i]+op.t;
        vector b=from_conventional.inverse()*(p-frame.origin)+t-w.constant;
        vector xyz=vector::Zero();
        for(int j=0;j<3;++j) for(int l=0;l<3;++l)
          if(std::abs(w.linear(l,j))==1) { xyz[j]=b[l]/w.linear(l,j); break; }
        if(!equivalent(w.linear*xyz,b,dimension)) continue;
        seed candidate{w.letter,wrap(xyz,dimension)};
        std::vector<site> expanded;
        try { expanded=expand(candidate); } catch(const error &) { continue; }
        std::vector<bool> seen=used;
        for(const auto &s:expanded) {
          int j=0;
          while(j<int(positions.size())&&(seen[j]||!equivalent(positions[j],s.position,dimension))) ++j;
          if(j==int(positions.size())) break;
          seen[j]=true;
          candidate.members.push_back({j,shifts(positions[j]-s.position,dimension)});
        }
        if(candidate.members.size()==expanded.size() && seen[i]) { used=seen; return candidate; }
      }
      throw error("sites","Positions do not form complete orbits in this setting",i);
    };
    result.push_back(fit());
  }
  return result;
}
}
