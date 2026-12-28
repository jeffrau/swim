#include "detail.hpp"
#include <Eigen/QR>
namespace swim::symmetry {
using namespace detail;
namespace {
struct action { matrix left,right; bool swapped; };
enum class coordinates { cartesian, symmetric, exchange };
using row=Eigen::Matrix<double,9,1>;
matrix decode(const row &v,coordinates type) {
  matrix j;
  if(type==coordinates::exchange)
    j << v[0]+v[4],v[6]+v[3],v[7]-v[2],
         v[6]-v[3],v[0]+v[5],v[8]+v[1],
         v[7]+v[2],v[8]-v[1],v[0]-v[4]-v[5];
  else if(type==coordinates::symmetric)
    j << v[0],v[3],v[4],v[3],v[1],v[5],v[4],v[5],v[2];
  else j=Eigen::Map<const matrix>(v.data()).transpose();
  return j;
}
row encode(const matrix &j,coordinates type) {
  row v=row::Zero();
  if(type==coordinates::exchange) {
    const double iso=j.trace()/3;
    v << iso,(j(1,2)-j(2,1))/2,(j(2,0)-j(0,2))/2,(j(0,1)-j(1,0))/2,
         j(0,0)-iso,j(1,1)-iso,(j(0,1)+j(1,0))/2,(j(0,2)+j(2,0))/2,(j(1,2)+j(2,1))/2;
  } else if(type==coordinates::symmetric)
    v.head<6>() << j(0,0),j(1,1),j(2,2),j(0,1),j(0,2),j(1,2);
  else for(int i=0;i<9;++i) v[i]=j(i/3,i%3);
  return v;
}
// Average trial tensors over time reversal and the little group. Row reduction
// in the editor's coordinates fixes the ordering and scale of saved coefficients.
tensor_basis project_basis(const std::vector<action> &ops,const matrix &ta,const matrix &tb,
                           coordinates type,const std::string &prefix) {
  if(ops.empty()) throw error("operations","Empty stabilizer");
  const int n=type==coordinates::symmetric?6:9;
  std::vector<row> rows(n,row::Zero());
  for(int i=0;i<n;++i) {
    matrix trial=decode(row::Unit(i),type);
    matrix even=.5*(trial+ta*trial*tb.transpose());
    for(auto &op:ops) {
      matrix j=op.left*even*op.right.transpose();
      if(op.swapped) j.transposeInPlace();
      rows[i]+=encode(j,type);
    }
    rows[i]/=double(ops.size());
  }
  const char *exchange[]={"J","Dx","Dy","Dz","Γxx","Γyy","Γxy","Γxz","Γyz"};
  const char *symmetric[]={"gxx","gyy","gzz","gxy","gxz","gyz"};
  int rank=0;
  tensor_basis basis;
  for(int col=0;col<n && rank<n;++col) {
    int pivot=rank;
    for(int i=rank+1;i<n;++i)
      if(std::abs(rows[i][col])>std::abs(rows[pivot][col])) pivot=i;
    if(std::abs(rows[pivot][col])<1.e-8) continue;
    std::swap(rows[rank],rows[pivot]);
    rows[rank]/=rows[rank][col];
    for(int i=0;i<n;++i) if(i!=rank) rows[i]-=rows[i][col]*rows[rank];
    basis.labels.push_back(type==coordinates::exchange?std::string(exchange[col]):
                           type==coordinates::symmetric?std::string(symmetric[col]):
                           prefix+"xyz"[col/3]+"xyz"[col%3]);
    ++rank;
  }
  for(int i=0;i<rank;++i) basis.tensors.push_back(decode(rows[i].unaryExpr(&clean),type));
  return basis;
}
bool same(const bond &a,const bond &b) {
  return a.a==b.a && a.b==b.b && a.shift==b.shift;
}
void check_site(int i,size_t n) {
  if(i<0||size_t(i)>=n) throw error("site","Invalid site index",i);
}
}
matrix tensor_basis::evaluate(const std::vector<double> &values) const {
  if(values.size()!=tensors.size()) throw error("values","Wrong number of independent coefficients");
  matrix j=matrix::Zero();
  for(size_t i=0;i<values.size();++i) j+=values[i]*tensors[i];
  if(!j.allFinite()) throw error("values","Nonfinite tensor");
  return j;
}
std::vector<double> tensor_basis::project(const matrix &j) const {
  if(!j.allFinite()) throw error("tensor","Nonfinite tensor");
  if(tensors.empty()) return {};
  Eigen::MatrixXd a(9,tensors.size());
  for(size_t i=0;i<tensors.size();++i) a.col(i)=Eigen::Map<const row>(tensors[i].data());
  Eigen::VectorXd v=a.colPivHouseholderQr().solve(Eigen::Map<const row>(j.data()));
  return {v.data(),v.data()+v.size()};
}
std::vector<matrix> bond_orbit::evaluate(const std::vector<double> &values) const {
  matrix j=basis.evaluate(values);
  std::vector<matrix> result;
  for(auto &m:members) result.push_back(m.transform(j));
  return result;
}
bond_orbit crystal::exchange(const bond &ref,spin_basis axes,tensor_form form) const {
  int a=ref.a,b=ref.b;
  check_site(a,sites.size()); check_site(b,sites.size());
  if(!ref.shift.tail(3-dimension).isZero() || ref.shift.cast<double>().cwiseAbs().maxCoeff()>1.e8)
    throw error("shift","Invalid bond translation");
  const bool pseudo=sites[a].pseudo||sites[b].pseudo;
  bond_orbit orbit;
  orbit.members.push_back({ref,matrix::Identity(),matrix::Identity()});
  std::vector<action> stabilizer;
  for(const auto &op:operations) {
    const auto &i=op.sites[a],&j=op.sites[b];
    bond link{i.site,j.site,shifts(op.w*ref.shift.cast<double>(),dimension)+j.shift-i.shift};
    int k=0;
    for(; k<int(orbit.members.size());++k) {
      const auto &x=orbit.members[k].link;
      if(same(link,x)||same(link,x.reversed())) break;
    }
    if(k==int(orbit.members.size())) orbit.members.push_back({link,op.spin[a],op.spin[b]});
    bool reversed=!same(link,orbit.members[k].link);
    orbit.member_index.push_back(k);
    orbit.reversed.push_back(reversed);
    if(!k) stabilizer.push_back({op.spin[a],op.spin[b],reversed});
  }
  orbit.basis=project_basis(stabilizer,sites[a].time,sites[b].time,
                            pseudo?coordinates::cartesian:coordinates::exchange,"J");
  if(axes==spin_basis::local)
    orbit.basis=orbit.basis.components(form,sites[a].axes*spin_axes,sites[b].axes*spin_axes);
  else if(form!=tensor_form::standard) orbit.basis=orbit.basis.components(form);
  return orbit;
}
tensor_basis crystal::moment(int ref,spin_basis axes,tensor_form form) const {
  check_site(ref,sites.size());
  std::vector<action> stabilizer;
  for(const auto &op:operations) if(op.sites[ref].site==ref)
    stabilizer.push_back({axial(op.r),outer(spin_axes,op.spin[ref]),false});
  auto basis=project_basis(stabilizer,-matrix::Identity(),outer(spin_axes,sites[ref].time),
                           sites[ref].pseudo?coordinates::cartesian:coordinates::symmetric,"g");
  // Moment tensors here still have both indices in lab coordinates.
  // moments() applies spin_axes on the right only after evaluation.
  if(axes==spin_basis::local) return basis.components(form,sites[ref].axes,sites[ref].axes);
  if(form==tensor_form::standard) return basis;
  return basis.components(form,matrix::Identity(),spin_axes.transpose());
}
std::vector<matrix> crystal::moments(const std::vector<std::vector<double>> &values,
                                     spin_basis axes,tensor_form form) const {
  if(values.size()!=orbits.size()) throw error("moments","Supply one coefficient list per orbit");
  std::vector<matrix> out(sites.size());
  std::vector<bool> done(sites.size());
  for(int ref=0;ref<int(sites.size());++ref) if(!done[ref]) {
    const auto basis=moment(ref,axes,form);
    const auto &g=values[sites[ref].orbit];
    // A bare axial spin has the supplied axes exactly, including on
    // transported sites. No least-squares fit of the identity is needed.
    const bool bare=g.empty()&&!sites[ref].pseudo;
    matrix j=spin_axes;
    if(!bare) j=basis.evaluate(g.empty()?basis.project(matrix::Identity()):g)*spin_axes;
    for(const auto &op:operations) {
      int k=op.sites[ref].site;
      if(!done[k]) out[k]=bare?spin_axes:matrix(axial(op.r)*j*op.spin[ref].transpose());
      done[k]=true;
    }
  }
  return out;
}
}
