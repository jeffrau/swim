#include "model.hpp"
#include <crystal_geometry/geometry.hpp>
#include <stdexcept>

bool swim::validate_single_ions(const heisenberg_model &model) {
  vector<mat3> sums;
  for (const auto &bond : model.exchanges) {
    if (!is_single_ion(bond)) continue;
    if (sums.empty()) sums.resize(model.cell.sites.size(), mat3::Zero());
    sums.at(bond.site1) += bond.t;
  }
  for (const auto &j : sums)
    if (!j.allFinite() || !j.isApprox(j.transpose(), 1.e-11))
      throw std::invalid_argument("Single-ion anisotropy needs a finite symmetric tensor.");
  return !sums.empty();
}

unit_cell::unit_cell() : dim(3) {}
unit_cell::unit_cell(vec3 a1,vec3 a2,vec3 a3): a1(a1),a2(a2),a3(a3){
  units = 1.0;
  const double vol = volume();
  b1 = 2.0*pi/vol*a2.cross(a3);
  b2 = 2.0*pi/vol*a3.cross(a1);
  b3 = 2.0*pi/vol*a1.cross(a2);
  dim = 3;
}
unit_cell::unit_cell(vec3 a1,vec3 a2): a1(a1), a2(a2) {
  units = 1.0;
  const double padding=1e3*std::max(1.0,std::max(a1.norm(),a2.norm()));
  a3 = vec3(0,0,padding);
  if (a1.z()!=0. || a2.z()!=0.) a3=padding*a1.cross(a2).normalized();
  const double vol = volume();
  b1 = 2.0*pi/vol*a2.cross(a3);
  b2 = 2.0*pi/vol*a3.cross(a1);
  b3 = 2.0*pi/vol*a1.cross(a2);
  dim = 2;
}
unit_cell::unit_cell(vec3 a1): a1(a1) {
  units = 1.0;
  a2 = vec3(0,1e3*a1.norm(),0);
  a3 = vec3(0,0,1e3*a1.norm());
  if (a1.y()!=0. || a1.z()!=0.) {
    a2=1e3*a1.norm()*a1.unitOrthogonal();
    a3=1e3*a1.norm()*a1.cross(a2).normalized();
  }
  const double vol = volume();
  b1 = 2.0*pi/vol*a2.cross(a3);
  b2 = 2.0*pi/vol*a3.cross(a1);
  b3 = 2.0*pi/vol*a1.cross(a2);
  dim = 1;
}

double unit_cell::volume() {
  return (a1.dot(a2.cross(a3)));
}

void unit_cell::add_site(vec3 v) {
  sites.push_back(v);
  frames.push_back(mat3::Identity());
}

void unit_cell::add_site(vec3 v,double g) {
  sites.push_back(v);
  frames.push_back(g*mat3::Identity());
}


void unit_cell::add_site(vec3 v,mat3 frame) {
  sites.push_back(v);
  frames.push_back(frame);
}

vec3 return_to_bz(unit_cell cell, vec3 k) {
  mat3 B;
  B.col(0) = cell.b1;
  B.col(1) = cell.b2;  
  B.col(2) = cell.b3;
  mat3 Bi = B.inverse();
  vec3 f = Bi*k;
  double fx = f.x()-floor(f.x());
  double fy = f.y()-floor(f.y());
  double fz = f.z()-floor(f.z());

  vec3 q = fx*cell.b1 + fy*cell.b2 + fz*cell.b3;

  const int cut = 2; vec3 Qmin=q; double min_d=q.norm();
  for (int i1 = -cut; i1 <= cut; i1++) {
    for (int i2 = -cut; i2 <= cut; i2++) {
      for (int i3 = -cut; i3 <= cut; i3++) {
	vec3 Q = q-i1*cell.b1-i2*cell.b2-i3*cell.b3;
	if (Q.norm() <min_d) {
	  min_d = Q.norm();
	  Qmin = Q;
	}	
      }
    }    
  }

  return Qmin;
}

std::ostream& operator<<(std::ostream &out, bond& b) {
  out<<b.site1<<" -> "<<b.site2;
  out<<" ("<<b.index.x()<<","<<b.index.y()<<","<<b.index.z()<<")";
  return out;
}


bond::bond (int _site1,int _site2,vec3 _index) {
  site1=_site1; site2=_site2; index=_index;
}

bool operator==(bond x,bond y) {
  return ((y.site1 == x.site1) && (y.site2 == x.site2) && 
	  (y.index == x.index));
}

bond conjugate(const bond& x) {
  return bond(x.site2,x.site1,-x.index);
}
bool equivalent(const bond& x,const bond& y) {
  return (x == y || x == conjugate(y));
}


unit_cell build_cluster_cell(unit_cell& cell,int l1,int l2,int l3) {

  const vec3 a1 = cell.a1;
  const vec3 a2 = cell.a2;
  const vec3 a3 = cell.a3;
  vector<vec3>& sites = cell.sites;

  unit_cell cluster_cell;

  cluster_cell.a1 = l1*a1;
  cluster_cell.a2 = l2*a2;
  cluster_cell.a3 = l3*a3;

  for (int i1 = 0; i1 < l1; i1++) {
    for (int i2 = 0; i2 < l2; i2++) {
      for (int i3 = 0; i3 < l3; i3++) {
        for (int is = 0; is < sites.size(); is++) {
          vec3 v = i1*a1 + i2*a2 + i3*a3 + sites[is];	  	  
          cluster_cell.add_site(v,cell.frames[is]);
        }
      }
    }
  }
  cluster_cell.b1 = cell.b1/(double)l1;
  cluster_cell.b2 = cell.b2/(double)l2;
  cluster_cell.b3 = cell.b3/(double)l3;

  cluster_cell.dim = cell.dim;
  cluster_cell.units = cell.units;
  
  return cluster_cell;
}



namespace {
namespace cg = crystal_geometry;

cg::cell geometry(const unit_cell &c) {
  auto row = [](const vec3 &v) { return cg::point{v[0],v[1],v[2]}; };
  if (c.dim < 1 || c.dim > 3)
    throw std::invalid_argument("Expected one to three periodic vectors");
  vector<cg::point> axes{row(c.a1)}, sites;
  if (c.dim > 1) axes.push_back(row(c.a2));
  if (c.dim > 2) axes.push_back(row(c.a3));
  for (const auto &r : c.sites) sites.push_back(row(r));
  return {std::move(axes),std::move(sites)};
}

vector<bond> links_from_geometry(const vector<cg::bond> &links) {
  vector<bond> out;
  out.reserve(links.size());
  for (const auto &b : links)
    out.emplace_back(b.i,b.j,vec3(b.shift[0],b.shift[1],b.shift[2]));
  return out;
}

bool earlier(const bond &a, const bond &b) {
  return std::tie(a.site1,a.site2,a.index[0],a.index[1],a.index[2]) <
         std::tie(b.site1,b.site2,b.index[0],b.index[1],b.index[2]);
}

// Older models sometimes assign a nonsymmetric tensor directly to the
// returned direction. Equal distances used to be ordered by an unstable
// sort of a particular input sequence. Replay its tie order on small
// cells only, after the complete shell has already been determined.
// Unseen links retain their deterministic site/shift orientation.
vector<bond> orient(const unit_cell &c, int order, vector<bond> links) {
  // Crystal Geometry already returns links sorted by site and shift.
  const int n = c.sites.size();
  // Bound the optional replay's workspace. This limit never controls
  // which links are included in a shell.
  constexpr size_t replay_limit = 1u << 18;
  const double width = 2.*order+7;
  const double count = width*width*width*n*n;
  if (count > replay_limit) return links;
  const int r = order+3;
  vector<term<double>> ties;
  ties.reserve(size_t(count));
  for (int a=0; a<n; ++a) for (int b=0; b<n; ++b)
    for (int x=-r; x<=r; ++x) for (int y=-r; y<=r; ++y) for (int z=-r; z<=r; ++z) {
      const vec3 d = x*c.a1 + y*c.a2 + z*c.a3;
      ties.emplace_back(a,b,vec3(x,y,z),(c.sites[b]+d-c.sites[a]).norm());
    }
  std::sort(ties.begin(),ties.end());
  vector<bond> out;
  vector<bool> used(links.size());
  for (const bond &entry : ties) {
    const bond reverse = conjugate(entry);
    const bond &key = earlier(reverse,entry) ? reverse : entry;
    auto it = std::lower_bound(links.begin(),links.end(),key,earlier);
    if (it == links.end() || !(*it == key) || used[it-links.begin()]) continue;
    out.push_back(entry);
    used[it-links.begin()] = true;
    if (out.size() == links.size()) break;
  }
  for (size_t i=0; i<links.size(); ++i) if (!used[i]) out.push_back(links[i]);
  return out;
}
} // namespace

vector<bond> neighbours(unit_cell cell,int order) {
  if (order < 0 || cell.sites.empty())
    throw std::invalid_argument("Expected a populated cell and nonnegative shell number");
  if (!order) {
    vector<bond> onsite;
    for (int i=0; i<cell.sites.size(); ++i) onsite.emplace_back(i,i,vec3::Zero());
    return onsite;
  }
  auto links = cg::neighbours(geometry(cell),order,tol,cg::boundary::exclusive);
  return orient(cell,order,links_from_geometry(links));
}

vector<bond> neighbours(const unit_cell &cell,int order,double tolerance) {
  if (!std::isfinite(tolerance) || tolerance <= 0.)
    throw std::invalid_argument("Use a finite positive neighbour tolerance");
  auto lattice = geometry(cell);
  for (const auto &v : lattice.vectors)
    if (tolerance >= std::hypot(v[0],v[1],v[2])/2)
      throw std::invalid_argument("Neighbour tolerance must be less than half the shortest primitive vector");
  auto links = cg::neighbours(lattice,order,tolerance,cg::boundary::inclusive);
  return orient(cell,order,links_from_geometry(links));
}

vector<bond> shell(unit_cell cell,double cutoff) {
  return links_from_geometry(cg::within(geometry(cell),cutoff));
}

vector<vector<term<double> > > partition(vector<term<double> > terms) {
  sort(terms.begin(),terms.end());
  vector<vector<term<double> > > parted;
  vector<term<double> > current;
  double last=terms[0].t;
  for (int i=0; i < terms.size(); i++) {
    if (!eq(last,terms[i].t)) {
      parted.push_back(current);
      current.clear();
    }
    current.push_back(terms[i]);
    last = terms[i].t;
  }
  return parted;
}


mat3 axis_tensor(vec3 u) {
  mat3 ret;
  ret << 
    u.x()*u.x(),u.y()*u.x(),u.z()*u.x(),
    u.x()*u.y(),u.y()*u.y(),u.z()*u.y(),
    u.x()*u.z(),u.y()*u.z(),u.z()*u.z();
  return ret;
}
mat3 axis_cross(vec3 u) {
  mat3 ret;
  ret <<
    0.0,-u.z(),+u.y(),
    +u.z(),0.0,-u.x(),
    -u.y(),+u.x(),0.0;
  return ret;
}

mat3 rotation(vec3 axis,double angle) {
  vec3 u = axis.normalized();
  double c = cos(angle);
  double s = sin(angle);
  mat3 m1 = axis_cross(u);
  mat3 m2 = axis_tensor(u);
  return c*mat3::Identity()+s*m1+(1.0-c)*m2;
}

mat3 rotation_to_x(vec3 v) {
  const vec3 n = v/v.norm();
  const double theta = acos(n.z());
  const double phi   = atan2(n.y(),n.x());
  return rotation(vec3(0,1,0),pi/2.0-theta)*rotation(vec3(0,0,1),-phi);
}

vec3 find_lattice_part(unit_cell& cell,vec3 r) {
  mat3 a;
  a.col(0) = cell.a1;  a.col(1) = cell.a2;  a.col(2) = cell.a3;
  mat3 ai = a.inverse();
  
  vec3 index = ai*r;
  return vec3(round(index.x()),
	      round(index.y()),
	      round(index.z()));
}

pair<int,vec3> find_lattice_pair(unit_cell& cell,vec3 r) {
  vec3 base_index = find_lattice_part(cell,r);
  vec3 base = vector_from_index(cell,base_index);

  const int ns = cell.sites.size();

  const int range = 3;

  double min_dist = 1e10;
  vec3 min_ind = vec3(0,0,0);
  int min_is = 0;
  
  for (int i1 = -range; i1 <= range; i1++) {
    for (int i2 = -range; i2 <= range; i2++) {
      for (int i3 = -range; i3 <= range; i3++) {
	const vec3 ind = vec3(i1,i2,i3);
	for (int is = 0; is < ns; is++) {
	  vec3 cand = base + vector_from_index(cell,ind) + cell.sites[is];       
	  double dist = (cand-r).norm();
	  if (dist<min_dist) {
	    min_dist = dist;
	    min_ind = ind+base_index;
	    min_is = is;
	  }	  
	}
      }
    }
  }
  return pair<int,vec3>(min_is,min_ind);
}

bond apply_symmetry(mat3 rot, vec3 tau,
		    unit_cell& cell,
		    bond t) {
  const int is1 = t.site1;
  const int is2 = t.site2;  
  const vec3 index = t.index;
  
  const vec3 r1 = cell.sites[is1];
  const vec3 r2 = cell.sites[is2] + vector_from_index(cell,index);

  const vec3 r1p = rot*r1 + tau;
  const vec3 r2p = rot*r2 + tau;

  const pair<int,vec3> p1 = find_lattice_pair(cell,r1p);
  const pair<int,vec3> p2 = find_lattice_pair(cell,r2p);

  int is1p = p1.first;
  int is2p = p2.first;
  
  vec3 ind1p = p1.second;
  vec3 ind2p = p2.second;
  
  return bond(is1p,is2p,ind2p-ind1p);
}


    
void uniq_add(vector<bond >& ts,bond t) {
   for (int it = 0; it < ts.size(); it++) {
     if (equivalent(ts[it],t)) {
       return;
     }
   }
   ts.push_back(t);
}
int find_bond(vector<bond >& ts,bond t) {
   for (int it = 0; it < ts.size(); it++) {
     if (equivalent(ts[it],t)) {
       return it;
     }
   }
   return -1;
}



vector<vector<bond> > classify_terms(vector<pair<mat3,vec3> > symms,
				     unit_cell& cell,
				     vector<bond> bonds) {
  const int nb = bonds.size();
  const int ns = symms.size();
  
  vector<bool> visited(nb);
  vector<vector<bond> > cls;
  for (int ib = 0; ib < nb; ib++) {
    const bond b = bonds[ib];
    if (!visited[ib]) {
      vector<bond> cl;
      for (int is = 0; is < ns; is++) {
	const mat3 rot = symms[is].first;
	const vec3 tau = symms[is].second;
	const bond bp = apply_symmetry(rot,tau,cell,b);
	uniq_add(cl,bp);
	const int ibp = find_bond(bonds,bp);
	assert(ibp >= 0);
	visited[ibp] = true;
      }
      visited[ib] = true;
      cls.push_back(cl);
    }    
  }

  return cls;
}
