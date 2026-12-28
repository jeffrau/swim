#include "model.hpp"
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

unit_cell::unit_cell(){}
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
  a3 = vec3(0,0,1e3*std::max(1.0,std::max(a1.norm(),a2.norm())));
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

  cluster_cell.units = cell.units;
  
  return cluster_cell;
}



vector<bond> neighbours(unit_cell cell,int order) {
  int depth = order+3;
  vec3 v1,v2;

  vector<term<double> > terms;
  for (int s1=0; s1 < cell.sites.size(); s1++) {
    v1 = cell.sites[s1];
    for (int s2=0; s2 < cell.sites.size(); s2++) {
      for (int i1=-depth; i1 <= depth; i1++) {
	for (int i2=-depth; i2 <= depth; i2++) {
	  for (int i3=-depth; i3 <= depth; i3++) {
	    const vec3 index = vec3(i1,i2,i3);
	    v2 = cell.sites[s2] + vector_from_index(cell,index);
	    const double dist = (v2-v1).norm();
	    terms.push_back(term<double>(s1,s2,index,dist));
	  }
	}
      }
    }
  }

  vector<vector<term<double> > > parted = partition(terms);

  vector<term<double> > ret_terms = reduce(parted.at(order));

  vector<bond> ret_bonds;
  for (int i = 0; i < ret_terms.size(); i++) {
    ret_bonds.push_back(term_to_bond(ret_terms[i]));
  }
  
  return ret_bonds;
  
}

vector<bond> shell(unit_cell cell,double cutoff) {
  int depth = 3*round(cutoff);
  vec3 v1,v2;

  vector<term<double> > terms;
  for (int s1=0; s1 < cell.sites.size(); s1++) {
    v1 = cell.sites[s1];
    for (int s2=0; s2 < cell.sites.size(); s2++) {
      for (int i1=-depth; i1 <= depth; i1++) {
	for (int i2=-depth; i2 <= depth; i2++) {
	  for (int i3=-depth; i3 <= depth; i3++) {
	    const vec3 index = vec3(i1,i2,i3);
	    v2 = cell.sites[s2] + vector_from_index(cell,index);
	    const double dist = (v2-v1).norm();
	    if (dist <= cutoff && dist > 0) {
	      terms.push_back(term<double>(s1,s2,index,dist));
	    }
	  }
	}
      }
    }
  }
  vector<term<double> > ret_terms = reduce(terms);
  vector<bond> ret_bonds;
  for (int i = 0; i < ret_terms.size(); i++) {
    ret_bonds.push_back(term_to_bond(ret_terms[i]));
  }  
  return ret_bonds;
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
