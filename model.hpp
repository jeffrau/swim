#pragma once
#include "common.hpp"
#include "args.hpp"

using std::abs; using std::conj; using std::arg;
typedef std::complex<double> complex;

typedef Eigen::Vector3d vec3;
typedef Eigen::Matrix3d mat3;
typedef Eigen::MatrixXcd mat;
typedef Eigen::VectorXcd vec;

typedef Eigen::Vector3cd vec3c;
typedef Eigen::Matrix3cd mat3c;

typedef Eigen::MatrixXd matd;
typedef Eigen::VectorXd vecd;

struct unit_cell {
  vec3 a1,a2,a3;
  vec3 b1,b2,b3;
  int dim;
  vector<vec3> sites; 
  vector<mat3> frames;
  double units;
  unit_cell();
  unit_cell(vec3 a1,vec3 a2,vec3 a3);
  unit_cell(vec3 a1,vec3 a2);
  unit_cell(vec3 a1);
  void add_site(vec3 v);
  void add_site(vec3 v,double g);
  void add_site(vec3 v,mat3 frame);
  double volume();
};

struct bond {
  int site1,site2; vec3 index;
  bond() {};
  bond (int _site1,int _site2,vec3 _index);
};

std::ostream& operator<<(std::ostream &out, bond& b);

mat3 axis_tensor(vec3 u);
mat3 axis_cross(vec3 u);
mat3 rotation(vec3 axis,double angle);
mat3 rotation_to_x(vec3 v);


vec3 return_to_bz(unit_cell cell, vec3 k);


inline vec3 vector_from_index(unit_cell cell,vec3 index) {
  return cell.a1*index.x()+cell.a2*index.y()+cell.a3*index.z();
}

inline vec3 delta(unit_cell cell,bond b) {
  return cell.sites[b.site2] - cell.sites[b.site1] + vector_from_index(cell,b.index);
}

inline bool eq(const double x,const double y) {return fabs(x-y)<tol;}
inline bool eq(const complex x,const complex y) {
  return eq(real(x),real(y)) && eq(imag(x),imag(y));
}
inline bool eq(const vec3 u,const vec3 v) {
  return 
    eq(u.x(),v.x()) && 
    eq(u.y(),v.y()) &&
    eq(u.z(),v.z()); 
}

template <typename T>
struct term : public bond {
  T t;
  term () {}
  term (int _site1,int _site2,vec3 _index,T _t) :bond(_site1,_site2,_index){t=_t;}
};


template <typename T>
bool operator==(term<T> x,term<T> y) {
  return ((y.site1 == x.site1) && (y.site2 == x.site2) && 
	  (y.index == x.index) && (eq(y.t,x.t)));
}

inline double conjugate(double x) {return x;}
inline complex conjugate(complex x) {return conj(x);}
inline mat3 conjugate(mat3 x){return x.transpose();}

template <typename T>
term<T> conjugate(const term<T>& x) {
  return term<T>(x.site2,x.site1,-x.index,conjugate(x.t));
}

	
bool operator==(bond x,bond y);
bond conjugate(const bond& x);
bool equivalent(const bond& x,const bond& y);
 
template <typename T>
inline bool equivalent(const term<T>& x,const term<T>& y) {
  return (x == y || x == conjugate(y));
}
template <typename T>
bond term_to_bond(term<T> x) {
  return bond(x.site1,x.site2,x.index);
}  
template <typename T>
term<T> bond_to_term(bond b,T t) {
  return term<T>(b.site1,b.site2,b.index,t);
}

vec3 find_lattice_part(unit_cell& cell,vec3 r);
    
pair<int,vec3> find_lattice_pair(unit_cell& cell, vec3 r);


bond apply_symmetry(mat3 rot, vec3 tau,unit_cell& cell,bond t);
		   
vector<vector<bond> > classify_terms(vector<pair<mat3,vec3> > symms,
						 unit_cell& cell,
						 vector<bond> bonds);


    
inline bool operator<(const term<double>& x,const term<double>& y) {
  return x.t<y.t;
}

vector<vector<term<double> > > partition(vector<term<double> > terms);

template <typename T>
vector<term<T> > reduce(vector<term<T> > terms) {
  vector<term<T> > ret;
  for (int i = 0; i < terms.size(); i++) {
    bool found = false;
    for (int j = 0; j < ret.size(); j++) {
      if (terms[i] == ret[j]) {
	ret[j].t += terms[i].t; found=true; break;
      }
      if (terms[i] == conjugate(ret[j])) {
	ret[j].t += conjugate(terms[i].t); found=true; break;
      }     
    }
    if (!found){ret.push_back(terms[i]);}    
  }
  return ret;
}

vector<bond> neighbours(unit_cell cell,int order);
vector<bond> neighbours(const unit_cell &cell,int order,double tolerance);
vector<bond> shell(unit_cell cell,double cutoff);

inline int8 subl(const site_t ir,const int8 ns) {
  return ir%ns;
}
inline int8 part1(const site_t ir,const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  return (ir/ns)/(l2*l3);
}
inline int8 part2(const site_t ir,const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  return ((ir/ns)/l3)%l2;
}
inline int8 part3(const site_t ir,const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  return (ir/ns)%l3;
}

inline int8 shift(const site_t i,const int8 l) {
  return (i+l)%l;
}


inline site_t index(const int8 i1,const int8 i2,const int8 i3,
                    const int8 is,
                    const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  
  const int8 i1r = shift(i1,l1);
  const int8 i2r = shift(i2,l2);
  const int8 i3r = shift(i3,l3);  
  return ((l3*(l2*i1r+i2r)+i3r)*ns)+is;
}


inline site_t reindex(const site_t ir,
                      const int8 sh1,const int8 sh2,const int8 sh3,
                      const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  const int is = subl(ir,ns);
  const int i1 = part1(ir,l1,l2,l3,ns), i2 = part2(ir,l1,l2,l3,ns), i3 = part3(ir,l1,l2,l3,ns);  
  return index(i1+sh1,i2+sh2,i3+sh3,is,l1,l2,l3,ns);	  
}
inline site_t reindex(const site_t ir,
                      const int8 sh1,const int8 sh2,const int8 sh3, const int8 sh0,
                      const int8 l1,const int8 l2,const int8 l3,const int8 ns) {
  const int i1 = part1(ir,l1,l2,l3,ns), i2 = part2(ir,l1,l2,l3,ns), i3 = part3(ir,l1,l2,l3,ns);    
  return index(i1+sh1,i2+sh2,i3+sh3,sh0,l1,l2,l3,ns);	  
}


unit_cell build_cluster_cell(unit_cell& cell,int l1,int l2,int l3);

template <typename T>
vector<term<T> > build_cluster_terms(unit_cell& cell,
				     int l1,int l2,int l3,
				     vector<term<T> > terms) {
  const int sh = l1*l2*l3;
  
  const vec3 a1 = cell.a1;
  const vec3 a2 = cell.a2;
  const vec3 a3 = cell.a3;
  vector<vec3>& sites = cell.sites;
  
  vector<term<T> > cluster_terms;
  for (int i1 = 0; i1 < l1; i1++) {
    for (int i2 = 0; i2 < l2; i2++) {
      for (int i3 = 0; i3 < l3; i3++) {

        for (int ib = 0; ib < terms.size(); ib++) {
          const term<T> x = terms[ib];
          const int is1 = x.site1; 
          const int is2 = x.site2;
          const vec3 index = x.index;
          const T t = x.t;

          const vec3 delta = index + vec3(i1,i2,i3);
          const int r1 = ((int)delta.x()+sh) % l1; 
          const int r2 = ((int)delta.y()+sh) % l2; 
          const int r3 = ((int)delta.z()+sh) % l3; 

          const int d1 = ((int)delta.x()-r1)/l1;
          const int d2 = ((int)delta.y()-r2)/l2;
          const int d3 = ((int)delta.z()-r3)/l3;

          const int cluster_site1 = is1 + sites.size()*(i3+l3*(i2+l2*i1));
          const int cluster_site2 = is2 + sites.size()*(r3+l3*(r2+l2*r1));


          const vec3 cluster_index = vec3(d1,d2,d3);

          const term<T> cluster_term = term<T>(cluster_site1,
                                               cluster_site2,
                                               cluster_index,
                                               t);

          cluster_terms.push_back(cluster_term);
        }

      }
    }
  }

  return cluster_terms;
}

template<typename T>
vector<T> build_cluster_fields(unit_cell& cell,
			       int l1,int l2,int l3,
			       vector<T> fields) {

  const vec3 a1 = cell.a1;
  const vec3 a2 = cell.a2;
  const vec3 a3 = cell.a3;
  vector<vec3>& sites = cell.sites;

  vector<T> cluster_fields;
  
  for (int i1 = 0; i1 < l1; i1++) {
    for (int i2 = 0; i2 < l2; i2++) {
      for (int i3 = 0; i3 < l3; i3++) {
        for (int is = 0; is < sites.size(); is++) {
	  cluster_fields.push_back(fields[is]);
        }
      }
    }
  }
  return cluster_fields;
}


////////////////////////////////////////////////////////////////////////////////

template<typename ex_type,typename field_type>
struct spin_model {
  unit_cell cell;
  vector<term<ex_type> > exchanges;
  vector<field_type> fields;
};

template<typename ex_type,typename field_type>
spin_model<ex_type,field_type> build_cluster_spin_model(spin_model<ex_type,field_type> model,
							int l1,int l2,int l3) {
  spin_model<ex_type,field_type> cluster_model;
  cluster_model.cell      = build_cluster_cell(model.cell,l1,l2,l3);
  cluster_model.exchanges = build_cluster_terms(model.cell,l1,l2,l3,model.exchanges);
  cluster_model.fields    = build_cluster_fields(model.cell,l1,l2,l3,model.fields);
  return cluster_model;
}

typedef spin_model<mat3,vec3> heisenberg_model;
typedef spin_model<double,vec3> ising_model;

namespace swim {
inline bool is_single_ion(const term<mat3> &bond) {
  return bond.site1 == bond.site2 && bond.index.isZero(0.);
}

// Check the sum at each site, allowing multiple directed contributions.
// Returns true if the model has any explicit single-ion terms.
bool validate_single_ions(const heisenberg_model &model);
}

template<typename T>
string format_term(term<T> t) {
  std::stringstream ss;
  ss.precision(16);
  ss<<"[";
  ss<<format_value(t.site1)<<",";
  ss<<format_value(t.site2)<<",";
  ss<<format_value(t.index)<<",";
  ss<<format_value(t.t)<<"]";  
  return ss.str();  
}
template<>
inline string format_value(term<double> t){return format_term<double>(t);}
template<>
inline string format_value(term<mat3> t){return format_term<mat3>(t);}
template<>
inline string format_value(term<vec3> t){return format_term<vec3>(t);}


template<typename ex_type,typename field_type>
map<string,string> output_model(spin_model<ex_type,field_type> model) {
  map<string,string> output;

  output["a1"] = format_value(model.cell.a1);
  output["a2"] = format_value(model.cell.a2);
  output["a3"] = format_value(model.cell.a3);

  output["b1"] = format_value(model.cell.b1);
  output["b2"] = format_value(model.cell.b2);
  output["b3"] = format_value(model.cell.b3);
  
  output["sites"] = format_vector(model.cell.sites);
  output["frames"] = format_vector(model.cell.frames);

  output["exchanges"] = format_vector(model.exchanges);

  output["fields"] = format_vector(model.fields);

  return output;
}

////////////////////////////////////////////////////////////////////////////////
