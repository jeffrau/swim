#include "simulation.hpp"

float64 simulation::schedule (float64 x,float64 T0,float64 T1) {
  const float64 A  = 0.4;
  const float64 w  = 8.0*pi;
  const int n      = 4;
  const float64 f  = pow((1-x),n)*(1.0 + A*sin(w*x)*sin(w*x));
  return (T1-T0)*f+T0;
}

float64 simulation::linear_schedule (float64 x,float64 T0,float64 T1) {
  const float64 A  = 0.4;
  const float64 w  = 8.0*pi;
  const int n      = 4;
  const float64 f  = pow((1-x),n)*(1.0 + A*sin(w*x)*sin(w*x));
  return T1*(1-x)+T0*x;
}

simulation::simulation() {
  index_ir = nullptr;
  index_field = nullptr;
  index_nn = nullptr;
  index_ex = nullptr;
  
  s = nullptr;
  
}

simulation::simulation(spin_model<mat3,vec3> model,double S,
		       const int l1,const int l2,const int l3,
		       const int64 seed) : simulation() {
                         
  allocate(model,S,l1,l2,l3,seed);   
}

void simulation::allocate(spin_model<mat3,vec3> _model,double _S,
			  const int _l1,const int _l2,const int _l3,
			  const int64 _seed) {

  S = _S;
  l1 = _l1; l2 = _l2; l3 = _l3;

  base_model = _model;
  const bool anisotropy = swim::validate_single_ions(base_model);
  model = build_cluster_spin_model(base_model,l1,l2,l3);

  ////////////////////////////////////////////////////////////////////////////////
  
  ns = base_model.cell.sites.size();
  nr = model.cell.sites.size();
  nb = model.exchanges.size();

  ////////////////////////////////////////////////////////////////////////////////
  
  seed = _seed;

  ////////////////////////////////////////////////////////////////////////////////
  
  rng = rng_t(static_cast<pcg32::state_type>(seed));

  accepted = total = 0;
    
  ////////////////////////////////////////////////////////////////////////////////

  vector<vector<int> > index_table(nr);
  vector<vector<mat3> > exch_table(nr);

  local_quadratic.clear();
  if (anisotropy) local_quadratic.resize(nr, mat3::Zero());
  for (int ib = 0; ib < nb; ib++) {
    const auto b = model.exchanges[ib];
    const site_t ir1 = b.site1;
    const site_t ir2 = b.site2;    
    const mat3 t   = 0.5*S*S*b.t;

    const double t_norm = t.lpNorm<Eigen::Infinity>();

    if (t_norm != 0.) {
      if (anisotropy && ir1 == ir2)
        local_quadratic[ir1] += t + t.transpose();
      index_table[ir1].push_back(ir2);
      index_table[ir2].push_back(ir1);
      
      exch_table[ir1].push_back(t);
      exch_table[ir2].push_back(t.transpose());
    }
  }

  nn_max = 0;
  for (int ir = 0; ir < nr; ir++) {
    if (index_table[ir].size() > nn_max) {
      nn_max = index_table[ir].size();
    }
  }

  index_ir = new site_t[nn_max*nr];
  index_ex = new mat3[nn_max*nr];
  index_nn = new site_t[nr]; 

  for (int ir = 0; ir < nr; ir++) {
    index_nn[ir] = index_table[ir].size();
    for (int in = 0; in < index_nn[ir]; in++) {
      index_ir[ir*nn_max+in] = index_table[ir][in];
      index_ex[ir*nn_max+in] = exch_table[ir][in];      
    }    
  }

  index_field = new vec3[nr];
  for (int ir = 0; ir < nr; ir++) {
    const mat3 frame = model.cell.frames[ir];    
    index_field[ir] = -S*frame.transpose()*model.fields[ir];
  }
  
  ////////////////////////////////////////////////////////////////////////////////
  
  s = new vec3[nr];
  
  ////////////////////////////////////////////////////////////////////////////////

  ew_dipolar = false;
  
  ////////////////////////////////////////////////////////////////////////////////  
}

void simulation::enable_dipolar(double lambda, int cutoff) {
  ew_dipolar = true;
  ew = ewald(model,lambda,cutoff);

  ew_D.resize(nr);
  for (int ir = 0; ir < nr; ir++) {
    ew_D[ir].resize(nr);
  }
  for (int ir1 = 0; ir1 < nr; ir1++) {
    for (int ir2 = 0; ir2 < nr; ir2++) {
      ew_D[ir1][ir2] = S*S*ew.eval(ir1,ir2,vec3(0,0,0),vec3(0,0,0)).real();
    }
  }
  
}

void simulation::enable_dipolar() {
  const double lambda0 = sqrt(pi/std::abs(model.cell.volume()));
  const int cutoff0 = 8;
  enable_dipolar(lambda0,cutoff0);
}


simulation::~simulation() {

  if (s != nullptr) { delete [] s;}
  
  if (index_ir != nullptr) {delete [] index_ir;}
  if (index_nn != nullptr) {delete [] index_nn;}
  if (index_ex != nullptr) {delete [] index_ex;}
  if (index_field != nullptr) {delete [] index_field;}  
  
}

vec3 simulation::random_vec3() {  
  const double z = rng.uniform(-1.0,1.0);
  const double p = rng.uniform(0.0,2*pi);
  const double f = sqrt(1.0-z*z);
  return vec3(f*cos(p),f*sin(p),z);
}
   
void simulation::initialize() {   
  for (site_t ir = 0; ir < nr; ir++) {
    s[ir] = random_vec3();
  }
  energy = naive_energy();
  accepted = total = 0;  
}

void simulation::reinitialize() {
  energy = naive_energy();
  accepted = total = 0;  
}

  
double simulation::naive_energy() {
  long double en = 0.0;
  for (site_t ir = 0; ir < nr; ir++) {    
    const site_t nn = index_nn[ir];  
    const site_t *ind_ir = &index_ir[ir*nn_max];
    const mat3   *ind_ex = &index_ex[ir*nn_max];  
    
    for (site_t in = 0; in < nn; in++) {
      const site_t irp = ind_ir[in];
      const mat3   ex  = ind_ex[in];
      en += 0.5*s[ir].dot(ex*s[irp]);
    }
    
    en += s[ir].dot(index_field[ir]);
  }

  if (ew_dipolar) {    
    for (int ir1 = 0; ir1 < nr; ir1++) {
      for (int ir2 = 0; ir2 < nr; ir2++) {
	const mat3 d = ew_D[ir1][ir2];
	en += 0.5*s[ir1].dot(d*s[ir2]);
      }
    }
  }

  return en;
}


vec3 simulation::field(const site_t ir) {
    
  vec3 h = index_field[ir];  

  const site_t nn = index_nn[ir];
  const site_t k  = ir*nn_max;
  const site_t *ind_ir = &index_ir[k];
  const mat3   *ind_ex = &index_ex[k];
    
  for (site_t in = 0; in < nn; in++) {
    const site_t irp = ind_ir[in];
    h += (ind_ex[in]*s[irp]);
  }

  if (ew_dipolar) {    
    for (int irp = 0; irp < nr; irp++) {
      const mat3 d = ew_D[ir][irp];
      h += d*s[irp];
    }
  }  
      
  return h;    
}


namespace {
// field() is the derivative at the old spin. A finite update also
// changes the field created by that spin and its periodic images.
double move_energy(simulation &sim, site_t i, const vec3 &ds) {
  double change = sim.field(i).dot(ds);
  if (!sim.local_quadratic.empty()) {
    change += .5 * ds.dot(sim.local_quadratic[i] * ds);
    if (sim.ew_dipolar) change += .5 * ds.dot(sim.ew_D[i][i] * ds);
  }
  return change;
}
}

void simulation::flip_move(const site_t ir,const double T) {

  const double d0 = min(T,2.0);

  const vec3 s0 = s[ir];
  const vec3 ds = (s0+d0*random_vec3()).normalized() - s0;
  
  const double den = move_energy(*this, ir, ds);

  if (den <= 0.0 or den < -T*log(rng.uniform(0.0,1.0)) ) {
    s[ir]  += ds;
    energy += den;
    accepted++;
  }
  
  total++;
}

void simulation::heat_bath_move(const site_t ir,const double T) {
  if (!local_quadratic.empty()) {
    // A linear heat bath would violate detailed balance. Use a uniform
    // spherical Metropolis proposal, including for a field-free ion.
    const vec3 trial = random_vec3();
    const double change = move_energy(*this, ir, trial - s[ir]);
    if (change <= 0. || change < -T * log(rng.uniform(0.,1.))) {
      s[ir] = trial;
      energy += change;
    }
    return;
  }

  const vec3 x  = s[ir];
  
  const vec3 h  = field(ir);  
  const vec3 nh = h.normalized();
  
  const double K = h.norm()/T;
  const double p = rng.uniform(0.0,1.0);
  const double phi   = 2.0*pi*rng.uniform(0.0,1.0);

  constexpr double lim = log(std::numeric_limits<double>::max());
  
  double theta0;  
  if (K >= lim) {
    theta0 = acos(-(1.0 + log(p)/K));    
  } else if (K <= -lim) {
    theta0 = acos(1.0-log(1.0-p)/K);
  } else {
    const double z = exp(-K);
    theta0 = acos(-log(z*(1.0-p)+p/z)/K);
  }
  const double theta = theta0;  

  const vec3 y = vec3(cos(phi)*sin(theta),
		      sin(phi)*sin(theta),
		      cos(theta));

  const vec3 q = vec3(p,0,1).normalized();
  const vec3 u = q.cross(nh).normalized();
  const vec3 v = u.cross(nh);

  const mat3 rot = (mat3() << u, v, nh).finished();

  const vec3 xp = rot*y;

  
  const vec3 ds = xp-x;
  const double den = h.dot(ds);
  
  s[ir]   = xp;
  energy += den;
}


void simulation::relax_move(const site_t ir) {
  // Reflection in the instantaneous field only preserves linear energies.
  if (!local_quadratic.empty()) return;

  const vec3 x  = s[ir];
  const vec3 nh = field(ir).normalized();
  
  const vec3 xp = -x + 2.0*nh*(nh.dot(x));

  const vec3 d = xp-x;
  
  s[ir]  = xp;

}


void simulation::step(const double T) {
  const site_t ir = rng.uniform((site_t)0,nr-1);
  flip_move(ir,T);    
}


void simulation::sweep(const double T,const int n) {

  site_buffer.resize(n);  
  rng.generate(site_buffer,(site_t)0,nr-1);
  
  for (int i = 0; i < n; i++) {
    const site_t ir = site_buffer[i];
    heat_bath_move(ir,T);
    //flip_move(ir,T);
  }
 
  rng.generate(site_buffer,(site_t)0,nr-1);
  for (int i = 0; i < n; i++) {
    const site_t ir = site_buffer[i];
    relax_move(ir);
  }
  
}

void simulation::sweep(const double T) {
  sweep(T,nr);    
}

void simulation::thermalize(const double T,const int nsw) {
  for (int isw = 0; isw < nsw; isw++) {
    sweep(T);
  }
}
void simulation::anneal(const double T0,const double T1,const int nsw) {
  initialize();
  for(auto x : linspace(0.0,1.0,nsw)) {
    const double T = linear_schedule(x,T0,T1);
    sweep(T);    
  }
}

void simulation::iterative_minimization(const double Tmax,const int nsw) {
  anneal(1.e-16, Tmax, nsw);
  minimize_order(1.e-14, std::max(1, nsw));
}

vector<double> simulation::naive_energy_gradient() {
  vector<double> den(2*nr);
  for (int i = 0; i < nr; ++i) {
    const double t = acos(s[i].z()), p = atan2(s[i].y(),s[i].x());
    // Both copies of an on-site spin contribute to field(i). Project
    // the complete gradient onto the two tangents at that same site.
    const vec3 g = field(i);
    den[2*i] = g.dot(vec3(cos(t)*cos(p),cos(t)*sin(p),-sin(t)));
    den[2*i+1] = g.dot(vec3(-sin(p),cos(p),0)*sin(t));
  }
  return den;
}

classical_minimum simulation::minimize_order(double tolerance, int max_iter, int starts) {
  swim::classical_problem p;
  p.field.assign(index_field, index_field + nr);
  p.bonds.reserve(model.exchanges.size());
  // The native list is directed. The standalone energy counts each entry
  // once and differentiates both endpoints, even for a folded self-image.
  for (const auto &b : model.exchanges)
    p.bonds.push_back({b.site1, b.site2, .5*S*S*b.t});
  if (ew_dipolar)
    for (int i = 0; i < nr; ++i) for (int j = 0; j < nr; ++j)
      p.bonds.push_back({i, j, .5*ew_D[i][j]});
  matd initial(nr, 3);
  for (int i = 0; i < nr; ++i) initial.row(i) = s[i].transpose();
  auto best = swim::minimize_order(p, initial, tolerance, max_iter, starts, seed);
  for (int i = 0; i < nr; ++i) s[i] = best.order.row(i).transpose();
  energy = best.energy;
  return best;
}

void simulation::cond_anneal(const double T0,const double T1,const int nsw,
					const double energy0) {
  initialize();
  for(auto x : linspace(0.0,1.0,nsw)) {
    const double T = schedule(x,T0,T1);
    sweep(T);
    if (fabs(energy-energy0)<1e-10) {
      break;
    }
  }
}

void simulation::swap_state(simulation& sim) {
  
  swap(s,sim.s);
  swap(energy,sim.energy);
}
