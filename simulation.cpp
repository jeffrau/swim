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

  const auto t_tol = 1e-10;
  for (int ib = 0; ib < nb; ib++) {
    const auto b = model.exchanges[ib];
    const site_t ir1 = b.site1;
    const site_t ir2 = b.site2;    
    const mat3 t   = 0.5*S*S*b.t;

    const double t_norm = t.lpNorm<Eigen::Infinity>();

    if (t_norm > t_tol) {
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
  double en = 0.0;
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


void simulation::flip_move(const site_t ir,const double T) {

  const double d0 = min(T,2.0);

  const vec3 s0 = s[ir];
  const vec3 ds = (s0+d0*random_vec3()).normalized() - s0;
  
  const vec3 h = field(ir);

  const double den = h.dot(ds);

  if (den <= 0.0 or den < -T*log(rng.uniform(0.0,1.0)) ) {
    s[ir]  += ds;
    energy += den;
    accepted++;
  }
  
  total++;
}

void simulation::heat_bath_move(const site_t ir,const double T) {
  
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
  const int n = nr;
  const double Tmin = 1e-16;
  anneal(Tmin,Tmax,nsw);  
  for (int isw = 0; isw < nsw; isw++) {
    site_buffer.resize(n);  
    rng.generate(site_buffer,(site_t)0,nr-1);
    for (int i = 0; i < n; i++) {
      const site_t ir = site_buffer[i];
      heat_bath_move(ir,Tmin);
    }  
  }
}


vector<double> simulation::naive_energy_gradient() {
  vector<double> den(2*nr);  
  vector<vec3> dsdt(nr),dsdp(nr);
  for (int ir = 0; ir < nr; ir++) {
    const double t = acos(s[ir].z());
    const double p = atan2(s[ir].y(),s[ir].x());
    dsdt[ir] = vec3(cos(t)*cos(p),cos(t)*sin(p),-sin(t));
    dsdp[ir] = vec3(-sin(p),cos(p),0)*sin(t);
  }

  for (site_t ir = 0; ir < nr; ir++) {
    
    const site_t nn = index_nn[ir];  
    const site_t *ind_ir = &index_ir[ir*nn_max];
    const mat3   *ind_ex = &index_ex[ir*nn_max];

    double Dt = 0.0,Dp = 0.0;    
    for (site_t in = 0; in < nn; in++) {
      const site_t irp = ind_ir[in];
      const mat3   ex  = ind_ex[in];
      Dt += s[ir].dot(ex*dsdt[irp]);
      Dp += s[ir].dot(ex*dsdp[irp]);
    }
    
    den[2*ir+0] = Dt + index_field[ir].dot(dsdt[ir]);    
    den[2*ir+1] = Dp + index_field[ir].dot(dsdp[ir]);    
  }


  if (ew_dipolar) {    
    for (int ir1 = 0; ir1 < nr; ir1++) {
      double Dt = 0.0,Dp = 0.0;    
      for (int ir2 = 0; ir2 < nr; ir2++) {
	const mat3 d = ew_D[ir1][ir2];
	Dt += s[ir1].dot(d*dsdt[ir2]);
	Dp += s[ir1].dot(d*dsdp[ir2]);
      }    
      den[2*ir1+0] += Dt;
      den[2*ir1+1] += Dp;
    }
  }  

  return den;
}

#ifdef vertex_without_gsl
pair<double,int> simulation::direct_minimization(double, double, size_t) {
  throw std::runtime_error("Classical minimization requires a build with -Dvertex_gsl=on.");
}

pair<double,int> simulation::gradient_minimization(double, double) {
  throw std::runtime_error("Classical minimization requires a build with -Dvertex_gsl=on.");
}
#else
#include <gsl/gsl_multimin.h>

double gsl_energy(const gsl_vector *x,void *params) {
  simulation *sim = (simulation*)params;
  for (int ir = 0; ir < sim->nr; ir++) {
    const double t = gsl_vector_get(x,2*ir+0);
    const double p = gsl_vector_get(x,2*ir+1);
    const double vx = sin(t)*cos(p);
    const double vy = sin(t)*sin(p);
    const double vz = cos(t);
    sim->s[ir].x() = vx;
    sim->s[ir].y() = vy;
    sim->s[ir].z() = vz;    
  }
  const double en = sim->naive_energy();
  /*
  cout<<"# en"<<endl;
  cout<<"en = "<<en<<endl;
  cout<<"#"<<endl;*/
  return en;
}

void gsl_enden(const gsl_vector* x, void* params, double* f, gsl_vector * g) {
  simulation *sim = (simulation*)params;  
  for (int ir = 0; ir < sim->nr; ir++) {
    const double t = gsl_vector_get(x,2*ir+0);
    const double p = gsl_vector_get(x,2*ir+1);
    
    const double vx = sin(t)*cos(p);
    const double vy = sin(t)*sin(p);
    const double vz = cos(t);
    sim->s[ir].x() = vx;
    sim->s[ir].y() = vy;
    sim->s[ir].z() = vz;    
  }
  const double en = sim->naive_energy();
  const vector<double> den = sim->naive_energy_gradient();
  *f = en;
  for (int ir = 0; ir < sim->nr; ir++) {
    gsl_vector_set(g,2*ir+0,den[2*ir+0]);
    gsl_vector_set(g,2*ir+1,den[2*ir+1]);
  }
  /*
  cout<<"# en_den"<<endl;
  cout<<"en = "<<en<<endl;
  for (int ir = 0; ir < sim->nr; ir++) {
    cout<<"t[ir] = "<<den[2*ir+0]<<endl;
    cout<<"p[ir] = "<<den[2*ir+1]<<endl;
  }
  cout<<"#"<<endl;*/
}

void gsl_den(const gsl_vector* x, void* params, gsl_vector * g) {
  simulation *sim = (simulation*)params;  
  for (int ir = 0; ir < sim->nr; ir++) {
    const double t = gsl_vector_get(x,2*ir+0);
    const double p = gsl_vector_get(x,2*ir+1);
    
    const double vx = sin(t)*cos(p);
    const double vy = sin(t)*sin(p);
    const double vz = cos(t);
    sim->s[ir].x() = vx;
    sim->s[ir].y() = vy;
    sim->s[ir].z() = vz;    
  }
  const vector<double> den = sim->naive_energy_gradient();
  for (int ir = 0; ir < sim->nr; ir++) {
    gsl_vector_set(g,2*ir+0,den[2*ir+0]);
    gsl_vector_set(g,2*ir+1,den[2*ir+1]);
  }
  /*cout<<"# den"<<endl;
  for (int ir = 0; ir < sim->nr; ir++) {
    cout<<"t[ir] = "<<den[2*ir+0]<<endl;
    cout<<"p[ir] = "<<den[2*ir+1]<<endl;
  }
  cout<<"#"<<endl;*/
}

 

pair<double,int> simulation::direct_minimization(double ftol, double niter, size_t stall_limit) {

  const int n = 2*nr;

  const gsl_multimin_fminimizer_type *T = 
    gsl_multimin_fminimizer_nmsimplex2;
  
  gsl_multimin_fminimizer *sol = NULL;
  gsl_vector *ss, *x;
  gsl_multimin_function minex_func;

  size_t iter = 0;
  int status;
  double size = std::numeric_limits<double>::infinity();
  double best = size;
  size_t last_improvement = 0;

  /* Starting point */
  x = gsl_vector_alloc (n);
  for (int ir = 0; ir < nr; ir++) {
    const double t = acos(std::clamp(s[ir].z(), -1., 1.));
    const double p = atan2(s[ir].y(),s[ir].x());
    gsl_vector_set(x,2*ir+0,t);
    gsl_vector_set(x,2*ir+1,p);
  }

  /* Set initial step sizes to 1 */
  ss = gsl_vector_alloc (n);
  gsl_vector_set_all (ss, 1.0);

  /* Initialize method and iterate */
  minex_func.n = n;
  minex_func.f = gsl_energy;
  minex_func.params = this;

  sol = gsl_multimin_fminimizer_alloc (T, n);
  gsl_multimin_fminimizer_set (sol, &minex_func, x, ss);

  do {
      iter++;
      status = gsl_multimin_fminimizer_iterate(sol);
      if (status) 
        break;
      size = gsl_multimin_fminimizer_size (sol);
      status = gsl_multimin_test_size (size, ftol);
      if (stall_limit) {
        if (sol->fval < best) {
          best = sol->fval;
          last_improvement = iter;
        }
        if (iter - last_improvement >= stall_limit) break;
      }
  }
  while (status == GSL_CONTINUE && iter < niter);

  const int iter_final = iter;
  const double size_final = size;

  for (int ir = 0; ir < nr; ir++) {
    const double t = gsl_vector_get(sol->x,2*ir+0);
    const double p = gsl_vector_get(sol->x,2*ir+1);
    const double vx = sin(t)*cos(p);
    const double vy = sin(t)*sin(p);
    const double vz = cos(t);
    s[ir].x() = vx;
    s[ir].y() = vy;
    s[ir].z() = vz;    
  }
    
  gsl_vector_free(x);
  gsl_vector_free(ss);
  gsl_multimin_fminimizer_free (sol);

  return pair<double,int>(size_final,iter_final);
}



#endif

namespace {
// Sum of incident coupling norms bounds the change in the local field for
// a unit displacement. Include self-images as well as the Ewald interactions.
vector<double> field_scales(const simulation &sim) {
  vector<double> scale(sim.nr);
  for (int i = 0; i < sim.nr; ++i) {
    scale[i] = sim.index_field[i].norm();
    for (int j = 0; j < sim.index_nn[i]; ++j)
      scale[i] += sim.index_ex[i*sim.nn_max+j].norm();
    if (sim.ew_dipolar)
      for (const auto &d : sim.ew_D[i]) scale[i] += d.norm();
  }
  return scale;
}

// Near a minimum the energy can round to the same value for distinct spin
// directions. Finish with the tangent component of the native energy gradient.
// This also gives a convergence test independent of the azimuth at a pole.
classical_minimum relax(simulation &sim, const vector<double> &scale, double tolerance, int max_iter) {
  const double initial = sim.energy;
  if (!std::isfinite(initial)) throw std::runtime_error("Nonfinite initial energy");
  // Hand off to the torque test if the simplex stalls on a flat angle.
  const auto simplex = sim.direct_minimization(std::max(tolerance, 1e-7), max_iter,
                                                std::max(64, 16*sim.nr));
  int iterations = simplex.second;
  vector<vec3> step(sim.nr);
  double residual, torque;
  while (true) {
    residual = torque = 0.;
    for (int i = 0; i < sim.nr; ++i) {
      const vec3 t = sim.s[i].cross(sim.field(i));
      if (!t.allFinite()) throw std::runtime_error("Nonfinite spin torque");
      torque = std::max(torque, t.norm());
      step[i].setZero();
      if (scale[i] > 0) step[i] = t.cross(sim.s[i]) / scale[i];
      residual = std::max(residual, step[i].norm());
    }
    if (residual <= tolerance || iterations == max_iter) break;
    for (int i = 0; i < sim.nr; ++i) sim.s[i] = (sim.s[i] - step[i]).normalized();
    ++iterations;
  }
  const double final = sim.naive_energy();
  if (!std::isfinite(final)) throw std::runtime_error("Nonfinite minimized energy");
  matd directions(sim.nr, 3);
  for (int i = 0; i < sim.nr; ++i) directions.row(i) = sim.s[i].transpose();
  return {std::move(directions), final, initial, residual, torque, iterations, 0, residual <= tolerance};
}

} // namespace

// Start from s, then compare against independently initialized configurations.
classical_minimum simulation::minimize_order(double tolerance, int max_iter, int starts) {
  if (nr < 1 || starts < 1 || max_iter < 1 || !(tolerance > 0 && std::isfinite(tolerance)))
    throw std::invalid_argument("Invalid classical minimization settings");
  const auto scale = field_scales(*this);
  classical_minimum best{};
  reinitialize();
  for (int start = 0; start < starts; ++start) {
    if (start) initialize();
    auto trial = relax(*this, scale, tolerance, max_iter);
    if (start == 0 || trial.energy < best.energy) {
      best = std::move(trial);
      best.start = start;
    }
  }
  for (int i = 0; i < nr; ++i) s[i] = best.order.row(i).transpose();
  energy = best.energy;
  return best;
}

#ifndef vertex_without_gsl
pair<double,int> simulation::gradient_minimization(const double ftol,const double niter) {

  const int n = 2*nr;

  const gsl_multimin_fdfminimizer_type *T = 
    gsl_multimin_fdfminimizer_steepest_descent;
  
  gsl_multimin_fdfminimizer *sol = NULL;
  gsl_vector *x;
  gsl_multimin_function_fdf minex_func;

  size_t iter = 0;
  int status;

  x = gsl_vector_alloc (n);
  for (int ir = 0; ir < nr; ir++) {
    const double t = acos(s[ir].z());
    const double p = atan2(s[ir].y(),s[ir].x());
    gsl_vector_set(x,2*ir+0,t);
    gsl_vector_set(x,2*ir+1,p);
  }

  /* Initialize method and iterate */
  minex_func.n = n;
  minex_func.f = gsl_energy;
  minex_func.df = gsl_den;
  minex_func.fdf = gsl_enden;
  minex_func.params = this;

  sol = gsl_multimin_fdfminimizer_alloc (T, n);
  gsl_multimin_fdfminimizer_set (sol, &minex_func,x,0.01,1e-4);

  
  do {
      iter++;
      status = gsl_multimin_fdfminimizer_iterate(sol);

      if (status) 
        break;

      status = gsl_multimin_test_gradient (sol->gradient, ftol);

      if (status == GSL_SUCCESS) {};
      
  }
  while (status == GSL_CONTINUE && iter < niter);

  const int iter_final = iter;
  const double size_final = (status == GSL_SUCCESS ? ftol : status);

  for (int ir = 0; ir < nr; ir++) {
    const double t = gsl_vector_get(sol->x,2*ir+0);
    const double p = gsl_vector_get(sol->x,2*ir+1);
    const double vx = sin(t)*cos(p);
    const double vy = sin(t)*sin(p);
    const double vz = cos(t);
    s[ir].x() = vx;
    s[ir].y() = vy;
    s[ir].z() = vz;    
  }
  
  gsl_vector_free(x);
  gsl_multimin_fdfminimizer_free (sol);

  return pair<double,int>(size_final,iter_final);
}

#endif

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
