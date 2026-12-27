#pragma once

#include "common.hpp"
#include "model.hpp"
#include "ewald.hpp"

struct classical_minimum {
  matd order;
  double energy, initial_energy, residual, max_torque;
  int iterations, start;
  bool converged;
};

struct simulation {

  double S;
  
  spin_model<mat3,vec3> base_model;  
  spin_model<mat3,vec3> model; int8 l1,l2,l3;

  ////////////////////////////////////////////////////////////////////////////////
  
  site_t nr; site_t ns; site_t nb;
    
  ////////////////////////////////////////////////////////////////////////////////
  
  vec3 *s;
  double energy;

  ////////////////////////////////////////////////////////////////////////////////
  
  rng_t rng; int64 seed;
  vector<site_t> site_buffer;
  uint64 accepted; uint64 total;

  ////////////////////////////////////////////////////////////////////////////////

  site_t nn_max;
  site_t *index_ir;
  site_t *index_nn;
  mat3 *index_ex;
  vec3 *index_field;

  ////////////////////////////////////////////////////////////////////////////////
  
  ////////////////////////////////////////////////////////////////////////////////  
    
  simulation();
  
  simulation(spin_model<mat3,vec3> model,double S,
	     const int l1,const int l2,const int l3,
	     const int64 seed);
  
  void allocate(spin_model<mat3,vec3> _model,double _S,
		const int _l1,const int _l2,const int _l3,
                const int64 _seed);
  
  ~simulation();
    
  ////////////////////////////////////////////////////////////////////////////////

  bool ew_dipolar;
  ewald ew; vector<vector<mat3>> ew_D;
  void enable_dipolar(double lambda, int cutoff);
  void enable_dipolar();

  ////////////////////////////////////////////////////////////////////////////////
  
  vec3 random_vec3();

  ////////////////////////////////////////////////////////////////////////////////
  
  void initialize();
  void reinitialize();  
  
  ////////////////////////////////////////////////////////////////////////////////
  
  vec3 field(const site_t ir);

  ////////////////////////////////////////////////////////////////////////////////
  
  double naive_energy();
  vector<double> naive_energy_gradient();

  ////////////////////////////////////////////////////////////////////////////////
  
  void swap_state(simulation& sim);

  ////////////////////////////////////////////////////////////////////////////////

  void flip_move(const site_t ir,const double T);
  void relax_move(const site_t ir);
  void heat_bath_move(const site_t ir,const double T);
  
  void step(const double T);

  ////////////////////////////////////////////////////////////////////////////////
  
  void sweep(const double T);
  void sweep(const double T,const int n);
  
  void thermalize(const double T,const int nsw);
  void iterative_minimization(const double Tmax,const int nsw);
  void anneal(const double T0,const double T1, const int nsw);
  void cond_anneal(const double T0,const double T1, const int nsw,const double energy0);  

  pair<double,int> direct_minimization(double ftol, double niter, size_t stall_limit=0);
  classical_minimum minimize_order(double tolerance, int max_iter, int starts=1);
  pair<double,int> gradient_minimization(const double ftol,const double niter);
  
  float64 schedule (float64 x,float64 T0,float64 T1);
  float64 linear_schedule (float64 x,float64 T0,float64 T1);

};

