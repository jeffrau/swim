#include "common.hpp"
#include "model.hpp"
#include "args.hpp"
#include "simulation.hpp"
#include "ewald.hpp"
#pragma once

const int iP = 0;
const int iZ = 1;
const int iM = 2;

constexpr int sh(int i,int l) {
  const int r = i % l;
  return r < 0 ? r + l : r;
}
constexpr int indr(const int i1,const int i2, const int i3,
		  const int l1,const int l2,const int l3) {
  return sh(i3,l3) + l3*(sh(i2,l2) + l2*sh(i1,l1));
}
constexpr double krond(int i,int j) {
  return (i == j ? 1.0 : 0.0);
}

vector<double> convolve(vector<double> ws,vector<double> fs,double sigma);

typedef Eigen::ColPivHouseholderQR<mat> householder;

struct spin_waves {

  double S;
  
  spin_model<mat3,vec3> model;
  vector<vec3> order;
  
  double lambda;
  bool no_decay;
  bool classical = false;
  bool observation_window = false;

  rng_t rng;
  
  int ns,nt;
  vector<vec3c> ez,ep,em; vector<vec3c> es[3];
  vector<term<mat3c> > local_exchanges;
  vector<vec3c> local_fields;
  
  mat eta,chi;
  Eigen::GeneralizedSelfAdjointEigenSolver<mat> eigensolver;
  Eigen::SelfAdjointEigenSolver<mat> h_eigensolver;

  vector<vec3> tK; int l1,l2,l3,nk;
  // Legacy inputs. The periodic momentum algebra requires all three to be zero.
  double shift_x = 0., shift_y = 0., shift_z = 0.;
  vector<vector<double> > tE;
  vector<mat> tX,tY;

  vector<mat> tJ_ZZ,tJ_PZ,tJ_PM,tJ_PP;
  mat tJ_ZZ_true_0,tJ_PZ_true_0,tJ_PM_true_0,tJ_PP_true_0;
  
  vector<mat> tM,tdM;

  int num_threads;
  
  spin_waves();

  spin_waves(double S, spin_model<mat3,vec3> model,vector<vec3> order);
  spin_waves(double S, spin_model<mat3,vec3> model,vector<mat3> frames);

  complex J(int mu, int nu, int is1, int is2, vec3 k);
  complex J(int mu, int nu, int is1, int is2, vec3 k,vec3 approach);

  complex A(int is1, int is2,vec3 k,vec3 approach);  
  complex B(int is1, int is2,vec3 k,vec3 approach);
  complex A(int is1, int is2,vec3 k);  
  complex B(int is1, int is2,vec3 k);

  
  complex tA(int is1, int is2,int ik);  
  complex tB(int is1, int is2,int ik);

  mat M(vec3 k,vec3 approach);
  mat M(vec3 k);  
  mat M(int ik); // inconsistent naming
  
  complex T(int alpha, int beta, int mu, vec3 k, vec3 kp);
  complex tT(int alpha, int beta, int mu, int ik, int ikp) {
    return -sqrt(S) * (tJ_PZ[ikp](beta, alpha) * krond(alpha, mu) +
                       tJ_PZ[ik](alpha, beta) * krond(beta, mu));
  }
  
  complex _V(int alpha,int beta,int mu,int nu,
	     vec3 k,vec3 kp,vec3 q);
  complex V(int alpha,int beta,int mu,int nu,
	    vec3 k,vec3 kp,vec3 q);  
  complex _tV(int alpha,int beta,int mu,int nu,
	      int ik,int ikp,int iq);
  complex tV(int alpha,int beta,int mu,int nu,
	     int ik,int ikp,int iq);

  complex _D(int alpha,int beta,int mu,int nu,
	     vec3 k,vec3 kp,vec3 q);  
  complex D(int alpha,int beta,int mu,int nu,
	    vec3 k,vec3 kp,vec3 q);
  complex _tD(int alpha,int beta,int mu,int nu,
	      int ik,int ikp,int iq);
  complex tD(int alpha,int beta,int mu,int nu,
	     int ik,int ikp,int iq);
  
  complex tG0mp(int alpha,int beta,int ik,complex w);
  complex tG0mm(int alpha,int beta,int ik,complex w);
  complex tG0pp(int alpha,int beta,int ik,complex w);
  complex tG0pm(int alpha,int beta,int ik,complex w);
  
  mat tG0(int ik,complex w);

  double zero_point_energy();  double free_energy(double tau);
  
  complex one_boson(int alpha);
  
  double density0(int alpha);
  complex pair0(int alpha);
  
  vector<mat> Sigma_mm(int ik,vector<complex> ws);
  vector<mat> Sigma_mp(int ik,vector<complex> ws);
  
  vector<mat> Sigma_mp_fm(int ik,vector<complex> ws);
  
  mat Sigma_mm_static(int ik,vector<complex> one);
  mat Sigma_mp_static(int ik,vector<complex> one);

  vector<mat> Sigma_mm_static_batch();
  vector<mat> Sigma_mp_static_batch();

  vector<mat> Sigma_mm_T_static_batch(vector<complex>& ws);
  vector<mat> Sigma_mp_T_static_batch(vector<complex>& ws);

  void symmetrize_bogobiulov(vector<mat>& Qs);
  
  void self_consistent_mean_field_scinf(double mu,double lambda,
					double tol_err, int max_iter,
					int _l1,int _l2,int _l3);
  void self_consistent_mean_field_scinf(double mu,double lambda,
					vector<mat> dMk0,
					double tol_err, int max_iter,
					int _l1,int _l2,int _l3);

  void self_consistent_mean_field_sc0(double mu,double lambda,
				      double tol_err, int max_iter,
				      int _l1,int _l2,int _l3);
  void self_consistent_mean_field_sc0(double mu,double lambda,
				      vector<mat> dMk0,
				      double tol_err, int max_iter,
				      int _l1,int _l2,int _l3);
  
  void self_consistent_mean_field_scen(double mu,double lambda,
				      double tol_err, int max_iter,
				      int _l1,int _l2,int _l3);
  void self_consistent_mean_field_scen(double mu,double lambda,
				       vector<mat> dMk0,
				       double tol_err, int max_iter,
				       int _l1,int _l2,int _l3);

  void self_consistent_mean_field_scpole(double mu,double lambda,
				      double tol_err, int max_iter,
				      int _l1,int _l2,int _l3);
  void self_consistent_mean_field_scpole(double mu,double lambda,
				       vector<mat> dMk0,
				       double tol_err, int max_iter,
				       int _l1,int _l2,int _l3);

    
  void read_self_consistent_mean_field(int _l1,int _l2,int _l3,
				       string filename_Js,
				       string filename_mf,
				       vec3 approach);
  void write_self_consistent_mean_field(string filename);

  void read_Js(int _l1,int _l2,int _l3,string filename,vec3 approach);
  void write_Js(string filename);

  vector<mat> G(int ik,vector<double> ws,double delta);
  vector<mat> G(int ik,vector<complex> ws,double delta);

  vector<mat> G_ah(int ik,vector<double> ws,double delta); //only anti-hermitian part
  
  vector<householder> Gi(int ik,vector<double> ws,double delta);


  bool ew_dipolar;
  int ew_cutoff; double ew_lambda;
  ewald ew;

  bool ferro;
  
  void enable_dipolar(double lambda, int cutoff);
  void enable_dipolar();
  void approach_dipolar(vec3 n);
  
  void tabulate_ks(int _l1,int _l2,int _l3);

  void tabulate_Js();
  void tabulate_zone_center(vec3 approach);


  void tabulate_ham0(int ik,vec3 approach);
  void tabulate_ham0(vec3 approach);

    
  void tabulate_ham0(int ik);
  void tabulate_ham0();
  void tabulate_eig0(int ik);
  void tabulate_eig0();
  
  void tabulate(int _l1,int _l2,int _l3);
  
  vector<double> spectrum(vec3 k);
  vector<double> spectrum(vec3 k,vec3 approach);
  vector<complex> renormalized_spectrum(int ik,double delta);
  vector<complex> renormalized_spectrum_alt(int ik,double delta);

  pair<double,double> two_magnon_edges(int ik);
  vector<double> two_magnon_dos(int ik,vector<double> ws);

  ////////////////////////////////////////////////////////////////////////////////
  
  tuple<vector<mat>,
	vector<mat>,
	vector<mat>> spin_spin_parts(int iq1,int iq2,int iq3,
				     vector<double> ws,double delta);
  
  tuple<vector<mat>,
	vector<mat>,
	vector<mat>> structure_factor_parts(int iq1,int iq2,int iq3,
					    vector<double> ws,double delta, double temperature = 0.);
  
  vector<mat> spin_spin0(vec3 q,vec3 approach,vector<complex> ws);
  vector<mat> spin_spin0(vec3 q,vector<complex> ws);
  
  vector<mat> structure_factor0(vec3 q,vec3 approach,vector<double> ws,double delta,
                                 double temperature = 0.);
  vector<mat> structure_factor0(vec3 q,vector<double> ws,double delta);
  // Energies and transverse response from one harmonic solve at q.
  pair<vector<double>,vector<mat>> linear_spectrum(
      vec3 q, vec3 approach, const vector<double>& ws, double delta, double temperature);
  
  ////////////////////////////////////////////////////////////////////////////////
  
  inline complex Theta_mm(int rho,int rhop,int mu,int nu,
			       int ik,int iq,int ikmq) {
    return tX[iq](rho,mu)*tX[ikmq](rhop,nu);
  }
  inline complex Theta_mp(int rho,int rhop,int mu,int nu,
			       int ik,int iq,int ikmq) {
    return tX[iq](rho,mu)*tY[ikmq](rhop,nu);
  }
  inline complex Theta_pm(int rho,int rhop,int mu,int nu,
			       int ik,int iq,int ikmq) {
    return tY[iq](rho,mu)*tX[ikmq](rhop,nu);
  }
  inline complex Theta_pp(int rho,int rhop,int mu,int nu,
			       int ik,int iq,int ikmq) {
    return tY[iq](rho,mu)*tY[ikmq](rhop,nu);
  }
  inline complex cTheta_mm(int rho,int rhop,int mu,int nu,
				int imk,int imq,int iqmk) {
    return conj(Theta_pp(rho,rhop,mu,nu,imk,imq,iqmk));
  }
  inline complex cTheta_mp(int rho,int rhop,int mu,int nu,
				int imk,int imq,int iqmk) {
    return conj(Theta_pm(rho,rhop,mu,nu,imk,imq,iqmk));
  }
  inline complex cTheta_pm(int rho,int rhop,int mu,int nu,
				int imk,int imq,int iqmk) {
    return conj(Theta_mp(rho,rhop,mu,nu,imk,imq,iqmk));
  }
  inline complex cTheta_pp(int rho,int rhop,int mu,int nu,
				int imk,int imq,int iqmk) {
    return conj(Theta_mm(rho,rhop,mu,nu,imk,imq,iqmk));
  }
  

  inline vec3 get_q(int iq1,int iq2,int iq3) {
    const double f1 = (double)iq1/(double)l1;
    const double f2 = (double)iq2/(double)l2;
    const double f3 = (double)iq3/(double)l3;    
    const vec3 q =
      f1*model.cell.b1 +
      f2*model.cell.b2 +
      f3*model.cell.b3;
    return q;
  }

  inline vec3 get_q(int iq1,int iq2,int iq3,
		    int _l1,int _l2,int _l3) {
    const double f1 = (double)iq1/(double)_l1;
    const double f2 = (double)iq2/(double)_l2;
    const double f3 = (double)iq3/(double)_l3;    
    const vec3 q =
      f1*model.cell.b1 +
      f2*model.cell.b2 +
      f3*model.cell.b3;
    return q;
  }
  
  inline int ineg(int ik) {
    const int i3 = ik%l3;
    const int i2 = (ik/l3)%l2;
    const int i1 = (ik/l3/l2);
    return indr(l1-i1,l2-i2,l3-i3,l1,l2,l3);
  }

  inline int iadd(int ik,int jk) {
    const int i3 = ik%l3;
    const int i2 = (ik/l3)%l2;
    const int i1 = (ik/l3/l2);    
    const int j3 = jk%l3;
    const int j2 = (jk/l3)%l2;
    const int j1 = (jk/l3/l2);
    return indr(i1+j1,i2+j2,i3+j3,
		l1,l2,l3);
  }

  inline int ired(int ik) {
    const int i3 = ik%l3;
    const int i2 = (ik/l3)%l2;
    const int i1 = (ik/l3/l2);    
    return indr(i1,i2,i3,
		l1,l2,l3);
  }


  
};

void write_sf(vector<mat> sf,string filename);

void write_order(vector<vec3c> ez,vector<vec3c> ep,
		 string filename);
vector<vec3> read_order(string filename);
vector<mat3> read_frames(string filename);

void write_dos(vector<double> dos,string filename);

void standard_run(spin_model<mat3,vec3>& model,
		  vector<vec3> order,
		  int l1,int l2,int l3,
		  map<string,string> args);

void standard_linear_run(spin_model<mat3,vec3>& model,
			 vector<vec3> order,
			 int l1,int l2,int l3,
			 map<string,string> args);

vector<vec3> find_order(spin_model<mat3,vec3>& model,
			double S,
			double ftol,int niter,
			int ntries,
			int seed,
			bool ew_dipolar,double ew_lambda,int ew_cutoff);

vector<vec3> find_order_seed(spin_model<mat3,vec3>& model,
			     vector<vec3> order0,
			     double S,			     
			     double ftol,int niter,
			     bool ew_dipolar,double ew_lambda,int ew_cutoff);

vector<vec3> find_order(spin_model<mat3,vec3>& model,
			double S,
			double ftol,int niter,
			int ntries,
			int seed);

vector<vec3> find_order_seed(spin_model<mat3,vec3>& model,
			     vector<vec3> order0,
			     double S,			     
			     double ftol,int niter);


vector<vec3> find_order(spin_model<mat3,vec3>& model,double S);
