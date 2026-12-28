#include "spin-waves.hpp"
vector<vec3> find_order(spin_model<mat3, vec3> &model,
                        double S,
                        double ftol, int niter,
                        int ntries,
                        int seed,
                        bool ew_dipolar,
                        double ew_lambda,
                        int ew_cutoff)
{

  simulation sim = simulation(model, S, 1, 1, 1, seed);
  if (ew_dipolar)
  {
    sim.enable_dipolar(ew_lambda, ew_cutoff);
  }

  vector<vec3> best(sim.ns);
  double en_best;

  for (int k = 0; k < ntries; k++)
  {
    sim.initialize();
    sim.iterative_minimization(1.0, niter);

    const double en = sim.naive_energy();
    if (k == 0 || en < en_best)
    {
      en_best = en;
      for (int is = 0; is < sim.ns; is++)
      {
        best[is] = sim.s[is];
      }
    }
  }
  cout << "# en_best = " << en_best << endl;
  return best;
}
vector<vec3> find_order(spin_model<mat3, vec3> &model,
                        double S,
                        double ftol, int niter,
                        int ntries,
                        int seed)
{
  return find_order(model, S, ftol, niter, ntries, seed, false, 0.0, 0);
}

vector<vec3> find_order_seed(spin_model<mat3, vec3> &model,
                             vector<vec3> order0,
                             double S,
                             double ftol, int niter,
                             bool ew_dipolar,
                             double ew_lambda,
                             int ew_cutoff)
{

  simulation sim = simulation(model, S, 1, 1, 1, 0);
  if (ew_dipolar)
  {
    sim.enable_dipolar(ew_lambda, ew_cutoff);
  }
  assert(order0.size() == sim.ns);

  vector<vec3> ret(sim.ns);
  for (int is = 0; is < sim.ns; is++)
  {
    sim.s[is] = order0[is];
  }
  sim.energy = sim.naive_energy();
  cout << "# Starting minimization for order ..." << endl;
  cout << "# Initial energy = " << sim.naive_energy() << endl;
  const auto p = sim.minimize_order(ftol, niter);
  if (p.unstable) throw std::runtime_error("Unresolved instability in initial order");

  for (int is = 0; is < sim.ns; is++)
  {
    ret[is] = sim.s[is];
  }
  cout << "# ... done. " << p.iterations << " iterations, with residual = " << p.residual << endl;
  cout << "# Final energy = " << sim.naive_energy() << endl;
  cout << "# Found order: " << endl;
  for (int is = 0; is < sim.ns; is++)
  {
    const vec3 v = chop(ret[is]);
    cout << "# order[" << is << "] = (";
    cout << v.x() << ",";
    cout << v.y() << ",";
    cout << v.z() << ")";
    cout << endl;
  }

  return ret;
}
vector<vec3> find_order_seed(spin_model<mat3, vec3> &model,
                             vector<vec3> order0,
                             double S,
                             double ftol, int niter)
{
  return find_order_seed(model, order0, S, ftol, niter, false, 0.0, 0);
}
