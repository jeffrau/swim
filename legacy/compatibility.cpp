#include "bubbles.hpp"

// Low-level entry points used by material drivers and the reference probes.
complex spin_waves::_tV(int alpha, int beta, int mu, int nu,
                        int ik, int ikp, int iq)
{
  int ik1 = iadd(ik, iq);
  int ik2 = iadd(ik1, ineg(ikp));
  return (krond(alpha, mu) * krond(beta, nu) * tJ_ZZ[ik2](alpha, beta) +
          krond(alpha, nu) * krond(beta, mu) * tJ_ZZ[iq](alpha, beta)) -
         (krond(mu, nu) * krond(beta, mu) * tJ_PM[ik1](alpha, nu) +
          krond(alpha, beta) * krond(alpha, mu) * tJ_PM[ik](alpha, nu));
}

complex spin_waves::tV(int alpha, int beta, int mu, int nu,
                       int ik, int ikp, int iq)
{
  const int imq = ineg(iq);
  const int imkp = ineg(ikp);
  const int ikq = iadd(ik, iq);

  return 0.25 * (_tV(alpha, beta, mu, nu, ik, ikp, iq) +
                 _tV(beta, alpha, mu, nu, ik, ikp, iadd(ikp, ineg(ikq))) +
                 _tV(alpha, beta, nu, mu, ikp, ik, iadd(ikq, imkp)) +
                 _tV(beta, alpha, nu, mu, ikp, ik, imq));
}

complex spin_waves::_tD(int alpha, int beta, int mu, int nu,
                        int ik, int ikp, int iq)
{
  return -0.75 * (krond(alpha, mu) * krond(alpha, nu) * tJ_PP[ikp](beta, alpha) +
                  krond(mu, beta) * krond(nu, beta) * tJ_PP[ik](alpha, beta));
}
complex spin_waves::tD(int alpha, int beta, int mu, int nu,
                       int ik, int ikp, int iq)
{
  return (
             _tD(alpha, beta, mu, nu, ik, ikp, iq) +
             _tD(alpha, mu, beta, nu, ik, iq, ikp) +
             _tD(beta, alpha, mu, nu, ikp, ik, iq) +
             _tD(beta, mu, alpha, nu, ikp, iq, ik) +
             _tD(mu, beta, alpha, nu, iq, ikp, ik) +
             _tD(mu, alpha, beta, nu, iq, ik, ikp)) /
         6.0;
}

double spin_waves::density0(int alpha)
{
  double ret = 0.0;
  for (int ik = 0; ik < nk; ik++)
  {
    const mat Yk = tY[ik];
    ret += std::real((Yk.adjoint() * Yk)(alpha, alpha));
  }
  return ret / (double)nk;
}
complex spin_waves::pair0(int alpha)
{
  complex ret = 0.0;
  for (int ik = 0; ik < nk; ik++)
  {
    const mat Xk = tX[ik];
    const mat Yk = tY[ik];
    ret += (Yk.adjoint() * Xk)(alpha, alpha);
  }
  return ret / (double)nk;
}

complex spin_waves::one_boson(int alpha)
{
  return bubbles::EqualTime(*this).expectations()[alpha];
}

vector<mat> spin_waves::Sigma_mp_fm(int ik, vector<complex> ws)
{
  // The decay-only formula below assumes normal-ordered intersite bonds.
  if (std::any_of(model.exchanges.begin(), model.exchanges.end(), swim::is_single_ion))
    return bubbles::Batch(*this).mp(ik, ws);

  const int nw = ws.size();
  vector<mat> ret(nw);
  std::fill(ret.begin(), ret.end(), mat::Zero(ns, ns));

  vector<mat> T(ns);
  std::fill(T.begin(), T.end(), mat::Zero(ns, ns));
  vector<complex> L(ns);

  for (int iq = 0; iq < nk; iq++)
  {
    const int imq = ineg(iq);
    const int ikmq = iadd(ik, imq);

    for (int alpha = 0; alpha < ns; alpha++)
    {
      for (int beta = 0; beta < ns; beta++)
      {
        for (int mu = 0; mu < ns; mu++)
        {
          for (int nu = 0; nu < ns; nu++)
          {
            T[alpha](mu, nu) = tT(mu, nu, alpha, iq, ikmq);
          }
        }
      }
    }

    for (int rho = 0; rho < ns; rho++)
    {
      for (int rhop = 0; rhop < ns; rhop++)
      {
        const double pos_sum_E = tE[iq][rho] + tE[ikmq][rhop];

        std::fill(L.begin(), L.end(), 0.0);
        for (int mu = 0; mu < ns; mu++)
        {
          for (int nu = 0; nu < ns; nu++)
          {
            const complex t_mm = Theta_mm(rho, rhop, mu, nu, ik, iq, ikmq);
            for (int alpha = 0; alpha < ns; alpha++)
            {
              L[alpha] += T[alpha](mu, nu) * conj(t_mm);
            }
          }
        }

        for (int alpha = 0; alpha < ns; alpha++)
        {
          for (int beta = 0; beta < ns; beta++)
          {
            const complex num_pos = 0.5 * conj(L[alpha]) * L[beta] / (double)nk;
            for (int iw = 0; iw < nw; iw++)
            {
              ret[iw](alpha, beta) -= num_pos / (-I * ws[iw] + pos_sum_E);
            }
          }
        }
      }
    }
  }

  return ret;
}

vector<mat> spin_waves::G(int ik, vector<double> ws, double delta)
{
  return bubbles::Batch(*this).green(ik, ws, delta);
}

vector<double> spin_waves::spectrum(vec3 k)
{
  const mat Mk = M(k);
  eigensolver.compute(eta, Mk, Eigen::ABx_lx);
  vector<double> ret(ns);
  for (int is = 0; is < ns; is++)
  {
    ret[is] = eigensolver.eigenvalues()[is + ns];
  }
  return ret;
}
vector<double> spin_waves::spectrum(vec3 k, vec3 approach)
{
  const mat Mk = M(k, approach);
  eigensolver.compute(eta, Mk, Eigen::ABx_lx);
  vector<double> ret(ns);
  for (int is = 0; is < ns; is++)
  {
    ret[is] = eigensolver.eigenvalues()[is + ns];
  }
  return ret;
}

vector<complex> spin_waves::renormalized_spectrum(int ik, double delta)
{
  return bubbles::Batch(*this).shifts(ik, delta);
}

bubbles::Parts spin_waves::spin_spin_parts(int i, int j, int l,
                                           vector<double> ws, double delta) {
  const auto diagrams = bubbles::select_diagrams(*this, 0., "auto");
  return bubbles::Batch(*this, 0., diagrams).parts(indr(i, j, l, l1, l2, l3), ws, delta, false);
}

bubbles::Parts spin_waves::structure_factor_parts(int i, int j, int l,
                                                  vector<double> ws,
                                                  double delta, double temperature) {
  const auto diagrams = bubbles::select_diagrams(*this, temperature, "auto");
  return bubbles::Batch(*this, temperature, diagrams).parts(indr(i, j, l, l1, l2, l3), ws, delta, true);
}
