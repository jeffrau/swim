#include "bubbles.hpp"

// Historical zero-temperature iterations used for checkpoint reproduction.
// Both retain the cubic tadpole. sc0 adds the zero-frequency cubic bubble.
// The H4-only iteration in solver.cpp has a different fixed-point equation.
void spin_waves::self_consistent_mean_field_scinf(double mu, double lambda,
                                                  double tol_err, int max_iter,
                                                  int _l1, int _l2, int _l3)
{

  const int _nk = _l1 * _l2 * _l3;
  vector<mat> dMk0(_nk);
  for (int ik = 0; ik < _nk; ik++)
  {
    dMk0[ik] = mu * mat::Identity(2 * ns, 2 * ns);
  }
  self_consistent_mean_field_scinf(mu, lambda, dMk0, tol_err, max_iter, _l1, _l2, _l3);
}

void spin_waves::self_consistent_mean_field_scinf(double mu, double lambda,
                                                  vector<mat> dMk0,
                                                  double tol_err, int max_iter,
                                                  int _l1, int _l2, int _l3)
{

  tabulate_ks(_l1, _l2, _l3);
  tabulate_Js();
  tabulate_ham0();

  assert(dMk0.size() == nk);

  for (int ik = 0; ik < nk; ik++)
  {
    tdM[ik] = dMk0[ik];
  }

  omp_set_num_threads(num_threads);
  for (int it = 0; it < max_iter; it++)
  {
    tabulate_eig0();

    const bubbles::Batch batch(*this);
    const vector<mat> Ss_mp = batch.corrections(false);
    const vector<mat> Ss_mm = batch.corrections(true);

    double max_err = 0.0;
    for (int ik = 0; ik < nk; ik++)
    {
      const mat dMk = tdM[ik];
      const int imk = ineg(ik);

      const mat S_mp = Ss_mp[ik];
      const mat S_pm = (Ss_mp[imk]).transpose();
      const mat S_mm = Ss_mm[ik];
      const mat S_pp = (Ss_mm[ik]).adjoint();

      mat Sk = mat::Zero(2 * ns, 2 * ns);

      Sk.topLeftCorner(ns, ns) = S_mp;
      Sk.bottomRightCorner(ns, ns) = S_pm;
      Sk.topRightCorner(ns, ns) = S_mm;
      Sk.bottomLeftCorner(ns, ns) = S_pp;

      const mat Sk0 = Sk + dMk;
      tdM[ik] = lambda * Sk0 + (1 - lambda) * dMk;

      const double norm1 = (Sk).cwiseAbs().maxCoeff();
      if (norm1 > max_err)
      {
        max_err = norm1;
      }
    }
    cout << "# --- iteration = " << it << ", error = " << max_err << endl;
    if (max_err < tol_err)
    {
      break;
    }
  }
}

void spin_waves::self_consistent_mean_field_sc0(double mu, double lambda,
                                                double tol_err, int max_iter,
                                                int _l1, int _l2, int _l3)
{

  const int _nk = _l1 * _l2 * _l3;
  vector<mat> dMk0(_nk);
  for (int ik = 0; ik < _nk; ik++)
  {
    dMk0[ik] = mu * mat::Identity(2 * ns, 2 * ns);
  }
  self_consistent_mean_field_sc0(mu, lambda, dMk0, tol_err, max_iter, _l1, _l2, _l3);
}

void spin_waves::self_consistent_mean_field_sc0(double mu, double lambda,
                                                vector<mat> dMk0,
                                                double tol_err, int max_iter,
                                                int _l1, int _l2, int _l3)
{

  tabulate_ks(_l1, _l2, _l3);
  tabulate_Js();
  tabulate_ham0();

  assert(dMk0.size() == nk);

  for (int ik = 0; ik < nk; ik++)
  {
    tdM[ik] = dMk0[ik];
  }

  omp_set_num_threads(num_threads);

  vector<complex> zero(nk);

  for (int it = 0; it < max_iter; it++)
  {

    tabulate_eig0();

    // Both normal blocks sample the same zero-frequency sum at opposite k.
    const auto normal = Sigma_mp_T_static_batch(zero);
    const auto anomalous = Sigma_mm_T_static_batch(zero);

    const bubbles::Batch batch(*this);
    const vector<mat> Ss_mp = batch.corrections(false);
    const vector<mat> Ss_mm = batch.corrections(true);

    vector<mat> Sk(nk);
    for (int ik = 0; ik < nk; ik++)
    {
      const int imk = ineg(ik);
      const mat S_mp = Ss_mp[ik] + normal[ik];
      const mat S_pm = (Ss_mp[imk] + normal[imk]).transpose();
      const mat S_mm = Ss_mm[ik] + anomalous[ik];
      const mat S_pp = (S_mm).adjoint();

      Sk[ik] = mat::Zero(2 * ns, 2 * ns);

      Sk[ik].topLeftCorner(ns, ns) = S_mp;
      Sk[ik].bottomRightCorner(ns, ns) = S_pm;
      Sk[ik].topRightCorner(ns, ns) = S_mm;
      Sk[ik].bottomLeftCorner(ns, ns) = S_pp;
    }

    symmetrize_bogobiulov(Sk);

    double max_err = 0.0;
    for (int ik = 0; ik < nk; ik++)
    {
      const mat dMk = tdM[ik];
      const mat Sk0 = Sk[ik] + dMk;
      tdM[ik] = lambda * Sk0 + (1 - lambda) * dMk;
      const double norm1 = (Sk[ik]).cwiseAbs().maxCoeff();
      if (norm1 > max_err)
      {
        max_err = norm1;
      }
    }

    cout << "# --- iteration = " << it << ", error = " << max_err << endl;
    if (max_err < tol_err)
    {
      break;
    }
  }
}

void spin_waves::symmetrize_bogobiulov(vector<mat> &Qs)
{
  vector<bool> done(nk);
  std::fill(done.begin(), done.end(), false);
  for (int ik = 0; ik < nk; ik++)
  {
    const int imk = ineg(ik);
    const mat Q = Qs[ik];
    if (!done[ik])
    {
      if (ik != imk)
      {
        const mat mQ = Qs[imk];

        const mat A1 = Q.topLeftCorner(ns, ns);
        const mat A2 = mQ.bottomRightCorner(ns, ns).transpose();
        const mat A1h = (A1 + A1.adjoint()) / 2.0;
        const mat A2h = (A2 + A2.adjoint()) / 2.0;
        const mat A = (A1h + A2h) / 2.0;

        const mat tA1 = Q.bottomRightCorner(ns, ns);
        const mat tA2 = mQ.topLeftCorner(ns, ns).transpose();
        const mat tA1h = (tA1 + tA1.adjoint()) / 2.0;
        const mat tA2h = (tA2 + tA2.adjoint()) / 2.0;
        const mat tA = (tA1h + tA2h) / 2.0;

        const mat B1 = Q.topRightCorner(ns, ns);
        const mat B2 = mQ.topRightCorner(ns, ns).transpose();
        const mat B3 = Q.bottomLeftCorner(ns, ns).adjoint();
        const mat B4 = mQ.bottomLeftCorner(ns, ns).conjugate();

        const mat B = (B1 + B2 + B3 + B4) / 4.0;

        Qs[ik].topLeftCorner(ns, ns) = A;
        Qs[ik].bottomRightCorner(ns, ns) = tA;
        Qs[ik].topRightCorner(ns, ns) = B;
        Qs[ik].bottomLeftCorner(ns, ns) = B.adjoint();

        Qs[imk].topLeftCorner(ns, ns) = tA.transpose();
        Qs[imk].bottomRightCorner(ns, ns) = A.transpose();
        Qs[imk].topRightCorner(ns, ns) = B.transpose();
        Qs[imk].bottomLeftCorner(ns, ns) = B.conjugate();

        done[ik] = true;
        done[imk] = true;
      }
      else
      {
        const mat A1 = Q.topLeftCorner(ns, ns);
        const mat A2 = Q.bottomRightCorner(ns, ns).transpose();
        const mat A1h = (A1 + A1.adjoint()) / 2.0;
        const mat A2h = (A2 + A2.adjoint()) / 2.0;
        const mat A = (A1h + A2h) / 2.0;

        const mat tA1 = Q.bottomRightCorner(ns, ns);
        const mat tA2 = Q.topLeftCorner(ns, ns).transpose();
        const mat tA1h = (tA1 + tA1.adjoint()) / 2.0;
        const mat tA2h = (tA2 + tA2.adjoint()) / 2.0;
        const mat tA = (tA1h + tA2h) / 2.0;

        const mat B1 = Q.topRightCorner(ns, ns);
        const mat B2 = Q.topRightCorner(ns, ns).transpose();
        const mat B3 = Q.bottomLeftCorner(ns, ns).adjoint();
        const mat B4 = Q.bottomLeftCorner(ns, ns).conjugate();

        const mat B = (B1 + B2 + B3 + B4) / 4.0;

        Qs[ik].topLeftCorner(ns, ns) = A;
        Qs[ik].bottomRightCorner(ns, ns) = tA;
        Qs[ik].topRightCorner(ns, ns) = B;
        Qs[ik].bottomLeftCorner(ns, ns) = B.adjoint();
        done[ik] = true;
      }
    }
  }
}

vector<mat> spin_waves::Sigma_mm_T_static_batch(vector<complex> &ws)
{

  vector<mat> ret(nk);
  std::fill(ret.begin(), ret.end(), mat::Zero(ns, ns));

#pragma omp parallel for
  for (int ik = 0; ik < nk; ik++)
  {

    mat T1 = mat::Zero(ns, ns);
    mat T2 = mat::Zero(ns, ns);
    mat T3 = mat::Zero(ns, ns);
    mat T4 = mat::Zero(ns, ns);
    mat T5 = mat::Zero(ns, ns);
    mat T6 = mat::Zero(ns, ns);

    for (int alpha = 0; alpha < ns; alpha++)
    {
      for (int beta = 0; beta < ns; beta++)
      {

        complex work = 0.0;

        for (int iq = 0; iq < nk; iq++)
        {
          const int imk = ineg(ik);
          const int imq = ineg(iq);
          const int ikmq = iadd(ik, imq);
          const int iqmk = iadd(iq, imk);

          for (int mu = 0; mu < ns; mu++)
          {
            for (int nu = 0; nu < ns; nu++)
            {
              T1(mu, nu) = tT(alpha, mu, nu, ik, imq);
              T2(mu, nu) = tT(nu, beta, mu, ikmq, imk);
              T3(mu, nu) = conj(tT(mu, nu, beta, imq, iqmk));
              T4(mu, nu) = conj(tT(mu, nu, alpha, iq, ikmq));
              T5(mu, nu) = tT(beta, mu, nu, imk, iq);
              T6(mu, nu) = tT(nu, alpha, mu, iqmk, ik);
            }
          }

          for (int rho = 0; rho < ns; rho++)
          {
            for (int rhop = 0; rhop < ns; rhop++)
            {

              complex pL1 = 0.0, pR1 = 0.0, pL2 = 0.0, pR2 = 0.0, pL3 = 0.0, pR3 = 0.0, pL4 = 0.0, pR4 = 0.0, pL5 = 0.0, pR5 = 0.0;
              complex nL1 = 0.0, nR1 = 0.0, nL2 = 0.0, nR2 = 0.0, nL3 = 0.0, nR3 = 0.0, nL4 = 0.0, nR4 = 0.0, nL5 = 0.0, nR5 = 0.0;

              for (int mu = 0; mu < ns; mu++)
              {
                for (int nu = 0; nu < ns; nu++)
                {

                  const complex t_pm = Theta_pm(rho, rhop, mu, nu, ik, iq, ikmq);
                  const complex t_mp = Theta_mp(rho, rhop, mu, nu, ik, iq, ikmq);

                  pL1 += T1(mu, nu) * t_pm;
                  pR1 += T2(mu, nu) * conj(t_pm);
                  pR2 += T3(mu, nu) * conj(Theta_pp(rho, rhop, mu, nu, ik, iq, ikmq));
                  pL3 += T4(mu, nu) * Theta_mm(rho, rhop, mu, nu, ik, iq, ikmq);
                  pR3 += T5(mu, nu) * conj(t_mp);
                  pL4 += T6(mu, nu) * t_mp;

                  const complex ct_pm = cTheta_pm(rho, rhop, mu, nu, imk, imq, iqmk);
                  const complex ct_mp = cTheta_mp(rho, rhop, mu, nu, imk, imq, iqmk);

                  nL1 += T1(mu, nu) * ct_pm;
                  nR1 += T2(mu, nu) * conj(ct_pm);
                  nR2 += T3(mu, nu) * conj(cTheta_pp(rho, rhop, mu, nu, imk, imq, iqmk));
                  nL3 += T4(mu, nu) * cTheta_mm(rho, rhop, mu, nu, imk, imq, iqmk);
                  nR3 += T5(mu, nu) * conj(ct_mp);
                  nL4 += T6(mu, nu) * ct_mp;
                }
              }

              pL2 = pL1;
              pL5 = pL3;
              pR5 = pR2;
              pR4 = pR1;
              nL2 = nL1;
              nL5 = nL3;
              nR5 = nR2;
              nR4 = nR1;

              const complex num_pos = (pL1 * pR1 + pL2 * pR2 + pL3 * pR3 + pL4 * pR4 + 0.5 * pL5 * pR5) / (double)nk;
              const complex num_neg = (nL1 * nR1 + nL2 * nR2 + nL3 * nR3 + nL4 * nR4 + 0.5 * nL5 * nR5) / (double)nk;

              const double pos_sum_E = tE[iq][rho] + tE[ikmq][rhop];
              const double neg_sum_E = tE[imq][rho] + tE[iqmk][rhop];

              const complex w = ws[ik];
              work += num_pos / (-I * w + pos_sum_E) + num_neg / (I * w + neg_sum_E);
            }
          }
        }

        ret[ik](alpha, beta) = -work;
      }
    }
  }

  return ret;
}

vector<mat> spin_waves::Sigma_mp_T_static_batch(vector<complex> &ws)
{

  vector<mat> ret(nk);
  std::fill(ret.begin(), ret.end(), mat::Zero(ns, ns));

#pragma omp parallel for
  for (int ik = 0; ik < nk; ik++)
  {

    mat T1 = mat::Zero(ns, ns);
    mat T2 = mat::Zero(ns, ns);
    mat T3 = mat::Zero(ns, ns);
    mat T4 = mat::Zero(ns, ns);
    mat T5 = mat::Zero(ns, ns);
    mat T6 = mat::Zero(ns, ns);

    for (int alpha = 0; alpha < ns; alpha++)
    {
      for (int beta = 0; beta < ns; beta++)
      {

        complex work = 0.0;

        for (int iq = 0; iq < nk; iq++)
        {
          const int imq = ineg(iq);
          const int imk = ineg(ik);
          const int ikmq = iadd(ik, imq);
          const int iqmk = iadd(iq, imk);

          for (int mu = 0; mu < ns; mu++)
          {
            for (int nu = 0; nu < ns; nu++)
            {
              T1(mu, nu) = conj(tT(mu, nu, alpha, iq, ikmq));
              T2(mu, nu) = tT(mu, nu, beta, iq, ikmq);
              T3(mu, nu) = tT(nu, alpha, mu, iqmk, ik);
              T4(mu, nu) = conj(tT(nu, beta, mu, iqmk, ik));
              T5(mu, nu) = tT(nu, alpha, mu, iqmk, ik);
              T6(mu, nu) = conj(tT(beta, mu, nu, ik, imq));
            }
          }

          for (int rho = 0; rho < ns; rho++)
          {
            for (int rhop = 0; rhop < ns; rhop++)
            {

              complex pL1 = 0.0, pR1 = 0.0, pL2 = 0.0, pR2 = 0.0, pL3 = 0.0, pR3 = 0.0, pL4 = 0.0, pR4 = 0.0, pL5 = 0.0, pR5 = 0.0;
              complex nL1 = 0.0, nR1 = 0.0, nL2 = 0.0, nR2 = 0.0, nL3 = 0.0, nR3 = 0.0, nL4 = 0.0, nR4 = 0.0, nL5 = 0.0, nR5 = 0.0;

              for (int mu = 0; mu < ns; mu++)
              {
                for (int nu = 0; nu < ns; nu++)
                {

                  const complex t_mm = Theta_mm(rho, rhop, mu, nu, ik, iq, ikmq);
                  const complex t_mp = Theta_mp(rho, rhop, mu, nu, ik, iq, ikmq);

                  pL1 += T1(mu, nu) * t_mm;
                  pR1 += T2(mu, nu) * conj(t_mm);
                  pL2 += T3(mu, nu) * t_mp;
                  pR2 += T4(mu, nu) * conj(t_mp);
                  pL3 += T5(mu, nu) * t_mp;
                  pR5 += T6(mu, nu) * conj(Theta_pm(rho, rhop, mu, nu, ik, iq, ikmq));

                  const complex ct_mm = cTheta_mm(rho, rhop, mu, nu, imk, imq, iqmk);
                  const complex ct_mp = cTheta_mp(rho, rhop, mu, nu, imk, imq, iqmk);

                  nL1 += T1(mu, nu) * ct_mm;
                  nR1 += T2(mu, nu) * conj(ct_mm);
                  nL2 += T3(mu, nu) * ct_mp;
                  nR2 += T4(mu, nu) * conj(ct_mp);
                  nL3 += T5(mu, nu) * ct_mp;
                  nR5 += T6(mu, nu) * conj(cTheta_pm(rho, rhop, mu, nu, imk, imq, iqmk));
                }
              }

              pL4 = pL1;
              pL5 = pL2;
              pR3 = pR1;
              pR4 = pR2;
              nL4 = nL1;
              nL5 = nL2;
              nR3 = nR1;
              nR4 = nR2;

              const complex num_pos = (0.5 * pL1 * pR1 + pL2 * pR2 + pL3 * pR3 + pL4 * pR4 + pL5 * pR5) / (double)nk;
              const complex num_neg = (0.5 * nL1 * nR1 + nL2 * nR2 + nL3 * nR3 + nL4 * nR4 + nL5 * nR5) / (double)nk;

              const double pos_sum_E = tE[iq][rho] + tE[ikmq][rhop];
              const double neg_sum_E = tE[imq][rho] + tE[iqmk][rhop];

              const complex w = ws[ik];
              work += num_pos / (-I * w + pos_sum_E) + num_neg / (I * w + neg_sum_E);
            }
          }
        }

        ret[ik](alpha, beta) = -work;
      }
    }
  }

  return ret;
}
