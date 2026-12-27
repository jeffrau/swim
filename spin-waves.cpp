#include "spin-waves.hpp"
#include "bubbles.hpp"
#include "thermal.hpp"
#include "solver_profile.hpp"
#include <cstdint>

spin_waves::spin_waves() {}
spin_waves::spin_waves(double S, spin_model<mat3, vec3> model, vector<vec3> order)
    : S(S), model(model), order(order)
{

  num_threads = 1;
  no_decay = false;

  lambda = 1.0;

  ns = model.cell.sites.size();
  nt = model.exchanges.size();

  ////////////////////////////////////////////////////////////////////////////////

  eta = mat::Zero(2 * ns, 2 * ns);
  eta.topLeftCorner(ns, ns) = mat::Identity(ns, ns);
  eta.bottomRightCorner(ns, ns) = -mat::Identity(ns, ns);

  chi = mat::Zero(2 * ns, 2 * ns);
  chi.topRightCorner(ns, ns) = mat::Identity(ns, ns);
  chi.bottomLeftCorner(ns, ns) = mat::Identity(ns, ns);

  ////////////////////////////////////////////////////////////////////////////////

  ep = vector<vec3c>(ns);
  ez = vector<vec3c>(ns);
  em = vector<vec3c>(ns);

  assert(order.size() == ns);

  for (int is = 0; is < ns; is++)
  {
    const mat3 R = rot_to_z_axis(order[is].normalized());
    const vec3 x = R.transpose() * vec3(1, 0, 0);
    const vec3 y = R.transpose() * vec3(0, 1, 0);
    const vec3 z = R.transpose() * vec3(0, 0, 1);
    assert(fabs(x.dot(y)) < tol);
    assert(fabs(x.dot(z)) < tol);
    assert(fabs(y.dot(z)) < tol);
    assert(eq(R.determinant(), 1.0));
    assert((order[is].normalized() - z).norm() < tol);
    assert(fabs(y.dot(z)) < tol);
    ep[is] = (x + I * y) / sqrt(2.0);
    ez[is] = z;
    em[is] = (x - I * y) / sqrt(2.0);
  }

  es[iP] = ep;
  es[iZ] = ez;
  es[iM] = em;

  ////////////////////////////////////////////////////////////////////////////////

  local_exchanges = vector<term<mat3c>>(nt);

  for (int it = 0; it < nt; it++)
  {
    const term<mat3> ex = model.exchanges[it];
    const int is1 = ex.site1;
    const int is2 = ex.site2;

    term<mat3c> exc;
    exc.site1 = is1;
    exc.site2 = is2;
    exc.index = vector_from_index(model.cell, ex.index);

    exc.t = mat3c::Zero();

    // conjugate here b/c dot() also conjugates!
    exc.t(iP, iP) = ep[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iP, iZ) = ep[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iP, iM) = ep[is1].conjugate().dot(ex.t * em[is2]);

    exc.t(iZ, iP) = ez[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iZ, iZ) = ez[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iZ, iM) = ez[is1].conjugate().dot(ex.t * em[is2]);

    exc.t(iM, iP) = em[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iM, iZ) = em[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iM, iM) = em[is1].conjugate().dot(ex.t * em[is2]);

    local_exchanges[it] = exc;
  }

  ////////////////////////////////////////////////////////////////////////////////

  local_fields = vector<vec3c>(ns);

  for (int is = 0; is < ns; is++)
  {

    const vec3 B = model.fields[is];
    const mat3 g = model.cell.frames[is];
    const vec3 h = g.transpose() * B / S;

    // conjugate here b/c dot() also conjugates!
    local_fields[is][iP] = ep[is].conjugate().dot(h);
    local_fields[is][iZ] = ez[is].conjugate().dot(h);
    local_fields[is][iM] = em[is].conjugate().dot(h);
  }

  ////////////////////////////////////////////////////////////////////////////////

  ew_dipolar = false;

  ////////////////////////////////////////////////////////////////////////////////
}

void spin_waves::enable_dipolar(double lambda, int cutoff)
{

  ew_dipolar = true;
  ew_lambda = lambda;
  ew_cutoff = cutoff;

  ew = ewald(model, lambda, cutoff);
}

void spin_waves::enable_dipolar()
{
  ew_lambda = sqrt(pi / std::abs(model.cell.volume()));
  ew_cutoff = 8;
  enable_dipolar(ew_lambda, ew_cutoff);
}

// this exists to facilitat ethe PG mode curvature calculations where the
// local axes are specified externally
spin_waves::spin_waves(double S, spin_model<mat3, vec3> model,
                       vector<mat3> frames) : S(S), model(model)
{

  num_threads = 1;
  no_decay = false;

  lambda = 1.0;

  ns = model.cell.sites.size();
  nt = model.exchanges.size();

  ////////////////////////////////////////////////////////////////////////////////

  eta = mat::Zero(2 * ns, 2 * ns);
  eta.topLeftCorner(ns, ns) = mat::Identity(ns, ns);
  eta.bottomRightCorner(ns, ns) = -mat::Identity(ns, ns);

  chi = mat::Zero(2 * ns, 2 * ns);
  chi.topRightCorner(ns, ns) = mat::Identity(ns, ns);
  chi.bottomLeftCorner(ns, ns) = mat::Identity(ns, ns);

  ////////////////////////////////////////////////////////////////////////////////

  ep = vector<vec3c>(ns);
  ez = vector<vec3c>(ns);
  em = vector<vec3c>(ns);

  order.resize(ns);
  for (int is = 0; is < ns; is++)
  {
    order[is] = frames[is].col(2).normalized();
  }

  assert(order.size() == ns);

  for (int is = 0; is < ns; is++)
  {
    const vec3 x = frames[is].col(0).normalized();
    const vec3 y = frames[is].col(1).normalized();
    const vec3 z = order[is].normalized();
    assert(fabs(z.norm() - 1.0) < tol);
    assert(fabs(x.dot(y)) < tol);
    assert(fabs(x.dot(z)) < tol);
    assert(fabs(y.dot(z)) < tol);
    ep[is] = (x + I * y) / sqrt(2.0);
    ez[is] = z;
    em[is] = (x - I * y) / sqrt(2.0);
  }
  es[iP] = ep;
  es[iZ] = ez;
  es[iM] = em;

  ////////////////////////////////////////////////////////////////////////////////

  local_exchanges = vector<term<mat3c>>(nt);

  for (int it = 0; it < nt; it++)
  {
    const term<mat3> ex = model.exchanges[it];
    const int is1 = ex.site1;
    const int is2 = ex.site2;

    term<mat3c> exc;
    exc.site1 = is1;
    exc.site2 = is2;
    exc.index = vector_from_index(model.cell, ex.index);

    exc.t = mat3c::Zero();

    // conjugate here b/c dot() also conjugates!
    exc.t(iP, iP) = ep[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iP, iZ) = ep[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iP, iM) = ep[is1].conjugate().dot(ex.t * em[is2]);

    exc.t(iZ, iP) = ez[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iZ, iZ) = ez[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iZ, iM) = ez[is1].conjugate().dot(ex.t * em[is2]);

    exc.t(iM, iP) = em[is1].conjugate().dot(ex.t * ep[is2]);
    exc.t(iM, iZ) = em[is1].conjugate().dot(ex.t * ez[is2]);
    exc.t(iM, iM) = em[is1].conjugate().dot(ex.t * em[is2]);

    local_exchanges[it] = exc;
  }

  ////////////////////////////////////////////////////////////////////////////////

  local_fields = vector<vec3c>(ns);

  for (int is = 0; is < ns; is++)
  {

    const vec3 B = model.fields[is];
    const mat3 g = model.cell.frames[is];
    const vec3 h = g.transpose() * B / S;

    // conjugate here b/c dot() also conjugates!
    local_fields[is][iP] = ep[is].conjugate().dot(h);
    local_fields[is][iZ] = ez[is].conjugate().dot(h);
    local_fields[is][iM] = em[is].conjugate().dot(h);
  }

  ////////////////////////////////////////////////////////////////////////////////
  ew_dipolar = false;

  ////////////////////////////////////////////////////////////////////////////////
}

double spin_waves::zero_point_energy()
{
  if (classical) return 0.;
  double ret = 0.0;
  for (int ik = 0; ik < nk; ik++)
  {
    for (int is = 0; is < ns; is++)
    {
      ret += 0.5 * tE[ik][is];
    }
  }
  ret /= nk;
  return ret;
}

// fixing up log(1-exp(-x)); x>0
double free_en_fcn(double x)
{
  if (x < 0.6931471805599453)
    return log(-expm1(-x));
  if (x > 30.0)
  {
    return -exp(-x);
  }
  else
  {
    return log1p(-exp(-x));
  }
}

double spin_waves::free_energy(double tau)
{
  double ret = 0.0;
  for (int ik = 0; ik < nk; ik++)
  {
    for (int is = 0; is < ns; is++)
    {
      ret += tau * (classical ? std::log(tE[ik][is]) - std::log(tau)
                              : free_en_fcn(tE[ik][is] / tau));
    }
  }
  ret /= nk;
  return ret;
}

// recall: index set to cell displacement --
// (i1,i2,i3) -> i1*a1+i2*a2+i3*a3
complex spin_waves::J(int mu, int nu, int is1, int is2, vec3 k)
{
  if (k.norm() < tol)
  {
    return J(mu, nu, is1, is2, k, vec3(0, 0, 0));
  }
  return J(mu, nu, is1, is2, k, k / k.norm());
}

complex spin_waves::J(int mu, int nu, int is1, int is2, vec3 k, vec3 approach)
{
  complex ret = 0.0;
  for (int it = 0; it < nt; it++)
  {
    const term<mat3c> &ex = local_exchanges[it];
    if (is1 == ex.site1 && is2 == ex.site2)
    {
      const double p = ex.index.dot(k);
      ret += ex.t(mu, nu) * (cos(p) + I * sin(p));
    }
  }
  if (ew_dipolar)
  {
    const mat3c d = ew.eval(is1, is2, k, approach);
    ret += es[mu][is1].conjugate().dot(d * es[nu][is2]);
  }
  return ret;
}

// for LSWT AND updating the k=0 dispersion with the approach vector
complex spin_waves::A(int is1, int is2, vec3 k, vec3 approach)
{
  complex ret = J(iP, iM, is1, is2, k, approach);
  if (is1 == is2)
  {
    for (int is3 = 0; is3 < ns; is3++)
    {
      ret -= J(iZ, iZ, is1, is3, vec3(0, 0, 0), vec3(0, 0, 0));
    }
    ret += local_fields[is1][iZ];
  }
  return S * ret;
}
complex spin_waves::A(int is1, int is2, vec3 k)
{
  return A(is1, is2, k, vec3(0, 0, 0));
}

// *not* only for LSWT
complex spin_waves::B(int is1, int is2, vec3 k, vec3 approach)
{
  return S * J(iP, iP, is1, is2, k, approach);
}
complex spin_waves::B(int is1, int is2, vec3 k)
{
  return B(is1, is2, k, vec3(0, 0, 0));
}

// *not* only for LSWT
mat spin_waves::M(vec3 k, vec3 approach)
{
  mat M(2 * ns, 2 * ns);

  mat Apk = mat::Zero(ns, ns);
  mat Amk = mat::Zero(ns, ns);
  mat Bpk = mat::Zero(ns, ns);

  for (int is1 = 0; is1 < ns; is1++)
  {
    for (int is2 = 0; is2 < ns; is2++)
    {
      Apk(is1, is2) = A(is1, is2, k, approach);
      Amk(is1, is2) = A(is1, is2, -k, -approach);
      Bpk(is1, is2) = B(is1, is2, k, approach);
    }
  }

  M.topLeftCorner(ns, ns) = Apk;
  M.topRightCorner(ns, ns) = Bpk;
  M.bottomLeftCorner(ns, ns) = Bpk.adjoint();
  M.bottomRightCorner(ns, ns) = Amk.transpose();

  return M;
}

mat spin_waves::M(vec3 k)
{
  return M(k, vec3(0, 0, 0));
}

complex spin_waves::tA(int is1, int is2, int ik)
{
  complex ret = tJ_PM[ik](is1, is2);
  if (is1 == is2)
  {
    for (int is3 = 0; is3 < ns; is3++)
    {
      ret -= tJ_ZZ_true_0(is1, is3); // or ZZ_true_0?
    }
    ret += local_fields[is1][iZ];
  }
  return S * ret;
}

complex spin_waves::tB(int is1, int is2, int ik)
{
  return S * tJ_PP[ik](is1, is2);
}

mat spin_waves::M(int ik)
{
  const int imk = ineg(ik);

  mat M(2 * ns, 2 * ns);

  mat Apk = mat::Zero(ns, ns);
  mat Amk = mat::Zero(ns, ns);
  mat Bpk = mat::Zero(ns, ns);

  for (int is1 = 0; is1 < ns; is1++)
  {
    for (int is2 = 0; is2 < ns; is2++)
    {
      Apk(is1, is2) = tA(is1, is2, ik);
      Amk(is1, is2) = tA(is1, is2, imk);
      Bpk(is1, is2) = tB(is1, is2, ik);
    }
  }

  M.topLeftCorner(ns, ns) = Apk;
  M.topRightCorner(ns, ns) = Bpk;
  M.bottomLeftCorner(ns, ns) = Bpk.adjoint();
  M.bottomRightCorner(ns, ns) = Amk.transpose();
  return M;
}

complex spin_waves::T(int alpha, int beta, int mu, vec3 k, vec3 kp)
{
  return -sqrt(S) * (J(iP, iZ, beta, alpha, kp) * krond(alpha, mu) +
                     J(iP, iZ, alpha, beta, k) * krond(beta, mu));
}

complex spin_waves::_V(int alpha, int beta, int mu, int nu,
                       vec3 k, vec3 kp, vec3 q)
{
  return (krond(alpha, mu) * krond(beta, nu) * J(iZ, iZ, alpha, beta, k - kp + q) +
          krond(alpha, nu) * krond(beta, mu) * J(iZ, iZ, alpha, beta, q)) -
         (krond(mu, nu) * krond(beta, mu) * J(iP, iM, alpha, nu, k + q) +
          krond(alpha, beta) * krond(alpha, mu) * J(iP, iM, alpha, nu, k));
}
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

complex spin_waves::V(int alpha, int beta, int mu, int nu,
                      vec3 k, vec3 kp, vec3 q)
{
  return 0.25 * (_V(alpha, beta, mu, nu, k, kp, q) +
                 _V(beta, alpha, mu, nu, k, kp, kp - k - q) +
                 _V(alpha, beta, nu, mu, kp, k, k - kp + q) +
                 _V(beta, alpha, nu, mu, kp, k, -q));
}
complex spin_waves::tV(int alpha, int beta, int mu, int nu,
                       int ik, int ikp, int iq)
{
  const int imk = ineg(ik);
  const int imq = ineg(iq);
  const int imkp = ineg(ikp);
  const int ikq = iadd(ik, iq);

  return 0.25 * (_tV(alpha, beta, mu, nu, ik, ikp, iq) +
                 _tV(beta, alpha, mu, nu, ik, ikp, iadd(ikp, ineg(ikq))) +
                 _tV(alpha, beta, nu, mu, ikp, ik, iadd(ikq, imkp)) +
                 _tV(beta, alpha, nu, mu, ikp, ik, imq));
}

complex spin_waves::_D(int alpha, int beta, int mu, int nu,
                       vec3 k, vec3 kp, vec3 q)
{
  return -0.75 * (krond(alpha, mu) * krond(alpha, nu) * J(iP, iP, beta, alpha, kp) +
                  krond(mu, beta) * krond(nu, beta) * J(iP, iP, alpha, beta, k));
}
complex spin_waves::_tD(int alpha, int beta, int mu, int nu,
                        int ik, int ikp, int iq)
{
  return -0.75 * (krond(alpha, mu) * krond(alpha, nu) * tJ_PP[ikp](beta, alpha) +
                  krond(mu, beta) * krond(nu, beta) * tJ_PP[ik](alpha, beta));
}
complex spin_waves::D(int alpha, int beta, int mu, int nu,
                      vec3 k, vec3 kp, vec3 q)
{
  return (
             _D(alpha, beta, mu, nu, k, kp, q) +
             _D(alpha, mu, beta, nu, k, q, kp) +
             _D(beta, alpha, mu, nu, kp, k, q) +
             _D(beta, mu, alpha, nu, kp, q, k) +
             _D(mu, beta, alpha, nu, q, kp, k) +
             _D(mu, alpha, beta, nu, q, k, kp)) /
         6.0;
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

complex spin_waves::tG0mp(int alpha, int beta, int ik, complex w)
{
  complex ret = 0.0;
  const int ikm = ineg(ik);
  for (int mu = 0; mu < ns; mu++)
  {
    ret += tX[ik](mu, alpha) * conj(tX[ik](mu, beta)) / (-I * w + tE[ik][mu]);
    ret += conj(tY[ikm](mu, alpha)) * tY[ikm](mu, beta) / (I * w + tE[ikm][mu]);
  }
  return ret;
}
complex spin_waves::tG0mm(int alpha, int beta, int ik, complex w)
{
  complex ret = 0.0;
  const int ikm = ineg(ik);
  for (int mu = 0; mu < ns; mu++)
  {
    ret += tX[ik](mu, alpha) * conj(tY[ik](mu, beta)) / (-I * w + tE[ik][mu]);
    ret += conj(tY[ikm](mu, alpha)) * tX[ikm](mu, beta) / (I * w + tE[ikm][mu]);
  }
  return ret;
}

complex spin_waves::tG0pp(int alpha, int beta, int ik, complex w)
{
  complex ret = 0.0;
  const int ikm = ineg(ik);
  for (int mu = 0; mu < ns; mu++)
  {
    ret += tY[ik](mu, alpha) * conj(tX[ik](mu, beta)) / (-I * w + tE[ik][mu]);
    ret += conj(tX[ikm](mu, alpha)) * tY[ikm](mu, beta) / (I * w + tE[ikm][mu]);
  }
  return ret;
}
complex spin_waves::tG0pm(int alpha, int beta, int ik, complex w)
{
  complex ret = 0.0;
  const int ikm = ineg(ik);
  for (int mu = 0; mu < ns; mu++)
  {
    ret += tY[ik](mu, alpha) * conj(tY[ik](mu, beta)) / (-I * w + tE[ik][mu]);
    ret += conj(tX[ikm](mu, alpha)) * tX[ikm](mu, beta) / (I * w + tE[ikm][mu]);
  }
  return ret;
}

mat spin_waves::tG0(int ik, complex w)
{
  const mat Mk = tM[ik] + tdM[ik];
  return (-I * w * eta + Mk).inverse();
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

mat spin_waves::Sigma_mm_static(int ik, vector<complex> one)
{
  return bubbles::EqualTime(*this).correction(ik, one, true);
}

vector<mat> spin_waves::Sigma_mm_static_batch()
{
  return bubbles::Batch(*this).corrections(true);
}

mat spin_waves::Sigma_mp_static(int ik, vector<complex> one)
{
  return bubbles::EqualTime(*this).correction(ik, one, false);
}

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
  double current_max_err = 1e16;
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
    // if (max_err > current_max_err) {break;}
    current_max_err = max_err;
  }
}

////////////////////////////////////////////////////////////////////////////////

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
  double current_max_err = 1e16;

  vector<complex> wsR(nk), wsA(nk);
  const double del0 = 0.0;

  for (int it = 0; it < max_iter; it++)
  {

    tabulate_eig0();

    for (int ik = 0; ik < nk; ik++)
    {
      const double en0 = 0.0; // tE[ik][0];
      wsR[ik] = -I * en0 + del0;
      wsA[ik] = -I * en0 - del0;
    }

    const vector<mat> Ss_mp_T_R = Sigma_mp_T_static_batch(wsR);
    const vector<mat> Ss_mp_T_A = Sigma_mp_T_static_batch(wsA);
    const vector<mat> Ss_mm_T_R = Sigma_mm_T_static_batch(wsR);

    const bubbles::Batch batch(*this);
    const vector<mat> Ss_mp = batch.corrections(false);
    const vector<mat> Ss_mm = batch.corrections(true);

    vector<mat> Sk(nk);
    for (int ik = 0; ik < nk; ik++)
    {
      const int imk = ineg(ik);
      const mat S_mp = Ss_mp[ik] + Ss_mp_T_R[ik];
      const mat S_pm = (Ss_mp[imk] + Ss_mp_T_A[imk]).transpose();
      const mat S_mm = Ss_mm[ik] + Ss_mm_T_R[ik];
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
    current_max_err = max_err;
  }
}

////////////////////////////////////////////////////////////////////////////////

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
void spin_waves::self_consistent_mean_field_scen(double mu, double lambda,
                                                 double tol_err, int max_iter,
                                                 int _l1, int _l2, int _l3)
{

  const int _nk = _l1 * _l2 * _l3;
  vector<mat> dMk0(_nk);
  for (int ik = 0; ik < _nk; ik++)
  {
    dMk0[ik] = mu * mat::Identity(2 * ns, 2 * ns);
  }
  self_consistent_mean_field_scen(mu, lambda, dMk0, tol_err, max_iter, _l1, _l2, _l3);
}

void spin_waves::self_consistent_mean_field_scen(double mu, double lambda,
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

  double current_max_err = 1e16;

  vector<vector<complex>> wsR(2 * ns), wsA(2 * ns);
  for (int rho = 0; rho < 2 * ns; rho++)
  {
    wsR[rho].resize(nk);
    wsA[rho].resize(nk);
  }

  for (int it = 0; it < max_iter; it++)
  {

    tabulate_eig0();

    ////////////////////////////////////////////////////////////////////////////////

    vector<vector<mat>> Ss_mp_T_R(2 * ns);
    vector<vector<mat>> Ss_mp_T_A(2 * ns);
    vector<vector<mat>> Ss_mm_T_R(2 * ns);
    vector<vector<mat>> Ss_mm_T_A(2 * ns);

    vector<mat> sigma(nk), Sk(nk);

    const double del0 = 0.0;

    for (int rho = 0; rho < ns; rho++)
    {
      for (int ik = 0; ik < nk; ik++)
      {
        const int imk = ineg(ik);
        const int irho = ns - rho - 1;
        wsR[rho][ik] = -I * (-tE[imk][irho]) + del0;
        wsA[rho][ik] = -I * (-tE[imk][irho]) - del0;
        wsR[rho + ns][ik] = -I * tE[ik][rho] + del0;
        wsA[rho + ns][ik] = -I * tE[ik][rho] - del0;
      }
    }

    for (int i1 = 0; i1 < 2 * ns; i1++)
    {
      Ss_mp_T_R[i1] = Sigma_mp_T_static_batch(wsR[i1]);
      Ss_mp_T_A[i1] = Sigma_mp_T_static_batch(wsA[i1]);
      Ss_mm_T_R[i1] = Sigma_mm_T_static_batch(wsR[i1]);
      Ss_mm_T_A[i1] = Sigma_mm_T_static_batch(wsA[i1]);
    }

    vector<mat> Q(2 * ns);
    for (int ik = 0; ik < nk; ik++)
    {
      const int imk = ineg(ik);
      mat Ui(2 * ns, 2 * ns);
      Ui.topLeftCorner(ns, ns) = tY[imk].adjoint();
      Ui.topRightCorner(ns, ns) = tX[ik].transpose();
      Ui.bottomLeftCorner(ns, ns) = tX[imk].adjoint();
      Ui.bottomRightCorner(ns, ns) = tY[ik].transpose();
      mat U = Ui.inverse();

      for (int i1 = 0; i1 < 2 * ns; i1++)
      {
        const mat S_mp = Ss_mp_T_R[i1][ik];
        const mat S_pm = Ss_mp_T_A[i1][imk].transpose();
        const mat S_mm = Ss_mm_T_R[i1][ik];
        const mat S_pp = Ss_mm_T_A[i1][imk].adjoint();
        mat P(2 * ns, 2 * ns);
        P.topLeftCorner(ns, ns) = S_mp;
        P.bottomRightCorner(ns, ns) = S_pm;
        P.topRightCorner(ns, ns) = S_mm;
        P.bottomLeftCorner(ns, ns) = S_pp;
        Q[i1] = eta * U * (eta * P) * Ui;
      }

      sigma[ik] = mat::Zero(2 * ns, 2 * ns);

      for (int i1 = 0; i1 < 2 * ns; i1++)
      {
        for (int i2 = 0; i2 < 2 * ns; i2++)
        {
          sigma[ik](i1, i2) = (Q[i1](i1, i2) + Q[i2](i1, i2)) / 2.0;
        }
      }
    }

    symmetrize_bogobiulov(sigma);

    for (int ik = 0; ik < nk; ik++)
    {
      const int imk = ineg(ik);
      mat Ui(2 * ns, 2 * ns);
      Ui.topLeftCorner(ns, ns) = tY[imk].adjoint();
      Ui.topRightCorner(ns, ns) = tX[ik].transpose();
      Ui.bottomLeftCorner(ns, ns) = tX[imk].adjoint();
      Ui.bottomRightCorner(ns, ns) = tY[ik].transpose();
      mat U = Ui.inverse();
      Sk[ik] = eta * Ui * (eta * sigma[ik]) * U;
    }

    symmetrize_bogobiulov(Sk);

    ////////////////////////////////////////////////////////////////////////////////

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
      const mat S_pp = (S_mm).adjoint();

      mat W = Sk[ik];

      W.topLeftCorner(ns, ns) += S_mp;
      W.bottomRightCorner(ns, ns) += S_pm;
      W.topRightCorner(ns, ns) += S_mm;
      W.bottomLeftCorner(ns, ns) += S_pp;

      const mat Sk0 = W + dMk;
      tdM[ik] = lambda * Sk0 + (1 - lambda) * dMk;

      const double norm1 = (W).cwiseAbs().maxCoeff();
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
    current_max_err = max_err;
  }
}

////////////////////////////////////////////////////////////////////////////////

void spin_waves::self_consistent_mean_field_scpole(double mu, double lambda,
                                                   double tol_err, int max_iter,
                                                   int _l1, int _l2, int _l3)
{

  const int _nk = _l1 * _l2 * _l3;
  vector<mat> dMk0(_nk);
  for (int ik = 0; ik < _nk; ik++)
  {
    dMk0[ik] = mu * mat::Identity(2 * ns, 2 * ns);
  }
  self_consistent_mean_field_scpole(mu, lambda, dMk0, tol_err, max_iter, _l1, _l2, _l3);
}

void spin_waves::self_consistent_mean_field_scpole(double mu, double lambda,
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

    const int sc_max_iter = 128;
    const double sc_mf_tol = 1e-10;
    const double delta = 1e-3;

    vector<mat> vecs(nk);

    double max_err = 0.0;

#pragma omp parallel for
    for (int ik = 0; ik < nk; ik++)
    {

      vecs[ik] = mat::Zero(2 * ns, 2 * ns);
      const int imk = ineg(ik);

      vector<complex> ws(2 * ns), ws_old(2 * ns);
      vector<pair<complex, vec>> vals0(2 * ns), vals(2 * ns);

      for (int iw = 0; iw < ns; iw++)
      {
        ws[iw] = tE[ik][iw];
        ws[iw + ns] = -tE[imk][iw];
      }

      std::fill(ws_old.begin(), ws_old.end(), 0.0);

      Eigen::ComplexEigenSolver<mat> gen_eigensolver;
      gen_eigensolver.setMaxIterations(1000);

      for (int iter = 0; iter < sc_max_iter; iter++)
      {

        const vector<mat> Gk = G(ik, ws, delta);
        vector<mat> Heff(2 * ns);

        for (int iw = 0; iw < 2 * ns; iw++)
        {

          Heff[iw] = -eta * Gk[iw].inverse() + (ws[iw] + I * delta) * mat::Identity(2 * ns, 2 * ns);

          gen_eigensolver.compute(Heff[iw]);
          if (gen_eigensolver.info() != Eigen::Success)
          {
#pragma omp critical
            cout << "# error, convergence failure" << endl;
          }

          for (int k = 0; k < 2 * ns; k++)
          {
            const complex z = std::conj(gen_eigensolver.eigenvalues()[k]);
            const vec v = gen_eigensolver.eigenvectors().col(k);
            vals0[k] = pair<complex, vec>(z, v);
          }

          std::sort(vals0.begin(), vals0.end(),
                    [](const pair<complex, vec> &a,
                       const pair<complex, vec> &b) -> bool
                    {
                      return std::real(a.first) < std::real(b.first);
                    });

          for (int is = 0; is < ns; is++)
          {
            vals[is] = vals0[is + ns];
            vals[is + ns] = vals0[ns - is - 1];
          }

          ws[iw] = lambda * vals[iw].first + ws[iw] * (1 - lambda);
        }

        double err = 0.0;
        for (int iw = 0; iw < 2 * ns; iw++)
        {
          const double d = std::abs(ws[iw] - ws_old[iw]);
          if (d > err)
          {
            err = d;
          }
        }

        if (err < sc_mf_tol)
        {
          break;
        }
        ws_old = ws;
      }

      for (int iw = 0; iw < 2 * ns; iw++)
      {
        vecs[ik].col(iw) = vals[iw].second;
      }

      vecd Omega(2 * ns);
      for (int is = 0; is < ns; is++)
      {
        Omega[is] = std::real(ws[is]);
        Omega[is + ns] = std::real(ws[is + ns]);
      }

      // const mat Q = vecs[ik];
      // const mat Meff = eta*Q*Omega.asDiagonal()*Q.inverse();

      mat Ui(2 * ns, 2 * ns);
      Ui.topLeftCorner(ns, ns) = tX[ik].transpose();
      Ui.topRightCorner(ns, ns) = tY[imk].adjoint();
      Ui.bottomLeftCorner(ns, ns) = tY[ik].transpose();
      Ui.bottomRightCorner(ns, ns) = tX[imk].adjoint();
      const mat U = eta * Ui.adjoint() * eta;

      const mat Meff = eta * Ui * Omega.asDiagonal() * U;

      const mat dM0 = tdM[ik];
      tdM[ik] = (Meff - tM[ik]);

      const double norm1 = (tdM[ik] - dM0).cwiseAbs().maxCoeff();

      if (norm1 > max_err)
      {
#pragma omp critical
        max_err = norm1;
      }
    }

    symmetrize_bogobiulov(tdM);

    cout << "# --- iteration = " << it << ", error = " << max_err << endl;
    if (max_err < tol_err)
    {
      break;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////

namespace {
// Both checkpoint formats begin with nk and ns. Each momentum stores a
// row-major matrix, with either one complex value or four interleaved
// exchange channels per entry. Batch the stream operations without changing
// that layout or serializing any Eigen metadata.
template <class Transfer>
void checkpoint_blocks(int nk, int dim, size_t channels, Transfer transfer)
{
  const size_t stride = size_t(dim) * dim * channels;
  const size_t target = (size_t(1) << 20) / sizeof(complex);
  const size_t block = std::min(size_t(nk), std::max(size_t(1), target / stride));
  vector<complex> buffer(block * stride);
  for (size_t k = 0; k < size_t(nk); k += block)
  {
    const size_t count = std::min(block, size_t(nk) - k);
    transfer(buffer.data(), count * stride * sizeof(complex), int(k), int(k + count));
  }
}

template <class... Tables>
void write_checkpoint(const string &file, int nk, int ns, int dim,
                      const Tables &...tables)
{
  std::ofstream out(file, std::ios::binary);
  const int header[] = {nk, ns};
  out.write(reinterpret_cast<const char *>(header), sizeof(header));
  checkpoint_blocks(nk, dim, sizeof...(tables),
                    [&](complex *data, size_t bytes, int first, int end) {
    size_t index = 0;
    for (int k = first; k < end; ++k)
      for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
          ((data[index++] = tables[k](i, j)), ...);
    out.write(reinterpret_cast<const char *>(data), bytes);
    if (!out)
      throw std::runtime_error("Cannot write checkpoint " + file);
  });
  out.close();
  if (!out)
    throw std::runtime_error("Cannot close checkpoint " + file);
}

template <class... Tables>
void read_checkpoint(const string &file, int nk, int ns, int dim, int threads, Tables &...tables)
{
  std::ifstream in(file, std::ios::binary);
  int header[2];
  if (!in.read(reinterpret_cast<char *>(header), sizeof(header)) ||
      header[0] != nk || header[1] != ns)
    throw std::runtime_error("Missing or incompatible checkpoint " + file);
  (tables.resize(nk), ...);
  checkpoint_blocks(nk, dim, sizeof...(tables),
                    [&](complex *data, size_t bytes, int first, int end) {
    if (!in.read(reinterpret_cast<char *>(data), bytes))
      throw std::runtime_error("Incomplete checkpoint " + file);
    // Each momentum owns its matrices and a contiguous slice of the block.
#pragma omp parallel for num_threads(threads) if (threads > 1 && end - first >= 8 * threads && !omp_in_parallel())
    for (int k = first; k < end; ++k)
    {
      size_t index = size_t(k - first) * dim * dim * sizeof...(tables);
      (tables[k].resize(dim, dim), ...);
      for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
          ((tables[k](i, j) = data[index++]), ...);
    }
  });
}
} // namespace

void spin_waves::read_self_consistent_mean_field(int _l1, int _l2, int _l3,
                                                 string filename_Js,
                                                 string filename_mf,
                                                 vec3 approach)
{

  solver_profile::Timer profile;
  read_Js(_l1, _l2, _l3, filename_Js, approach);

  read_checkpoint(filename_mf, nk, ns, 2 * ns, std::max(1, num_threads), tdM);
  profile.split("setup.read_hamiltonians");
  tabulate_eig0();
  profile.split("setup.eigensystems");
}

void write_sf(vector<mat> sf, string filename)
{
  // The on-disk order is frequency, row, column, real/imaginary part.
  // Transpose Eigen's column-major storage once and write a full matrix.
  std::ofstream out(filename, std::ofstream::binary);
  mat packed;
  for (const mat &value : sf)
  {
    packed = value.transpose();
    out.write(reinterpret_cast<const char *>(packed.data()), packed.size() * sizeof(complex));
  }
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write spectrum " + filename);
}
void write_dos(vector<double> dos, string filename)
{
  std::ofstream out(filename, std::ofstream::binary);
  out.write(reinterpret_cast<const char *>(dos.data()), dos.size() * sizeof(double));
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write density of states " + filename);
}
void write_order(vector<vec3c> ez, vector<vec3c> ep,
                 string filename)
{
  std::ofstream out(filename, std::ofstream::binary);

  const int ns = ep.size();
  out.write((char *)&ns, sizeof(int));

  for (int i = 0; i < ns; i++)
  {
    const double re_x = std::real(ez[i].x());
    const double re_y = std::real(ez[i].y());
    const double re_z = std::real(ez[i].z());
    out.write((char *)&re_x, sizeof(double));
    out.write((char *)&re_y, sizeof(double));
    out.write((char *)&re_z, sizeof(double));
  }

  for (int i = 0; i < ns; i++)
  {
    const double re_x = std::real(ep[i].x());
    const double re_y = std::real(ep[i].y());
    const double re_z = std::real(ep[i].z());

    const double im_x = std::imag(ep[i].x());
    const double im_y = std::imag(ep[i].y());
    const double im_z = std::imag(ep[i].z());

    out.write((char *)&re_x, sizeof(double));
    out.write((char *)&re_y, sizeof(double));
    out.write((char *)&re_z, sizeof(double));

    out.write((char *)&im_x, sizeof(double));
    out.write((char *)&im_y, sizeof(double));
    out.write((char *)&im_z, sizeof(double));
  }
  out.close();
}

vector<mat3> read_frames(string filename)
{
  std::ifstream in(filename, std::ifstream::binary);
  int ns;
  in.read((char *)&ns, sizeof(int));

  vector<vec3> order(ns);
  for (int i = 0; i < ns; i++)
  {
    double re_x, re_y, re_z;
    in.read((char *)&re_x, sizeof(double));
    in.read((char *)&re_y, sizeof(double));
    in.read((char *)&re_z, sizeof(double));
    order[i] = vec3(re_x, re_y, re_z);
  }

  vector<vec3c> ep(ns), em(ns);
  for (int i = 0; i < ns; i++)
  {
    double re_x, re_y, re_z;
    double im_x, im_y, im_z;
    in.read((char *)&re_x, sizeof(double));
    in.read((char *)&re_y, sizeof(double));
    in.read((char *)&re_z, sizeof(double));
    in.read((char *)&im_x, sizeof(double));
    in.read((char *)&im_y, sizeof(double));
    in.read((char *)&im_z, sizeof(double));
    ep[i] = vec3c(re_x + I * im_x, re_y + I * im_y, re_z + I * im_z);
    em[i] = ep[i].conjugate();
  }
  in.close();

  vector<mat3> frames(ns);
  for (int is = 0; is < ns; is++)
  {
    frames[is].col(0) = (ep[is] + em[is]).real() / sqrt(2);
    frames[is].col(1) = ((ep[is] - em[is]) / sqrt(2) / I).real();
    frames[is].col(2) = order[is].real();
  }
  return frames;
}

vector<vec3> read_order(string filename)
{
  std::ifstream in(filename, std::ifstream::binary);
  int ns;
  in.read((char *)&ns, sizeof(int));

  vector<vec3> order(ns);

  for (int i = 0; i < ns; i++)
  {
    double re_x, re_y, re_z;
    in.read((char *)&re_x, sizeof(double));
    in.read((char *)&re_y, sizeof(double));
    in.read((char *)&re_z, sizeof(double));
    order[i] = vec3(re_x, re_y, re_z);
  }
  in.close();
  return order;
  /*
  for (int i = 0; i < ns; i++) {
    double re_x,re_y,re_z;
    double im_x,im_y,im_z;
    in.read((char*)&re_x, sizeof(double));
    in.read((char*)&re_y, sizeof(double));
    in.read((char*)&re_z, sizeof(double));
    in.read((char*)&im_x, sizeof(double));
    in.read((char*)&im_y, sizeof(double));
    in.read((char*)&im_z, sizeof(double));
    ep[i] = vec3c(re_x+I*im_x,re_y+I*im_y,re_z+I*im_z);
    em[i] = ep[i].conjugate();
  }
  in.close();
  */
}

void spin_waves::write_self_consistent_mean_field(string filename)
{
  write_checkpoint(filename, nk, ns, 2 * ns, tdM);
}

void spin_waves::write_Js(string filename)
{
  write_checkpoint(filename, nk, ns, ns, tJ_ZZ, tJ_PZ, tJ_PM, tJ_PP);
}

void spin_waves::read_Js(int _l1, int _l2, int _l3,
                         string filename, vec3 approach)
{

  tabulate_ks(_l1, _l2, _l3);

  read_checkpoint(filename, nk, ns, ns, std::max(1, num_threads), tJ_ZZ, tJ_PZ, tJ_PM, tJ_PP);

  tabulate_zone_center(approach);
  tabulate_ham0(approach);
}

void spin_waves::tabulate_zone_center(vec3 approach)
{
  tJ_ZZ_true_0 = mat::Zero(ns, ns);
  tJ_PZ_true_0 = mat::Zero(ns, ns);
  tJ_PM_true_0 = mat::Zero(ns, ns);
  tJ_PP_true_0 = mat::Zero(ns, ns);

  for (int alpha = 0; alpha < ns; alpha++)
  {
    for (int beta = 0; beta < ns; beta++)
    {

      tJ_ZZ[0](alpha, beta) = J(iZ, iZ, alpha, beta, vec3(0, 0, 0), approach);
      tJ_PZ[0](alpha, beta) = J(iP, iZ, alpha, beta, vec3(0, 0, 0), approach);
      tJ_PM[0](alpha, beta) = J(iP, iM, alpha, beta, vec3(0, 0, 0), approach);
      tJ_PP[0](alpha, beta) = J(iP, iP, alpha, beta, vec3(0, 0, 0), approach);

      tJ_ZZ_true_0(alpha, beta) = J(iZ, iZ, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PZ_true_0(alpha, beta) = J(iP, iZ, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PM_true_0(alpha, beta) = J(iP, iM, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PP_true_0(alpha, beta) = J(iP, iP, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
    }
  }
}

vector<mat> spin_waves::Sigma_mp_static_batch()
{
  return bubbles::Batch(*this).corrections(false);
}

vector<mat> spin_waves::Sigma_mm_T_static_batch(vector<complex> &ws)
{

  vector<mat> ret(nk);
  std::fill(ret.begin(), ret.end(), mat::Zero(ns, ns));

////////////////////////////////////////////////////////////////////////////////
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

        ////////////////////////////////////////////////////////////////////////////////

        for (int iq = 0; iq < nk; iq++)
        {
          const vec3 q = tK[iq];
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

                  ////////////////////////////////////////////////////////////////////////////////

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

vector<mat> spin_waves::Sigma_mp_fm(int ik, vector<complex> ws)
{

  const int nw = ws.size();
  vector<mat> ret(nw);
  std::fill(ret.begin(), ret.end(), mat::Zero(ns, ns));

  ////////////////////////////////////////////////////////////////////////////////

  vector<mat> T(ns);
  std::fill(T.begin(), T.end(), mat::Zero(ns, ns));
  vector<complex> L(ns);

  ////////////////////////////////////////////////////////////////////////////////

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

                  ////////////////////////////////////////////////////////////////////////////////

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

vector<mat> spin_waves::G(int ik, vector<complex> ws, double delta)
{
  const int imk = ineg(ik);
  const vec3 k = tK[ik];
  const mat Mk = tM[ik] + tdM[ik];

  const int nw = ws.size();

  vector<complex> zR(nw);
  vector<complex> zA(nw);
  vector<complex> mzA(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const complex w = ws[iw];
    zR[iw] = -I * w + delta;
    zA[iw] = -I * w - delta;
    mzA[iw] = +I * w - delta;
  }

  bubbles::Batch batch(*this);
  vector<mat> S_mp = batch.mp(ik, zR);
  vector<mat> S_mm = batch.mm(ik, zR);
  vector<mat> hS_pp = batch.mm(ik, zA);
  vector<mat> hS_pm = batch.mp(imk, mzA);

  vector<mat> output(nw);
  for (int iw = 0; iw < nw; iw++)
  {

    mat Sigma(2 * ns, 2 * ns);

    Sigma.topLeftCorner(ns, ns) = S_mp[iw];
    Sigma.topRightCorner(ns, ns) = S_mm[iw];
    Sigma.bottomLeftCorner(ns, ns) = hS_pp[iw].adjoint();
    Sigma.bottomRightCorner(ns, ns) = hS_pm[iw].transpose();

    const complex w = ws[iw];
    const mat Gi = -I * (-I * w + delta) * eta + Mk + Sigma;
    output[iw] = -Gi.inverse();
  }

  return output;
}

vector<mat> spin_waves::G(int ik, vector<double> ws, double delta)
{
  return bubbles::Batch(*this).green(ik, ws, delta);
}

vector<mat> bubbles::Batch::green(int ik, const vector<double> &ws, double delta,
                                  vector<mat> *advanced, const vector<double> *widths)
{
  const int ns = sw.ns;
  const int imk = sw.ineg(ik);
  const mat Mk = sw.tM[ik] + sw.tdM[ik];

  const int nw = ws.size();

  vector<complex> zR(nw);
  vector<complex> zA(nw);
  vector<complex> mzA(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    zR[iw] = -I * w + (widths ? (*widths)[iw] : delta);
    zA[iw] = -conj(zR[iw]);
    mzA[iw] = -zR[iw];
  }

#ifndef SW_CUDA
  prepare_sweep(ik, ws.size(), delta);
#endif
  vector<mat> S_mp = mp(ik, zR);
  if (block_diagonal()) {
    const auto reverse = mp(imk, mzA);
    vector<mat> result(nw);
    if (advanced) advanced->resize(nw);
    const int threads = std::max(1, sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 && !omp_in_parallel())
    for (int iw = 0; iw < nw; ++iw) {
      mat a = Mk.topLeftCorner(ns, ns) + S_mp[iw];
      mat b = Mk.bottomRightCorner(ns, ns) + reverse[iw].transpose();
      a.diagonal().array() -= I * zR[iw];
      b.diagonal().array() += I * zR[iw];
      auto &g = result[iw];
      g = mat::Zero(2*ns, 2*ns);
      g.topLeftCorner(ns, ns) = -a.inverse();
      g.bottomRightCorner(ns, ns) = -b.inverse();
      // Only the vacuum spectral assembly asks for an advanced block.
      if (advanced) (*advanced)[iw] = g.adjoint();
    }
    return result;
  }
  vector<mat> S_mm = mm(ik, zR);
  vector<mat> hS_pp = mm(ik, zA);
  vector<mat> hS_pm = mp(imk, mzA);

  // At real frequencies the dynamic normal residues are Hermitian,
  // and the anomalous blocks swap under the adjoint. Keep any asymmetric
  // static part explicit, including the supplied counterterm.
  mat skew;
  if (advanced)
  {
    advanced->resize(nw);
    mat h = Mk;
    h.topLeftCorner(ns, ns) += base(ik, false);
    h.bottomRightCorner(ns, ns) += base(imk, false).transpose();
    skew = h - h.adjoint();
  }
  vector<mat> output(nw);
  const int threads = std::max(1, sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 && !omp_in_parallel())
  for (int iw = 0; iw < nw; iw++)
  {

    mat Sigma(2 * ns, 2 * ns);

    Sigma.topLeftCorner(ns, ns) = S_mp[iw];
    Sigma.topRightCorner(ns, ns) = S_mm[iw];
    Sigma.bottomLeftCorner(ns, ns) = hS_pp[iw].adjoint();
    Sigma.bottomRightCorner(ns, ns) = hS_pm[iw].transpose();

    const mat Gi = -I * zR[iw] * sw.eta + Mk + Sigma;
    output[iw] = -Gi.inverse();
    if (advanced)
      (*advanced)[iw] = -(Gi.adjoint() + skew).inverse();
  }

  return output;
}

vector<mat> spin_waves::G_ah(int ik, vector<double> ws, double delta)
{
  const int imk = ineg(ik);
  const vec3 k = tK[ik];
  const mat Mk = tM[ik] + tdM[ik];

  const int nw = ws.size();

  vector<complex> zR(nw);
  vector<complex> zA(nw);
  vector<complex> mzA(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    zR[iw] = -I * w + delta;
    zA[iw] = -I * std::conj(w) - delta;
    mzA[iw] = +I * std::conj(w) - delta;
  }

  bubbles::Batch batch(*this);
#ifndef SW_CUDA
  batch.prepare_sweep(ik, ws.size(), delta);
#endif
  vector<mat> S_mp = batch.mp(ik, zR);
  vector<mat> S_mm = batch.mm(ik, zR);
  vector<mat> hS_pp = batch.mm(ik, zA);
  vector<mat> hS_pm = batch.mp(imk, mzA);

  vector<mat> output(nw);
  for (int iw = 0; iw < nw; iw++)
  {

    mat Sigma(2 * ns, 2 * ns);

    Sigma.topLeftCorner(ns, ns) = S_mp[iw];
    Sigma.topRightCorner(ns, ns) = S_mm[iw];
    Sigma.bottomLeftCorner(ns, ns) = hS_pp[iw].adjoint();
    Sigma.bottomRightCorner(ns, ns) = hS_pm[iw].transpose();

    const double w = ws[iw];
    const mat Gi = -I * (-I * w + delta) * eta + Mk + (Sigma - Sigma.adjoint()) / 2.0;
    output[iw] = -Gi.inverse();
  }

  return output;
}

vector<householder> spin_waves::Gi(int ik, vector<double> ws, double delta)
{
  const int imk = ineg(ik);
  const vec3 k = tK[ik];
  const mat Mk = tM[ik] + tdM[ik];

  const int nw = ws.size();

  vector<complex> zR(nw);
  vector<complex> zA(nw);
  vector<complex> mzA(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    zR[iw] = -I * w + delta;
    zA[iw] = -I * w - delta;
    mzA[iw] = +I * w - delta;
  }

  bubbles::Batch batch(*this);
#ifndef SW_CUDA
  batch.prepare_sweep(ik, ws.size(), delta);
#endif
  vector<mat> S_mp = batch.mp(ik, zR);
  vector<mat> S_mm = batch.mm(ik, zR);
  vector<mat> hS_pp = batch.mm(ik, zA);
  vector<mat> hS_pm = batch.mp(imk, mzA);

  vector<householder> output(nw);
  for (int iw = 0; iw < nw; iw++)
  {

    mat Sigma(2 * ns, 2 * ns);

    Sigma.topLeftCorner(ns, ns) = S_mp[iw];
    Sigma.topRightCorner(ns, ns) = S_mm[iw];
    Sigma.bottomLeftCorner(ns, ns) = hS_pp[iw].adjoint();
    Sigma.bottomRightCorner(ns, ns) = hS_pm[iw].transpose();

    const double w = ws[iw];
    const mat Gi = -I * (-I * w + delta) * eta + Mk + Sigma;
    output[iw].compute(-Gi);
  }

  return output;
}

void spin_waves::tabulate_ks(int _l1, int _l2, int _l3)
{
  // iadd, ineg and the uniform response all assume a group with Gamma at 0.
  if (shift_x || shift_y || shift_z)
    throw std::invalid_argument("Periodic spin waves require an unshifted momentum grid.");

  l1 = _l1;
  l2 = _l2;
  l3 = _l3;

  nk = l1 * l2 * l3;
  tK.resize(nk);

  for (int ik1 = 0; ik1 < l1; ik1++)
  {
    for (int ik2 = 0; ik2 < l2; ik2++)
    {
      for (int ik3 = 0; ik3 < l3; ik3++)
      {
        const int ik = indr(ik1, ik2, ik3, l1, l2, l3);
        tK[ik] = get_q(ik1, ik2, ik3);
      }
    }
  }
}

void spin_waves::tabulate_Js()
{
  tJ_ZZ.resize(nk);
  tJ_PZ.resize(nk);
  tJ_PM.resize(nk);
  tJ_PP.resize(nk);

#pragma omp parallel for
  for (int ik = 0; ik < nk; ik++)
  {
    const vec3 k = tK[ik];

    tJ_ZZ[ik] = mat::Zero(ns, ns);
    tJ_PZ[ik] = mat::Zero(ns, ns);
    tJ_PM[ik] = mat::Zero(ns, ns);
    tJ_PP[ik] = mat::Zero(ns, ns);

    for (int alpha = 0; alpha < ns; alpha++)
    {
      for (int beta = 0; beta < ns; beta++)
      {
        tJ_ZZ[ik](alpha, beta) = J(iZ, iZ, alpha, beta, k);
        tJ_PZ[ik](alpha, beta) = J(iP, iZ, alpha, beta, k);
        tJ_PM[ik](alpha, beta) = J(iP, iM, alpha, beta, k);
        tJ_PP[ik](alpha, beta) = J(iP, iP, alpha, beta, k);
      }
    }
  }

  tJ_ZZ_true_0 = mat::Zero(ns, ns);
  tJ_PZ_true_0 = mat::Zero(ns, ns);
  tJ_PM_true_0 = mat::Zero(ns, ns);
  tJ_PP_true_0 = mat::Zero(ns, ns);

  for (int alpha = 0; alpha < ns; alpha++)
  {
    for (int beta = 0; beta < ns; beta++)
    {
      tJ_ZZ_true_0(alpha, beta) = J(iZ, iZ, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PZ_true_0(alpha, beta) = J(iP, iZ, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PM_true_0(alpha, beta) = J(iP, iM, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
      tJ_PP_true_0(alpha, beta) = J(iP, iP, alpha, beta, vec3(0, 0, 0), vec3(0, 0, 0));
    }
  }
}

////////////////////////////////////////////////////////////////////////////////

void spin_waves::tabulate_ham0(int ik, vec3 approach)
{
  if (ik == 0 && ew_dipolar)
  {
    tM[ik] = M(tK[ik], approach);
    tdM[ik] = mat::Zero(2 * ns, 2 * ns);
  }
  else
  {
    tM[ik] = M(ik);
    tdM[ik] = mat::Zero(2 * ns, 2 * ns);
  }
}

void spin_waves::tabulate_ham0(vec3 approach)
{
  tM.resize(nk);
  tdM.resize(nk);
  const int threads = std::max(1, num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 && !omp_in_parallel())
  for (int ik = 0; ik < nk; ik++)
  {
    tabulate_ham0(ik, approach);
  }
}

void spin_waves::tabulate_ham0(int ik)
{
  tabulate_ham0(ik, vec3(0, 0, 0));
}

void spin_waves::tabulate_ham0()
{
  tabulate_ham0(vec3(0, 0, 0));
}

namespace {
// A single solve supplies k and -k. The lower grid index is always the
// representative, preserving the original eigenvector gauge at both points.
void solve_pair(spin_waves &sw, int k,
                Eigen::GeneralizedSelfAdjointEigenSolver<mat> &solver)
{
  const int mk = sw.ineg(k), n = sw.ns;
  const mat M = sw.tM[k] + sw.tdM[k];
  solver.compute(sw.eta, M, Eigen::ABx_lx | Eigen::ComputeEigenvectors);
  const auto &values = solver.eigenvalues();
  const auto &vectors = solver.eigenvectors();
  sw.tE[k].resize(n);
  sw.tX[k].resize(n, n);
  sw.tY[k].resize(n, n);
  if (mk != k)
  {
    sw.tE[mk].resize(n);
    sw.tX[mk].resize(n, n);
    sw.tY[mk].resize(n, n);
  }
  for (int i = 0; i < n; ++i)
  {
    const int pos = n + i, neg = n - 1 - i;
    sw.tE[k][i] = values[pos];
    const double scale = sqrt(fabs(values[pos]));
    sw.tX[k].row(i) = scale * vectors.col(pos).head(n).transpose();
    sw.tY[k].row(i) = scale * vectors.col(pos).tail(n).transpose();
    if (mk != k)
    {
      sw.tE[mk][i] = -values[neg];
      const double other = sqrt(fabs(values[neg]));
      sw.tX[mk].row(i) = other * vectors.col(neg).tail(n).adjoint();
      sw.tY[mk].row(i) = other * vectors.col(neg).head(n).adjoint();
    }
    // At a time-reversal invariant momentum the positive branch fixes
    // the gauge. Never overwrite it with the negative branch.
#ifndef NDEBUG
    const vec v = scale * vectors.col(pos);
    const vec u = sqrt(fabs(values[neg])) * vectors.col(neg);
    assert(sw.tE[k][i] >= 0.0 && sw.tE[mk][i] >= 0.0);
    assert(fabs(sw.tE[mk][i] + values[neg]) < tol);
    assert((sw.eta * M * v - sw.tE[k][i] * v).norm() < tol * v.norm());
    assert((sw.eta * M * u + sw.tE[mk][i] * u).norm() < tol * u.norm());
    assert(abs(v.dot(sw.eta * u)) < tol * v.norm() * u.norm());
    assert(abs(u.dot(sw.eta * u) + 1.0) < tol * pow(u.norm(), 2));
    assert(abs(v.dot(sw.eta * v) - 1.0) < tol * pow(v.norm(), 2));
#endif
  }
}
} // namespace

void spin_waves::tabulate_eig0(int ik)
{
  solve_pair(*this, ik, eigensolver);
}

void spin_waves::tabulate_eig0()
{
  tE.resize(nk);
  tX.resize(nk);
  tY.resize(nk);

  const int threads = std::max(1, num_threads);
#pragma omp parallel num_threads(threads) if (threads > 1 && !omp_in_parallel())
  {
    Eigen::GeneralizedSelfAdjointEigenSolver<mat> worker;
    auto &solver = omp_get_thread_num() == 0 ? eigensolver : worker;
    // Interleave short contiguous runs because most representatives can
    // lie in the first half of a regular grid. No two pairs share an output.
#pragma omp for schedule(static, 16)
    for (int ik = 0; ik < nk; ++ik)
      if (ik <= ineg(ik))
        solve_pair(*this, ik, solver);
  }
}

void spin_waves::tabulate(int _l1, int _l2, int _l3)
{
  tabulate_ks(_l1, _l2, _l3);
  tabulate_Js();
  tabulate_ham0();
  tabulate_eig0();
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

namespace {
struct TwoMagnonStats {
  double minimum, maximum;
  vector<double> dos;
};

// Exchanging (q,a) and (k-q,b) preserves their energy, even when the
// dispersion differs at q and -q. Each bin receives identical increments.
// Repeat the addition for the exchanged pair to preserve DOS rounding.
template <bool edges, bool histogram>
TwoMagnonStats two_magnon_stats(spin_waves &sw, int k,
                                const vector<double> &ws) {
  const int nw = ws.size();
  const double lo = nw ? ws.front() : 0., hi = nw ? ws.back() : 0.;
  // Seed with an allowed pair. Two magnons at k generally carry 2k.
  const double initial = sw.tE[0][0] + sw.tE[k][0];
  TwoMagnonStats stats{initial, initial, vector<double>(nw)};
  const double weight = 1. / sw.nk;
  const int threads = omp_in_parallel() ? 1 : std::max(1, std::min(sw.num_threads, sw.nk / 256));
  // Count occupations exactly in thread-private histograms. Replay each
  // bin's identical increments in order, even when 1/nk is inexact.
  vector<size_t> counts(size_t(threads) * nw);
  double low = initial, high = initial;
#pragma omp parallel for num_threads(threads) if (threads > 1) reduction(min:low) reduction(max:high)
  for (int q = 0; q < sw.nk; ++q) {
    const int p = sw.iadd(k, sw.ineg(q));
    if (p < q)
      continue;
    for (int a = 0; a < sw.ns; ++a)
      for (int b = 0; b < sw.ns; ++b) {
        const double energy = sw.tE[q][a] + sw.tE[p][b];
        if constexpr (edges) {
          low = std::min(low, energy);
          high = std::max(high, energy);
        }
        if constexpr (histogram) {
          // The original conversion truncates toward zero at the low edge.
          const double bin = (energy - lo) / (hi - lo) * nw;
          if (bin > -1. && bin < nw) {
            counts[size_t(omp_get_thread_num()) * nw + int(bin)] += (q == p ? 1 : 2);
          }
        }
      }
  }
  stats.minimum = low;
  stats.maximum = high;
  if constexpr (histogram) {
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static, 1)
    for (int i = 0; i < nw; ++i) {
      size_t count = 0;
      for (int t = 0; t < threads; ++t)
        count += counts[size_t(t) * nw + i];
      double value = 0.;
      if ((sw.nk & (sw.nk - 1)) == 0 && static_cast<std::uint64_t>(count) <= (1ULL << 53))
        value = double(count) * weight;
      else
        for (size_t j = 0; j < count; ++j)
          value += weight;
      stats.dos[i] = value;
    }
  }
  return stats;
}
} // namespace

pair<double, double> spin_waves::two_magnon_edges(int ik)
{
  const auto stats = two_magnon_stats<true, false>(*this, ik, {});
  return {stats.minimum, stats.maximum};
}

vector<double> spin_waves::two_magnon_dos(int ik, vector<double> ws)
{
  return two_magnon_stats<false, true>(*this, ik, ws).dos;
}

vector<complex> spin_waves::renormalized_spectrum(int ik, double delta)
{
  return bubbles::Batch(*this).shifts(ik, delta);
}

vector<complex> bubbles::Batch::shifts(int ik, double delta)
{
  const int ns = sw.ns, imk = sw.ineg(ik);
  if (diagrams == diagram_set::vacuum) return vector<complex>(ns);
  vector<double> ws(ns);
  vector<vec> Vs(ns);
  vector<vec> Us(ns);

  const mat Mk = sw.tM[ik] + sw.tdM[ik];

  for (int is = 0; is < ns; is++)
  {
    ws[is] = sw.tE[ik][is];

    Vs[is] = vec::Zero(2 * ns);
    Us[is] = vec::Zero(2 * ns);

    for (int isp = 0; isp < ns; isp++)
    {
      Vs[is][isp] = sw.tX[ik](is, isp);
      Vs[is][isp + ns] = sw.tY[ik](is, isp);

      Us[is][isp] = conj(sw.tY[imk](is, isp));
      Us[is][isp + ns] = conj(sw.tX[imk](is, isp));
    }

    // assert((eta*Mk*Vs[is] - ws[is]*Vs[is]).norm()<tol);
    // TODO: FIX THIS! assert((eta*Mk*Us[is] + ws[is]*Us[is]).norm()<tol);
    //  assert(fabs(Vs[is].dot(eta*Vs[is])-1.0)<tol);
    // assert(fabs(Us[is].dot(eta*Us[is])+1.0)<tol);
    // assert(fabs(Us[is].dot(eta*Vs[is])-0.0)<tol);
    // assert(fabs(Vs[is].dot(eta*Us[is])-0.0)<tol);
  }

  vector<double> uniq_ens;
  vector<vector<int>> inds;

  for (int is = 0; is < ns; is++)
  {
    bool found = false;
    for (int i = 0; i < uniq_ens.size(); i++)
    {
      if (fabs(ws[is] - uniq_ens[i]) < tol)
      {
        inds[i].push_back(is);
        found = true;
        break;
      }
    }
    if (!found)
    {
      uniq_ens.push_back(ws[is]);
      inds.push_back({is});
    }
  }

  vector<complex> zR(ns);
  vector<complex> zA(ns);
  vector<complex> mzA(ns);
  for (int is = 0; is < ns; is++)
  {
    const double w = ws[is];
    zR[is] = -I * w + delta;
    zA[is] = -I * w - delta;
    mzA[is] = +I * w - delta;
  }

  prepare_static(ik);
  vector<mat> S_mp = mp(ik, zR);
  vector<mat> S_mm, hS_pp, hS_pm;
  if (!block_diagonal()) {
    S_mm = mm(ik, zR);
    hS_pp = mm(ik, zA);
    hS_pm = mp(imk, mzA);
  }

  vector<complex> qnm(ns);

  Eigen::ComplexEigenSolver<mat> solv;
  for (int i = 0; i < uniq_ens.size(); i++)
  {
    const int d = inds[i].size();

    const int is0 = inds[i][0];

    mat Sigma = mat::Zero(2 * ns, 2 * ns);
    Sigma.topLeftCorner(ns, ns) = S_mp[is0];
    if (!block_diagonal()) {
      Sigma.topRightCorner(ns, ns) = S_mm[is0];
      Sigma.bottomLeftCorner(ns, ns) = hS_pp[is0].adjoint();
      Sigma.bottomRightCorner(ns, ns) = hS_pm[is0].transpose();
    }

    mat H_eff = mat::Zero(d, d);

    for (int row = 0; row < d; row++)
    {
      for (int col = 0; col < d; col++)
      {
        const int is1 = inds[i][row];
        const int is2 = inds[i][col];
        H_eff(row, col) = Vs[is1].dot(Sigma * Vs[is2]);
      }
    }

    solv.compute(H_eff);

    vector<complex> vals(d);
    for (int id = 0; id < d; id++)
    {
      vals[id] = solv.eigenvalues()[id];
    }

    sort(vals.begin(), vals.end(),
         [](const complex &a, const complex &b) -> bool
         { return std::real(a) < std::real(b); });

    for (int id = 0; id < d; id++)
    {
      const int is = inds[i][id];
      qnm[is] = vals[id];
    }
  }
  return qnm;
}

vector<complex> spin_waves::renormalized_spectrum_alt(int ik, double delta)
{
  const vec3 k = tK[ik];
  const int imk = ineg(ik);

  vector<double> ws(ns);
  vector<vec> Vs(ns);
  vector<vec> Us(ns);

  const mat Mk = tM[ik] + tdM[ik];

  for (int is = 0; is < ns; is++)
  {
    ws[is] = tE[ik][is];

    Vs[is] = vec::Zero(2 * ns);
    Us[is] = vec::Zero(2 * ns);

    for (int isp = 0; isp < ns; isp++)
    {
      Vs[is][isp] = tX[ik](is, isp);
      Vs[is][isp + ns] = tY[ik](is, isp);

      Us[is][isp] = conj(tY[imk](is, isp));
      Us[is][isp + ns] = conj(tX[imk](is, isp));
    }
  }

  vector<double> uniq_ens;
  vector<vector<int>> inds;

  for (int is = 0; is < ns; is++)
  {
    bool found = false;
    for (int i = 0; i < uniq_ens.size(); i++)
    {
      if (fabs(ws[is] - uniq_ens[i]) < tol)
      {
        inds[i].push_back(is);
        found = true;
        break;
      }
    }
    if (!found)
    {
      uniq_ens.push_back(ws[is]);
      inds.push_back({is});
    }
  }

  vector<complex> zR(ns);
  vector<complex> zA(ns);
  vector<complex> mzA(ns);
  for (int is = 0; is < ns; is++)
  {
    const double w = ws[is];
    zR[is] = -I * w + delta;
    zA[is] = -I * w - delta;
    mzA[is] = +I * w - delta;
  }

  bubbles::Batch batch(*this);
  vector<mat> S_mp = batch.mp(ik, zR);
  vector<mat> S_mm = batch.mm(ik, zR);
  vector<mat> hS_pp = batch.mm(ik, zA);
  vector<mat> hS_pm = batch.mp(imk, mzA);

  vector<complex> qnm(ns);

  Eigen::ComplexEigenSolver<mat> solv;

  for (int i = 0; i < uniq_ens.size(); i++)
  {
    const int d = inds[i].size();

    const int is0 = inds[i][0];

    mat Sigma(2 * ns, 2 * ns);
    Sigma.topLeftCorner(ns, ns) = S_mp[is0];
    Sigma.topRightCorner(ns, ns) = S_mm[is0];
    Sigma.bottomLeftCorner(ns, ns) = hS_pp[is0].adjoint();
    Sigma.bottomRightCorner(ns, ns) = hS_pm[is0].transpose();

    mat H_eff = mat::Zero(2 * d, 2 * d);
    mat etad = mat::Zero(2 * d, 2 * d);
    for (int id = 0; id < d; id++)
    {
      etad(id, id) = +1.0;
      etad(id + d, id + d) = -1.0;
    }

    for (int row = 0; row < d; row++)
    {
      for (int col = 0; col < d; col++)
      {
        const int is1 = inds[i][row];
        const int is2 = inds[i][col];
        H_eff(row, col) = Vs[is1].dot(Sigma * Vs[is2]);
        H_eff(row, col + d) = Vs[is1].dot(Sigma * Us[is2]);
        H_eff(row + d, col) = Us[is1].dot(Sigma * Vs[is2]);
        H_eff(row + d, col + d) = Us[is1].dot(Sigma * Us[is2]);
      }
    }

    solv.compute(etad * H_eff);

    vector<complex> vals(2 * d);
    for (int id = 0; id < 2 * d; id++)
    {
      vals[id] = solv.eigenvalues()[id];
    }

    sort(vals.begin(), vals.end(),
         [](const complex &a, const complex &b) -> bool
         { return std::real(a) < std::real(b); });

    for (int id = 0; id < d; id++)
    {
      const int is = inds[i][id];
      qnm[is] = vals[id];
    }
  }

  return qnm;
}

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

bubbles::Parts spin_waves::spin_spin_parts(int i, int j, int l,
                                           vector<double> ws, double delta) {
  return bubbles::Batch(*this).parts(indr(i, j, l, l1, l2, l3), ws, delta,
                                     false);
}

bubbles::Parts spin_waves::structure_factor_parts(int i, int j, int l,
                                                  vector<double> ws,
                                                  double delta, double temperature) {
  return bubbles::Batch(*this, temperature).parts(indr(i, j, l, l1, l2, l3), ws, delta,
                                     true);
}

bubbles::Parts bubbles::Batch::parts(int k, const vector<double> &ws,
                                     double delta, bool spectral) {
  if (spectral && !ws.empty()) {
    if (temperature > 0.) return thermal_parts(k, ws, delta);
    if (sw.observation_window && diagrams != diagram_set::vacuum)
      return window_parts(k, ws, delta);
  }
  return assemble(k, ws, delta, spectral);
}

bubbles::Parts bubbles::Batch::assemble(int k, const vector<double> &ws,
                                        double delta, bool spectral,
                                        const vector<double> *widths) {
  const int n = sw.ns, nw = ws.size();
  solver_profile::Timer profile;
  // In a number-conserving vacuum with no cubic interaction the upper
  // block contains exactly the creation poles. No contour integral is needed.
  const bool creation_only = spectral && sw.observation_window && diagrams == diagram_set::vacuum;
  const auto resp = response(k, ws, delta, widths);
  profile.split("response.mixed_ll");
  vector<mat> advanced;
  const auto gr = green(k, ws, delta, spectral ? &advanced : nullptr, widths);
  profile.split("response.green");
  vector<mat> tt(nw), ll(nw), tl(nw);
  // Rotate the three local axes once per site. As in the original output,
  // the basis-position phases are applied downstream by the file reader.
  vector<vec3c> p(n), m(n), z(n);
  for (int a = 0; a < n; ++a) {
    const auto &frame = sw.model.cell.frames[a];
    p[a] = frame * sw.ep[a];
    m[a] = frame * sw.em[a];
    z[a] = frame * sw.ez[a];
  }
  const int threads = std::max(1, sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 &&               \
                                                      !omp_in_parallel())
  for (int i = 0; i < nw; ++i) {
    tt[i] = mat::Zero(3 * n, 3 * n);
    ll[i] = mat::Zero(3 * n, 3 * n);
    tl[i] = mat::Zero(3 * n, 3 * n);
    if (spectral && !creation_only && ws[i] < 0.)
      continue;
    // F stacks the PP and PM mixed vertices. Include the site-diagonal
    // tadpoles before multiplying so the internal site sum is done once,
    // independently of the nine choices of laboratory axes.
    mat gf, fg;
    if (mixed()) {
      mat fr(2 * n, n), fa(2 * n, n);
      fr.topRows(n) = resp.pp[i];
      fr.bottomRows(n) = resp.pm[i];
      fa.topRows(n) = resp.pp[i + nw];
      fa.bottomRows(n) = resp.pm[i + nw];
      for (int a = 0; a < n; ++a) {
        const complex tad = -sqrt(sw.S) * one[a];
        fr(a, a) += tad;
        fa(a, a) += tad;
        fr(a + n, a) += conj(tad);
        fa(a + n, a) += conj(tad);
      }
      gf.noalias() = gr[i] * fr;
      fg.noalias() = fa.adjoint() * gr[i];
      if (spectral) {
        gf.noalias() -= advanced[i] * fa;
        fg.noalias() -= fr.adjoint() * advanced[i];
      }
    }
    mat g = gr[i], d = resp.ll[i];
    if (spectral) {
      g -= advanced[i];
      if (creation_only) g.bottomRightCorner(n,n).setZero();
      // The density residue is D D^dagger at each real pole.
      d -= resp.ll[i].adjoint();
    }
    const double scale = spectral ? -1. / (2. * pi) : 1.;
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        const complex gmp = g(a, b), gmm = g(a, b + n), gpp = g(a + n, b),
                      gpm = g(a + n, b + n);
        const double s = sw.S - 0.5 * (density[a] + density[b]);
        const complex da = pair[a], db = pair[b];
        const complex tmp = s * gmp - 0.25 * (conj(db) * gmm + da * gpp);
        const complex tmm = s * gmm - 0.25 * (db * gmp + da * gpm);
        const complex tpp = s * gpp - 0.25 * (conj(db) * gpm + conj(da) * gmp);
        const complex tpm = s * gpm - 0.25 * (db * gpp + conj(da) * gmm);
        for (int u = 0; u < 3; ++u)
          for (int v = 0; v < 3; ++v) {
            const int row = 3 * a + u, col = 3 * b + v;
            tt[i](row, col) =
                scale * (m[a][u] * (p[b][v] * tmp + m[b][v] * tmm) +
                         p[a][u] * (p[b][v] * tpp + m[b][v] * tpm));
            ll[i](row, col) = scale * z[a][u] * z[b][v] * d(a, b);
            if (mixed())
              tl[i](row, col) =
                  scale *
                  ((p[a][u] * gf(a + n, b) + m[a][u] * gf(a, b)) * z[b][v] +
                   z[a][u] * (p[b][v] * fg(a, b) + m[b][v] * fg(a, b + n)));
          }
      }
  }
  profile.split("response.projection");
  return {std::move(tt), std::move(ll), std::move(tl)};
}
vector<double> convolve(vector<double> ws, vector<double> fs, double sigma)
{
  const int nw = ws.size();
  const double dw = ws[1] - ws[0];
  const int idw = (int)ceil(4.0 * sigma / dw);
  vector<double> ret(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    ret[iw] = 0.0;
    for (int iwp = max(0, iw - idw); iwp <= min(nw - 1, iw + idw); iwp++)
    {
      const double wp = ws[iwp];
      ret[iw] += exp(-pow((wp - w) / sigma, 2) / 2.0) / sqrt(2.0 * pi) / sigma * fs[iwp];
    }
  }
  return ret;
}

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
  const auto p = sim.direct_minimization(ftol, niter);
  //  const auto p = sim.gradient_minimization(ftol,niter);

  for (int is = 0; is < sim.ns; is++)
  {
    ret[is] = sim.s[is];
  }
  cout << "# ... done. " << p.second << " iterations, with value = " << p.first << endl;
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

vector<vec3> find_order(spin_model<mat3, vec3> &model, double S)
{
  const int seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
  return find_order(model, S, 1e-14, 1e6, 12, seed);
}

namespace {
using Momentum = tuple<int, int, int>;

vector<Momentum> read_momenta(const string &file)
{
  std::ifstream input(file);
  if (!input)
    throw std::runtime_error("Cannot open momentum path " + file);
  vector<Momentum> points;
  string line;
  int number = 0;
  while (std::getline(input, line))
  {
    ++number;
    std::istringstream row(line.substr(0, line.find('#')));
    row >> std::ws;
    if (row.eof())
      continue;
    int i, j, l;
    string extra;
    if (!(row >> i >> j >> l) || (row >> extra))
      throw std::runtime_error(file + " line " + to_string(number) +
                               " requires three integer momentum indices");
    points.emplace_back(i, j, l);
  }
  if (input.bad() || points.empty())
    throw std::runtime_error("Unreadable or empty momentum path " + file);
  return points;
}
} // namespace

namespace {
double read_temperature(const map<string, string> &args) {
  const auto entry = args.find("temperature");
  if (entry == args.end())
    return 0.;
  double tau;
  std::istringstream input(entry->second);
  if (!(input >> tau) || !input.eof() || !(tau >= 0. && std::isfinite(tau)))
    throw std::invalid_argument("Temperature must be a finite nonnegative energy.");
  return tau;
}

bool read_window(const map<string, string> &args) {
  const auto mode = args.find("broadening");
  if (mode == args.end() || mode->second == "legacy") return false;
  if (mode->second != "window")
    throw std::invalid_argument("Use -broadening legacy or -broadening window.");
  return true;
}

bool read_classical(const map<string, string> &args, double temperature) {
  const auto mode = args.find("statistics");
  if (mode == args.end() || mode->second == "quantum") return false;
  if (mode->second != "classical")
    throw std::invalid_argument("Use -statistics quantum or -statistics classical.");
  if (temperature == 0.)
    throw std::invalid_argument("Classical spin waves require a positive temperature.");
  return true;
}
} // namespace

void standard_run(spin_model<mat3, vec3> &model,
                  vector<vec3> order0,
                  int l1, int l2, int l3,
                  map<string, string> args)
{
  // Let clients plan exact reciprocal grids before allocating solver tables.
  if (args.count("describe"))
  {
    auto info = output_model(model);
    info["dim"] = format_value(model.cell.dim);
    info["units"] = format_value(model.cell.units);
    info["order"] = format_vector(order0);
#ifdef SW_CUDA
    info["cuda"] = "true";
#else
    info["cuda"] = "false";
#endif
    cout << "# model " << json_output(info) << endl;
    return;
  }
  // Preserve each driver's defaults unless explicitly overridden.
  l1 = parse_arg<int>(args, "l1", l1);
  l2 = parse_arg<int>(args, "l2", l2);
  l3 = parse_arg<int>(args, "l3", l3);
  if (l1 <= 0 || l2 <= 0 || l3 <= 0 || l1 > std::numeric_limits<int>::max() / l2 / l3)
  {
    std::cerr << "Invalid momentum grid dimensions" << endl;
    std::exit(EXIT_FAILURE);
  }

  auto start = std::chrono::system_clock::now();
  std::time_t start_time = std::chrono::system_clock::to_time_t(start);

  cout << "################################################################################" << endl;
  cout << "# Starting run at " << std::ctime(&start_time);

  const double S = parse_arg<double>(args, "S", 0.5);

  const double del = parse_arg<double>(args, "del", 1e-3);

  const double pinning_field = parse_arg<double>(args, "pinning", 0.0);

  ////////////////////////////////////////////////////////////////////////////////

  const bool prep = parse_arg<bool>(args, "prep");
  const bool ansatz = parse_arg<bool>(args, "ansatz");

  const bool scinf = parse_arg<bool>(args, "scinf");
  const bool sc0 = parse_arg<bool>(args, "sc0");
  const bool scen = parse_arg<bool>(args, "scen");
  const bool scpole = parse_arg<bool>(args, "scpole");
  assert(!(scinf && sc0));
  assert(!(scinf && scen));
  assert(!(scen && sc0));

  const bool linear = parse_arg<bool>(args, "linear");
  const double temperature = read_temperature(args);
  const bool classical = read_classical(args, temperature);
  if (temperature > 0. && (scinf || sc0 || scen || scpole))
    throw std::invalid_argument("Finite-temperature self-consistency is not implemented.");

  const bool path = args.count("path") != 0;
  vector<Momentum> points;
  if (path)
  {
    try
    {
      if (prep || linear || args.count("q1") || args.count("q2") || args.count("q3"))
        throw std::invalid_argument("Use -path for a prepared nonlinear query without -q1, -q2 or -q3");
      points = read_momenta(args.at("path"));
    }
    catch (const std::exception &e)
    {
      std::cerr << e.what() << endl;
      std::exit(EXIT_FAILURE);
    }
  }
  else
    points.emplace_back(parse_arg<int>(args, "q1", 0),
                        parse_arg<int>(args, "q2", 0),
                        parse_arg<int>(args, "q3", 0));

  if (linear)
  {
    standard_linear_run(model, order0, l1, l2, l3, args);
    return;
  }

  const double mf_mu = parse_arg<double>(args, "mu", 0.0);
  const double mf_lambda = parse_arg<double>(args, "lambda", 0.5);

  const int mf_iter = parse_arg<int>(args, "mf_iter", 1000);
  const double mf_tol = parse_arg<double>(args, "mf_tol", 1e-8);

  const int order_iter = parse_arg<int>(args, "order_iter", 1e6);
  const double order_tol = parse_arg<double>(args, "order_tol", 1e-14);

  ////////////////////////////////////////////////////////////////////////////////

  const bool ew_dipolar = parse_arg<bool>(args, "dipolar");
  const double ew_lambda = parse_arg<double>(args, "ew_lambda", sqrt(pi / std::abs(model.cell.volume())));
  const int ew_cutoff = parse_arg<int>(args, "ew_cutoff", 8);

  const int nq1 = parse_arg<int>(args, "nq1", 0);
  const int nq2 = parse_arg<int>(args, "nq2", 0);
  const int nq3 = parse_arg<int>(args, "nq3", 0);

  ////////////////////////////////////////////////////////////////////////////////

  const string output_prefix = parse_arg<string>(args, "prefix", "output");
  const string common = parse_arg<string>(args, "common", "output");

  const string file_order = common + "-order.data";
  const string file_mf = common + "-mf.data";
  const string file_Js = common + "-exchanges.data";

  ////////////////////////////////////////////////////////////////////////////////

  int num_threads = parse_arg<int>(args, "threads", 1);
  if (num_threads <= 0)
  {
    num_threads = std::thread::hardware_concurrency();
  }

  ////////////////////////////////////////////////////////////////////////////////

  vector<mat3> frames;
  vector<vec3> order;
  spin_waves sw;
  if (prep)
  {
    cout << "################################################################################" << endl;
    if (ansatz)
    {
      cout << "# Classical ground state from ansatz." << endl;
      order = order0;
      for (int is = 0; is < order.size(); is++)
      {
        const vec3 v = chop(order[is]);
        cout << "# order[" << is << "] = (";
        cout << v.x() << ",";
        cout << v.y() << ",";
        cout << v.z() << ")";
        cout << endl;
      }
    }
    else
    {
      cout << "# Finding classical ground state ... " << endl;
      order = find_order_seed(model, order0, S, order_tol, order_iter, ew_dipolar, ew_lambda, ew_cutoff);
      cout << "# ... done" << endl;
    }
    sw = spin_waves(S, model, order);
    cout << "################################################################################" << endl;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading classical ground state ... " << endl;
    vector<mat3> frames = read_frames(file_order);
    cout << "# ... done. Order read from in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    sw = spin_waves(S, model, frames);
  }

  ////////////////////////////////////////////////////////////////////////////////

  // spin_waves sw(S,model,order);
  sw.num_threads = num_threads;
  sw.classical = classical;
  sw.observation_window = read_window(args);
  const auto mode = parse_arg<string>(args, "diagrams", "auto");
  bubbles::apply_bond_identities(sw, mode);
  sw.ew_dipolar = ew_dipolar;
  if (ew_dipolar)
  {
    sw.enable_dipolar(ew_lambda, ew_cutoff);
  }

  const vec3 approach = (nq1 == 0 && nq2 == 0 && nq3 == 0 ? vec3(0, 0, 0) : sw.get_q(nq1, nq2, nq3, l1, l2, l3).normalized());

  const int ns = model.cell.sites.size();

  for (int is = 0; is < sw.ns; is++)
  {
    sw.local_fields[is] += pinning_field * vec3(0, 1, 0);
  }

  ////////////////////////////////////////////////////////////////////////////////

  if (prep)
  {
    cout << "################################################################################" << endl;
    cout << "# Writing classical ground state ... " << endl;
    write_order(sw.ez, sw.ep, file_order);
    cout << "# ... done. Order written in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    cout << "################################################################################" << endl;
    if (scinf)
    {
      cout << "# Self-consistent calculation (scinf) starting ... " << endl;
      sw.self_consistent_mean_field_scinf(mf_mu, mf_lambda,
                                          mf_tol, mf_iter,
                                          l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else if (sc0)
    {
      cout << "# Self-consistent calculation (sc0) starting ... " << endl;
      sw.self_consistent_mean_field_sc0(mf_mu, mf_lambda,
                                        mf_tol, mf_iter,
                                        l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else if (scen)
    {
      cout << "# Self-consistent calculation (scen) starting ... " << endl;
      sw.self_consistent_mean_field_scen(mf_mu, mf_lambda,
                                         mf_tol, mf_iter,
                                         l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else if (scpole)
    {
      cout << "# Self-consistent calculation (scpole) starting ... " << endl;
      sw.self_consistent_mean_field_scpole(mf_mu, mf_lambda,
                                           mf_tol, mf_iter,
                                           l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else
    {
      cout << "# Non-self-consistent calculation. " << endl;
      cout << "# Solving free problem ... ";
      cout.flush();
      sw.tabulate(l1, l2, l3);
      cout << " done #" << endl;
    }
    sw.write_self_consistent_mean_field(file_mf);
    cout << "# Mean-field written in:" << endl;
    cout << "# --- [" << file_mf << "]" << endl;
    cout << "# ... done #" << endl;
    sw.write_Js(file_Js);
    cout << "# Exchanges written in:" << endl;
    cout << "# --- [" << file_Js << "]" << endl;
    cout << "# ... done #" << endl;
    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;
    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;
    return;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading self-consistent mean-field and exchanges from: " << endl;
    cout << "# --- [" << file_Js << "]" << endl;
    cout << "# --- [" << file_mf << "]" << endl;
    cout << "# ... done (possibly empty) #" << endl;
    cout << "# Solving free problem ... ";
    cout.flush();
    sw.read_self_consistent_mean_field(l1, l2, l3, file_Js, file_mf, approach);
    cout << " done #" << endl;
    cout << "################################################################################" << endl;
  }

  ////////////////////////////////////////////////////////////////////////////////

  double en_max = 0;
  for (int ik = 0; ik < sw.nk; ik++)
  {
    for (int alpha = 0; alpha < ns; alpha++)
    {
      const double en_curr = sw.tE[ik][alpha];
      if (en_curr > en_max)
      {
        en_max = en_curr;
      }
    }
  }

  const int nw = parse_arg<int>(args, "nw", 1024);
  const double wmin = parse_arg<double>(args, "wmin", 0.0);
  const double wmax = parse_arg<double>(args, "wmax", 2.05 * en_max);
  const int supersample = parse_arg<int>(args, "supersample", 2);

  ////////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////

  ////////////////////////////////////////////////////////////////////////////////

  const vector<double> ws = linspace(wmin, wmax, nw);
  const int nw_raw = std::max((int)round((wmax - wmin) / del * supersample), nw);
  const vector<double> ws_raw = linspace(wmin, wmax, nw_raw);

  ////////////////////////////////////////////////////////////////////////////////

  cout << "# Computing one- and two-boson expectations ...";
  cout.flush();
  solver_profile::Timer setup;
  const auto diagrams = bubbles::select_diagrams(sw, temperature, mode);
  bubbles::Batch batch(sw, temperature, diagrams);
  setup.split("setup.batch");
  const auto &one = batch.one;
  const auto &Gamma = batch.density;
  const auto &Delta = batch.pair;
  cout << " done #" << endl;

  for (size_t index = 0; index < points.size(); ++index)
  {
    const auto point_start = std::chrono::steady_clock::now();
    if (path)
    {
      start = std::chrono::system_clock::now();
      start_time = std::chrono::system_clock::to_time_t(start);
    }
    const auto [iq1, iq2, iq3] = points[index];
    const string prefix = path ? output_prefix + "-" + to_string(index) : output_prefix;
    const string file_manifest = prefix + "-manifest.data";

    const string file_sf_trs_trs = prefix + "-sf-trs-trs.data";
    const string file_sf_lng_lng = prefix + "-sf-lng-lng.data";
    const string file_sf_trs_lng = prefix + "-sf-trs-lng.data";

    const string file_dos_en2 = prefix + "-dos-en2.data";

    const vec3 q = sw.get_q(iq1, iq2, iq3);
    const int iq = indr(iq1, iq2, iq3, l1, l2, l3);

    ////////////////////////////////////////////////////////////////////////////////

    const vector<double> en0 = sw.tE[iq];

    ////////////////////////////////////////////////////////////////////////////////
    cout << "# Wave-vector q = 2*pi*(";
    cout << q.x() / (2.0 * pi) << ",";
    cout << q.y() / (2.0 * pi) << ",";
    cout << q.z() / (2.0 * pi) << ")" << endl;
    cout << "# Approach vector nq = (";
    cout << approach.x() << ",";
    cout << approach.y() << ",";
    cout << approach.z() << ")" << endl;

    cout << "# Computing two-magnon edges and density of states ...";
    cout.flush();
    solver_profile::Timer profile;
#ifdef SW_CUDA
    // The on-shell frequencies use the same linewidth as the spectrum.
    // Build its reusable expansion before doing four short queries.
    if (diagrams != bubbles::diagram_set::vacuum) {
      auto &device = batch.device(iq);
      profile.split("point.device_pairs");
      device.prepare_sweep(ws_raw.size(), del);
    }
#else
    batch.prepare_sweep(iq, ws_raw.size(), del);
#endif
    profile.split("point.prepare_sweep");
    const auto stats = two_magnon_stats<true, true>(sw, iq, ws);
    const double en2_min = stats.minimum, en2_max = stats.maximum;
    const auto &dos_en2 = stats.dos;
    profile.split("point.edges_and_dos");
    cout << " done #" << endl;
    cout << "# Computing quasi-normal modes ...";
    cout.flush();
    const vector<complex> qnm = batch.shifts(iq, del);
    profile.split("point.shifts");

    vector<double> sigma_re(qnm.size()), sigma_im(qnm.size());
    for (int is = 0; is < qnm.size(); is++)
    {
      sigma_re[is] = std::real(qnm[is]);
      sigma_im[is] = std::imag(qnm[is]);
    }
    cout << " done #" << endl;

    ////////////////////////////////////////////////////////////////////////////////

    cout << "# Computing dynamical structure factor ...";
    cout.flush();
    const auto sf_parts_raw = batch.parts(iq, ws_raw, del, true);
    profile.split("point.spectrum");
    cout << " done #" << endl;

    ////////////////////////////////////////////////////////////////////////////////

    cout << "# Binning dynamical structure factor ...";
    cout.flush();
    vector<mat> sf_trs_trs(nw), sf_lng_lng(nw), sf_trs_lng(nw);

    std::fill(sf_trs_trs.begin(), sf_trs_trs.end(), mat::Zero(3 * ns, 3 * ns));
    std::fill(sf_lng_lng.begin(), sf_lng_lng.end(), mat::Zero(3 * ns, 3 * ns));
    std::fill(sf_trs_lng.begin(), sf_trs_lng.end(), mat::Zero(3 * ns, 3 * ns));

    for (int iw_raw = 0; iw_raw < nw_raw; iw_raw++)
    {
      const double w_raw = ws_raw[iw_raw];
      const int iw = nw * (w_raw - wmin) / (wmax - wmin);
      if (iw >= 0 && iw < nw)
      {
        sf_trs_trs[iw] += get<0>(sf_parts_raw)[iw_raw];
        sf_lng_lng[iw] += get<1>(sf_parts_raw)[iw_raw];
        sf_trs_lng[iw] += get<2>(sf_parts_raw)[iw_raw];
      }
    }
    cout << " done #" << endl;

    ////////////////////////////////////////////////////////////////////////////////
    profile.split("point.binning");
    cout << "# Writing manifest file ..." << endl;
    map<string, string> output = output_model(model);

    output["S"] = format_value<double>(S);
    if (temperature > 0.)
      output["temperature"] = format_value<double>(temperature);
    if (classical) output["statistics"] = format_value<string>("classical");
    if (sw.observation_window) output["broadening"] = format_value<string>("window");
    output["order"] = format_vector<vec3>(order);

    output["pinning"] = format_value<double>(pinning_field);
    output["del"] = format_value<double>(del);

    output["l1"] = format_value<int>(l1);
    output["l2"] = format_value<int>(l2);
    output["l3"] = format_value<int>(l3);

    output["iq1"] = format_value<int>(iq1);
    output["iq2"] = format_value<int>(iq2);
    output["iq3"] = format_value<int>(iq3);

    output["q"] = format_value<vec3>(q);

    output["en0"] = format_vector<double>(en0);

    output["en2_min"] = format_value<double>(en2_min);
    output["en2_max"] = format_value<double>(en2_max);

    output["sigma_re"] = format_vector<double>(sigma_re);
    output["sigma_im"] = format_vector<double>(sigma_im);

    output["nw"] = format_value<int>(nw);
    output["wmin"] = format_value<double>(wmin);
    output["wmax"] = format_value<double>(wmax);

    output["one_boson"] = format_vector<complex>(one);
    output["two_boson_normal"] = format_vector<double>(Gamma);
    output["two_boson_anomalous"] = format_vector<complex>(Delta);

    output["ew_dipolar"] = format_value<bool>(ew_dipolar);
    output["ew_lambda"] = format_value<double>(ew_lambda);
    output["ew_cutoff"] = format_value<int>(ew_cutoff);

    output["approach"] = format_value<vec3>(approach);
    output["nq1"] = format_value<int>(nq1);
    output["nq2"] = format_value<int>(nq2);
    output["nq3"] = format_value<int>(nq3);

    output["file_order"] = format_value<string>(file_order);
    output["file_mf"] = format_value<string>(file_mf);
    output["file_dos_en2"] = format_value<string>(file_dos_en2);
    output["file_sf_trs_trs"] = format_value<string>(file_sf_trs_trs);
    output["file_sf_lng_lng"] = format_value<string>(file_sf_lng_lng);
    output["file_sf_trs_lng"] = format_value<string>(file_sf_trs_lng);

    output["file_list"] = format_vector<string>({file_manifest,
                                                 file_dos_en2, file_sf_trs_trs, file_sf_lng_lng, file_sf_trs_lng});

    output["common_file_list"] = format_vector<string>({file_order, file_mf, file_Js});

    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;

    output["start_time"] = format_value<string>(chop_end(std::ctime(&start_time)));
    output["end_time"] = format_value<string>(chop_end(std::ctime(&end_time)));
    output["run_time"] = format_value<int>(elapsed_seconds.count());

    std::ofstream output_manifest(file_manifest);
    output_manifest << json_output(output) << endl;
    output_manifest.close();
    cout << "# --- [" << file_manifest << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Writing two-magnon density of states file ..." << endl;
    write_dos(dos_en2, file_dos_en2);
    cout << "# --- [" << file_dos_en2 << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Writing dynamical structure factor files ..." << endl;
    write_sf(std::move(sf_trs_trs), file_sf_trs_trs);
    cout << "# --- [" << file_sf_trs_trs << "]" << endl;
    write_sf(std::move(sf_lng_lng), file_sf_lng_lng);
    cout << "# --- [" << file_sf_lng_lng << "]" << endl;
    write_sf(std::move(sf_trs_lng), file_sf_trs_lng);
    profile.split("point.output");
    cout << "# --- [" << file_sf_trs_lng << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;
    ////////////////////////////////////////////////////////////////////////////////
    if (path)
    {
      const auto elapsed = std::chrono::steady_clock::now() - point_start;
      cout << "# point_ms " << index << " "
           << std::chrono::duration<double, std::milli>(elapsed).count() << endl;
    }
  }
}
////////////////////////////////////////////////////////////////////////////////

void standard_linear_run(spin_model<mat3, vec3> &model,
                         vector<vec3> order0,
                         int l1, int l2, int l3,
                         map<string, string> args)
{

  auto start = std::chrono::system_clock::now();
  std::time_t start_time = std::chrono::system_clock::to_time_t(start);

  cout << "################################################################################" << endl;
  cout << "# Starting run at " << std::ctime(&start_time);

  const double S = parse_arg<double>(args, "S", 0.5);

  const int iq1 = parse_arg<int>(args, "q1", 0);
  const int iq2 = parse_arg<int>(args, "q2", 0);
  const int iq3 = parse_arg<int>(args, "q3", 0);

  const double del = parse_arg<double>(args, "del", 1e-3);

  const double pinning_field = parse_arg<double>(args, "pinning", 0.0);

  ////////////////////////////////////////////////////////////////////////////////

  const bool prep = parse_arg<bool>(args, "prep");
  const bool ansatz = parse_arg<bool>(args, "ansatz");
  const double temperature = read_temperature(args);
  const bool classical = read_classical(args, temperature);

  const double mf_mu = parse_arg<double>(args, "mu", 0.0);
  const double mf_lambda = parse_arg<double>(args, "lambda", 0.5);

  const int mf_iter = parse_arg<int>(args, "mf_iter", 1000);
  const double mf_tol = parse_arg<double>(args, "mf_tol", 1e-8);

  const int order_iter = parse_arg<int>(args, "order_iter", 1e6);
  const double order_tol = parse_arg<double>(args, "order_tol", 1e-15);

  ////////////////////////////////////////////////////////////////////////////////

  const bool ew_dipolar = parse_arg<bool>(args, "dipolar");
  const double ew_lambda = parse_arg<double>(args, "ew_lambda", sqrt(pi / std::abs(model.cell.volume())));
  const int ew_cutoff = parse_arg<int>(args, "ew_cutoff", 8);

  const int nq1 = parse_arg<int>(args, "nq1", 0);
  const int nq2 = parse_arg<int>(args, "nq2", 0);
  const int nq3 = parse_arg<int>(args, "nq3", 0);

  ////////////////////////////////////////////////////////////////////////////////

  const string prefix = parse_arg<string>(args, "prefix", "output");
  const string common = parse_arg<string>(args, "common", "output");

  const string file_order = common + "-order.data";
  const string file_mf = common + "-mf.data";
  const string file_Js = common + "-exchanges.data";

  const string file_manifest = prefix + "-manifest.data";

  const string file_sf_trs_trs = prefix + "-sf-trs-trs.data";
  const string file_sf_lng_lng = prefix + "-sf-lng-lng.data";
  const string file_sf_trs_lng = prefix + "-sf-trs-lng.data";

  const string file_dos_en2 = prefix + "-dos-en2.data";

  ////////////////////////////////////////////////////////////////////////////////

  int num_threads = parse_arg<int>(args, "threads", 1);
  if (num_threads <= 0)
  {
    num_threads = std::thread::hardware_concurrency();
  }

  ////////////////////////////////////////////////////////////////////////////////

  vector<mat3> frames;
  vector<vec3> order;
  spin_waves sw;
  if (prep)
  {
    cout << "################################################################################" << endl;
    if (ansatz)
    {
      cout << "# Classical ground state from ansatz." << endl;
      order = order0;
      for (int is = 0; is < order.size(); is++)
      {
        const vec3 v = chop(order[is]);
        cout << "# order[" << is << "] = (";
        cout << v.x() << ",";
        cout << v.y() << ",";
        cout << v.z() << ")";
        cout << endl;
      }
    }
    else
    {
      cout << "# Finding classical ground state ... " << endl;
      order = find_order_seed(model, order0, S, order_tol, order_iter, ew_dipolar, ew_lambda, ew_cutoff);
      cout << "# ... done" << endl;
    }
    std::ofstream out(file_mf, std::ofstream::binary);
    out.close();
    sw = spin_waves(S, model, order);
    cout << "################################################################################" << endl;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading classical ground state ... " << endl;
    vector<mat3> frames = read_frames(file_order);
    // order = read_order(file_order);
    cout << "# ... done. Order read from in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    sw = spin_waves(S, model, frames);
  }

  sw.num_threads = num_threads;
  sw.classical = classical;
  sw.observation_window = read_window(args);
  sw.ew_dipolar = ew_dipolar;
  if (ew_dipolar)
  {
    sw.enable_dipolar(ew_lambda, ew_cutoff);
  }
  const vec3 approach = (nq1 == 0 && nq2 == 0 && nq3 == 0 ? vec3(0, 0, 0) : sw.get_q(nq1, nq2, nq3, l1, l2, l3).normalized());

  const int ns = model.cell.sites.size();

  for (int is = 0; is < sw.ns; is++)
  {
    sw.local_fields[is] += pinning_field * vec3(0, 1, 0);
  }

  ////////////////////////////////////////////////////////////////////////////////

  if (prep)
  {
    cout << "################################################################################" << endl;
    cout << "# Writing classical ground state ... " << endl;
    write_order(sw.ez, sw.ep, file_order);
    cout << "# ... done. Order written in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    cout << "################################################################################" << endl;
    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;
    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;
    return;
  }

  ////////////////////////////////////////////////////////////////////////////////

  const double f1 = (double)iq1 / (double)l1;
  const double f2 = (double)iq2 / (double)l2;
  const double f3 = (double)iq3 / (double)l3;
  const vec3 q =
      f1 * model.cell.b1 +
      f2 * model.cell.b2 +
      f3 * model.cell.b3;

  const vector<double> en0 = temperature > 0. ? sw.spectrum(q, approach) : sw.spectrum(q);

  const double en_max = en0[ns - 1];

  const int nw = parse_arg<int>(args, "nw", 1024);
  const double wmin = parse_arg<double>(args, "wmin", 0.0);
  const double wmax = parse_arg<double>(args, "wmax"); //,2.05*en_max);

  ////////////////////////////////////////////////////////////////////////////////

  cout << "# Computing one- and two-boson expectations ...";
  cout.flush();

  vector<complex> one(ns);
  vector<double> Gamma(ns);
  vector<complex> Delta(ns);

  std::fill(one.begin(), one.end(), 0.0);
  std::fill(Gamma.begin(), Gamma.end(), 0.0);
  std::fill(Delta.begin(), Delta.end(), 0.0);

  cout << " done #" << endl;
  ////////////////////////////////////////////////////////////////////////////////
  cout << "# Computing two-magnon edges ...";
  cout.flush();
  const double en2_min = 0.0;
  const double en2_max = 0.0;
  cout << " done #" << endl;
  ////////////////////////////////////////////////////////////////////////////////

  cout << "# Computing quasi-normal modes ...";
  cout.flush();

  vector<double> sigma_re(ns), sigma_im(ns);
  for (int is = 0; is < ns; is++)
  {
    sigma_re[is] = 0.0;
    sigma_im[is] = 0.0;
  }
  cout << " done #" << endl;

  ////////////////////////////////////////////////////////////////////////////////

  const vector<double> ws = linspace(wmin, wmax, nw);
  cout << "# Computing two-magnon density of states ...";
  cout.flush();
  vector<double> dos_en2(nw);
  std::fill(dos_en2.begin(), dos_en2.end(), 0.0);

  cout << " done #" << endl;
  const int supersample = parse_arg<int>(args, "supersample", 2);
  const int nw_raw = std::max((int)round((wmax - wmin) / del * supersample), nw);
  const vector<double> ws_raw = linspace(wmin, wmax, nw_raw);

  tuple<vector<mat>, vector<mat>, vector<mat>> sf_parts_raw;

  cout << "# Computing dynamical structure factor ...";
  cout.flush();

  const auto sf0 = sw.structure_factor0(q, approach, ws_raw, del, temperature);
  get<0>(sf_parts_raw) = sf0;
  get<1>(sf_parts_raw).resize(nw_raw);
  get<2>(sf_parts_raw).resize(nw_raw);
  std::fill(get<1>(sf_parts_raw).begin(), get<1>(sf_parts_raw).end(), mat::Zero(3 * ns, 3 * ns));
  std::fill(get<2>(sf_parts_raw).begin(), get<2>(sf_parts_raw).end(), mat::Zero(3 * ns, 3 * ns));
  cout << " done #" << endl;

  ////////////////////////////////////////////////////////////////////////////////
  cout << "# Binning dynamical structure factor ...";
  cout.flush();
  vector<mat> sf_trs_trs(nw), sf_lng_lng(nw), sf_trs_lng(nw);

  std::fill(sf_trs_trs.begin(), sf_trs_trs.end(), mat::Zero(3 * ns, 3 * ns));
  std::fill(sf_lng_lng.begin(), sf_lng_lng.end(), mat::Zero(3 * ns, 3 * ns));
  std::fill(sf_trs_lng.begin(), sf_trs_lng.end(), mat::Zero(3 * ns, 3 * ns));

  for (int iw_raw = 0; iw_raw < nw_raw; iw_raw++)
  {
    const double w_raw = ws_raw[iw_raw];
    const int iw = (int)(nw * (w_raw - wmin) / (wmax - wmin));
    if (iw >= 0 && iw < nw)
    {
      sf_trs_trs[iw] += get<0>(sf_parts_raw)[iw_raw];
      sf_lng_lng[iw] += get<1>(sf_parts_raw)[iw_raw];
      sf_trs_lng[iw] += get<2>(sf_parts_raw)[iw_raw];
    }
  }
  cout << " done #" << endl;

  ////////////////////////////////////////////////////////////////////////////////
  cout << "# Writing manifest file ..." << endl;
  map<string, string> output = output_model(model);

  output["S"] = format_value<double>(S);
  if (temperature > 0.)
    output["temperature"] = format_value<double>(temperature);
  if (classical) output["statistics"] = format_value<string>("classical");
  if (sw.observation_window) output["broadening"] = format_value<string>("window");
  output["order"] = format_vector<vec3>(order);

  output["pinning"] = format_value<double>(pinning_field);
  output["del"] = format_value<double>(del);

  output["l1"] = format_value<int>(l1);
  output["l2"] = format_value<int>(l2);
  output["l3"] = format_value<int>(l3);

  output["iq1"] = format_value<int>(iq1);
  output["iq2"] = format_value<int>(iq2);
  output["iq3"] = format_value<int>(iq3);

  output["q"] = format_value<vec3>(q);

  output["en0"] = format_vector<double>(en0);

  output["en2_min"] = format_value<double>(en2_min);
  output["en2_max"] = format_value<double>(en2_max);

  output["sigma_re"] = format_vector<double>(sigma_re);
  output["sigma_im"] = format_vector<double>(sigma_im);

  output["nw"] = format_value<int>(nw);
  output["wmin"] = format_value<double>(wmin);
  output["wmax"] = format_value<double>(wmax);

  output["one_boson"] = format_vector<complex>(one);
  output["two_boson_normal"] = format_vector<double>(Gamma);
  output["two_boson_anomalous"] = format_vector<complex>(Delta);

  output["file_order"] = format_value<string>(file_order);
  output["file_mf"] = format_value<string>(file_mf);
  output["file_dos_en2"] = format_value<string>(file_dos_en2);
  output["file_sf_trs_trs"] = format_value<string>(file_sf_trs_trs);
  output["file_sf_lng_lng"] = format_value<string>(file_sf_lng_lng);
  output["file_sf_trs_lng"] = format_value<string>(file_sf_trs_lng);

  output["file_list"] = format_vector<string>({file_manifest,
                                               file_dos_en2, file_sf_trs_trs, file_sf_lng_lng, file_sf_trs_lng});

  output["common_file_list"] = format_vector<string>({file_order, file_mf, file_Js});

  auto end = std::chrono::system_clock::now();
  std::time_t end_time = std::chrono::system_clock::to_time_t(end);
  std::chrono::duration<double> elapsed_seconds = end - start;

  output["start_time"] = format_value<string>(chop_end(std::ctime(&start_time)));
  output["end_time"] = format_value<string>(chop_end(std::ctime(&end_time)));
  output["run_time"] = format_value<int>(elapsed_seconds.count());

  std::ofstream output_manifest(file_manifest);
  output_manifest << json_output(output) << endl;
  output_manifest.close();
  cout << "# --- [" << file_manifest << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Writing two-magnon density of states file ..." << endl;
  write_dos(dos_en2, file_dos_en2);
  cout << "# --- [" << file_dos_en2 << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Writing dynamical structure factor files ..." << endl;
  write_sf(sf_trs_trs, file_sf_trs_trs);
  cout << "# --- [" << file_sf_trs_trs << "]" << endl;
  write_sf(sf_lng_lng, file_sf_lng_lng);
  cout << "# --- [" << file_sf_lng_lng << "]" << endl;
  write_sf(sf_trs_lng, file_sf_trs_lng);
  cout << "# --- [" << file_sf_trs_lng << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Ending run at " << std::ctime(&end_time);
  cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
  cout << "################################################################################" << endl;
  ////////////////////////////////////////////////////////////////////////////////
}

////////////////////////////////////////////////////////////////////////////////

vector<mat> spin_waves::spin_spin0(vec3 q, vec3 approach, vector<complex> ws)
{

  const mat Mk = M(q, approach);

  const int nw = ws.size();
  vector<mat> output(nw), g0(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const complex w = ws[iw];
    output[iw] = mat::Zero(3 * ns, 3 * ns);
    g0[iw] = (-I * w * eta + Mk).inverse();
  }

  for (int mu = 0; mu < 3; mu++)
  {
    for (int mup = 0; mup < 3; mup++)
    {

      for (int alpha = 0; alpha < ns; alpha++)
      {
        for (int alphap = 0; alphap < ns; alphap++)
        {

          const mat3 gf = model.cell.frames[alpha];
          const mat3 gfp = model.cell.frames[alphap];

          complex fac_mp = 0.0, fac_mm = 0.0, fac_pp = 0.0, fac_pm = 0.0;
          for (int nu = 0; nu < 3; nu++)
          {
            for (int nup = 0; nup < 3; nup++)
            {
              fac_mp += em[alpha][nu] * ep[alphap][nup] * gf(mu, nu) * gfp(mup, nup);
              fac_mm += em[alpha][nu] * em[alphap][nup] * gf(mu, nu) * gfp(mup, nup);
              fac_pp += ep[alpha][nu] * ep[alphap][nup] * gf(mu, nu) * gfp(mup, nup);
              fac_pm += ep[alpha][nu] * em[alphap][nup] * gf(mu, nu) * gfp(mup, nup);
            }
          }

          for (int iw = 0; iw < nw; iw++)
          {
            const complex w = ws[iw];
            complex g_mp = g0[iw].topLeftCorner(ns, ns)(alpha, alphap);
            complex g_mm = g0[iw].topRightCorner(ns, ns)(alpha, alphap);
            complex g_pp = g0[iw].bottomLeftCorner(ns, ns)(alpha, alphap);
            complex g_pm = g0[iw].bottomRightCorner(ns, ns)(alpha, alphap);

            output[iw](3 * alpha + mu, 3 * alphap + mup) +=
                S * (fac_mp * g_mp + fac_mm * g_mm + fac_pp * g_pp + fac_pm * g_pm);
          }
        }
      }
    }
  }

  return output;
}

vector<mat> spin_waves::spin_spin0(vec3 q, vector<complex> ws)
{
  return spin_spin0(q, vec3(0, 0, 0), ws);
}

pair<vector<double>, vector<mat>> spin_waves::linear_spectrum(
    vec3 q, vec3 approach, const vector<double> &ws, double delta, double temperature)
{
  if (!(temperature >= 0. && std::isfinite(temperature) && delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Check temperature and linewidth.");
  const mat h = M(q, approach);
  if (!h.allFinite() || !h.isApprox(h.adjoint(), 1e-10))
    throw std::domain_error("The harmonic Hamiltonian must be finite and Hermitian.");
  vector<double> energies(ns);
  if (h.llt().info() != Eigen::Success) {
    if (temperature > 0.)
      throw std::domain_error("Thermal spectra require a positive definite Hamiltonian.");
    if (observation_window && !ws.empty())
      throw std::domain_error("Window spectra need positive mode energies. Check order and pinning.");
    // At a Goldstone point the mode normalization can be singular. Obtain
    // the energies from sqrt(h) eta sqrt(h), then use the broadened resolvent.
    h_eigensolver.compute(h);
    const double roundoff = 64 * ns * std::numeric_limits<double>::epsilon()
                            * h.cwiseAbs().maxCoeff();
    if (h_eigensolver.info() != Eigen::Success || h_eigensolver.eigenvalues().minCoeff() < -roundoff)
      throw std::domain_error("Unstable harmonic Hamiltonian. Check order and pinning.");
    const mat root = h_eigensolver.eigenvectors() *
                     h_eigensolver.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
    h_eigensolver.compute(root.adjoint() * eta * root, Eigen::EigenvaluesOnly);
    if (h_eigensolver.info() != Eigen::Success)
      throw std::runtime_error("Could not determine the spin-wave modes.");
    for (int i = 0; i < ns; ++i)
      energies[i] = std::max(0., h_eigensolver.eigenvalues()[ns+i]);
    return {std::move(energies), structure_factor0(q, approach, ws, delta, 0.)};
  }
  eigensolver.compute(eta, h, Eigen::ABx_lx | (ws.empty() ? Eigen::EigenvaluesOnly
                                                         : Eigen::ComputeEigenvectors));
  if (eigensolver.info() != Eigen::Success)
    throw std::runtime_error("Could not determine the spin-wave modes.");
  // Both signs come from the same Nambu problem, including nonreciprocal bands.
  vector<mat> output(ws.size(), mat::Zero(3*ns, 3*ns));
  for (int i = 0; i < 2*ns; ++i) {
    const double e = eigensolver.eigenvalues()[i];
    if (!(std::isfinite(e) && (i < ns ? e < 0. : e > 0.)))
      throw std::domain_error("Invalid harmonic mode. Check order and pinning.");
    if (i >= ns) energies[i-ns] = e;
    if (ws.empty() || (observation_window && temperature == 0. && e < 0.)) continue;
    // At T=0 the original structure_factor0 takes the signed spectral
    // difference before cutting off negative frequencies. At T>0 the Bose
    // factors instead act on the two poles before broadening.
    double weight = e;
    if (classical) weight = temperature;
    else if (temperature > 0.)
      weight = std::abs(e) * (bubbles::population(std::abs(e), temperature, false) + (e > 0.));
    const auto leg = eigensolver.eigenvectors().col(i);
    vec moment(3*ns);
    for (int a = 0; a < ns; ++a)
      moment.segment<3>(3*a) = model.cell.frames[a] * (em[a]*leg[a] + ep[a]*leg[a+ns]);
    const mat pole = (I * S * weight * delta / pi) * (moment * moment.adjoint());
    for (size_t j = 0; j < ws.size(); ++j) {
      if (!observation_window && temperature == 0. && ws[j] < 0.) continue;
      const double distance = ws[j] - e;
      output[j] += pole / (distance * distance + delta * delta);
    }
  }
  return {std::move(energies), std::move(output)};
}

vector<mat> spin_waves::structure_factor0(vec3 q, vec3 approach, vector<double> ws,
                                          double delta, double temperature)
{
  if (temperature != 0. || (observation_window && !ws.empty()))
    return linear_spectrum(q, approach, ws, delta, temperature).second;
  const int nw = ws.size();

  vector<complex> ws_R(nw);
  vector<complex> ws_A(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    ws_R[iw] = -I * w + delta;
    ws_A[iw] = -I * w - delta;
  }

  vector<mat> output_R = spin_spin0(q, approach, ws_R);
  vector<mat> output_A = spin_spin0(q, approach, ws_A);

  vector<mat> output(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    const double w = ws[iw];
    const double fac = (w >= 0.0 ? 1.0 : 0.0); // 1.0/(1.0 - exp(-beta*w))
    output[iw] = ((output_R[iw] - output_A[iw]) / (2.0 * pi) * fac);
  }

  return output;
}
vector<mat> spin_waves::structure_factor0(vec3 q, vector<double> ws, double delta)
{
  return structure_factor0(q, vec3(0, 0, 0), ws, delta);
}
