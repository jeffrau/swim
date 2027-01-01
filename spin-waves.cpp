#include "spin-waves.hpp"
#include "bubbles.hpp"
#include <swim/solver.hpp>
#include "thermal.hpp"
#include "solver_profile.hpp"
#include "two_magnon.hpp"
#include <cstdint>
#include <limits>

spin_waves::spin_waves() {}
spin_waves::spin_waves(double S, spin_model<mat3, vec3> model, vector<vec3> order)
    : S(S), model(model), order(order)
{
  swim::validate_single_ions(model);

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
#ifdef SWIM_STUDIO
  last_a = -1;
#endif
  ew_lambda = lambda;
  ew_cutoff = cutoff;

  ew = ewald(model, lambda, cutoff);
}

void spin_waves::enable_dipolar()
{
  ew_lambda = ewald_splitting(model.cell);
  ew_cutoff = 8;
  enable_dipolar(ew_lambda, ew_cutoff);
}

// Keep the supplied transverse axes for curvature calculations and checkpoint replay.
spin_waves::spin_waves(double S, spin_model<mat3, vec3> model,
                       vector<mat3> frames) : S(S), model(model)
{
  swim::validate_single_ions(model);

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

complex spin_waves::exchange_J(int mu, int nu, int is1, int is2, vec3 k)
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
  return ret;
}

complex spin_waves::J(int mu, int nu, int is1, int is2, vec3 k, vec3 approach)
{
  complex ret = exchange_J(mu,nu,is1,is2,k);
  if (ew_dipolar)
  {
#ifdef SWIM_STUDIO
    if (is1!=last_a || is2!=last_b || k!=last_k || approach!=last_limit) {
      last_d = ew.eval(is1,is2,k,approach);
      last_a=is1; last_b=is2; last_k=k; last_limit=approach;
    }
    const mat3c &d = last_d;
#else
    const mat3c d = ew.eval(is1, is2, k, approach);
#endif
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

// *not* only for LSWT
complex spin_waves::B(int is1, int is2, vec3 k, vec3 approach)
{
  return S * J(iP, iP, is1, is2, k, approach);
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

mat spin_waves::tG0(int ik, complex w)
{
  const mat Mk = tM[ik] + tdM[ik];
  return (-I * w * eta + Mk).inverse();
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

namespace {
// For a Hermitian static part the advanced propagator is exactly the
// adjoint. For a small skew term expand (A* + skew)^-1 about A* to avoid
// subtracting two independently rounded inverses on a sharp resonance.
// Keep the exact second solve for a genuinely asymmetric counterterm.
mat advanced_green(const mat &inverse, const mat &retarded, const mat &skew) {
  if (!skew.size() || skew.isZero(0.))
    return retarded.adjoint();
  if (skew.squaredNorm() * retarded.squaredNorm() <
      std::numeric_limits<double>::epsilon()) {
    mat g = retarded.adjoint();
    return g + (g * skew) * g;
  }
  return -(inverse.adjoint() + skew).inverse();
}
} // namespace

vector<mat> bubbles::Batch::green(int ik, const vector<double> &ws,
                                  double delta, vector<mat> *advanced,
                                  const vector<double> *widths) {
  const int ns = sw.ns;
  const int imk = sw.ineg(ik);
  const mat Mk = sw.tM[ik] + sw.tdM[ik];

  const int nw = ws.size();

  if (diagrams == diagram_set::longitudinal) {
    // H3 is absent or omitted. Keep both Nambu blocks, but the entire
    // self-energy is static. A converged quartic solve already includes it.
    mat h = Mk;
    if (!dressed) {
      prepare_static(ik);
      h.topLeftCorner(ns, ns) += base(ik, false);
      h.bottomRightCorner(ns, ns) += base(imk, false).transpose();
      h.topRightCorner(ns, ns) += base(ik, true);
      h.bottomLeftCorner(ns, ns) += base(ik, true).adjoint();
    }
    vector<mat> output(nw);
    if (advanced) advanced->resize(nw);
    mat skew;
    if (advanced && !dressed && h != h.adjoint()) skew = h - h.adjoint();
    const int threads = std::max(1, sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 && !omp_in_parallel())
    for (int i = 0; i < nw; ++i) {
      const complex z(ws[i], widths ? (*widths)[i] : delta);
      mat inverse = h;
      inverse.diagonal().head(ns).array() -= z;
      inverse.diagonal().tail(ns).array() += z;
      output[i] = -inverse.inverse();
      if (advanced)
        (*advanced)[i] = advanced_green(inverse, output[i], skew);
    }
    return output;
  }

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
  const bool check = sw.refine_green && mixed();
  vector<char> sensitive(check ? nw : 0);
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
    // ||G|| ||Sigma|| bounds relative amplification of self-energy
    // roundoff. Revisit frequencies at risk of losing 11 bits or more.
    constexpr double amplification = 1 << 11;
    if (check)
      sensitive[iw] = Sigma.norm() * output[iw].norm() > amplification;
    if (advanced)
      (*advanced)[iw] = advanced_green(Gi, output[iw], skew);
  }

  if (!check) return output;
  vector<int> indices;
  for (int j = 0; j < nw; ++j)
    if (sensitive[j])
      indices.push_back(j);
  if (!indices.empty())
    refine(ik, zR, indices, output, advanced);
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

// Evaluate cell translations modulo the exact periods. Integer arithmetic
// gives opposite grid points conjugate phases even on a skew lattice.
complex spin_waves::grid_phase(int k, int n, int l1, int l2, int l3,
                   const std::array<int, 3> &shift) {
  using wide = std::int64_t;
  const int j = k / l3;
  auto term = [n](int q, int l, int x) -> wide {
    return ((wide(q) * x) % l) * (n / l);
  };
  wide m = (term(j / l2, l1, shift[0]) + term(j % l2, l2, shift[1]) +
            term(k % l3, l3, shift[2])) %
           n;
  if (2 * m > n)
    m -= n;
  if (2 * m < -wide(n))
    m += n;
  if (!m)
    return 1.;
  if (2 * std::abs(m) == n)
    return -1.;
  if (4 * std::abs(m) == n)
    return m > 0 ? I : -I;
  const double theta = 2 * pi * double(m) / n;
  return complex(cos(theta), sin(theta));
}

void spin_waves::tabulate_Js() {
  // Legacy models may contain fractional shifts. Keep the Cartesian
  // Fourier sum for those, and the direction-dependent Ewald path.
  vector<std::array<int, 3>> shifts;
  if (!ew_dipolar) {
    shifts.reserve(nt);
    for (const auto &bond : model.exchanges) {
      if (!bond.index.allFinite() ||
          !(bond.index.array() == bond.index.array().round()).all()) {
        shifts.clear();
        break;
      }
      shifts.push_back({int(std::fmod(bond.index.x(), l1)),
                        int(std::fmod(bond.index.y(), l2)),
                        int(std::fmod(bond.index.z(), l3))});
    }
  }
  tJ_ZZ.resize(nk);
  tJ_PZ.resize(nk);
  tJ_PM.resize(nk);
  tJ_PP.resize(nk);

  const int threads=std::max(1,num_threads);
#ifndef SWIM_STUDIO
  const auto table=ew_dipolar ? ew.grid_table(tK,threads) : nullptr;
#endif
#pragma omp parallel for num_threads(threads) if(threads>1 && !omp_in_parallel())
  for (int ik = 0; ik < nk; ik++)
  {
#ifdef SWIM_STUDIO
    if (ewald_progress && ik % std::max(1,nk/100)==0) ewald_progress(ik,nk);
#endif
    const vec3 k = tK[ik];

    tJ_ZZ[ik] = mat::Zero(ns, ns);
    tJ_PZ[ik] = mat::Zero(ns, ns);
    tJ_PM[ik] = mat::Zero(ns, ns);
    tJ_PP[ik] = mat::Zero(ns, ns);

    if (ew_dipolar) {
      vector<double> scratch;
      const double *row;
#ifndef SWIM_STUDIO
      if (table) row=table->data()+size_t(ik)*ew.width();
      else
#endif
      {
        scratch.resize(ew.width());
#ifdef SWIM_STUDIO
        if (ewald_row) ewald_row(ik,scratch.data(),scratch.size());
        else
#endif
          ew.row(k,scratch.data());
        row=scratch.data();
      }
      for (int a=0; a<ns; ++a) for (int b=0; b<ns; ++b) {
        const mat3c d=ew.project(row,a,b);
        auto component=[&](int mu,int nu) {
          return exchange_J(mu,nu,a,b,k) + es[mu][a].conjugate().dot(d * es[nu][b]);
        };
        tJ_ZZ[ik](a,b)=component(iZ,iZ);
        tJ_PZ[ik](a,b)=component(iP,iZ);
        tJ_PM[ik](a,b)=component(iP,iM);
        tJ_PP[ik](a,b)=component(iP,iP);
      }
      continue;
    }
    if (!shifts.empty()) {
      for (int i = 0; i < nt; ++i) {
        const auto &e = local_exchanges[i];
        const int a = e.site1, b = e.site2;
        const complex s = grid_phase(ik, nk, l1, l2, l3, shifts[i]);
        tJ_ZZ[ik](a, b) += s * e.t(iZ, iZ);
        tJ_PZ[ik](a, b) += s * e.t(iP, iZ);
        tJ_PM[ik](a, b) += s * e.t(iP, iM);
        tJ_PP[ik](a, b) += s * e.t(iP, iP);
      }
      continue;
    }
    for (int alpha = 0; alpha < ns; alpha++) {
      for (int beta = 0; beta < ns; beta++)
      {
        tJ_ZZ[ik](alpha, beta) = J(iZ, iZ, alpha, beta, k);
        tJ_PZ[ik](alpha, beta) = J(iP, iZ, alpha, beta, k);
        tJ_PM[ik](alpha, beta) = J(iP, iM, alpha, beta, k);
        tJ_PP[ik](alpha, beta) = J(iP, iP, alpha, beta, k);
      }
    }
  }

#ifdef SWIM_STUDIO
  if (ewald_progress) ewald_progress(nk,nk);
#endif
  // The first row is still the static origin. tabulate_zone_center
  // installs the macroscopic fluctuation limit only after this copy.
  if (ew_dipolar) {
    tJ_ZZ_true_0=tJ_ZZ[0];
    tJ_PZ_true_0=tJ_PZ[0];
    tJ_PM_true_0=tJ_PM[0];
    tJ_PP_true_0=tJ_PP[0];
    return;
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
  if (ik == 0 && directional_dipoles())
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

void spin_waves::tabulate_ham0()
{
  tabulate_ham0(vec3(0, 0, 0));
}

namespace {
// A single solve supplies k and -k. The lower grid index is always the
// representative, preserving the original eigenvector gauge at both points.
template <class values_type, class vectors_type>
void store_pair(spin_waves &sw, int k, const mat &M, const values_type &values,
                const vectors_type &vectors)
{
  const int mk = sw.ineg(k), n = sw.ns;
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
    const auto scale = std::sqrt(std::abs(values[pos]));
    sw.tX[k].row(i) = (scale * vectors.col(pos).head(n).transpose()).template cast<complex>();
    sw.tY[k].row(i) = (scale * vectors.col(pos).tail(n).transpose()).template cast<complex>();
    if (mk != k)
    {
      sw.tE[mk][i] = -values[neg];
      const auto other = std::sqrt(std::abs(values[neg]));
      sw.tX[mk].row(i) = (other * vectors.col(neg).tail(n).adjoint()).template cast<complex>();
      sw.tY[mk].row(i) = (other * vectors.col(neg).head(n).adjoint()).template cast<complex>();
    }
    // At a time-reversal invariant momentum the positive branch fixes
    // the gauge. Never overwrite it with the negative branch.
#ifndef NDEBUG
    const vec v = (scale * vectors.col(pos)).template cast<complex>();
    const vec u = (std::sqrt(std::abs(values[neg])) * vectors.col(neg)).template cast<complex>();
    assert(sw.tE[k][i] >= 0.0 && sw.tE[mk][i] >= 0.0);
    assert(fabs(sw.tE[mk][i] + values[neg]) < tol);
    assert((sw.eta * M * v - sw.tE[k][i] * v).norm() < tol * v.norm());
    assert((sw.eta * M * u + sw.tE[mk][i] * u).norm() < tol * u.norm());
    assert(abs(v.dot(sw.eta * u)) < tol * v.norm() * u.norm());
    assert(abs(u.dot(sw.eta * u) + 1.0) < tol * pow(u.norm(), 2));
    assert(abs(v.dot(sw.eta * v) - 1.0) < tol * pow(v.norm(), 2));
#endif
  }
  // Exact conjugate partners admit the same gauge. Use it to eliminate
  // spurious odd contributions when summing over a reciprocal pair.
  if (mk != k && (sw.tM[mk] + sw.tdM[mk]) == M.conjugate()) {
    sw.tE[mk] = sw.tE[k];
    sw.tX[mk] = sw.tX[k].conjugate();
    sw.tY[mk] = sw.tY[k].conjugate();
  }
}

using scalar = std::complex<long double>;
using wide = Eigen::Matrix<scalar, Eigen::Dynamic, Eigen::Dynamic>;

// The uniform mode sets the susceptibility of the one-point source.
// A wide factorization alone cannot recover a stiffness already lost
// when summing rotated bonds. Rebuild the bare uniform matrix from the
// microscopic exchanges in the same spherical frame as the solver.
// Respect custom gauges, dipolar terms and externally modified matrices.
wide uniform_matrix(spin_waves &sw) {
  const int n = sw.ns;
  auto original = [&]() -> wide { return sw.tM[0].cast<scalar>(); };
  if (sw.ew_dipolar || sw.tM[0] != sw.M(0))
    return original();
  using axis = Eigen::Matrix<long double, 3, 1>;
  using frame = Eigen::Matrix<scalar, 3, 3>;
  vector<frame> axes(n);
  wide h = wide::Zero(2 * n, 2 * n);
  for (int i = 0; i < n; ++i) {
    const mat3 r = rot_to_z_axis(sw.order[i].normalized());
    const vec3c plus =
        (r.row(0).transpose() + I * r.row(1).transpose()) / sqrt(2.);
    if (sw.ep[i] != plus || sw.ez[i] != r.row(2).transpose())
      return original();
    const axis z = sw.order[i].cast<long double>().normalized();
    const auto radius = std::hypot(z.x(), z.y());
    const axis y =
        radius == 0 ? axis(0, 1, 0) : axis(-z.y() / radius, z.x() / radius, 0);
    axes[i].col(iZ) = z.cast<scalar>();
    axes[i].col(iP) =
        (y.cross(z).cast<scalar>() + scalar(0, 1) * y.cast<scalar>()) /
        std::sqrt(2.L);
    axes[i].col(iM) = axes[i].col(iP).conjugate();
    h(i, i) = sw.local_fields[i][iZ];
  }
  for (int l = 0; l < sw.nt; ++l) {
    const auto &b = sw.model.exchanges[l];
    const int i = b.site1, j = b.site2;
    const frame t = axes[i].transpose() * b.t.cast<scalar>() * axes[j];
    h(i, i) -= t(iZ, iZ);
    h(i, j) += t(iP, iM);
    if (sw.local_exchanges[l].t(iP, iP) != complex{})
      h(i, n + j) += t(iP, iP);
  }
  h.bottomRightCorner(n, n) = h.topLeftCorner(n, n).transpose();
  h.bottomLeftCorner(n, n) = h.topRightCorner(n, n).adjoint();
  h *= static_cast<long double>(sw.S);
  // Legacy callers can also supply their own Fourier tables.
  if (!h.cast<complex>().isApprox(sw.tM[0],
                                  64 * std::numeric_limits<double>::epsilon()))
    return original();
  return h;
}

void solve_pair(spin_waves &sw, int k,
                Eigen::GeneralizedSelfAdjointEigenSolver<mat> &solver) {
  const mat M = sw.tM[k] + sw.tdM[k];
  solver.compute(sw.eta, M, Eigen::ABx_lx | Eigen::ComputeEigenvectors);
  // A small energy on the scale of a matrix element signals possible
  // cancellation between the normal and anomalous blocks. At a decade of
  // separation a squared mode energy can already lose two decimal digits.
  // Recompute only these pairs, normalizing before rounding to FP64.
  if constexpr (std::numeric_limits<long double>::digits >
                std::numeric_limits<double>::digits) {
    if (solver.eigenvalues().cwiseAbs().minCoeff() <
        .1 * M.cwiseAbs().maxCoeff()) {
      Eigen::GeneralizedSelfAdjointEigenSolver<wide> precise;
      wide input = k == 0 ? uniform_matrix(sw) : sw.tM[k].cast<scalar>();
      input += sw.tdM[k].cast<scalar>();
      // A barely positive FP64 input can be singular on reassembly.
      // Never pass a non-positive metric to the generalized solver.
      if (k == 0 && Eigen::LLT<wide>(input).info() != Eigen::Success)
        input = M.cast<scalar>();
      precise.compute(sw.eta.cast<scalar>(), input,
                      Eigen::ABx_lx | Eigen::ComputeEigenvectors);
      if (precise.info() == Eigen::Success) {
        store_pair(sw, k, M, precise.eigenvalues(), precise.eigenvectors());
        return;
      }
    }
  }
  store_pair(sw, k, M, solver.eigenvalues(), solver.eigenvectors());
}
} // namespace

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

pair<double, double> spin_waves::two_magnon_edges(int ik)
{
  const auto stats = bubbles::two_magnon_stats<true, false>(*this, ik, {});
  return {stats.minimum, stats.maximum};
}

vector<double> spin_waves::two_magnon_dos(int ik, vector<double> ws)
{
  return bubbles::two_magnon_stats<false, true>(*this, ik, ws).dos;
}

vector<complex> bubbles::Batch::shifts(int ik, double delta)
{
  const int ns = sw.ns, imk = sw.ineg(ik);
  if (diagrams == diagram_set::vacuum && !ion.normal.size()) return vector<complex>(ns);
  vector<double> ws(ns);
  vector<vec> Vs(ns);

  for (int is = 0; is < ns; is++)
  {
    ws[is] = sw.tE[ik][is];

    Vs[is] = vec::Zero(2 * ns);

    for (int isp = 0; isp < ns; isp++)
    {
      Vs[is][isp] = sw.tX[ik](is, isp);
      Vs[is][isp + ns] = sw.tY[ik](is, isp);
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

bubbles::Parts bubbles::Batch::parts(int k, const vector<double> &ws,
                                     double delta, bool spectral) {
  if (sw.mori) return mori_parts(k, ws, delta, spectral, true);
  if (spectral && !ws.empty()) {
    if (temperature > 0.) return thermal_parts(k, ws, delta);
    if (sw.observation_window && diagrams != diagram_set::vacuum)
      return window_parts(k, ws, delta);
  }
  return assemble(k, ws, delta, spectral);
}

bubbles::Parts bubbles::Batch::integrated(int k, const swim::energy_selection &cut,
                                          double delta) {
  if (mixed() || temperature != 0. || sw.observation_window)
    throw std::logic_error("This response requires integration after spectral assembly.");
  return assemble(k, cut.frequencies(), delta, true, nullptr, &cut);
}

bubbles::Parts bubbles::Batch::assemble(int k, const vector<double> &ws,
                                        double delta, bool spectral,
                                        const vector<double> *widths,
                                        const swim::energy_selection *cut, bool moments) {
  const int n = sw.ns, nw = cut ? cut->bands() : int(ws.size());
  solver_profile::Timer profile;
  // In a number-conserving vacuum with no cubic interaction the upper
  // block contains exactly the creation poles. No contour integral is needed.
  const bool creation_only = spectral && sw.observation_window && diagrams == diagram_set::vacuum;
  auto resp = response(k, ws, delta, widths);
  profile.split("response.mixed_ll");
  vector<mat> advanced;
  auto gr = green(k, ws, delta, spectral ? &advanced : nullptr, widths);
  profile.split("response.green");
  if (cut) {
    // The inverse must be evaluated at every energy. The spin rotations
    // and operator corrections are linear and independent of energy.
    for (size_t i = 0; i < ws.size(); ++i) {
      if (ws[i] < 0.) {
        gr[i].setZero();
        resp.ll[i].setZero();
      } else {
        gr[i] -= advanced[i];
        resp.ll[i] -= resp.ll[i].adjoint().eval();
      }
    }
    gr = cut->integrate(gr);
    resp.ll = cut->integrate(resp.ll);
  }
  vector<mat> tt(nw), ll(nw), tl(nw);
  // Rotate the three local axes once per site. As in the original output,
  // the basis-position phases are applied downstream by the file reader.
  vector<vec3c> p(n), m(n), z(n);
  for (int a = 0; a < n; ++a) {
    const mat3 frame = moments ? sw.model.cell.frames[a] : mat3::Identity();
    p[a] = frame * sw.ep[a];
    m[a] = frame * sw.em[a];
    z[a] = frame * sw.ez[a];
    if (sw.vertex_product) {
      // Apply the local Hermitian spin-operator correction on both legs.
      // F below already contains sqrt(S) times the longitudinal vertex.
      const double r = 1. - density[a] / (2. * sw.S);
      const complex t = -pair[a] / (4. * sw.S);
      const vec3c minus = r * m[a] + conj(t) * p[a];
      p[a] = r * p[a] + t * m[a];
      m[a] = minus;
    }
  }
  const int threads = std::max(1, sw.num_threads);
#pragma omp parallel for num_threads(threads) if (threads > 1 &&               \
                                                      !omp_in_parallel())
  for (int i = 0; i < nw; ++i) {
    tt[i] = mat::Zero(3 * n, 3 * n);
    ll[i] = mat::Zero(3 * n, 3 * n);
    tl[i] = mat::Zero(3 * n, 3 * n);
    if (!cut && spectral && !creation_only && ws[i] < 0.)
      continue;
    // F stacks the PP and PM mixed vertices. Include the site-diagonal
    // tadpoles before multiplying so the internal site sum is done once,
    // independently of the nine choices of laboratory axes.
    mat gf, fg, feedback;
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
      // The left vertex at z is F(z*)^dagger. Form the entire ordered
      // product before taking the spectral difference, including at T=0.
      if (sw.vertex_product)
        feedback.noalias() = fa.adjoint() * gf;
      if (spectral) {
        if (sw.vertex_product) {
          const mat ga = advanced[i] * fa;
          feedback.noalias() -= fr.adjoint() * ga;
          gf -= ga;
        } else {
          gf.noalias() -= advanced[i] * fa;
        }
        fg.noalias() -= fr.adjoint() * advanced[i];
      }
    }
    mat g = gr[i], d = resp.ll[i];
    if (spectral && !cut) {
      g -= advanced[i];
      if (creation_only) g.bottomRightCorner(n,n).setZero();
      // The density residue is D D^dagger at each real pole.
      d -= resp.ll[i].adjoint();
    }
    if (sw.vertex_product && mixed()) d += feedback / sw.S;
    const double scale = spectral ? -1. / (2. * pi) : 1.;
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        const complex gmp = g(a, b), gmm = g(a, b + n), gpp = g(a + n, b),
                      gpm = g(a + n, b + n);
        // In product mode p,m already include the density and pair terms.
        const double s = sw.vertex_product ? sw.S : sw.S - 0.5 * (density[a] + density[b]);
        const complex da = sw.vertex_product ? 0. : pair[a], db = sw.vertex_product ? 0. : pair[b];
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

vector<mat> spin_waves::spin_spin0(vec3 q, vec3 approach, vector<complex> ws, bool moments)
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

          const mat3 gf = moments ? model.cell.frames[alpha] : mat3::Identity();
          const mat3 gfp = moments ? model.cell.frames[alphap] : mat3::Identity();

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

// The Hermitian H and eta H have the same kernel. A near-zero
// frequency is only a screen. Confirm with H before rejecting a mode.
double spin_waves::stiffness_tolerance(const mat &h) const {
  return 64 * ns * std::numeric_limits<double>::epsilon() *
         std::max(stiffness_scale, h.cwiseAbs().rowwise().sum().maxCoeff());
}

bool spin_waves::soft_pair(const mat &h, double energy) const {
  if (energy <= soft_energy) return true;
  if (!ew_dipolar && stiffness_scale > 0.) return false;
  return energy <= std::sqrt(64 * ns * std::numeric_limits<double>::epsilon()) *
                   h.cwiseAbs().rowwise().sum().maxCoeff();
}

spin_waves::kernel spin_waves::check_kernel(const mat &h, double tolerance) const {
  Eigen::SelfAdjointEigenSolver<mat> eig(h);
  if (eig.info() != Eigen::Success)
    throw std::runtime_error("Cannot resolve harmonic stiffness.");
  const int count = (eig.eigenvalues().array().abs() <= tolerance).count();
  const bool negative = eig.eigenvalues()[0] < -tolerance;
  if (!count || negative) return {count, 0, negative};
  const auto z = eig.eigenvectors().leftCols(count);
  const mat gram = z.adjoint() * eta * z;
  eig.compute(gram, Eigen::EigenvaluesOnly);
  if (eig.info() != Eigen::Success)
    throw std::runtime_error("Cannot resolve zero-mode metric.");
  const double tol = std::sqrt(64 * ns * std::numeric_limits<double>::epsilon());
  return {count, int((eig.eigenvalues().array().abs() <= tol).count()), false};
}

pair<vector<double>, vector<mat>> spin_waves::linear_spectrum(
    vec3 q, vec3 approach, const vector<double> &ws, double delta, double temperature,
    bool retarded, bool moments)
{
  if (!(temperature >= 0. && std::isfinite(temperature) && delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("Check temperature and linewidth.");
  const mat h = M(q, approach);
  if (!h.allFinite() || !h.isApprox(h.adjoint(), 1e-10))
    throw std::domain_error("The harmonic Hamiltonian must be finite and Hermitian.");
  vector<double> energies(ns);
  bool singular = h.llt().info() != Eigen::Success;
  if (!singular) {
    eigensolver.compute(eta, h, Eigen::ABx_lx | (ws.empty() ? Eigen::EigenvaluesOnly
                                                           : Eigen::ComputeEigenvectors));
    if (eigensolver.info() != Eigen::Success)
      throw std::runtime_error("Could not determine the spin-wave modes.");
    const auto &e = eigensolver.eigenvalues();
    if (soft_pair(h, std::min(-e[ns-1], e[ns]))) {
      const auto z = check_kernel(h, stiffness_tolerance(h));
      singular = z.negative || z.singular || (temperature > 0. && z.nullity);
    }
  }
  if (singular) {
    // Keep the finite-width T=0 resolvent at an exact zero. No normalized
    // oscillator or thermal population is constructed there.
    h_eigensolver.compute(h);
    const double roundoff = stiffness_tolerance(h);
    if (h_eigensolver.info() != Eigen::Success || h_eigensolver.eigenvalues()[0] < -roundoff)
      throw std::domain_error("Unstable harmonic Hamiltonian. Check order and pinning.");
    if (temperature > 0.)
      throw std::domain_error("Unregulated zero mode. Thermal spectra require a positive definite Hamiltonian. Check pinning.");
    if (!retarded && observation_window && !ws.empty())
      throw std::domain_error("Window spectra need positive mode energies. Check order and pinning.");
    // At a Goldstone point the mode normalization can be singular. Obtain
    // the energies from sqrt(h) eta sqrt(h), then use the broadened resolvent.
    const mat root = h_eigensolver.eigenvectors() *
                     h_eigensolver.eigenvalues().unaryExpr([&](double x) {
                       return x > roundoff ? std::sqrt(x) : 0.;
                     }).asDiagonal();
    h_eigensolver.compute(root.adjoint() * eta * root, Eigen::EigenvaluesOnly);
    if (h_eigensolver.info() != Eigen::Success)
      throw std::runtime_error("Could not determine the spin-wave modes.");
    for (int i = 0; i < ns; ++i)
      energies[i] = std::max(0., h_eigensolver.eigenvalues()[ns+i]);
    if (retarded) {
      vector<complex> z;
      for (double w : ws) z.emplace_back(delta, -w);
      return {std::move(energies), spin_spin0(q, approach, std::move(z), moments)};
    }
    return {std::move(energies), structure_factor0(q, approach, ws, delta, 0.)};
  }
  // Both signs come from the same Nambu problem, including nonreciprocal bands.
  vector<mat> output(ws.size(), mat::Zero(3*ns, 3*ns));
  for (int i = 0; i < 2*ns; ++i) {
    const double e = eigensolver.eigenvalues()[i];
    if (!(std::isfinite(e) && (i < ns ? e < 0. : e > 0.)))
      throw std::domain_error("Invalid harmonic mode. Check order and pinning.");
    if (i >= ns) energies[i-ns] = e;
    if (ws.empty() || (!retarded && observation_window && temperature == 0. && e < 0.)) continue;
    const auto leg = eigensolver.eigenvectors().col(i);
    vec moment(3*ns);
    for (int a = 0; a < ns; ++a) {
      const mat3 frame = moments ? model.cell.frames[a] : mat3::Identity();
      moment.segment<3>(3*a) = frame * (em[a]*leg[a] + ep[a]*leg[a+ns]);
    }
    if (retarded) {
      // The eigenvectors are H-normalized. The signed e supplies both
      // their bosonic normalization and the sign of the commutator.
      const mat pole = (S * e) * (moment * moment.adjoint());
      for (size_t j = 0; j < ws.size(); ++j)
        output[j] += pole / complex(e - ws[j], -delta);
      continue;
    }
    // At T=0 the original structure_factor0 takes the signed spectral
    // difference before cutting off negative frequencies. At T>0 the Bose
    // factors instead act on the two poles before broadening.
    double weight = e;
    if (classical) weight = temperature;
    else if (temperature > 0.)
      weight = std::abs(e) * (bubbles::population(std::abs(e), temperature, false) + (e > 0.));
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
