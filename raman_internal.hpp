#pragma once
#include <swim/solver.hpp>
#include "spin-waves.hpp"
#include "raman_lines.hpp"
#include "thermal.hpp"
#include <limits>

namespace swim::raman_detail {
using real_weights = Eigen::Matrix<double,6,1>;

template<class T>
vector<T> combine(const vector<T> &one, const vector<T> &pair, const vector<T> &thermal) {
  vector<T> result(one.size());
  for (size_t i=0; i<one.size(); ++i) result[i] = one[i] + pair[i] + thermal[i];
  return result;
}

inline packed pack(const optical_matrix &matrix) {
  packed result;
  int j = 6;
  for (int a=0; a<6; ++a) {
    result.v[a] = matrix(a,a).real();
    for (int b=a+1; b<6; ++b) {
      result.v[j++] = matrix(a,b).real();
      result.v[j++] = matrix(a,b).imag();
    }
  }
  return result;
}

inline void add(optical_matrix &target, const packed &source) {
  int j = 6;
  for (int a=0; a<6; ++a) {
    target(a,a) += source.v[a];
    for (int b=a+1; b<6; ++b) {
      target(a,b) += complex(source.v[j],source.v[j+1]);
      target(b,a) = conj(target(a,b));
      j += 2;
    }
  }
}

// Accumulate the moments of the original lines separately from the
// Lorentzian bin averages. Bounded chunks keep storage independent of N.
template<class Data>
struct lines {
  Data &data;
  vector<optical_matrix> &density;
  double delta;
  int threads;
  vector<line> pending;

  lines(Data &data, vector<optical_matrix> &density, double delta, int threads)
      : data(data), density(density), delta(delta), threads(threads) {
    density.assign(data.energy.size(),optical_matrix::Zero());
  }

  void flush() {
    if (pending.empty()) return;
    const int bins = int(density.size());
    vector<packed> chunk(bins);
#ifdef SW_CUDA
    broaden_cuda(pending.data(), int(pending.size()), data.edges.data(), bins, delta, chunk.data());
#else
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int b=0; b<bins; ++b) {
      packed sum = {};
      for (const auto &p : pending) {
        const double a = profile(data.edges[b],data.edges[b+1],p.energy,delta);
        for (int i=0; i<36; ++i) sum.v[i] += a*p.area.v[i];
      }
      chunk[b] = sum;
    }
#endif
    for (int b=0; b<bins; ++b) add(density[b],chunk[b]);
    pending.clear();
  }

  void broaden(double energy, const optical_matrix &area) {
    pending.push_back({energy,pack(area)});
    if (pending.size() == 8192) flush();
  }

  void deposit(double energy, const optical_vector &amplitude, double weight) {
    if (!weight || amplitude.isZero(0.)) return;
    const optical_matrix area = weight * (amplitude.conjugate()*amplitude.transpose());
    data.zeroth_moment += area;
    if (!energy) {
      data.zero_energy_weight += area;
      return;
    }
    data.first_moment += energy * area;
    broaden(energy,area);
  }
};

struct bond_vertex {
  int index;
  real_weights weights;
  std::array<int,3> shift;
  bool periodic;
};

// Build the optical moments from the original displacements before grid
// reduction. local_exchanges contains Cartesian translations, not indices.
struct probe {
  vector<bond_vertex> bonds;
  mat torque;
  matd diagonal;
  optical_vector constant = optical_vector::Zero();

  explicit probe(const spin_waves &sw)
      : torque(mat::Zero(2*sw.ns,6)), diagonal(matd::Zero(sw.ns,6)) {
    const int periods[] = {sw.l1,sw.l2,sw.l3};
    for (int t=0; t<sw.nt; ++t) {
      const auto &b = sw.model.exchanges[t];
      if (is_single_ion(b)) continue;
      const auto &local = sw.local_exchanges[t];
      const auto &r = sw.model.cell.sites;
      vec3 d = r[b.site2]-r[b.site1]+local.index;
      const double length = d.stableNorm();
      if (!(length > 0. && std::isfinite(length)))
        throw std::invalid_argument("Raman requires a nonzero displacement for bond "
            +to_string(t)+" ("+to_string(b.site1)+" -> "+to_string(b.site2)
            +", shift ["+to_string(b.index[0])+", "+to_string(b.index[1])+", "
            +to_string(b.index[2])+"]).");
      d /= length;
      bond_vertex v{t,{}, {}, (b.index.array()==b.index.array().round()).all()};
      v.weights << d.x()*d.x(),d.y()*d.y(),d.z()*d.z(),d.x()*d.y(),d.x()*d.z(),d.y()*d.z();
      for (int a=0; a<3; ++a) v.shift[a] = int(std::fmod(b.index[a],periods[a]));
      bonds.push_back(v);

      // Both directions are present. Each outgoing bond supplies one
      // derivative at its first site. Only the classical constant needs 1/2.
      const double zz = local.t(iZ,iZ).real();
      constant += (.5*sw.S*sw.S*zz)*v.weights;
      diagonal.row(b.site1) -= sw.S*zz*v.weights.transpose();
      torque.row(b.site1) += sw.S*std::sqrt(sw.S)*local.t(iP,iZ)*v.weights.transpose();
    }
    torque.bottomRows(sw.ns) = torque.topRows(sw.ns).conjugate();
  }

  // V=(X,Y) columns for positive modes at k and negative modes at -k.
  // The upper rows of V^dagger M_R V give the transfer and pair vertices.
  void transform(spin_waves &sw, int k, int mk, std::array<mat,6> &blocks,
                 optical_vector &normal_trace) const {
    const int n = sw.ns;
    mat v(2*n,2*n);
    v << sw.tX[k].transpose(),sw.tY[mk].adjoint(),
         sw.tY[k].transpose(),sw.tX[mk].adjoint();
    for (int a=0; a<6; ++a) {
      auto &h = blocks[a];
      h.setZero(2*n,2*n);
      h.diagonal().head(n) = diagonal.col(a);
      h.diagonal().tail(n) = diagonal.col(a);
    }
    for (const auto &b : bonds) {
      const auto &ex = sw.local_exchanges[b.index];
      const complex phase = b.periodic ?
          spin_waves::grid_phase(k,sw.nk,sw.l1,sw.l2,sw.l3,b.shift) :
          std::polar(1.,sw.tK[k].dot(ex.index));
      for (int a=0; a<6; ++a) {
        if (b.weights[a]==0.) continue;
        const complex f = sw.S*b.weights[a]*phase;
        auto &h = blocks[a];
        const int i=ex.site1, j=ex.site2;
        h(i,j) += f*ex.t(iP,iM);
        h(i,n+j) += f*ex.t(iP,iP);
        h(n+j,i) += conj(f*ex.t(iP,iP));
        h(n+j,n+i) += conj(f)*ex.t(iP,iM);
      }
    }
    for (int a=0; a<6; ++a) {
      auto &h = blocks[a];
      normal_trace[a] = h.topLeftCorner(n,n).trace();
      h = (v.leftCols(n).adjoint()*h*v).eval();
    }
  }
};

inline optical_vector coefficients(const vec3c &incoming, const vec3c &outgoing) {
  auto normalized = [](const vec3c &v) -> vec3c {
    const double scale = std::max(v.real().cwiseAbs().maxCoeff(),v.imag().cwiseAbs().maxCoeff());
    if (!v.allFinite() || !(scale>0.))
      throw std::invalid_argument("Use nonzero finite Raman polarizations.");
    const vec3c scaled = v/scale;
    return scaled.normalized();
  };
  const vec3c a = normalized(incoming), b = normalized(outgoing).conjugate();
  optical_vector c;
  c << a[0]*b[0],a[1]*b[1],a[2]*b[2],a[0]*b[1]+a[1]*b[0],
       a[0]*b[2]+a[2]*b[0],a[1]*b[2]+a[2]*b[1];
  return c;
}

template<class Data>
Data energy_grid(double lo, double hi, int bins, double delta) {
  if (!(bins>0 && lo<hi && std::isfinite(hi-lo) && delta>0. && std::isfinite(delta)))
    throw std::invalid_argument("Check Raman energy range, bins and delta.");
  Data r;
  r.energy.resize(bins);
  r.edges.resize(size_t(bins)+1);
  r.edges[0] = lo;
  const double width = (hi-lo)/bins;
  for (int i=0; i<bins; ++i) {
    r.edges[i+1] = i+1==bins ? hi : lo+(i+1)*width;
    if (!(r.edges[i]<r.edges[i+1])) throw std::invalid_argument("Raman bins below energy precision.");
    r.energy[i] = r.edges[i]+.5*(r.edges[i+1]-r.edges[i]);
  }

  return r;
}

} // namespace swim::raman_detail
