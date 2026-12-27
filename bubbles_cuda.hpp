#pragma once
#include <complex>
#include <memory>
#include <vector>

// No Eigen or CUDA headers cross this interface.
namespace bubbles {
enum class Channel { Normal, Anomalous, LL, PM, PP };
// With no harmonic pairing the surviving blocks depend on both H3 and T.
// At T=0 only the decay self-energy can survive. At T>0 scattering can
// generate anomalous and mixed responses even when the bare Y is zero.
enum class diagram_set { full, vacuum, decay, density, thermal };

// A packed table also contains the normal residue at -k. Under momentum
// reversal both the energy and the weight change sign. At zero frequency
// this leaves only the matrix transformations below.
struct residue_map {
  int channel;
  bool transpose = false, conjugate = false;
  residue_map(Channel ch, bool reverse) : channel(int(ch)) {
    if (!reverse) return;
    if (ch == Channel::Normal) channel = 5;
    else if (ch == Channel::LL || ch == Channel::Anomalous) transpose = true;
    else {
      channel = int(ch == Channel::PM ? Channel::PP : Channel::PM);
      conjugate = true;
    }
  }
  int index(int a, int b, int n) const {
    return channel*n*n + (transpose ? b*n+a : a*n+b);
  }
};

class Device {
  using Complex = std::complex<double>;
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  Device(int n, int nk, double spin, const double *energies, const Complex *x,
         const Complex *y, const Complex *j, double temperature = 0.,
         const double *occupation = nullptr, diagram_set diagrams = diagram_set::full);
  ~Device();
  bool contains(int k) const;
  int moment_bins() const;
  // Each entry contains q, p, -q, -p for an unordered pair with q+p=k.
  void select(int k, int mk, const std::vector<int> &pairs);
  // A full spectrum and its preceding on-shell shifts share the same poles.
  void prepare_sweep(size_t count, double delta);
  std::vector<Complex> sum(Channel channel, int k,
                           const std::vector<Complex> &ws);
};
} // namespace bubbles
