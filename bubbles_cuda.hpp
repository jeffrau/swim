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
// longitudinal keeps harmonic pairing and all signed LL poles. Unlike
// density it needs the hole amplitudes, including at zero temperature.
enum class diagram_set { full, vacuum, decay, density, thermal, longitudinal };

inline bool ll_only(diagram_set set) {
  return set == diagram_set::density || set == diagram_set::longitudinal;
}

// Double-complex circular convolution on the native momentum grid. Each
// backend keeps the transformed exchange for the lifetime of the iteration.
class quartic_fft {
  struct implementation;
  std::unique_ptr<implementation> data;

public:
  quartic_fft(int l1, int l2, int l3, size_t pairs, int threads);
  ~quartic_fft();
  void prepare(size_t pair, const std::complex<double> *exchange);
  void convolve(size_t pair, std::complex<double> *field);
};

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
         const double *occupation = nullptr, diagram_set diagrams = diagram_set::full,
         bool classical = false);
  ~Device();
  bool contains(int k) const;
  bool prepare_cut(int k, const std::vector<double> &ws, double delta);
  int moment_bins() const;
  // Each entry contains q, p, -q, -p for an unordered pair with q+p=k.
  void select(int k, int mk, const std::vector<int> &pairs);
  // A full spectrum and its preceding on-shell shifts share the same poles.
  void prepare_sweep(size_t count, double delta);
  std::vector<Complex> sum(Channel channel, int k,
                           const std::vector<Complex> &ws);
};
} // namespace bubbles
