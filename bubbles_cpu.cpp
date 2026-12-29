#include "bubbles_cpu.hpp"
#include "thermal.hpp"
#include "solver_profile.hpp"
#include <array>
#include <unsupported/Eigen/FFT>
#include <cstring>
#ifdef __linux__
#include <unistd.h>
#endif
#include <limits>

#if (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#define SW_X86_SIMD
#endif

namespace bubbles {
namespace {
// Eigen supplies the double-complex mixed-radix FFT. For lengths containing
// other prime factors use Bluestein's convolution, so even a prime-length
// axis needs only O(L log L) work. No padding of the physical grid occurs.
struct fft_axis {
  int length, stride;
  vector<complex> chirp, kernel;

  fft_axis(int n, int stride) : length(n), stride(stride) {
    int rest = n;
    for (int radix : {2,3,5}) while (rest % radix == 0) rest /= radix;
    if (rest == 1) return;
    int padded = 1;
    while (padded < 2LL*n-1) {
      if (padded > std::numeric_limits<int>::max()/2)
        throw std::length_error("FFT axis exceeds the supported index range.");
      padded *= 2;
    }
    chirp.resize(n);
    vector<complex> tmp(padded);
    for (int j = 0; j < n; ++j) {
      chirp[j] = std::polar(1., -pi * ((1LL*j*j) % (2LL*n)) / n);
      tmp[j] = conj(chirp[j]);
      if (j) tmp[padded-j] = tmp[j];
    }
    Eigen::FFT<double> fft;
    fft.fwd(kernel,tmp);
  }
};

struct fft_worker {
  Eigen::FFT<double> fft;
  vector<complex> input, output;

  void transform(const fft_axis &axis, complex *line, bool inverse) {
    const int n = axis.length, step = axis.stride;
    if (axis.chirp.empty()) {
      for (int j = 0; j < n; ++j) input[j] = line[j*step];
      if (inverse) fft.inv(output.data(),input.data(),n);
      else fft.fwd(output.data(),input.data(),n);
      for (int j = 0; j < n; ++j) line[j*step] = output[j];
      return;
    }
    const int padded = int(axis.kernel.size());
    for (int j = 0; j < n; ++j)
      input[j] = axis.chirp[j] * (inverse ? conj(line[j*step]) : line[j*step]);
    std::fill(input.begin()+n,input.begin()+padded,complex{});
    fft.fwd(output.data(),input.data(),padded);
    for (int j = 0; j < padded; ++j) output[j] *= axis.kernel[j];
    fft.inv(input.data(),output.data(),padded);
    for (int j = 0; j < n; ++j) {
      const complex v = input[j] * axis.chirp[j];
      line[j*step] = inverse ? conj(v)/double(n) : v;
    }
  }
};
} // namespace

struct quartic_fft::implementation {
  const int nk, threads;
  std::array<fft_axis,3> axes;
  vector<fft_worker> workers;
  vector<complex> kernels;

  implementation(int a, int b, int c, size_t pairs, int threads)
      : nk(a*b*c), threads(threads), axes{fft_axis(c,1),fft_axis(b,c),fft_axis(a,b*c)},
        workers(threads), kernels(pairs*nk) {
    size_t width = 0;
    for (const auto &axis : axes)
      width = std::max({width,size_t(axis.length),axis.kernel.size()});
    for (auto &worker : workers) {
      worker.input.resize(width);
      worker.output.resize(width);
    }
  }

  void transform(complex *field, bool inverse) {
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
      auto &worker = workers[omp_get_thread_num()];
      for (const auto &axis : axes) {
        if (axis.length == 1) continue;
        const int lines = nk / axis.length;
#pragma omp for
        for (int i = 0; i < lines; ++i) {
          const int first = (i/axis.stride)*axis.length*axis.stride + i%axis.stride;
          worker.transform(axis,field+first,inverse);
        }
      }
    }
  }
};

quartic_fft::quartic_fft(int a, int b, int c, size_t pairs, int threads)
    : data(std::make_unique<implementation>(a,b,c,pairs,threads)) {}
quartic_fft::~quartic_fft() = default;

void quartic_fft::prepare(size_t pair, const complex *exchange) {
  auto *kernel = data->kernels.data() + pair*data->nk;
  std::copy_n(exchange,data->nk,kernel);
  data->transform(kernel,false);
  // Eigen normalizes the inverse. This factor is the momentum average.
  for (int k = 0; k < data->nk; ++k) kernel[k] /= double(data->nk);
}

void quartic_fft::convolve(size_t pair, complex *field) {
  const auto *kernel = data->kernels.data() + pair*data->nk;
  data->transform(field,false);
#pragma omp parallel for num_threads(data->threads) if (data->threads > 1)
  for (int k = 0; k < data->nk; ++k) field[k] *= kernel[k];
  data->transform(field,true);
}

namespace {
// Limit the additional moment workspace independently of the original
// tabulation. On Linux use installed memory, with a conservative fallback
// for systems where a physical memory query is unavailable.
size_t workspace_limit() {
#ifdef __linux__
  const long pages = sysconf(_SC_PHYS_PAGES), bytes = sysconf(_SC_PAGESIZE);
  if (pages > 0 && bytes > 0)
    return size_t(pages / 4) * bytes;
#endif
  return size_t(1) << 30;
}
constexpr int orders = 32;
constexpr int tile = 4; // two real weight vectors per frequency
constexpr int fanout = 4;
constexpr int block = 64;

// C += weights^T * values. Build, translate and evaluate moments with the
// same small real matrix product. The inner dimension is the pole (or
// order), so vectorization across response components preserves its order.
// weights has exactly eight columns. The value stride is a multiple of 8.
using Product = void (*)(int, int, const double *, const double *, double *);

void portable(int count, int stride, const double *w, const double *v,
              double *out) {
  for (int c = 0; c < stride; c += 8) {
    double acc[8][8]{};
    for (int p = 0; p < count; ++p)
      for (int h = 0; h < 8; ++h) {
#pragma omp simd
        for (int j = 0; j < 8; ++j)
          acc[h][j] += w[p * 8 + h] * v[p * stride + c + j];
      }
    for (int h = 0; h < 8; ++h)
      for (int j = 0; j < 8; ++j)
        out[h * stride + c + j] += acc[h][j];
  }
}

#ifdef SW_X86_SIMD
__attribute__((target("avx512f"))) void
wide(int count, int stride, const double *w, const double *v, double *out) {
  for (int c = 0; c < stride; c += 16) {
    const bool two = c + 8 < stride;
    __m512d a[8]{}, b[8]{};
    for (int p = 0; p < count; ++p) {
      const auto x = _mm512_loadu_pd(v + p * stride + c);
      const auto y =
          two ? _mm512_loadu_pd(v + p * stride + c + 8) : _mm512_setzero_pd();
#pragma GCC unroll 8
      for (int h = 0; h < 8; ++h) {
        const auto t = _mm512_set1_pd(w[p * 8 + h]);
        a[h] = _mm512_fmadd_pd(t, x, a[h]);
        b[h] = _mm512_fmadd_pd(t, y, b[h]);
      }
    }
    for (int h = 0; h < 8; ++h) {
      double *dst = out + h * stride + c;
      _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), a[h]));
      if (two)
        _mm512_storeu_pd(dst + 8,
                         _mm512_add_pd(_mm512_loadu_pd(dst + 8), b[h]));
    }
  }
}

__attribute__((target("avx2,fma"))) void
medium(int count, int stride, const double *w, const double *v, double *out) {
  for (int c = 0; c < stride; c += 4) {
    __m256d a[8]{};
    for (int p = 0; p < count; ++p) {
      const auto x = _mm256_loadu_pd(v + p * stride + c);
#pragma GCC unroll 8
      for (int h = 0; h < 8; ++h)
        a[h] = _mm256_fmadd_pd(_mm256_set1_pd(w[p * 8 + h]), x, a[h]);
    }
    for (int h = 0; h < 8; ++h) {
      double *dst = out + h * stride + c;
      _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), a[h]));
    }
  }
}
#endif

Product product() {
#ifdef SW_X86_SIMD
  if (__builtin_cpu_supports("avx512f"))
    return wide;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    return medium;
#endif
  return portable;
}

constexpr int reverse_normal = 5;
constexpr int channels = 6;
constexpr int all = -1;

struct Pair {
  int q, p, mq, mp;
};

// A node contains either <=32 individual poles or 32 normalized moments.
// Raw leaves avoid padding a nearly empty energy interval with zeros.
struct Node {
  double center, radius;
  int first, count; // sorted poles at leaves, child nodes otherwise
  int offset;       // first coefficient in the shared array
  bool raw;
  int size() const { return raw ? count : orders; }
  bool descend(double lo, double hi) const {
    return std::max(lo - center, center - hi) < 4.01 * radius;
  }
};

struct Tile {
  complex ws[tile];
  double lo, hi, *dst;
};

int terms(double distance, double radius) {
  // Round up 2^(64/m) for each m. As on the GPU a leaf's radius is
  // already bounded by one quarter of the minimum imaginary part.
  const double r = distance / radius;
  return r >= 66000  ? 4
         : r >= 257  ? 8
         : r >= 40.5 ? 12
         : r >= 16.1 ? 16
         : r >= 9.25 ? 20
         : r >= 6.4  ? 24
         : r >= 4.9  ? 28
                     : orders;
}

bool enabled(const char *name) {
  const char *v = std::getenv(name);
  return v && std::strcmp(v, "1") == 0;
}
} // namespace

struct CpuSums::Impl {
  spin_waves &sw;
  const double temperature;
  const vector<double> &occupation;
  const diagram_set diagrams;
  const int n, threads;
  int site_stride() const {
    if (diagrams == diagram_set::density) return 2;       // X
    if (diagrams == diagram_set::longitudinal) return 4;  // X and Y
    return 4 + 2*n;                                      // plus n cubic terms
  }
  size_t leg_stride() const { return 1 + size_t(n) * site_stride(); }
  signed_pair signs_for(int index) const {
    if (diagrams == diagram_set::density) return signed_pair(2 + (index >= branch));
    return signed_pair(temperature > 0. ? index / branch : int(index >= branch));
  }
  int branch = 0;
  inline static const size_t budget = workspace_limit();
  const Product multiply = product();
  const bool direct = enabled("SW_DIRECT_SUM");
  const bool trace = enabled("SW_TRACE_SUM");
  int k = -1, mk = -1, only = all;
  double width = 0;
  int stride = 0, leaves = 0;
  bool axis_safe = false;
  vector<int> lookup;
  // One contiguous record per (momentum, band), reused for the entire batch.
  std::unique_ptr<double[]> legs;
  vector<Pair> pairs;
  vector<int> permutation;
  vector<Node> nodes;
  vector<double> energies;
  std::unique_ptr<double[]> data;
  size_t capacity = 0;
  bool streaming = false;
  vector<complex> grid;
  vector<double> values;
  // Per-leaf static sums, reduced in fixed energy order after the parallel
  // build. Independent of the dynamic frequency cache and the worker count.
  vector<double> zero;

  // Amortize worker startup on small sweeps. Limit moment workers to
  // the requested team, with roughly 4k poles per additional worker.
  Impl(spin_waves &s, double tau, const vector<double> &f, diagram_set active)
      : sw(s), temperature(tau), occupation(f), diagrams(active), n(s.ns),
        threads(omp_in_parallel()
                    ? 1
                    : int(std::min(size_t(std::max(1, s.num_threads)),
                                   2 + size_t(s.nk) * n * n / 4096))) {}

  void layout();
  bool partition(size_t cut_bytes = 0);
  bool cut(int q, const vector<double> &ws, double delta);
  void pack();
  template <int sites>
  void make_residues(int index, double *v, double &energy, complex *work) const;
  void residues(int index, double *v, double &energy, complex *work) const;
  void leaf(const Node &b, double *scratch, complex *work, double *stat);
  void translate(const Node &parent);
  void stream(Node &b, int offset, Tile *begin, Tile *end, double *scratch,
              complex *work);
  void prepare(int q, size_t count, double delta, int channel);
  void visit(const Node &b, double lo, double hi, const complex *ws,
             double *dst) const;
  void evaluate(int count);
  bool add(Channel channel, int q, const vector<complex> &ws, vector<mat> &out);
};

void CpuSums::Impl::layout() {
  // Reverse-normal, normal and density are Hermitian before multiplying
  // by a complex frequency denominator. Complement marks a conjugated row.
  lookup.resize(channels * n * n);
  int cols = 0;
  for (int ch = 0; ch < channels; ++ch) {
    if (only != all && ch != only)
      continue;
    if (ll_only(diagrams) && ch != int(Channel::LL)) continue;
    if (diagrams == diagram_set::decay && ch != int(Channel::Normal) &&
        ch != reverse_normal) continue;
    const bool hermitian = ch == int(Channel::Normal) ||
                           ch == int(Channel::LL) || ch == reverse_normal;
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        int &row = lookup[(ch * n + a) * n + b];
        if (hermitian && b < a)
          row = ~lookup[(ch * n + b) * n + a];
        else {
          row = cols;
          cols += 2;
        }
      }
  }
  stride = (cols + 7) / 8 * 8;
}

// Stable counting sort. Fixed, disjoint input ranges give exactly the same
// pole order with one thread or many. Only the permutation survives the sort.
bool CpuSums::Impl::partition(size_t cut_bytes) {
  pairs.clear();
  pairs.reserve(size_t(sw.nk) / 2 + 8);
  for (int q = 0; q < sw.nk; ++q) {
    const int mq = sw.ineg(q), p = sw.iadd(k, mq);
    if (q <= p)
      pairs.push_back({q, p, mq, sw.ineg(p)});
  }
  const uint64_t per_branch = uint64_t(pairs.size()) * n * n;
  const uint64_t poles = (temperature > 0. && diagrams != diagram_set::density ? 4 : 2) * per_branch;
  if (poles > size_t(std::numeric_limits<int>::max()) / 2)
    return false;
  const int total = int(poles);
  branch = int(per_branch);
  const uint64_t base_bytes = uint64_t(sw.nk) * n * leg_stride() * sizeof(double) +
                            pairs.size() * sizeof(Pair) +
                            2 * poles * sizeof(int) +
                            uint64_t(threads) * block * stride * sizeof(double);
  if (base_bytes > budget)
    return false;
  // A short sweep consumes the unsorted pairs in bounded blocks.
  if (cut_bytes) return cut_bytes <= budget - base_bytes;
  double maximum = 0.;
#pragma omp parallel for num_threads(threads) if (threads > 1)                 \
    reduction(max : maximum)
  for (int q = 0; q < sw.nk; ++q)
    for (int r = 0; r < n; ++r)
      maximum = std::max(maximum, std::abs(sw.tE[q][r]));
  const double radius = width * 0.25, step = radius * 1.92;
  const double extent = 2 * maximum / step;
  const int chunks = threads;
  // Bound the scratch histograms independently of linewidth and thread count.
  if (!(extent < (size_t(32) << 20) / sizeof(int) / chunks / 2 - 2.))
    return false;
  const int mid = int(extent) + 1, slots = 2 * mid + 1;
  vector<int> histogram(size_t(chunks) * slots);
  std::unique_ptr<int[]> key(new int[total]);
  int invalid = 0;
#pragma omp parallel for num_threads(chunks) if (chunks > 1)                   \
    reduction(| : invalid)
  for (int t = 0; t < chunks; ++t) {
    int *hist = histogram.data() + t * slots;
    const int end = size_t(total) * (t + 1) / chunks;
    for (int i = size_t(total) * t / chunks; i < end; ++i) {
      const auto signs = signs_for(i);
      const int id = temperature > 0. ? i % branch : (i >= branch ? i - branch : i);
      const auto pair = pairs[id / (n * n)];
      const int q = signs.first ? pair.mq : pair.q, p = signs.second ? pair.mp : pair.p;
      const double e =
          signs.energy(sw.tE[q][id / n % n], sw.tE[p][id % n]);
      const double bin = std::floor(e / step + 0.5);
      if (!(std::abs(bin) <= mid && std::abs(e - bin * step) <= radius)) {
        invalid = 1;
        continue;
      }
      key[i] = mid + int(bin);
      ++hist[key[i]];
    }
  }
  if (invalid)
    return false;
  nodes.clear();
  int pos = 0, offset = 0;
  // Each compact leaf represents one populated interval. Combine adjacent
  // sparse leaves when their individual poles fit in one direct block.
  for (int j = 0; j < slots; ++j) {
    const int begin = pos;
    for (int t = 0; t < chunks; ++t) {
      int &h = histogram[t * slots + j];
      const int length = h;
      h = pos;
      pos += length;
    }
    const int count = pos - begin;
    if (!count)
      continue;
    const double center = (j - mid) * step;
    if (!nodes.empty() && nodes.back().raw &&
        nodes.back().count + count <= orders) {
      auto &b = nodes.back();
      const double lo = b.center - b.radius, hi = center + radius;
      b.center = (lo + hi) * 0.5;
      b.radius = (hi - lo) * 0.5;
      b.count += count;
      offset += count;
    } else {
      nodes.push_back({center, radius, begin, count, offset, count <= orders});
      offset += nodes.back().size();
    }
  }
  // An imaginary-axis probe can reuse a real-frequency tree even
  // arbitrarily close to zero if every expansion is separated from zero.
  axis_safe = temperature == 0. && std::all_of(nodes.begin(), nodes.end(),
      [](const Node &b) { return b.raw || std::abs(b.center) >= 4.01 * b.radius; });
  leaves = int(nodes.size());
  if (!leaves)
    return false;
  int levels = 0;
  for (int start = 0, end = leaves; end - start > 1;) {
    ++levels;
    for (int i = start; i < end; i += fanout) {
      const int last = std::min(end, i + fanout);
      const double lo = nodes[i].center - nodes[i].radius;
      const double hi = nodes[last - 1].center + nodes[last - 1].radius;
      const double center = (lo + hi) * 0.5;
      double r = 0;
      for (int h = i; h < last; ++h)
        r = std::max(r, std::abs(nodes[h].center - center) + nodes[h].radius);
      nodes.push_back({center, r, i, last - i, offset, false});
      offset += orders;
    }
    start = end;
    end = int(nodes.size());
  }
  // Large trees stream one sibling group per level. Static thermal
  // samples then take the direct sum, without a retained residue tree.
#ifdef SWIM_STUDIO
  streaming = uint64_t(offset) * (stride + 1) * sizeof(double) > (32u << 20);
#endif
  const int rows = streaming ? orders * (1 + fanout * levels) : offset;
  const uint64_t needed = uint64_t(rows) * stride;
  const size_t static_size = !streaming && temperature > 0. && only == all ? size_t(leaves)*stride : 0;
  const uint64_t workspace = base_bytes + nodes.size() * sizeof(Node) +
                           uint64_t(rows) * sizeof(double) +
                           (needed + static_size) * sizeof(double) +
                           histogram.size() * sizeof(int);
  if (workspace > budget)
    return false;
  if (needed > capacity) {
    data.reset();
    capacity = 0;
    data.reset(new double[needed]);
    capacity = needed;
  }
  energies.resize(rows);
  zero.assign(static_size, 0.);
  permutation.resize(total);
#pragma omp parallel for num_threads(chunks) if (chunks > 1)
  for (int t = 0; t < chunks; ++t) {
    int *hist = histogram.data() + t * slots;
    const int end = size_t(total) * (t + 1) / chunks;
    for (int i = size_t(total) * t / chunks; i < end; ++i)
      permutation[hist[key[i]]++] = i;
  }
  if (trace)
    std::fprintf(stderr,
                 "CPU moments, %d poles, %d leaves, %d real columns, %.2f MiB "
                 "coefficients, %.2f MiB estimated build workspace\n",
                 total, leaves, stride, needed * sizeof(double) / 1048576.,
                 workspace / 1048576.);
  return true;
}

// Each A(q,r,a,m) = conj(J(q,m,a)) X(q,r,m) + J(-q,m,a) Y(q,r,m)
// depends on only one internal magnon. Keep the individual terms, since
// summing over m early changes the vertex rounding at soft modes. The
// hole transform gives conj(A(-q,r,a,m)). Pack X, Y and A together.
void CpuSums::Impl::pack() {
  const int pitch = leg_stride();
  legs.reset(new double[size_t(sw.nk) * n * pitch]);
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int q = 0; q < sw.nk; ++q) {
    const auto &Q = sw.tJ_PZ[q], &mQ = sw.tJ_PZ[sw.ineg(q)];
    const auto &X = sw.tX[q], &Y = sw.tY[q];
    for (int r = 0; r < n; ++r) {
      double *dst = legs.get() + (size_t(q) * n + r) * pitch;
      *dst++ = sw.tE[q][r];
      for (int a = 0; a < n; ++a) {
        auto write = [&](complex z) {
          *dst++ = z.real();
          *dst++ = z.imag();
        };
        write(X(r, a));
        if (diagrams == diagram_set::density) continue;
        write(Y(r, a));
        if (diagrams == diagram_set::longitudinal) continue;
        for (int m = 0; m < n; ++m)
          write(conj(Q(m, a)) * X(r, m) + mQ(m, a) * Y(r, m));
      }
    }
  }
}

namespace {
// Explicit real products let the compiler vectorize finite spin vertices
// without relaxing floating point semantics in the rest of the solver.
inline complex mul(complex x, complex y) {
  return {x.real() * y.real() - x.imag() * y.imag(),
          x.real() * y.imag() + x.imag() * y.real()};
}
} // namespace

void CpuSums::Impl::residues(int index, double *v, double &energy,
                             complex *work) const {
  switch (n) {
  case 2:
    return make_residues<2>(index, v, energy, work);
  case 4:
    return make_residues<4>(index, v, energy, work);
  case 6:
    return make_residues<6>(index, v, energy, work);
  default:
    return make_residues<0>(index, v, energy, work);
  }
}

// The pair has q+p=k. Its hole partner is (-q,-p), with the opposite
// energy and weight. Compute the three site vectors once for all channels.
// Stacking (L,conj(R),D) gives the six blocks of a Hermitian outer product.
template <int sites>
void CpuSums::Impl::make_residues(int index, double *v, double &energy,
                                  complex *work) const {
  const int n = sites ? sites : this->n;
  const auto signs = signs_for(index);
  const int id = temperature > 0. ? index % branch : (index >= branch ? index - branch : index);
  const Pair pair = pairs[id / (n * n)];
  const int q = signs.first ? pair.mq : pair.q, p = signs.second ? pair.mp : pair.p;
  const int r = id / n % n, s = id % n;
  const double *first = legs.get() + (size_t(q) * n + r) * leg_stride();
  const double *second = legs.get() + (size_t(p) * n + s) * leg_stride();
  energy = signs.energy(*first++, *second++);
  // Keep both orderings when q=p, each at half weight.
  const double w = temperature == 0. ? (signs.first ? 1. : -1.) :
      signs.weight(energy, occupation[size_t(q)*n+r], occupation[size_t(p)*n+s],
                   temperature, !zero.empty(), sw.classical);
  const double weight = w / sw.nk * (pair.q == pair.p ? 0.5 : 1.);
  const auto &K = sw.tJ_PZ[k], &mK = sw.tJ_PZ[mk];
  std::array<complex, 3 * sites> local;
  complex *l = sites ? local.data() : work, *h = l + n, *d = h + n;
  auto read = [](const double *v, int i) { return complex(v[i], v[i + 1]); };
  const int pitch = site_stride();
  auto leg = [read](const double *v, int i, bool hole) {
    const complex z = read(v, i);
    return hole ? conj(z) : z;
  };
  if (diagrams == diagram_set::density) {
    for (int a = 0; a < n; ++a)
      d[a] =
          mul(leg(first, 2 * a, signs.first), leg(second, 2 * a, signs.second));
  } else if (diagrams == diagram_set::decay) {
    // Only ++ contributes at k and only -- contributes to the cached -k.
    for (int a = 0; a < n; ++a) {
      const double *A = first + a * pitch, *B = second + a * pitch;
      const complex x = read(A, 0), u = read(B, 0);
      complex sum{};
      for (int m = 0; m < n; ++m)
        sum += mul(x, read(B, 4 + 2 * m)) + mul(u, read(A, 4 + 2 * m));
      l[a] = signs.first ? complex{} : sum;
      h[a] = signs.first ? sum : complex{};
    }
  } else {
    for (int a = 0; a < n; ++a) {
      const double *A = first + a * pitch, *B = second + a * pitch;
      const auto x = leg(A, signs.first ? 2 : 0, signs.first);
      const auto y = leg(A, signs.first ? 0 : 2, signs.first);
      const auto u = leg(B, signs.second ? 2 : 0, signs.second);
      const auto v2 = leg(B, signs.second ? 0 : 2, signs.second);
      d[a] = mul(x, v2) + mul(y, u);
    }
    if (diagrams != diagram_set::longitudinal) {
      for (int a = 0; a < n; ++a) {
        const double *A = first + a * pitch, *B = second + a * pitch;
        const auto x = leg(A, signs.first ? 2 : 0, signs.first);
        const auto u = leg(B, signs.second ? 2 : 0, signs.second);
        const auto y = conj(leg(A, signs.first ? 0 : 2, signs.first));
        const auto z = conj(leg(B, signs.second ? 0 : 2, signs.second));
        complex left{}, right{};
        for (int m = 0; m < n; ++m) {
          const auto first_amp = leg(A, 4 + 2 * m, signs.first);
          const auto second_amp = leg(B, 4 + 2 * m, signs.second);
          left += mul(x, second_amp) + mul(u, first_amp) + mul(K(a, m), d[m]);
          if (only != int(Channel::Normal))
            right += mul(y, conj(second_amp)) + mul(z, conj(first_amp)) +
                     mul(mK(a, m), conj(d[m]));
        }
        l[a] = left;
        h[a] = right;
      }
    }
  }
  int c = 0;
  auto put = [&](complex x) {
    v[c++] = x.real();
    v[c++] = x.imag();
  };
  auto normal = [&](const complex *b, double scale) {
    for (int i = 0; i < n; ++i)
      for (int j = i; j < n; ++j)
        put(mul(scale * b[i], conj(b[j])));
  };
  const double scale = weight * sw.S;
  if (ll_only(diagrams)) {
    normal(d, weight);
  } else if (diagrams == diagram_set::decay) {
    normal(l, scale);
    if (only == all)
      normal(h, scale);
  } else {
    if (only == all || only == int(Channel::Normal))
      normal(l, scale);
    if (only == all || only == int(Channel::Anomalous))
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          put(mul(scale * l[i], h[j]));
    if (only == all) {
      normal(d, weight);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          put(mul(scale * conj(h[i]), conj(d[j])));
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          put(mul(scale * l[i], conj(d[j])));
      normal(h, scale);
    }
  }
  std::fill(v + c, v + stride, 0.);
}

namespace {
void powers(double *w, int rows, const double *e, const Node &b) {
  for (int i = 0; i < rows; ++i) {
    const double x = (e[i] - b.center) / b.radius;
    double power = 1.;
    for (int m = 0; m < orders; ++m) {
      w[(m / 8 * rows + i) * 8 + m % 8] = power;
      power *= x;
    }
  }
}
} // namespace

void CpuSums::Impl::leaf(const Node &b, double *scratch, complex *work, double *stat) {
  double *dst = data.get() + size_t(b.offset) * stride;
  auto build = [&](int index, double *v, double &energy) {
    residues(index, v, energy, work);
    if (!stat) return;
    if (energy == 0.) {
      // The connected covariance is already the static limit. The
      // retarded commutator has no residue for this transition.
      for (int j = 0; j < stride; ++j) stat[j] += v[j];
      std::fill_n(v, stride, 0.);
    } else {
      const double inverse = 1. / energy;
      for (int j = 0; j < stride; ++j) stat[j] += inverse * v[j];
    }
  };
  if (b.raw) {
    for (int i = 0; i < b.count; ++i)
      build(permutation[b.first + i], dst + i * stride, energies[b.offset + i]);
    return;
  }
  std::fill_n(dst, orders * stride, 0.);
  double e[block], w[block * orders];
  for (int start = 0; start < b.count; start += block) {
    const int len = std::min(block, b.count - start);
    const int *ids = permutation.data() + b.first + start;
    for (int i = 0; i < len; ++i) {
#if defined(__GNUC__) || defined(__clang__)
      // Energy sorting breaks spatial locality. Issue both leg reads
      // several poles before use on grids larger than the shared cache.
      if (permutation.size() > (1u << 20) && start + i + 8 < b.count) {
        const int future = ids[i + 8];
        const auto signs = signs_for(future);
        const int id = temperature > 0. ? future % branch : (future >= branch ? future - branch : future);
        const auto &pair = pairs[id / (n * n)];
        const int q = signs.first ? pair.mq : pair.q, p = signs.second ? pair.mp : pair.p;
        const int pitch = leg_stride();
        const double *a = legs.get() + (size_t(q) * n + id / n % n) * pitch;
        const double *b = legs.get() + (size_t(p) * n + id % n) * pitch;
        for (int j = 0; j < pitch; j += 8) {
          __builtin_prefetch(a + j, 0, 1);
          __builtin_prefetch(b + j, 0, 1);
        }
      }
#endif
      build(ids[i], scratch + i * stride, e[i]);
    }
    powers(w, len, e, b);
    for (int j = 0; j < orders; j += 8)
      multiply(len, stride, w + j * len, scratch, dst + j * stride);
  }
}

// Translate child moments of x to powers of a+b*x. Expanding this
// polynomial is exact through the stored degree, with no series truncation.
void CpuSums::Impl::translate(const Node &parent) {
  double *dst = data.get() + size_t(parent.offset) * stride;
  std::fill_n(dst, orders * stride, 0.);
  for (int h = parent.first; h < parent.first + parent.count; ++h) {
    const auto &child = nodes[h];
    double w[orders * orders];
    if (child.raw)
      powers(w, child.count, energies.data() + child.offset, parent);
    else {
      const double a = (child.center - parent.center) / parent.radius;
      const double b = child.radius / parent.radius;
      double coeff[orders]{1.};
      for (int m = 0; m < orders; ++m) {
        if (m) {
          for (int j = m; j > 0; --j)
            coeff[j] = a * coeff[j] + b * coeff[j - 1];
          coeff[0] *= a;
        }
        for (int j = 0; j < orders; ++j)
          w[(m / 8 * orders + j) * 8 + m % 8] = coeff[j];
      }
    }
    const double *src = data.get() + size_t(child.offset) * stride;
    for (int m = 0; m < orders; m += 8)
      multiply(child.raw ? child.count : m + 8, stride, w + m * child.size(),
               src, dst + m * stride);
  }
}

void CpuSums::Impl::prepare(int q, size_t count, double delta, int channel) {
  const double d = std::abs(delta);
  if (direct || !(d >= 1e-100 && d <= 1e100))
    return;
  // Keep each worker's initial summation order independent of whether
  // its previous job was -q. Still reuse the tree within a single sweep.
#ifdef SWIM_STUDIO
  const bool reverse = channel != all && only == all && q == mk;
#else
  const bool reverse = only == all && q == mk;
#endif
  if (leaves && (width == d || (temperature > 0. && width < d)) && (q == k || reverse) &&
      (only == all || only == channel))
    return;
  // The innermost SIMD products index a block with signed ints.
  if (size_t(n) * n > size_t(std::numeric_limits<int>::max()) / (16 * block) ||
      count < (channel == all ? 24u : 64u) || size_t(sw.nk) * n * n < 256)
    return;
  solver_profile::Timer profile;
  grid.clear();
  zero.clear();
  leaves = 0;
  k = q;
  mk = sw.ineg(k);
  width = d;
  only = channel;
  layout();
  if (!partition()) {
    leaves = 0;
    if (trace)
      std::fprintf(
          stderr,
          "CPU direct sum, interval grid or coefficient budget exceeded\n");
    return;
  }
  profile.split("cpu.partition");
  if (!legs) {
    pack();
    profile.split("cpu.pack");
  }
  if (streaming)
    return; // Build and consume coefficients together in evaluate().
#pragma omp parallel num_threads(threads) if (threads > 1)
  {
    vector<double> scratch(size_t(block) * stride);
    vector<complex> work(3 * n);
#pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < leaves; ++i)
      leaf(nodes[i], scratch.data(), work.data(),
           zero.empty() ? nullptr : zero.data() + size_t(i)*stride);
  }
  if (!zero.empty()) {
    for (int i = 1; i < leaves; ++i) {
      const auto *src = zero.data() + size_t(i)*stride;
      for (int j = 0; j < stride; ++j) zero[j] += src[j];
    }
    zero.resize(stride);
  }
  profile.split("cpu.residues_and_leaves");
  // Keep one worker team alive through the level barriers.
#pragma omp parallel num_threads(threads) if (threads > 1)
  {
    for (int start = leaves, size = leaves; size > 1;) {
      size = (size + fanout - 1) / fanout;
#pragma omp for schedule(static)
      for (int i = start; i < start + size; ++i)
        translate(nodes[i]);
      start += size;
    }
  }
  profile.split("cpu.translate");
}

// Evaluate four frequencies together. One pair of real reductions covers
// both signs of the linewidth and every response block. Keeping real and
// imaginary coefficients separate also permits conjugating just the residue.
void CpuSums::Impl::visit(const Node &b, double lo, double hi,
                          const complex *ws, double *dst) const {
  const double distance = std::max(lo - b.center, b.center - hi);
  const bool leaf = &b < nodes.data() + leaves;
  if (!leaf && b.descend(lo, hi)) {
    for (int i = b.first; i < b.first + b.count; ++i)
      visit(nodes[i], lo, hi, ws, dst);
    return;
  }
  double w[orders * 2 * tile];
  const int len = b.raw ? b.count : terms(distance, b.radius);
  for (int j = 0; j < tile; ++j) {
    const double y = ws[j].real();
    if (b.raw) {
      for (int m = 0; m < len; ++m) {
        const double x = energies[b.offset + m] + ws[j].imag();
        const double inv = 1. / (x * x + y * y);
        w[8 * m + 2 * j] = x * inv;
        w[8 * m + 2 * j + 1] = y * inv;
      }
    } else {
      const double x = b.center + ws[j].imag();
      const double inv = 1. / (x * x + y * y);
      double a = x * inv, c = y * inv;
      const double u = -b.radius * a, v = -b.radius * c;
      for (int m = 0; m < len; ++m) {
        w[8 * m + 2 * j] = a;
        w[8 * m + 2 * j + 1] = c;
        const double next = a * u - c * v;
        c = a * v + c * u;
        a = next;
      }
    }
  }
  multiply(len, stride, w, data.get() + size_t(b.offset) * stride, dst);
}

// Reuse every signed pair across all channels and all frequency tiles.
// The final packed rows have exactly the layout used by evaluate().
bool CpuSums::Impl::cut(int q, const vector<double> &ws, double delta) {
  if (direct || temperature != 0. || ws.empty() || ws.size() > 12 ||
      size_t(n)*n > size_t(std::numeric_limits<int>::max()) / (16*block))
    return false;
  // A short cut uses its own reduction. Reusing a tree from the previous
  // full sweep would make the answer depend on worker assignment.
#ifndef SWIM_STUDIO
  if (leaves && only == all && (q == k || q == mk) && width == delta)
    return true;
#endif
  grid.clear();
  zero.clear();
  leaves = 0;
  k = q;
  mk = sw.ineg(k);
  only = all;
  width = delta;
  layout();

  const int count = int(ws.size()), tiles = (count + tile - 1) / tile;
  const uint64_t pitch = uint64_t(tiles) * 2 * tile * stride;
  // Keep the reduction independent of the worker count. Larger sums
  // distribute additional blocks among the same partials.
  constexpr int chunk = 8 * block;
  const uint64_t capacity = (uint64_t(32) << 20) / (pitch * sizeof(double));
  if (!capacity) return false;
  const int chunks = int(std::min(capacity, (2*uint64_t(sw.nk)*n*n + chunk-1)/chunk));
  if (!partition((chunks+1)*pitch*sizeof(double))) return false;
  if (!legs) pack();
  const int total = 2 * branch;
  const int groups = std::min(chunks, (total + chunk - 1) / chunk);
  vector<double> partial(size_t(groups) * pitch);
#pragma omp parallel num_threads(threads) if (threads > 1 && groups > 1)
  {
    vector<double> scratch(size_t(block) * stride);
    vector<complex> work(3*n);
    double energies[block], weights[block * 2 * tile];
#pragma omp for schedule(static)
    for (int b = 0; b < groups; ++b) {
      auto *dst = partial.data() + size_t(b) * pitch;
      for (int begin = b*chunk; begin < total; begin += groups*chunk) {
        for (int start = begin; start < std::min(begin+chunk, total); start += block) {
          const int len = std::min(total-start, block);
          for (int i = 0; i < len; ++i)
            residues(start+i, scratch.data()+i*stride, energies[i], work.data());
          for (int t = 0; t < tiles; ++t) {
            for (int j = 0; j < tile; ++j) {
              const double w = ws[std::min(count-1, t*tile+j)];
              for (int i = 0; i < len; ++i) {
                const double x = energies[i] - w, inv = 1. / (x*x + delta*delta);
                weights[2*(tile*i+j)] = x*inv;
                weights[2*(tile*i+j)+1] = delta*inv;
              }
            }
            multiply(len, stride, weights, scratch.data(), dst + t*2*tile*stride);
          }
        }
      }
    }
    for (int step = 1; step < groups; step *= 2) {
#pragma omp for schedule(static)
      for (int b = 0; b < groups-step; b += 2*step) {
        auto *dst = partial.data() + size_t(b) * pitch;
        const auto *src = dst + size_t(step) * pitch;
#pragma omp simd
        for (size_t j = 0; j < pitch; ++j) dst[j] += src[j];
      }
    }
  }
  values.assign(partial.begin(), partial.begin()+pitch);
  grid.reserve(ws.size());
  for (double w : ws) grid.emplace_back(delta, -w);
  return true;
}

// Serial Wasm worker. All children are needed for the parent moments, but
// only nearby frequency tiles need their individual contributions. Preserve
// the original left-to-right summation order within each tile. Later siblings
// reuse the slots occupied by a completed child's descendants.
void CpuSums::Impl::stream(Node &b, int offset, Tile *begin, Tile *end,
                           double *scratch, complex *work) {
  b.offset = offset;
  if (&b < nodes.data() + leaves) {
    leaf(b, scratch, work, nullptr);
  } else {
    auto middle = std::partition(begin, end, [&](const Tile &t) {
      return b.descend(t.lo, t.hi);
    });
    for (int i = 0; i < b.count; ++i)
      stream(nodes[b.first + i], offset + (i + 1) * orders, begin, middle,
             scratch, work);
    translate(b);
    begin = middle;
  }
  for (auto t = begin; t != end; ++t)
    visit(b, t->lo, t->hi, t->ws, t->dst);
}

void CpuSums::Impl::evaluate(int count) {
  solver_profile::Timer profile;
  const int tiles = (count + tile - 1) / tile;
  const size_t required = size_t(tiles) * 2 * tile * stride;
  if (values.size() < required)
    values.resize(required);
  vector<Tile> pending(streaming ? tiles : 0);
#pragma omp parallel for num_threads(threads) if (threads > 1 && tiles > 1)    \
    schedule(static)
  for (int i = 0; i < tiles; ++i) {
    complex ws[tile];
    double lo = 1e100, hi = -1e100;
    for (int j = 0; j < tile; ++j) {
      ws[j] = grid[std::min(i * tile + j, count - 1)];
      lo = std::min(lo, -ws[j].imag());
      hi = std::max(hi, -ws[j].imag());
    }
    double *dst = values.data() + size_t(i) * 2 * tile * stride;
    std::fill_n(dst, 2 * tile * stride, 0.);
    if (streaming) {
      auto &t = pending[i];
      std::copy_n(ws, tile, t.ws);
      t.lo = lo;
      t.hi = hi;
      t.dst = dst;
    } else
      visit(nodes.back(), lo, hi, ws, dst);
  }
  if (streaming) {
    vector<double> scratch(size_t(block) * stride);
    vector<complex> work(3 * n);
    stream(nodes.back(), 0, pending.data(), pending.data() + tiles,
           scratch.data(), work.data());
  }
  profile.split("cpu.evaluate");
}

bool CpuSums::Impl::add(Channel channel, int q, const vector<complex> &ws,
                        vector<mat> &out) {
  if (direct || ws.empty())
    return false;
  if (!zero.empty() && leaves && (q == k || q == mk) &&
      std::all_of(ws.begin(), ws.end(), [](complex w) { return w == complex{}; })) {
    const residue_map map(channel, q != k);
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        const int row = lookup[map.index(a, b, n)];
        const int c = row < 0 ? ~row : row;
        const complex value(zero[c], (map.conjugate != (row < 0) ? -1. : 1.) * zero[c+1]);
        for (auto &matrix : out) matrix(a,b) += value;
      }
    return true;
  }
  const bool on_axis = axis_safe && leaves && (q == k || q == mk) && only == all &&
      std::all_of(ws.begin(), ws.end(), [](complex z) { return z.imag() == 0.; });
  double d = 1e100;
  for (auto z : ws) {
    if (on_axis) break;
    if (!(std::abs(z.real()) >= 1e-100 && std::abs(z.real()) <= 1e100 &&
          std::abs(z.imag()) <= 1e100))
      return false;
    d = std::min(d, std::abs(z.real()));
  }
  if (!on_axis && (channel == Channel::Normal || channel == Channel::Anomalous))
    prepare(q, ws.size(), d, int(channel));
  if ((!leaves && grid.empty()) || width > d || (q != k && q != mk) ||
      (only != all && (q != k || only != int(channel))))
    return false;
  size_t count = ws.size();
  // Mixed responses append advanced frequencies in the same order.
  if ((channel == Channel::PM || channel == Channel::PP) && count % 2 == 0 &&
      std::equal(ws.begin(), ws.begin() + count / 2, ws.begin() + count / 2,
                 [](complex a, complex b) { return a == -conj(b); }))
    count /= 2;
  if (count > (size_t(128) << 20) / sizeof(double) / 2 / stride)
    return false;
  bool reverse = q != k;
  auto matches = [&](bool flip) {
    if (grid.size() != count)
      return false;
    for (size_t i = 0; i < count; ++i)
      if (grid[i].imag() != (flip ? -ws[i].imag() : ws[i].imag()) ||
          grid[i].real() != std::abs(ws[i].real()))
        return false;
    return true;
  };
  if (!matches(reverse)) {
    if (k == mk && only == all && matches(true))
      reverse = true;
    else {
      // Without a tree only the explicitly prepared frequencies exist.
      if (!leaves) return false;
      grid.resize(count);
      for (size_t i = 0; i < count; ++i)
        grid[i] = {std::abs(ws[i].real()),
                   reverse ? -ws[i].imag() : ws[i].imag()};
      evaluate(int(count));
    }
  }
  // Reversing momentum negates the energy and weight. LL and anomalous
  // transpose, and the mixed residues swap and conjugate.
  const residue_map map(channel, reverse);
#pragma omp parallel for num_threads(threads) if (threads > 1 && count >= 64)
  for (size_t i = 0; i < ws.size(); ++i) {
    const double *x = values.data() + 2 * (i % count) * stride, *y = x + stride;
    const double sign = (reverse != (ws[i].real() < 0.)) ? -1. : 1.;
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        const int row = lookup[map.index(a,b,n)];
        const int c = row < 0 ? ~row : row;
        const double imag = (map.conjugate != (row < 0)) ? -1. : 1.;
        out[i](a, b) += complex(x[c] - sign * imag * y[c + 1],
                                imag * x[c + 1] + sign * y[c]);
      }
  }
  return true;
}

CpuSums::CpuSums(spin_waves &s, double temperature, const vector<double> &occupation,
                 diagram_set diagrams)
    : impl(std::make_unique<Impl>(s, temperature, occupation, diagrams)) {}
CpuSums::~CpuSums() = default;
void CpuSums::prepare(int q, size_t count, double delta) {
  impl->prepare(q, count, delta, all);
}
bool CpuSums::prepare_cut(int k, const vector<double> &ws, double delta) {
  return impl->cut(k, ws, delta);
}
int CpuSums::moment_bins() const { return impl->leaves; }
bool CpuSums::add(Channel c, int q, const vector<complex> &ws,
                  vector<mat> &out) {
  return impl->add(c, q, ws, out);
}
} // namespace bubbles
