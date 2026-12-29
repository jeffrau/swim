#include "bubbles_cuda.hpp"
#include "thermal.hpp"
#include "free_energy.hpp"
#include "solver_profile.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cufft.h>
#include <stdexcept>
#include <string>

namespace bubbles {
namespace {
using Complex = std::complex<double>;
static_assert(sizeof(Complex) == sizeof(double2), "unexpected complex layout");

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) +
                             " failed: " + cudaGetErrorString(status));
}

// Event timings are nested in the host's prepare_sweep time. Synchronize
// only when profiling, so the default path introduces no extra barriers.
struct MomentProfile {
  cudaEvent_t events[4]{};
  double totals[3]{};
  MomentProfile() {
    if (solver_profile::events())
      for (auto &event : events)
        check(cudaEventCreate(&event), "create profile event");
  }
  ~MomentProfile() {
    for (auto event : events)
      if (event)
        cudaEventDestroy(event);
  }
  void mark(int i) {
    if (!events[0])
      return;
    check(cudaEventRecord(events[i]), "record profile event");
    if (i == 3) {
      check(cudaEventSynchronize(events[i]), "wait for profile events");
      for (int j = 0; j < 3; ++j) {
        float ms;
        check(cudaEventElapsedTime(&ms, events[j], events[j + 1]),
              "time moment kernel");
        totals[j] += ms;
      }
    }
  }
  void report() const {
    if (events[0])
      std::fprintf(stderr,
                   "SW_PROFILE cuda.vertices %.6f ms\n"
                   "SW_PROFILE cuda.segment_moments %.6f ms\n"
                   "SW_PROFILE cuda.collect_moments %.6f ms\n",
                   totals[0], totals[1], totals[2]);
  }
};

template <class T> class Buffer {
  size_t capacity = 0;

public:
  T *data = nullptr;
  Buffer() = default;
  ~Buffer() {
    if (data)
      cudaFree(data);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  size_t reserved() const { return capacity; }
  void reserve(size_t count) {
    if (count <= capacity)
      return;
    if (data)
      check(cudaFree(data), "cudaFree");
    data = nullptr;
    capacity = 0;
    check(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
    capacity = count;
  }
  void upload(const void *src, size_t count) {
    reserve(count);
    upload_at(0, src, count);
  }
  void upload_at(size_t offset, const void *src, size_t count) {
    if (offset > capacity || count > capacity - offset)
      throw std::logic_error("upload exceeds reserved CUDA buffer");
    check(cudaMemcpy(data + offset, src, count * sizeof(T), cudaMemcpyHostToDevice),
          "upload");
  }
};

constexpr int threads = 128;
constexpr int tile = 256;
constexpr int group = 4;

__device__ inline double2 operator+(double2 x, double2 y) {
  return make_double2(x.x + y.x, x.y + y.y);
}
__device__ inline double2 operator*(double2 x, double2 y) {
  return make_double2(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}
__device__ inline double2 operator*(double x, double2 y) {
  return make_double2(x * y.x, x * y.y);
}
__device__ inline double2 cc(double2 x) { return make_double2(x.x, -x.y); }

void check_fft(cufftResult status, const char *operation) {
  if (status != CUFFT_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed with cuFFT status " +
                             std::to_string(int(status)));
}

__global__ void multiply_fft(double2 *values, const double2 *kernel, int nk, double scale) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < nk) values[k] = scale * (values[k] * kernel[k]);
}

struct Tables {
  int n;
  const double *e;
  const double2 *x, *y, *j;
  const double *occupation;
  double temperature;
  bool is_static;
  diagram_set diagrams;
  bool classical;
  bool capture_zero = false;
  __device__ size_t at(int k, int row, int col) const {
    return (size_t(k) * n + col) * n + row;
  }
};

// A pole stores three site vectors, shared between all five responses.
// Changing k to -k exchanges L and R, conjugates D and reverses the signs
// of both the weight and the energy. No inversion symmetry of E is needed.
struct Vertices {
  double *e, *weight;
  double2 *l, *r, *d;

  Vertices slice(int offset) const {
    return {e + offset, weight + offset, l ? l + offset : nullptr,
            r ? r + offset : nullptr, d + offset};
  }
};

__global__ void vertices(Tables t, int k, int mk, const int4 *pairs,
                         size_t branch, size_t start, int count, double norm,
                         Vertices out, const int *permutation = nullptr,
                         bool scatter = false) {
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= count)
    return;
  const int a = blockIdx.y, n = t.n;
  const int permuted = permutation ? permutation[lane] : lane;
  const int i = scatter ? permuted : lane;
  const size_t pole = start + (scatter ? lane : permuted);
  const bool thermal = t.temperature > 0.;
  const signed_pair signs(t.diagrams == diagram_set::density ? 2 + int(pole >= branch)
                          : thermal ? int(pole / branch) : int(pole >= branch));
  const size_t index = thermal ? pole % branch : (pole >= branch ? pole - branch : pole);
  const int4 pair = pairs[index / (n * n)];
  const int q = signs.first ? pair.z : pair.x, p = signs.second ? pair.w : pair.y;
  const int r = (index / n) % n, s = index % n;
  if (a == 0) {
    const size_t u = size_t(q) * n + r, v = size_t(p) * n + s;
    const double e = signs.energy(t.e[u], t.e[v]);
    const double w = thermal ? signs.weight(e, t.occupation[u], t.occupation[v],
                                              t.temperature, t.is_static || t.capture_zero, t.classical)
                             : (signs.first ? 1. : -1.);
    out.e[i] = t.is_static && e == 0. ? 1. : e;
    out.weight[i] = w * norm * (pair.x == pair.y ? 0.5 : 1.);
  }
  if (t.diagrams == diagram_set::density) {
    const auto x = t.x[t.at(q,r,a)], u = t.x[t.at(p,s,a)];
    out.d[a * count + i] = signs.first ? cc(x)*u : x*cc(u);
    return;
  }
  if ((t.diagrams == diagram_set::decay || t.diagrams == diagram_set::thermal) &&
      signs.first == signs.second) {
    const auto x = t.x[t.at(q,r,a)], u = t.x[t.at(p,s,a)];
    double2 sum{};
    for (int m = 0; m < n; ++m)
      sum = sum + (x * (cc(t.j[t.at(p,m,a)]) * t.x[t.at(p,s,m)]) +
                   u * (cc(t.j[t.at(q,m,a)]) * t.x[t.at(q,r,m)]));
    out.l[a * count + i] = signs.first ? double2{} : sum;
    out.r[a * count + i] = signs.first ? sum : double2{};
    out.d[a * count + i] = {};
    return;
  }
  const auto xa = signs.first ? cc(t.y[t.at(q, r, a)]) : t.x[t.at(q, r, a)];
  const auto ua = signs.second ? cc(t.y[t.at(p, s, a)]) : t.x[t.at(p, s, a)];
  const auto ya = signs.first ? cc(t.x[t.at(q, r, a)]) : t.y[t.at(q, r, a)];
  const auto va = signs.second ? cc(t.x[t.at(p, s, a)]) : t.y[t.at(p, s, a)];
  out.d[a * count + i] = xa * va + ya * ua;
  if (t.diagrams == diagram_set::longitudinal) return;
  double2 left{}, right{};
  for (int m = 0; m < n; ++m) {
    const auto x = signs.first ? cc(t.y[t.at(q, r, m)]) : t.x[t.at(q, r, m)];
    const auto y = signs.first ? cc(t.x[t.at(q, r, m)]) : t.y[t.at(q, r, m)];
    const auto u = signs.second ? cc(t.y[t.at(p, s, m)]) : t.x[t.at(p, s, m)];
    const auto v = signs.second ? cc(t.x[t.at(p, s, m)]) : t.y[t.at(p, s, m)];
    const auto Q = t.j[t.at(pair.x, m, a)], P = t.j[t.at(pair.y, m, a)];
    const auto mQ = t.j[t.at(pair.z, m, a)], mP = t.j[t.at(pair.w, m, a)];
    const auto density = x * v + y * u;
    left = left + (xa * (cc(P) * u + mP * v) + ua * (cc(Q) * x + mQ * y) +
                   t.j[t.at(k, a, m)] * density);
    right = right + (cc(ya) * (cc(mP) * cc(v) + P * cc(u)) +
                     cc(va) * (cc(mQ) * cc(y) + Q * cc(x)) +
                     t.j[t.at(mk, a, m)] * cc(density));
  }
  out.l[a * count + i] = left;
  out.r[a * count + i] = right;
}

__device__ inline double2 residue_at(Vertices v, int count, int row, int col,
                                     int i, Channel channel, bool opposite,
                                     double spin) {
  const int a = row * count + i;
  const int b = col * count + i;
  const auto *l = opposite ? v.r : v.l;
  const auto *r = opposite ? v.l : v.r;
  const auto db = opposite ? v.d[b] : cc(v.d[b]);
  const double scale = v.weight[i] * (channel == Channel::LL ? 1. : spin);
  double2 x, y;
  switch (channel) {
  case Channel::Normal:
    x = l[a];
    y = cc(l[b]);
    break;
  case Channel::Anomalous:
    x = l[a];
    y = r[b];
    break;
  case Channel::LL:
    x = opposite ? cc(v.d[a]) : v.d[a];
    y = db;
    break;
  case Channel::PM:
    x = cc(r[a]);
    y = db;
    break;
  case Channel::PP:
    x = l[a];
    y = db;
    break;
  }
  return (scale * x) * y;
}

__global__ void residues(Vertices v, int n, int count, int row, Channel channel,
                         bool opposite, double spin, double2 *out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int index = row + blockIdx.y;
  out[blockIdx.y * count + i] =
      residue_at(v, count, index / n, index % n, i, channel, opposite, spin);
}

// All lanes in a warp read the same pole. Reuse its inverse denominator
// for several matrix elements before advancing to the next pole.
__global__ void partial_sums(const double *energy, const double2 *residue,
                             const double2 *ws, double2 *partial, int count,
                             int nw, int rows, bool opposite) {
  __shared__ double e[tile];
  __shared__ double2 r[group][tile];
  const int start = blockIdx.z * tile;
  const int len = min(tile, count - start);
  const int lane = threadIdx.x;
  const int iw = blockIdx.x * threads + lane;
  const int row = group * blockIdx.y;
  for (int j = lane; j < len; j += threads) {
    e[j] = energy[start + j];
#pragma unroll
    for (int h = 0; h < group; ++h)
      r[h][j] =
          row + h < rows ? residue[(row + h) * count + start + j] : double2{};
  }
  __syncthreads();
  if (iw >= nw)
    return;
  const double2 w = opposite ? -1.0 * ws[iw] : ws[iw];
  double2 sums[group]{};
  for (int j = 0; j < len; ++j) {
    const double x = e[j] + w.y;
    const double y = w.x;
    const double norm = x * x + y * y;
    double2 inv;
    if (norm > 1e-280 && norm < 1e280) {
      inv = (1.0 / norm) * make_double2(x, y);
    } else {
      const double scale = fmax(fabs(x), fabs(y));
      const double u = x / scale, v = y / scale;
      const double z = 1.0 / (u * u + v * v);
      inv = make_double2((u * z) / scale, (v * z) / scale);
    }
#pragma unroll
    for (int h = 0; h < group; ++h)
      sums[h] = sums[h] + r[h][j] * inv;
  }
#pragma unroll
  for (int h = 0; h < group; ++h)
    if (row + h < rows)
      partial[((row + h) * gridDim.z + blockIdx.z) * size_t(nw) + iw] = sums[h];
}

__global__ void reduce_tiles(const double2 *partial, double2 *result, int nt,
                             int nw, bool add) {
  const int iw = blockIdx.x * threads + threadIdx.x;
  if (iw >= nw)
    return;
  const size_t i = blockIdx.y * size_t(nw) + iw;
  double2 sum = add ? result[i] : double2{};
  for (int t = 0; t < nt; ++t)
    sum = sum + partial[(blockIdx.y * nt + t) * size_t(nw) + iw];
  result[i] = sum;
}
// For real pole energy E within radius r of c, expand 1/(E-z) about c.
// With r <= |Im z|/4 the relative truncation error for each pole is at
// most (1/4)^32 = 2^-64, even on resonance. This bound is per term,
// not a relative error bound on a sum with cancellations.
constexpr int orders = 32;
constexpr int centers_per_tile = 8;
static_assert(threads == group * orders, "one lane per entry and order");
constexpr int channels = 6; // five channels and the normal one at -k

// Both normal residues and LL have the form w u u^dagger with real
// w. All moment weights and tree translations are real, so each of these
// matrices needs only its upper triangle. The frequency denominator is
// complex: restore the other triangle BEFORE evaluating the series.
struct MomentRows {
  Buffer<int3> sites; // packed row -> (channel, a, b)
  // Full row to packed row, bitwise complement for conjugate.
  Buffer<int> lookup;
  std::vector<int> host_lookup;
  int count = 0;

  void init(int n, diagram_set diagrams) {
    if (count)
      return;
    std::vector<int3> entries;
    auto &index = host_lookup;
    index.resize(channels * n * n);
    for (int ch = 0; ch < channels; ++ch) {
      if (ll_only(diagrams) && ch != int(Channel::LL)) continue;
      if (diagrams == diagram_set::decay && ch != int(Channel::Normal) &&
          ch != channels - 1) continue;
      const bool hermitian = ch == int(Channel::Normal) ||
                             ch == int(Channel::LL) || ch == channels - 1;
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
          int &row = index[(ch * n + a) * n + b];
          if (hermitian && b < a) {
            row = ~index[(ch * n + b) * n + a];
          } else {
            row = int(entries.size());
            entries.push_back(make_int3(ch, a, b));
          }
        }
    }
    sites.upload(entries.data(), entries.size());
    lookup.upload(index.data(), index.size());
    count = int(entries.size());
  }
};

__device__ double2 warp_sum(double2 value) {
  for (int offset = 16; offset; offset /= 2) {
    value.x += __shfl_down_sync(0xffffffff, value.x, offset);
    value.y += __shfl_down_sync(0xffffffff, value.y, offset);
  }
  return value;
}

// For a short cut each warp visits 256 poles in one packed row. Reuse
// the residue for all selected energies and both sides of the real axis.
template<int width>
__global__ void cut_weights(Vertices v, int rows, const int3 *sites, int count,
                            double spin, const double *omega, double delta, int nw,
                            double2 *partial) {
  const int row = blockIdx.y, lane = threadIdx.x % 32;
  const int warp = blockIdx.x * (threads / 32) + threadIdx.x / 32;
  const int stride = gridDim.x * (threads / 32);
  const auto site = sites[row];
  const bool reverse = site.x == channels - 1;
  const auto channel = reverse ? Channel::Normal : Channel(site.x);
  double2 x[width]{}, y[width]{};
  for (int i = warp * tile + lane; i < min(count, (warp+1)*tile); i += 32) {
    const auto r = residue_at(v, count, site.y, site.z, i, channel, reverse, spin);
#pragma unroll
    for (int j = 0; j < width; ++j) {
      if (j >= nw) break;
      const double d = v.e[i] - omega[j], inv = 1. / (d*d + delta*delta);
      x[j] = x[j] + (d*inv)*r;
      y[j] = y[j] + (delta*inv)*r;
    }
  }
#pragma unroll
  for (int j = 0; j < width; ++j) {
    if (j >= nw) break;
    x[j] = warp_sum(x[j]);
    y[j] = warp_sum(y[j]);
    if (!lane) {
      const int offset = 2 * (j*rows + row);
      partial[offset*stride + warp] = x[j];
      partial[(offset+1)*stride + warp] = y[j];
    }
  }
}

// One warp per packed row. Chunks from consecutive sort windows run in
// stream order, with a fixed tree within a chunk and no atomic additions.
__global__ void collect_zero(const double2 *partial, int count, double2 *out) {
  const int row = blockIdx.x, lane = threadIdx.x;
  double2 sum{};
  for (int i = lane; i < count; i += 32)
    sum = sum + partial[row * count + i];
  sum = warp_sum(sum);
  if (!lane) out[row] = out[row] + sum;
}

// Each of four warps accumulates two rows. An XOR permutation spreads
// both reads and writes across banks without padding the transpose,
// keeping the entire block within 48 KiB of static shared memory.
constexpr int segment_rows = 2 * group;
__global__ void segment_moments(Vertices v, int rows, const int3 *sites,
                                int count, const int3 *ranges,
                                const double2 *centers, double radius,
                                double spin, double2 *partial, double2 *stat) {
  __shared__ double powers[threads][orders];
  __shared__ double2 values[segment_rows][threads];
  const int lane = threadIdx.x;
  const int3 range = ranges[blockIdx.x];
  const int first = segment_rows * blockIdx.y;
  if (lane < range.y) {
    const int pole = range.x + lane;
    const double offset = (v.e[pole] - centers[range.z].x) / radius;
    // Equal-energy scattering stores its connected covariance in values
    // for the static sum only. Its retarded residue is identically zero.
    double power = stat && v.e[pole] == 0. ? 0. : 1.;
#pragma unroll
    for (int m = 0; m < orders; ++m) {
      powers[lane][m ^ (lane % orders)] = power;
      power *= offset;
    }
#pragma unroll
    for (int h = 0; h < segment_rows; ++h) {
      const int row = first + h;
      if (row < rows) {
        const int3 entry = sites[row];
        const bool reverse = entry.x == channels - 1;
        const auto ch = reverse ? Channel::Normal : Channel(entry.x);
        values[h][lane] =
            residue_at(v, count, entry.y, entry.z, pole, ch, reverse, spin);
      } else {
        values[h][lane] = {};
      }
    }
  }
  __syncthreads();
  const int h = lane / orders, m = lane % orders;
  if (first + h >= rows)
    return;
  double2 a{}, b{};
#pragma unroll 4
  for (int i = 0; i < range.y; ++i) {
    const double power = powers[i][m ^ (i % orders)];
    a = a + power * values[h][i];
    b = b + power * values[h + group][i];
  }
  partial[((first + h) * gridDim.x + blockIdx.x) * orders + m] = a;
  if (first + h + group < rows)
    partial[((first + h + group) * gridDim.x + blockIdx.x) * orders + m] = b;
  if (stat) {
    static_assert(orders == 32, "one warp per pair of rows");
    double2 x{}, y{};
    for (int i = m; i < range.y; i += orders) {
      const double e = v.e[range.x+i];
      const double factor = e == 0. ? 1. : 1. / e;
      x = x + factor * values[h][i];
      y = y + factor * values[h+group][i];
    }
    x = warp_sum(x);
    y = warp_sum(y);
    if (!m) {
      stat[(first+h)*gridDim.x + blockIdx.x] = x;
      if (first+h+group < rows)
        stat[(first+h+group)*gridDim.x + blockIdx.x] = y;
    }
  }
}

// Each interval owns its output. Intersect its segment range with the
// current chunk, continuing the sum in order across chunks and sort windows.
__global__ void collect_moments(const double2 *partial, const int2 *spans,
                                int start, int num, int first, int bins,
                                double2 *moments) {
  const int bin = first + blockIdx.x;
  const int2 span = spans[bin];
  const int row = blockIdx.y;
  const int m = threadIdx.x;
  const int index = (row * bins + bin) * orders + m;
  if (span.x == span.y)
    return;
  double2 sum = moments[index];
  for (int j = max(start, span.x); j < min(start + num, span.y); ++j)
    sum = sum + partial[(row * num + j - start) * orders + m];
  moments[index] = sum;
}

// Adjacent occupied intervals form a 4-way tree. Each parent encloses
// its children, including the gaps in a sparse or asymmetric spectrum.
// Levels share one row-major moment array, with leaves first.
constexpr int fanout = 4;
constexpr int sweep_threads = 32;
struct IntervalTree {
  std::vector<double2> boxes; // center, radius
  std::vector<int> levels;    // starting offsets plus final sentinel

  void build() {
    levels = {0, int(boxes.size())};
    while (levels.back() - levels[levels.size() - 2] > centers_per_tile) {
      const int end = levels.back();
      for (int i = levels[levels.size() - 2]; i < end; i += fanout) {
        const int stop = std::min(i + fanout, end);
        const double center = 0.5 * (boxes[i].x + boxes[stop - 1].x);
        double radius = 0;
        for (int j = i; j < stop; ++j)
          radius = std::max(radius, std::abs(boxes[j].x - center) + boxes[j].y);
        boxes.push_back(make_double2(center, radius));
      }
      levels.push_back(int(boxes.size()));
    }
  }

  // Use a parent only if the whole frequency tile is at least four
  // radii away. Leaves already satisfy the bound via the linewidth.
  void visit(int level, int i, double lo, double hi,
             std::vector<int> &out) const {
    const auto b = boxes[i];
    const double distance = std::max(lo - b.x, b.x - hi);
    if (level == 0 || distance >= 4.01 * b.y) {
      // For M terms require (radius / distance)^M <= 2^-64 across
      // the entire tile. Round each cutoff up from 2^(64/M). The
      // linewidth already guarantees the bound at M=32 for leaves.
      const double ratio = distance / b.y;
      const int terms = ratio >= 66000  ? 4
                        : ratio >= 257  ? 8
                        : ratio >= 40.5 ? 12
                        : ratio >= 16.1 ? 16
                        : ratio >= 9.25 ? 20
                        : ratio >= 6.4  ? 24
                        : ratio >= 4.9  ? 28
                                        : orders;
      // Index the final coefficient directly. All rows share the plan.
      out.push_back(i * orders + terms - 1);
      return;
    }
    const int first = levels[level - 1] + (i - levels[level]) * fanout;
    for (int j = first; j < std::min(first + fanout, levels[level]); ++j)
      visit(level - 1, j, lo, hi, out);
  }

  int select(const Complex *ws, int nw, bool opposite,
             std::vector<int> &out) const {
    const int blocks = (nw + sweep_threads - 1) / sweep_threads;
    out.resize(blocks + 1);
    const int top = int(levels.size()) - 2;
    int longest = 0;
    for (int b = 0; b < blocks; ++b) {
      const int first = b * sweep_threads;
      double lo = 1e100, hi = -1e100;
      for (int i = first; i < std::min(first + sweep_threads, nw); ++i) {
        const double w = opposite ? ws[i].imag() : -ws[i].imag();
        lo = std::min(lo, w);
        hi = std::max(hi, w);
      }
      out[b] = int(out.size());
      for (int i = levels[top]; i < levels.back(); ++i)
        visit(top, i, lo, hi, out);
      longest = std::max(longest, int(out.size()) - out[b]);
    }
    out[blocks] = int(out.size());
    return (longest + centers_per_tile - 1) / centers_per_tile;
  }
};

// One warp translates several rows with the same binomial weights.
constexpr int merge_warps = 6;
constexpr int rows_per_warp = 4;
constexpr int merge_rows = merge_warps * rows_per_warp;
// For a child centered at c with radius r, the parent's normalized
// coordinate is (c-C)/R + (r/R)*(E-c)/r. The binomial transform is
// exact through each stored degree, with no additional series truncation.
__global__ void merge_moments(const double2 *boxes, double2 *moments,
                              const double *choose, int stride, int rows,
                              int children, int parents) {
  __shared__ double2 values[merge_rows][orders];
  __shared__ double powers[2][orders];
  const int h = threadIdx.y, m = threadIdx.x;
  const int first_row = blockIdx.y * merge_rows + h * rows_per_warp;
  const int parent = parents + blockIdx.x;
  const double2 box = boxes[parent];
  const int first = children + fanout * int(blockIdx.x);
  double2 sum[rows_per_warp]{};
  for (int i = first; i < min(first + fanout, parents); ++i) {
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
      const int row = first_row + r;
      values[h * rows_per_warp + r][m] =
          row < rows ? moments[(row * stride + i) * orders + m] : double2{};
    }
    if (h < 2) {
      const double2 child = boxes[i];
      double x = (h == 0 ? child.x - box.x : child.y) / box.y;
      double v = 1.;
#pragma unroll
      for (int bit = 1; bit < orders; bit *= 2) {
        if (m & bit)
          v *= x;
        x *= x;
      }
      powers[h][m] = v;
    }
    __syncthreads();
    if (first_row < rows)
      for (int j = 0; j <= m; ++j) {
        const double weight =
            choose[j * orders + m] * powers[0][m - j] * powers[1][j];
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r)
          sum[r] = sum[r] + weight * values[h * rows_per_warp + r][j];
      }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < rows_per_warp; ++r) {
    const int row = first_row + r;
    if (row < rows)
      moments[(row * stride + parent) * orders + m] = sum[r];
  }
}

// Horner evaluation for a frequency tile. On momentum reversal LL and
// anomalous residues transpose, and the two mixed residues swap and
// conjugate. Both the energy and the weight change sign.
__global__ void evaluate_moments(const double2 *centers, const double2 *moments,
                                 int stride, const int *visits,
                                 const int *lookup, int n, Channel channel,
                                 bool opposite, const double2 *ws, int nw,
                                 double2 *partial) {
  __shared__ double2 c[centers_per_tile];
  __shared__ int degree[centers_per_tile];
  __shared__ double2 a[group][centers_per_tile][orders];
  const int start = visits[blockIdx.x] + centers_per_tile * blockIdx.z;
  const int len = min(centers_per_tile, max(0, visits[blockIdx.x + 1] - start));
  const int lane = threadIdx.x;
  const int first = group * blockIdx.y;
  const int elements = n * n;
  int ch = static_cast<int>(channel);
  bool transpose = false, conjugate = false;
  if (opposite) {
    if (channel == Channel::Normal)
      ch = channels - 1;
    else if (channel == Channel::LL || channel == Channel::Anomalous)
      transpose = true;
    else {
      ch = static_cast<int>(channel == Channel::PM ? Channel::PP : Channel::PM);
      conjugate = true;
    }
  }
  int packed[group];
#pragma unroll
  for (int h = 0; h < group; ++h) {
    int index = first + h;
    if (transpose)
      index = (index % n) * n + index / n;
    packed[h] = first + h < elements ? lookup[ch * elements + index] : 0;
  }
  if (lane < len) {
    const int last = visits[start + lane];
    c[lane] = centers[last / orders];
    degree[lane] = last % orders;
  }
  for (int j = lane; j < len * orders; j += sweep_threads) {
    const int last = visits[start + j / orders];
    if (j % orders > last % orders)
      continue;
    const int id = last / orders;
#pragma unroll
    for (int h = 0; h < group; ++h) {
      const int row = packed[h] < 0 ? ~packed[h] : packed[h];
      const double2 v = moments[(row * stride + id) * orders + j % orders];
      a[h][j / orders][j % orders] = (conjugate != (packed[h] < 0)) ? cc(v) : v;
    }
  }
  __syncthreads();
  const int iw = blockIdx.x * sweep_threads + lane;
  if (iw >= nw)
    return;
  const auto w = opposite ? -1. * ws[iw] : ws[iw];
  double2 sums[group]{};
  for (int j = 0; j < len; ++j) {
    const int top = degree[j];
    const double x = c[j].x + w.y, y = w.x;
    const double2 inv = (1. / (x * x + y * y)) * make_double2(x, y);
    const double2 u = -c[j].y * inv;
    double2 p[group];
#pragma unroll
    for (int h = 0; h < group; ++h)
      p[h] = a[h][j][top];
#pragma unroll 4
    for (int m = top - 1; m >= 0; --m) {
#pragma unroll
      for (int h = 0; h < group; ++h)
        p[h] = a[h][j][m] + p[h] * u;
    }
#pragma unroll
    for (int h = 0; h < group; ++h)
      sums[h] = sums[h] + p[h] * inv;
  }
#pragma unroll
  for (int h = 0; h < group; ++h)
    if (first + h < elements)
      partial[((first + h) * gridDim.z + blockIdx.z) * size_t(nw) + iw] =
          sums[h];
}
// Fixed-size blocks stream the triangle of mode pairs. Adjacent threads
// cover consecutive j, with no workspace proportional to the pair count.
template<class T>
__global__ void sum_cubic(free_sum::tables<T> data, size_t count, T *out) {
  __shared__ T partial[threads];
  const unsigned lane = threadIdx.x;
  T sum{}, error{};
  for (size_t i=blockIdx.x; i<count; i+=gridDim.x)
    for (size_t j=lane; j<=i; j+=threads) {
      const T term = data.pair(i,j)-error;
      const T next = sum+term;
      error = (next-sum)-term;
      sum = next;
    }
  partial[lane] = sum;
  __syncthreads();
  for (int stride=threads/2; stride; stride/=2) {
    if (lane < stride) partial[lane] += partial[lane+stride];
    __syncthreads();
  }
  if (!lane) out[blockIdx.x] = partial[0];
}
} // namespace

template<class T>
T free_sum::cuda_sum(tables<T> data, size_t count) {
  Buffer<mode<T>> modes;
  Buffer<leg> legs;
  Buffer<T> sums;
  modes.upload(data.modes,count);
  legs.upload(data.legs,count*data.n);
  data.modes = modes.data;
  data.legs = legs.data;
  const int blocks = int(std::min<size_t>(count,65535));
  sums.reserve(blocks);
  sum_cubic<<<blocks,threads>>>(data,count,sums.data);
  check(cudaGetLastError(),"three-magnon free energy");
  std::vector<T> rows(blocks);
  check(cudaMemcpy(rows.data(),sums.data,blocks*sizeof(T),cudaMemcpyDeviceToHost),
        "download three-magnon free energy");
  accumulator<T> total;
  for (T row : rows) total.add(row);
  return total.value();
}

template double free_sum::cuda_sum(free_sum::tables<double>, size_t);
template free_sum::jet free_sum::cuda_sum(free_sum::tables<free_sum::jet>, size_t);

struct quartic_fft::implementation {
  const int nk;
  cufftHandle plan{};
  Buffer<double2> kernels, work;

  implementation(int a, int b, int c, size_t pairs) : nk(a*b*c) {
    kernels.reserve(pairs*nk);
    work.reserve(nk);
    check_fft(cufftPlan3d(&plan,a,b,c,CUFFT_Z2Z), "quartic FFT plan");
  }
  ~implementation() { cufftDestroy(plan); }
};

quartic_fft::quartic_fft(int a, int b, int c, size_t pairs, int)
    : data(std::make_unique<implementation>(a,b,c,pairs)) {}
quartic_fft::~quartic_fft() = default;

void quartic_fft::prepare(size_t pair, const Complex *exchange) {
  const size_t offset = pair*data->nk;
  data->kernels.upload_at(offset,exchange,data->nk);
  auto *kernel = data->kernels.data + offset;
  check_fft(cufftExecZ2Z(data->plan,kernel,kernel,CUFFT_FORWARD), "quartic exchange FFT");
}

void quartic_fft::convolve(size_t pair, Complex *field) {
  const int nk = data->nk;
  data->work.upload(field,nk);
  auto *work = data->work.data;
  check_fft(cufftExecZ2Z(data->plan,work,work,CUFFT_FORWARD), "quartic covariance FFT");
  // One factor of nk for the inverse transform, one for the momentum average.
  multiply_fft<<<1+(nk-1)/threads,threads>>>(work,data->kernels.data+pair*nk,nk,
                                            1./(double(nk)*nk));
  check(cudaGetLastError(),"quartic Fourier product");
  check_fft(cufftExecZ2Z(data->plan,work,work,CUFFT_INVERSE), "inverse quartic FFT");
  check(cudaMemcpy(field,work,nk*sizeof(Complex),cudaMemcpyDeviceToHost),
        "download quartic convolution");
}

struct Device::Impl {
  int n, nk, k = -1, mk = -1;
  double spin;
  size_t branch = 0, cached = size_t(-1);
  diagram_set diagrams = diagram_set::full;
  double temperature = 0.;
  bool classical = false;
  Buffer<double> energies, e, weight, occupation, cut_frequencies;
  std::vector<double> cut_grid;
  std::vector<Complex> cut_values;
  double cut_delta = 0.;
  std::vector<Complex> cut_series(Channel channel, bool opposite,
                                  const std::vector<Complex> &ws) const;
  size_t pole_count() const {
    return (temperature > 0. && diagrams != diagram_set::density ? 4 : 2) * branch;
  }
  Buffer<int4> pairs;
  Buffer<double2> x, y, j, l, r, d, residue, frequencies, partial, result;
  // A stable counting sort packs poles into intervals. Only pole indices
  // are reordered. The GPU still evaluates each original energy and vertex.
  std::vector<double> host_e;
  std::vector<int> host_pairs;
  Buffer<int> permutation;
  Buffer<int3> ranges;
  Buffer<int2> spans;
  IntervalTree tree;
  MomentRows layout;
  Buffer<int> visits;
  Buffer<double> choose;
  Buffer<double2> centers;
  Buffer<double2> moments;
  Buffer<double2> zero_partial, zero_sum;
  std::vector<Complex> zero;
  int bins = 0;
  bool axis_safe = false;
  double radius = 0;
  const bool direct = [] {
    const char *value = std::getenv("SW_DIRECT_SUM");
    return value && std::string(value) == "1";
  }();

  void prepare_moments(double requested);
  bool use_moments(size_t count, double width, bool shared);
  std::vector<Complex> series(Channel channel, bool opposite,
                              const std::vector<Complex> &ws);
  std::vector<Complex> static_series(Channel channel, bool opposite, size_t count);
};

void Device::Impl::prepare_moments(double requested) {
  solver_profile::Timer profile;
  MomentProfile kernels;
  cut_grid.clear();
  bins = 0;
  zero.clear();
  radius = requested;
  layout.init(n, diagrams);
  const int rows = layout.count;
  const size_t total = pole_count();
  const double width = 1.92 * radius; // leave room for center rounding
  // Distant intervals are evaluated in groups, so even relatively sparse
  // leaf bins can pay for themselves across a full frequency sweep.
  const int max_bins = std::min(
      total / 4, (size_t(256) << 20) / (rows * orders * sizeof(double2)));
  const int max_index = 4 * max_bins;

  // The pole count can exceed INT_MAX. Only the indices within one
  // counting-sort window need to fit in int. Both arrays together use
  // at most 32 MiB, independent of the size of the momentum grid.
  const size_t window = std::min(total, (size_t(32) << 20) / (2 * sizeof(int)));
  const char *value = std::getenv("SW_TRACE_SUM");
  const bool trace = value && std::string(value) == "1";
  std::vector<int> keys(window), order(window);
  std::vector<int> slot(2 * max_index + 1, -1);
  auto key = [&](size_t i) -> int {
    const signed_pair signs(diagrams == diagram_set::density ? 2 + int(i >= branch)
                            : temperature > 0. ? int(i / branch) : int(i >= branch));
    const size_t pole = temperature > 0. ? i % branch : (i >= branch ? i - branch : i);
    const size_t pair = 4 * (pole / (n * n));
    const int q = host_pairs[pair + (signs.first ? 2 : 0)];
    const int p = host_pairs[pair + (signs.second ? 3 : 1)];
    const double energy = signs.energy(host_e[size_t(q) * n + (pole / n) % n],
                                       host_e[size_t(p) * n + pole % n]);
    const double bin = std::floor(energy / width + 0.5);
    if (!(std::abs(bin) <= max_index &&
          std::abs(energy - bin * width) <= radius))
      return -1;
    return int(bin) + max_index;
  };

  // Discover a common, ordered set of centers across all windows. Retain
  // the first window's keys to avoid a second pass on smaller grids.
  int occupied = 0;
  for (size_t i = 0; i < total; ++i) {
    const int id = key(i);
    if (id < 0) {
      if (trace)
        std::fprintf(stderr, "CUDA direct sum, pole outside interval grid\n");
      return;
    }
    if (slot[id] < 0) {
      if (++occupied > max_bins) {
        if (trace)
          std::fprintf(stderr, "CUDA direct sum, more than %d occupied bins\n",
                       max_bins);
        return;
      }
      slot[id] = 0;
    }
    if (i < window)
      keys[i] = id;
  }
  auto &c = tree.boxes;
  c.clear();
  c.reserve(occupied * 2);
  for (int id = 0; id <= 2 * max_index; ++id) {
    if (slot[id] >= 0) {
      slot[id] = int(c.size());
      c.push_back(make_double2((id - max_index) * width, radius));
    }
  }

  // At T=0 the entire imaginary axis can be far from every leaf.
  axis_safe = temperature == 0. && std::all_of(c.begin(), c.end(),
      [](double2 b) { return std::abs(b.x) >= 4.01 * b.y; });
  tree.build();
  profile.split("prepare.discover");
  centers.upload(c.data(), c.size());
  const size_t coefficients = c.size() * rows * orders;
  if (trace)
    std::fprintf(stderr,
                 "CUDA moments, %zu poles in %zu sort windows, %d bins, "
                 "%.2f MiB host sort arrays, %.2f MiB device moments\n",
                 total, (total + window - 1) / window, occupied,
                 2 * window * sizeof(int) / 1048576.,
                 coefficients * sizeof(double2) / 1048576.);
  moments.reserve(coefficients);
  check(cudaMemset(moments.data, 0, coefficients * sizeof(double2)),
        "clear moments");
  if (tree.levels.size() > 2 && !choose.data) {
    double table[orders * orders]{};
    for (int m = 0; m < orders; ++m) {
      table[m] = 1.;
      for (int j = 1; j <= m; ++j)
        table[j * orders + m] = table[(j - 1) * orders + m] * (m - j + 1) / j;
    }
    choose.upload(table, orders * orders);
  }

  // A segment still sums up to 128 poles in the original order. Group
  // more segments into a launch without growing partials past 64 MiB.
  const size_t max_pieces = window / threads + occupied;
  const int segments =
      int(std::min({max_pieces, size_t(1024),
                    (size_t(64) << 20) / (rows * orders * sizeof(double2))}));
  partial.reserve(segments * rows * orders);
  if (temperature > 0.) {
    zero_partial.reserve(segments * rows);
    zero_sum.reserve(rows);
    check(cudaMemset(zero_sum.data, 0, rows * sizeof(double2)), "clear static sum");
  }
  // In natural order the n*n band pairs for one internal momentum
  // share eigenvectors and exchange matrices. Scatter their vertices
  // into energy order once per window. When space is tight, gather
  // the same poles a chunk at a time in the original sorted order.
  const size_t chunk_cap = std::min(size_t(segments * threads), window);
  const size_t vertex_bytes = 2 * sizeof(double) + (ll_only(diagrams) ? 1 : 3) * n * sizeof(double2);
  bool scatter = window == chunk_cap || d.reserved() >= n * window;
  if (!scatter) {
    size_t available, capacity;
    check(cudaMemGetInfo(&available, &capacity), "query CUDA vertex space");
    scatter = window * vertex_bytes <= available / 8;
  }
  // Allow the low-memory path to be exercised on a large device too.
  const char *gather = std::getenv("SW_VERTEX_GATHER");
  if (gather && std::string(gather) == "1")
    scatter = false;
  const size_t cap = scatter ? window : chunk_cap;
  if (trace)
    std::fprintf(stderr, "CUDA vertex %s, %.2f MiB workspace\n",
                 scatter ? "scatter" : "gather", cap * vertex_bytes / 1048576.);
  e.reserve(cap);
  weight.reserve(cap);
  if (!ll_only(diagrams)) {
    l.reserve(cap * n);
    r.reserve(cap * n);
  }
  d.reserve(cap * n);

  // A synchronous host upload between launches would drain the stream.
  // Stage whole windows first, then enqueue the final group so CUDA can
  // run while the host computes the static self-energies. A smaller
  // staging budget just requires more groups, never a direct-sum fallback.
  const size_t windows = (total + window - 1) / window;
  size_t slots = 1;
  if (windows > 1) {
    size_t available, capacity;
    check(cudaMemGetInfo(&available, &capacity), "query CUDA staging space");
    const size_t bytes = window * sizeof(int) + max_pieces * sizeof(int3) +
                         occupied * sizeof(int2);
    const size_t budget = std::min(size_t(256) << 20, available / 8);
    slots = std::min(windows, std::max(size_t(1), budget / bytes));
  }
  permutation.reserve(std::min(total, slots * window));
  ranges.reserve(slots * max_pieces);
  spans.reserve(slots * occupied);
  struct Chunk {
    size_t base, slot;
    int start, num, begin, count, first, bins;
  };
  std::vector<Chunk> queue;
  size_t next_slot = 0;
  const Tables tables{n, energies.data, x.data, y.data, j.data,
                      occupation.data, temperature, false, diagrams, classical, temperature > 0.};
  Vertices v{e.data, weight.data, l.data, r.data, d.data};
  cached = size_t(-1);

  std::vector<int> offsets(occupied + 1);
  std::vector<int2> limits(occupied);
  std::vector<int3> pieces;
  for (size_t base = 0; base < total; base += window) {
    const int len = int(std::min(window, total - base));
    std::fill(offsets.begin(), offsets.end(), 0);
    for (int i = 0; i < len; ++i) {
      const int id = base == 0 ? keys[i] : key(base + i);
      keys[i] = slot[id];
      ++offsets[keys[i] + 1];
    }
    pieces.clear();
    for (int bin = 0; bin < occupied; ++bin) {
      const int size = offsets[bin + 1];
      offsets[bin + 1] += offsets[bin];
      const int first = pieces.size();
      for (int offset = 0; offset < size; offset += threads)
        pieces.push_back(make_int3(offsets[bin] + offset,
                                   std::min(size - offset, threads), bin));
      limits[bin] = make_int2(first, pieces.size());
    }
    if (scatter) {
      for (int i = 0; i < len; ++i)
        order[i] = offsets[keys[i]]++;
    } else {
      for (int i = 0; i < len; ++i)
        order[offsets[keys[i]]++] = i;
    }
    const size_t pos = next_slot++;
    spans.upload_at(pos * occupied, limits.data(), limits.size());
    permutation.upload_at(pos * window, order.data(), len);
    for (int start = 0; start < int(pieces.size()); start += segments) {
      const int num = std::min(segments, int(pieces.size()) - start);
      auto *chunk = pieces.data() + start;
      const int begin = chunk[0].x, first = chunk[0].z;
      const int count = chunk[num - 1].x + chunk[num - 1].y - begin;
      for (int h = 0; h < num; ++h)
        chunk[h].x -= begin;
      queue.push_back({base, pos, start, num, begin, count, first,
                       chunk[num - 1].z - first + 1});
    }
    ranges.upload_at(pos * max_pieces, pieces.data(), pieces.size());
    // Put any short group first to maximize overlap on the last group.
    if ((windows - base / window - 1) % slots != 0)
      continue;
    for (const auto &q : queue) {
      const int stride =
          scatter ? int(std::min(window, total - q.base)) : q.count;
      const int offset = scatter ? q.begin : 0;
      kernels.mark(0);
      if (!scatter || q.start == 0) {
        vertices<<<dim3((stride + threads - 1) / threads, n), threads>>>(
            tables, k, mk, pairs.data, branch, q.base, stride, 1. / nk, v,
            permutation.data + q.slot * window + (scatter ? 0 : q.begin),
            scatter);
        check(cudaGetLastError(), "ordered vertices");
      }
      kernels.mark(1);
      segment_moments<<<dim3(q.num, (rows + segment_rows - 1) / segment_rows),
                        threads>>>(v.slice(offset), rows, layout.sites.data,
                                   stride,
                                   ranges.data + q.slot * max_pieces + q.start,
                                   centers.data, radius, spin, partial.data, zero_partial.data);
      check(cudaGetLastError(), "segment_moments");
      kernels.mark(2);
      collect_moments<<<dim3(q.bins, rows), orders>>>(
          partial.data, spans.data + q.slot * occupied, q.start, q.num, q.first,
          c.size(), moments.data);
      check(cudaGetLastError(), "collect_moments");
      if (temperature > 0.) {
        collect_zero<<<rows,32>>>(zero_partial.data, q.num, zero_sum.data);
        check(cudaGetLastError(), "collect_zero");
      }
      kernels.mark(3);
    }
    queue.clear();
    next_slot = 0;
  }
  profile.split("prepare.sort_and_kernels");
  kernels.report();
  for (size_t level = 1; level + 1 < tree.levels.size(); ++level) {
    const int parents = tree.levels[level];
    const int count = tree.levels[level + 1] - parents;
    merge_moments<<<dim3(count, (rows + merge_rows - 1) / merge_rows),
                    dim3(orders, merge_warps)>>>(
        centers.data, moments.data, choose.data, c.size(), rows,
        tree.levels[level - 1], parents);
    check(cudaGetLastError(), "merge_moments");
  }
  if (solver_profile::events()) {
    check(cudaStreamSynchronize(0), "profile tree");
    profile.split("prepare.merge");
  }
  bins = occupied;
}

bool Device::Impl::use_moments(size_t count, double width, bool shared) {
  if (direct || n > 8 || branch < 4096 || !(width >= 1e-100 && width <= 1e100))
    return false;
  if (radius != width * 0.25 && !(temperature > 0. && bins && radius < width * 0.25)) {
    // An isolated self-energy pays for all six channels but consumes only
    // one. Keep short queries direct unless the response shares the build.
    // An already prepared table can serve even a single on-shell frequency.
    if (count < (shared ? 32 : 128))
      return false;
    prepare_moments(width * 0.25);
  }
  return bins != 0;
}

void Device::prepare_sweep(size_t count, double delta) {
  impl->use_moments(count, std::abs(delta), true);
}

std::vector<Complex> Device::Impl::static_series(Channel channel, bool opposite,
                                               size_t count) {
  if (zero.empty()) {
    zero.resize(layout.count);
    check(cudaMemcpy(zero.data(), zero_sum.data, zero.size() * sizeof(Complex),
                     cudaMemcpyDeviceToHost), "download static sum");
  }
  const residue_map map(channel, opposite);
  std::vector<Complex> out(size_t(n)*n*count);
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b) {
      const int row = layout.host_lookup[map.index(a,b,n)];
      const Complex z = zero[row < 0 ? ~row : row];
      std::fill_n(out.data() + (a*n+b)*count, count,
                  map.conjugate != (row < 0) ? std::conj(z) : z);
    }
  return out;
}

std::vector<Complex> Device::Impl::series(Channel channel, bool opposite,
                                          const std::vector<Complex> &ws) {
  if (ws.empty())
    return {};
  const bool on_axis = bins && axis_safe && std::all_of(ws.begin(), ws.end(),
      [](Complex z) { return z.imag() == 0.; });
  double min_width = 1e100;
  for (auto w : ws) {
    if (on_axis) break;
    if (!(std::abs(w.real()) >= 1e-100 && std::abs(w.real()) <= 1e100 &&
          std::abs(w.imag()) <= 1e100))
      return {};
    min_width = std::min(min_width, std::abs(w.real()));
  }
  if (!on_axis && !use_moments(ws.size(), min_width, false))
    return {};

  const int rows = n * n;
  const int worst_tiles = (bins + centers_per_tile - 1) / centers_per_tile;
  const int nf = std::min(ws.size(), (size_t(1) << 21) / rows / worst_tiles);
  result.reserve(size_t(rows) * nf);
  std::vector<Complex> output(size_t(rows) * ws.size());
  std::vector<int> ids;
  for (size_t start = 0; start < ws.size(); start += nf) {
    const int nw = std::min(size_t(nf), ws.size() - start);
    const int nt = tree.select(ws.data() + start, nw, opposite, ids);
    partial.reserve(size_t(rows) * nt * nw);
    visits.upload(ids.data(), ids.size());
    frequencies.upload(ws.data() + start, nw);
    const int blocks = (nw + sweep_threads - 1) / sweep_threads;
    evaluate_moments<<<dim3(blocks, (rows + group - 1) / group, nt),
                       sweep_threads>>>(
        centers.data, moments.data, tree.boxes.size(), visits.data,
        layout.lookup.data, n, channel, opposite, frequencies.data, nw,
        partial.data);
    check(cudaGetLastError(), "evaluate_moments");
    reduce_tiles<<<dim3((nw + threads - 1) / threads, rows), threads>>>(
        partial.data, result.data, nt, nw, false);
    check(cudaGetLastError(), "reduce moment tiles");
    check(cudaMemcpy2D(output.data() + start, ws.size() * sizeof(Complex),
                       result.data, nw * sizeof(double2), nw * sizeof(double2),
                       rows, cudaMemcpyDeviceToHost),
          "download moment sum");
  }
  return output;
}

Device::Device(int n, int nk, double spin, const double *energies,
               const Complex *x, const Complex *y, const Complex *j,
               double temperature, const double *occupation, diagram_set diagrams, bool classical)
    : impl(std::make_unique<Impl>()) {
  auto &b = *impl;
  b.n = n;
  b.nk = nk;
  b.spin = spin;
  b.temperature = temperature;
  b.classical = classical;
  b.diagrams = diagrams;
  if (temperature > 0.) {
    if (!occupation)
      throw std::invalid_argument("Missing Bose occupations.");
    b.occupation.upload(occupation, size_t(nk) * n);
  }
  b.host_e.assign(energies, energies + size_t(nk) * n);
  b.energies.upload(energies, size_t(nk) * n);
  b.x.upload(x, size_t(nk) * n * n);
  if (diagrams != diagram_set::density)
    b.y.upload(y, size_t(nk) * n * n);
  if (!ll_only(diagrams))
    b.j.upload(j, size_t(nk) * n * n);
}
Device::~Device() = default;

int Device::moment_bins() const { return impl->bins; }

bool Device::contains(int k) const { return impl->k == k || impl->mk == k; }

void Device::select(int k, int mk, const std::vector<int> &pairs) {
  auto &b = *impl;
  b.bins = 0;
  b.zero.clear();
  b.radius = 0.;
  b.cut_grid.clear();
  b.host_pairs = pairs;
  b.pairs.upload(pairs.data(), pairs.size() / 4);
  b.k = k;
  b.mk = mk;
  b.branch = (pairs.size() / 4) * b.n * b.n;
  b.cached = size_t(-1);
}

bool Device::prepare_cut(int k, const std::vector<double> &ws, double delta) {
  auto &b = *impl;
  if (b.direct || b.temperature != 0. || ws.empty() || ws.size() > 4)
    return false;
  if (b.bins && b.radius == delta * .25) return true;
  const int n = b.n, nw = int(ws.size());
  // Keep row indices and the y launch dimension in range. Larger cells
  // use the normal row-windowed sum.
  if (size_t(n)*n*channels > 65535) return false;
  b.layout.init(n, b.diagrams);
  const int rows = b.layout.count, outputs = 2 * rows * nw;
  constexpr int warps = threads / 32;
  // Bound each leg array at 16 MiB and partial sums at 32 MiB. Stream
  // consecutive pole ranges into the same output in fixed order.
  constexpr size_t budget = size_t(1) << 20;
  const size_t total = b.pole_count();
  const int cap = int(std::min({total, budget/n, (2*budget/outputs/warps)*warps*tile}));
  if (!cap) return false;
  const int span = warps*tile;
  b.cut_grid.clear();
  b.bins = 0;
  b.radius = 0.;
  b.cached = size_t(-1);
  auto omega = ws;
  if (k != b.k)
    for (auto &w : omega) w = -w;
  b.cut_frequencies.upload(omega.data(), nw);
  if (!ll_only(b.diagrams)) {
    b.l.reserve(cap*n);
    b.r.reserve(cap*n);
  }
  b.d.reserve(cap*n);
  b.e.reserve(cap);
  b.weight.reserve(cap);
  b.partial.reserve(size_t(outputs) * ((cap+span-1)/span) * warps);
  b.result.reserve(outputs);
  check(cudaMemset(b.result.data, 0, outputs*sizeof(double2)), "clear cut sums");
  const Tables tables{n, b.energies.data, b.x.data, b.y.data, b.j.data,
                      b.occupation.data, 0., false, b.diagrams, false};
  Vertices v{b.e.data, b.weight.data, b.l.data, b.r.data, b.d.data};
  for (size_t start = 0; start < total; start += cap) {
    const int count = int(std::min(size_t(cap), total-start));
    const int blocks = (count+span-1)/span;
    vertices<<<dim3((count+threads-1)/threads, n), threads>>>(
        tables, b.k, b.mk, b.pairs.data, b.branch, start, count, 1./b.nk, v);
    check(cudaGetLastError(), "cut vertices");
    if (nw == 1)
      cut_weights<1><<<dim3(blocks, rows), threads>>>(
          v, rows, b.layout.sites.data, count, b.spin, b.cut_frequencies.data, delta, nw, b.partial.data);
    else
      cut_weights<4><<<dim3(blocks, rows), threads>>>(
          v, rows, b.layout.sites.data, count, b.spin, b.cut_frequencies.data, delta, nw, b.partial.data);
    check(cudaGetLastError(), "cut weights");
    collect_zero<<<outputs,32>>>(b.partial.data, blocks*warps, b.result.data);
    check(cudaGetLastError(), "collect cut sums");
  }
  b.cut_values.resize(outputs);
  check(cudaMemcpy(b.cut_values.data(), b.result.data, outputs*sizeof(Complex),
                   cudaMemcpyDeviceToHost), "download cut sums");
  b.cut_delta = delta;
  b.cut_grid = std::move(omega);
  return true;
}

std::vector<Complex> Device::Impl::cut_series(Channel channel, bool opposite,
                                              const std::vector<Complex> &ws) const {
  const size_t nw = cut_grid.size();
  if (ws.size() != nw && ws.size() != 2*nw) return {};
  auto matches = [&](bool reverse) {
    for (size_t i = 0; i < ws.size(); ++i)
      if (std::abs(ws[i].real()) != cut_delta ||
          cut_grid[i % nw] != (reverse ? ws[i].imag() : -ws[i].imag()))
        return false;
    return true;
  };
  // At a self-inverse k the second Nambu block still requests -omega.
  if (!matches(opposite)) {
    if (k != mk || !matches(!opposite)) return {};
    opposite = !opposite;
  }
  residue_map map(channel, opposite);
  std::vector<Complex> out(size_t(n)*n*ws.size());
  for (int a = 0; a < n; ++a)
    for (int j = 0; j < n; ++j) {
      const int index = layout.host_lookup[map.index(a,j,n)];
      for (size_t i = 0; i < ws.size(); ++i) {
        const int row = (i%nw)*layout.count + (index < 0 ? ~index : index);
        auto x = cut_values[2*row], y = cut_values[2*row+1];
        if (map.conjugate != (index < 0)) {
          x = std::conj(x);
          y = std::conj(y);
        }
        const double sign = (opposite != (ws[i].real() < 0.)) ? -1. : 1.;
        out[(a*n+j)*ws.size()+i] = x + Complex(-sign*y.imag(), sign*y.real());
      }
    }
  return out;
}

std::vector<Complex> Device::sum(Channel channel, int k,
                                 const std::vector<Complex> &ws) {
  auto &b = *impl;
  const int n = b.n, elements = n * n;
  const bool opposite = k != b.k;
  const bool is_static = b.temperature > 0. && !ws.empty() &&
      std::all_of(ws.begin(), ws.end(), [](Complex z) { return z == Complex{}; });
  if (!b.cut_grid.empty()) {
    auto result = b.cut_series(channel, opposite, ws);
    if (!result.empty()) return result;
  }
  if (is_static && b.bins)
    return b.static_series(channel, opposite, ws.size());
  auto accelerated = b.series(channel, opposite, ws);
  if (!accelerated.empty())
    return accelerated;
  const Tables tables{n, b.energies.data, b.x.data, b.y.data, b.j.data,
                      b.occupation.data, b.temperature, is_static, b.diagrams, b.classical};
  size_t first = 0, total = b.pole_count();
  if (b.diagrams == diagram_set::decay) {
    first = opposite ? b.branch : 0;
    total = b.branch;
  } else if (b.diagrams == diagram_set::thermal && channel != Channel::Normal) {
    first = 2 * b.branch;
    total = 2 * b.branch;
  }
  // Bound each site-vector and residue buffer to 16 MiB, and partial sums
  // to 32 MiB. Only the final sum of all pole chunks crosses back to host.
  constexpr size_t budget = (size_t(1) << 20);
  const int cap = std::min({size_t(16384), total, budget / n});
  const int nt = (cap + tile - 1) / tile;
  const int nf = std::min(ws.size(), 2 * budget / nt);
  const int rows = std::min(
      {size_t(elements), budget / cap, 2 * budget / nt / nf, size_t(65535)});
  if (!ll_only(b.diagrams)) {
    b.l.reserve(cap * n);
    b.r.reserve(cap * n);
  }
  b.d.reserve(cap * n);
  b.e.reserve(cap);
  b.weight.reserve(cap);
  b.residue.reserve(rows * cap);
  b.partial.reserve(size_t(rows) * nt * nf);
  b.result.reserve(size_t(rows) * nf);
  Vertices v{b.e.data, b.weight.data, b.l.data, b.r.data, b.d.data};
  std::vector<Complex> output(size_t(elements) * ws.size());
  for (size_t w0 = 0; w0 < ws.size(); w0 += nf) {
    const int nw = std::min(size_t(nf), ws.size() - w0);
    const int blocks = (nw + threads - 1) / threads;
    b.frequencies.upload(ws.data() + w0, nw);
    for (int row = 0; row < elements; row += rows) {
      const int nr = std::min(rows, elements - row);
      for (size_t start = 0; start < total; start += cap) {
        const int count = std::min(size_t(cap), total - start);
        const int tiles = (count + tile - 1) / tile;
        const int nb = (count + threads - 1) / threads;
        if (is_static || b.cached != first + start) {
          vertices<<<dim3(nb, n), threads>>>(tables, b.k, b.mk, b.pairs.data,
                                             b.branch, first + start, count, 1. / b.nk,
                                             v);
          check(cudaGetLastError(), "vertices");
          b.cached = is_static ? size_t(-1) : first + start;
        }
        residues<<<dim3(nb, nr), threads>>>(v, n, count, row, channel, opposite,
                                            b.spin, b.residue.data);
        check(cudaGetLastError(), "residues");
        partial_sums<<<dim3(blocks, (nr + group - 1) / group, tiles),
                       threads>>>(v.e, b.residue.data, b.frequencies.data,
                                  b.partial.data, count, nw, nr, opposite);
        check(cudaGetLastError(), "partial_sums");
        reduce_tiles<<<dim3(blocks, nr), threads>>>(
            b.partial.data, b.result.data, tiles, nw, start != 0);
        check(cudaGetLastError(), "reduce_tiles");
      }
      check(cudaMemcpy2D(output.data() + row * ws.size() + w0,
                         ws.size() * sizeof(Complex), b.result.data,
                         nw * sizeof(double2), nw * sizeof(double2), nr,
                         cudaMemcpyDeviceToHost),
            "download pole sum");
    }
  }
  return output;
}
} // namespace bubbles
