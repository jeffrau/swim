#include <cuda_runtime.h>
#include "raman_lines.hpp"
#include <stdexcept>
#include <string>

namespace swim::raman_detail {
namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA Raman sum: ") + cudaGetErrorString(error));
}

template<class T>
struct buffer {
  T *ptr = nullptr;
  explicit buffer(size_t size) { check(cudaMalloc(&ptr, size*sizeof(T))); }
  buffer(const buffer &) = delete;
  ~buffer() { cudaFree(ptr); }
};

// One block per output bin. All 36 entries share the same line profile.
// Each warp sums a fixed subsequence, then a fixed order across warps.
constexpr int workers = 128;
__global__ void broaden(const line *lines, int count, const double *edges,
                         double delta, packed *output) {
  const int b = blockIdx.x, t = threadIdx.x;
  const double lo = edges[b], hi = edges[b+1];
  packed sum = {};
  for (int i = t; i < count; i += workers) {
    const double a = profile(lo,hi,lines[i].energy,delta);
#pragma unroll
    for (int j=0; j<36; ++j) sum.v[j] += a*lines[i].area.v[j];
  }
  __shared__ packed partial[workers/32];
#pragma unroll
  for (int j=0; j<36; ++j) {
    double v = sum.v[j];
    for (int step=16; step; step/=2)
      v += __shfl_down_sync(0xffffffffu,v,step);
    if (t%32 == 0) partial[t/32].v[j] = v;
  }
  __syncthreads();
  if (t<36) {
    double v = 0.;
    for (int w=0; w<workers/32; ++w) v += partial[w].v[t];
    output[b].v[t] = v;
  }
}
} // namespace

void broaden_cuda(const line *lines, int count, const double *edges,
                  int bins, double delta, packed *output) {
  buffer<line> device_lines(count);
  buffer<double> device_edges(size_t(bins)+1);
  buffer<packed> result(bins);
  check(cudaMemcpy(device_lines.ptr, lines, count*sizeof(line), cudaMemcpyHostToDevice));
  check(cudaMemcpy(device_edges.ptr, edges, (size_t(bins)+1)*sizeof(double), cudaMemcpyHostToDevice));
  broaden<<<bins,workers>>>(device_lines.ptr,count,device_edges.ptr,delta,result.ptr);
  check(cudaGetLastError());
  check(cudaMemcpy(output, result.ptr, bins*sizeof(packed), cudaMemcpyDeviceToHost));
}
} // namespace swim::raman_detail
