#include "spin-waves.hpp"
#include "solver_profile.hpp"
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
