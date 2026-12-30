#pragma once
#include "model.hpp"
#include <optional>

// The native model remains independent of the order chosen for a calculation.
struct model_input {
  heisenberg_model h;
  vector<vec3> order;
  std::optional<double> angstrom;
  std::optional<mat3> hkl;
  // Default length carried by a model imported from a fixed-spin Hamiltonian.
  std::optional<double> spin;
};

// Directed input may contain multiple contributions to a single bond.
inline void validate_exchanges(const heisenberg_model &model) {
  std::map<std::array<int,5>,mat3> sums;
  for (const auto &term : model.exchanges) {
    auto d = term.index.cast<int>();
    std::array<int,5> key = {term.site1,term.site2,d[0],d[1],d[2]};
    sums.try_emplace(key, mat3::Zero()).first->second += term.t;
  }
  for (const auto &[key, value] : sums) {
    const auto [i,j,x,y,z] = key;
    auto reverse = sums.find({j,i,-x,-y,-z});
    if (reverse == sums.end() || !value.isApprox(reverse->second.transpose(),1e-11))
      throw std::invalid_argument("Each exchange must have a transposed reverse at the opposite offset");
  }
}
