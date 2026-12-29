#pragma once
// Support the documented standalone compile command with just -Iinclude.
#if __has_include(<crystal_symmetry/symmetry.hpp>)
#include <crystal_symmetry/symmetry.hpp>
#else
#include "../../vendor/crystal-symmetry/include/crystal_symmetry/symmetry.hpp"
#endif
namespace swim { namespace symmetry = ::crystal_symmetry; }
