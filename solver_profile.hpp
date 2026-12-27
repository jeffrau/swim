#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace solver_profile {
enum class Mode { Off, Wall, Events };
inline Mode mode() {
  static const Mode selected = [] {
    const char *value = std::getenv("SW_PROFILE");
    if (value && std::strcmp(value, "1") == 0)
      return Mode::Events;
    if (value && std::strcmp(value, "wall") == 0)
      return Mode::Wall;
    return Mode::Off;
  }();
  return selected;
}
inline bool enabled() { return mode() != Mode::Off; }
inline bool events() { return mode() == Mode::Events; }

// Timings are opt-in and go to stderr, never to a manifest or spectrum.
class Timer {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = enabled() ? Clock::now() : Clock::time_point{};

public:
  void split(const char *name) {
    if (!enabled())
      return;
    const auto now = Clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(now - start).count();
    std::fprintf(stderr, "SW_PROFILE %s %.6f ms\n", name, ms);
    start = Clock::now();
  }
};
} // namespace solver_profile
