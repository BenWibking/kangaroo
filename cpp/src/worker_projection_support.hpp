#pragma once

#include "kangaroo/kernel_params.hpp"

#include <cmath>
#include <cstddef>
#include <string_view>

namespace kangaroo {

inline bool is_worker_projection_accumulate(std::string_view kernel) {
  return kernel == "uniform_projection_worker_accumulate" ||
         kernel == "sky_projection_worker_accumulate";
}

inline bool is_worker_projection_finalize(std::string_view kernel) {
  return kernel == "uniform_projection_worker_finalize" ||
         kernel == "sky_projection_worker_finalize";
}

inline std::size_t sky_projection_pixels(int32_t nside) {
  if (nside < 1 || nside > 8192) {
    throw std::runtime_error("sky projection nside must be in [1, 8192]");
  }
  return 12 * static_cast<std::size_t>(nside) * nside;
}

inline void validate_sky_projection_geometry(const SkyProjectionParams &p) {
  const auto finite = [](const auto &v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
  };
  const auto dot = [](const auto &a, const auto &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
  const auto unit = [&](const auto &v) {
    return finite(v) && std::abs(dot(v, v) - 1.0) <= tolerance;
  };
  if (!finite(p.observer) || !unit(p.longitude_zero) || !unit(p.east) || !unit(p.north) ||
      std::abs(dot(p.longitude_zero, p.east)) > tolerance ||
      std::abs(dot(p.longitude_zero, p.north)) > tolerance || std::abs(dot(p.east, p.north)) > tolerance) {
    throw std::runtime_error("sky projection requires a finite observer and orthonormal sky frame");
  }
  const auto &[lo, hi] = p.distance_bounds;
  if (!std::isfinite(lo) || lo < 0.0 || !(hi > lo)) {
    throw std::runtime_error("invalid sky projection distance bounds");
  }
}

inline int32_t worker_projection_accumulator_id(const KernelParamsIR &params) {
  if (const auto *sky = std::get_if<SkyProjectionParams>(&params)) {
    return sky->accumulator_id;
  }
  return std::get<UniformProjectionParams>(params).accumulator_id;
}

inline std::size_t worker_projection_pixels(const KernelParamsIR &params) {
  if (const auto *sky = std::get_if<SkyProjectionParams>(&params)) {
    return sky_projection_pixels(sky->nside);
  }
  const auto &[nx, ny] = std::get<UniformProjectionParams>(params).resolution;
  if (nx <= 0 || ny <= 0) {
    throw std::runtime_error("invalid worker projection image size");
  }
  return static_cast<std::size_t>(nx) * ny;
}

} // namespace kangaroo
