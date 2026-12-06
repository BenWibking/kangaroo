#pragma once

#include "kangaroo/kernel_params.hpp"

#include <cstddef>
#include <string_view>

namespace kangaroo {

inline bool is_worker_projection_accumulate(std::string_view kernel) {
  return kernel == "uniform_projection_worker_accumulate";
}

inline bool is_worker_projection_finalize(std::string_view kernel) {
  return kernel == "uniform_projection_worker_finalize";
}

inline int32_t worker_projection_accumulator_id(const KernelParamsIR &params) {
  return std::get<UniformProjectionParams>(params).accumulator_id;
}

inline std::size_t worker_projection_pixels(const KernelParamsIR &params) {
  const auto &[nx, ny] = std::get<UniformProjectionParams>(params).resolution;
  if (nx <= 0 || ny <= 0) {
    throw std::runtime_error("invalid worker projection image size");
  }
  return static_cast<std::size_t>(nx) * ny;
}

} // namespace kangaroo
