#pragma once

#include "amrexpr.hpp"

#include <hpx/synchronization/mutex.hpp>

#include <mutex>
#include <string>

namespace kangaroo {

inline void define_field_expression(amrexpr::Parser &parser,
                                    const std::string &expression) {
  // AMReX's lexer and parser use shared state during define(). Precompiled
  // executors can be evaluated independently once parsing is complete.
  static hpx::mutex mutex;
  std::lock_guard<hpx::mutex> lock(mutex);
  parser.define(expression);
}

} // namespace kangaroo
