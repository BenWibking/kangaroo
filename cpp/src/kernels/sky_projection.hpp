#pragma once

#include <functional>
#include <span>

namespace kangaroo {

struct LevelMeta;
struct SkyProjectionParams;

// Read local (i,j,k) indices in one valid AMR block, depositing into a RING map.
void accumulate_sky_projection(const LevelMeta &level, int block,
                               const SkyProjectionParams &params,
                               const std::function<double(int, int, int)> &read,
                               std::span<double> image);

} // namespace kangaroo
