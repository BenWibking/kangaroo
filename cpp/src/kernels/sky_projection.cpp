#include "sky_projection.hpp"

#include "kangaroo/box_spatial_index.hpp"
#include "kangaroo/kernel_params.hpp"
#include "kangaroo/runmeta.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <vector>

namespace kangaroo {
namespace {

using Vec = std::array<double, 3>;
constexpr double pi = std::numbers::pi_v<double>;
constexpr double pad = 32 * std::numeric_limits<double>::epsilon();
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Ring {
  std::size_t first;
  int count;
  double z;
  double radial;
  double phase;  // Fraction of the azimuthal pixel spacing.
};

// HEALPix RING is iso-latitude, with rings numbered 1 .. 4*nside - 1.
Ring ring_at(int nside, int ring) {
  const auto n = static_cast<std::size_t>(nside);
  if (ring >= nside && ring <= 3 * nside) {
    const double z = (2 * nside - ring) * (2.0 / (3 * nside));
    return {2 * n * (n - 1) + (ring - nside) * (4 * n), 4 * nside,
            z, std::sqrt((1 - z) * (1 + z)), (ring + nside) % 2 ? 0.0 : 0.5};
  }
  const bool north = ring < nside;
  const int i = north ? ring : 4 * nside - ring;
  const auto m = static_cast<std::size_t>(i);
  const double f = (static_cast<double>(i) / nside) * (static_cast<double>(i) / nside) / 3.0;
  return {north ? 2 * m * (m - 1) : 12 * n * n - 2 * m * (m + 1), 4 * i,
          north ? 1 - f : f - 1, std::sqrt(f * (2 - f)), 0.5};
}

double dot(const Vec &a, const Vec &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct Cap {
  // In sky coordinates. cos_radius <= -1 denotes the whole sky.
  Vec axis{};
  double cos_radius = -1;
  double zmin = -1;
  double zmax = 1;
};

Cap enclosing_cap(const Vec &lo, const Vec &hi, const SkyProjectionParams &params) {
  Vec center, half;
  for (int a = 0; a < 3; ++a) {
    center[a] = std::midpoint(lo[a], hi[a]);
    half[a] = std::max(center[a] - lo[a], hi[a] - center[a]);
  }
  const double distance = std::hypot(center[0], center[1], center[2]);
  const double radius = std::hypot(half[0], half[1], half[2]);
  if (distance <= radius || !std::isfinite(distance)) return {};
  const double sin_radius = radius / distance + pad;
  if (sin_radius >= 1) return {};
  for (auto &v : center) v /= distance;
  const Vec axis{dot(center, params.longitude_zero), dot(center, params.east), dot(center, params.north)};
  const double theta = std::atan2(std::hypot(axis[0], axis[1]), axis[2]);
  const double alpha = std::asin(sin_radius);
  return {axis, std::sqrt((1 - sin_radius) * (1 + sin_radius)) - pad,
          std::cos(std::min(pi, theta + alpha)) - pad,
          std::cos(std::max(0.0, theta - alpha)) + pad};
}

// Find the first ring with z <= target (or z < target for an exclusive end).
int ring_bound(int nside, double target, bool inclusive) {
  int lo = 1, hi = 4 * nside;
  while (lo < hi) {
    const int mid = std::midpoint(lo, hi);
    const double z = ring_at(nside, mid).z;
    if (z > target || (!inclusive && z == target)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Enumerate only the latitude rings and azimuth intervals intersecting the cap.
// Pad the interval by one index at either end; exact slab clipping follows.
template <typename Visit>
void visit_rays(int nside, const Cap &cap, Visit visit) {
  const double phi0 = std::atan2(cap.axis[1], cap.axis[0]);
  const double transverse = std::hypot(cap.axis[0], cap.axis[1]);
  const int first = ring_bound(nside, cap.zmax, true);
  const int last = ring_bound(nside, cap.zmin, false);
  for (int i = first; i < last; ++i) {
    const auto ring = ring_at(nside, i);
    const double spacing = 2 * pi / ring.count;
    int start = 0, count = ring.count;
    const double rhs = cap.cos_radius - ring.z * cap.axis[2];
    const double amplitude = ring.radial * transverse;
    if (rhs > amplitude) continue;
    if (rhs > -amplitude) {
      const double delta = std::acos(rhs / amplitude);
      const int lo = static_cast<int>(std::floor((phi0 - delta) / spacing - ring.phase));
      const int hi = static_cast<int>(std::ceil((phi0 + delta) / spacing - ring.phase));
      start = lo;
      count = std::min(ring.count, hi - lo + 1);
    }
    for (int j = start; j < start + count; ++j) {
      const int pixel = (j % ring.count + ring.count) % ring.count;
      const double phi = (pixel + ring.phase) * spacing;
      visit(ring.first + pixel,
            Vec{ring.radial * std::cos(phi), ring.radial * std::sin(phi), ring.z});
    }
  }
}

using Edges = std::array<std::vector<double>, 3>;

// The slab test and cell walk share the same observer-relative edges, so a
// parallel ray on a shared face is owned only by the block on its upper side.
template <typename Read>
double trace_ray(const Edges &edges, const Vec &dir, std::array<double, 2> bounds,
                 const Read &read) {
  auto [enter, leave] = bounds;
  for (int a = 0; a < 3; ++a) {
    const double lo = edges[a].front(), hi = edges[a].back();
    if (dir[a] == 0.0) {
      if (lo > 0.0 || hi <= 0.0) return 0.0;
      continue;
    }
    const double t0 = lo / dir[a], t1 = hi / dir[a];
    enter = std::max(enter, std::min(t0, t1));
    leave = std::min(leave, std::max(t0, t1));
    if (enter >= leave) return 0.0;
  }

  std::array<int, 3> cell, step;
  Vec next;
  const auto crossing = [&](int a) {
    if (step[a] == 0) return infinity;
    return edges[a][cell[a] + (step[a] > 0)] / dir[a];
  };
  for (int a = 0; a < 3; ++a) {
    const auto &e = edges[a];
    step[a] = (dir[a] > 0.0) - (dir[a] < 0.0);
    // Search internal edges in distance order. At an exact entry edge choose
    // the cell into which the ray travels (or the upper cell when parallel).
    const auto across = std::partition_point(e.begin() + 1, e.end() - 1, [&](double edge) {
      if (!step[a]) return edge <= 0.0;
      return step[a] > 0 ? edge / dir[a] <= enter : edge / dir[a] > enter;
    });
    cell[a] = static_cast<int>(across - e.begin()) - 1;
    next[a] = crossing(a);
  }

  double total = 0.0;
  for (double s = enter; s < leave;) {
    const double end = std::min({leave, next[0], next[1], next[2]});
    if (end > s) total += (end - s) * read(cell[0], cell[1], cell[2]);
    if (end >= leave) break;
    // A corner/edge crossing can change two or three voxel indices at once.
    for (int a = 0; a < 3; ++a) {
      if (next[a] == end) {
        cell[a] += step[a];
        next[a] = crossing(a);
      }
    }
    s = end;
  }
  return total;
}

} // namespace

void accumulate_sky_projection(const LevelMeta &level, int block,
                               const SkyProjectionParams &params,
                               const std::function<double(int, int, int)> &read,
                               std::span<double> image) {
  const auto &box = level.boxes.at(block);
  const int32_t lo[] = {box.lo.x, box.lo.y, box.lo.z};
  const int32_t hi[] = {box.hi.x, box.hi.y, box.hi.z};
  const int nx = hi[0] - lo[0] + 1, ny = hi[1] - lo[1] + 1, nz = hi[2] - lo[2] + 1;
  const auto index = [ny, nz](int i, int j, int k) {
    return (static_cast<std::size_t>(i) * ny + j) * nz + k;
  };
  std::vector<std::uint8_t> covered;
  bool fully_covered = false;
  if (params.coverage_index) {
    params.coverage_index->visit_intersections(lo, hi, [&](const BlockBox &b) {
      if (fully_covered) return;
      if (b.lo.x <= lo[0] && b.lo.y <= lo[1] && b.lo.z <= lo[2] &&
          b.hi.x >= hi[0] && b.hi.y >= hi[1] && b.hi.z >= hi[2]) {
        fully_covered = true;
        return;
      }
      if (covered.empty()) covered.resize(static_cast<std::size_t>(nx) * ny * nz, 0);
      for (int x = std::max(lo[0], b.lo.x); x <= std::min(hi[0], b.hi.x); ++x) {
        for (int y = std::max(lo[1], b.lo.y); y <= std::min(hi[1], b.hi.y); ++y) {
          const auto begin = index(x - lo[0], y - lo[1], std::max(lo[2], b.lo.z) - lo[2]);
          const auto end = index(x - lo[0], y - lo[1], std::min(hi[2], b.hi.z) - lo[2]);
          std::fill(covered.begin() + begin, covered.begin() + end + 1, 1);
        }
      }
    });
  }
  if (fully_covered) return;

  Edges edges;
  Vec low, high;
  for (int a = 0; a < 3; ++a) {
    const auto &geom = level.geom;
    const auto count = static_cast<std::size_t>(hi[a] - lo[a]) + 2;
    edges[a].reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto global = static_cast<int64_t>(lo[a]) + static_cast<int64_t>(i);
      const double edge = geom.x0[a] + (global - geom.index_origin[a]) * geom.dx[a];
      edges[a].push_back(edge - params.observer[a]);
    }
    low[a] = edges[a].front();
    high[a] = edges[a].back();
    if (!(low[a] < high[a])) return;
  }
  const auto cap = enclosing_cap(low, high, params);
  visit_rays(params.nside, cap, [&](std::size_t pixel, const Vec &sky) {
    Vec dir;
    for (int a = 0; a < 3; ++a) {
      dir[a] = sky[0] * params.longitude_zero[a] + sky[1] * params.east[a] + sky[2] * params.north[a];
      // Preserve exact parallel rays at symmetry axes (e.g. cos(pi/2)).
      if (std::abs(dir[a]) <= pad / 8) dir[a] = 0.0;
    }
    image[pixel] += trace_ray(edges, dir, params.distance_bounds, [&](int i, int j, int k) {
      return !covered.empty() && covered[index(i, j, k)] ? 0.0 : read(i, j, k);
    });
  });
}

} // namespace kangaroo
