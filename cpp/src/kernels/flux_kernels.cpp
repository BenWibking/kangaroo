#include "default_kernel_families.hpp"

#include "flux_geometry_support.hpp"
#include "kernel_buffer_support.hpp"
#include "kernel_expression_support.hpp"
#include "kernel_param_support.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <unordered_map>

namespace kangaroo {

void register_flux_kernels(KernelRegistry &registry) {
  for (bool bulk_profiles : {false, true}) {
    using Params = FluxSurfaceParams;

    /**
     * @brief Accumulates fluxes through concentric spherical surfaces.
     * @par Chunk inputs Real block grids ordered as density, momentum x/y/z,
     * total energy, passive scalar, and magnetic field x/y/z; an optional tenth
     * input supplies temperature when temperature binning is enabled.
     * @par Typed parameters `radii` (or `radius`), `radius_indices`,
     * `num_radii`, `temperature_bins`, `gamma`, `excluded_cylinder`, `octants`,
     * `latitude_bins`,
     * and `covered_boxes` select the surfaces, output slots, thermodynamic bins,
     * equation of state, disk cut, and AMR mask.
     * @par Chunk outputs `outputs[0]` is an f64 tensor of signed mass,
     * momentum, energy, and passive-scalar flux for each radius (then octant
     * or latitude bin, when `octants` or `latitude_bins` is set), and
     * temperature bin.
     */
    const char *kernel_name = bulk_profiles ? "flux_surface_bulk_accumulate"
                                            : "flux_surface_integral_accumulate";
    registry.register_typed_kernel<Params>(
        KernelDesc{.name = kernel_name,
                   .n_inputs = bulk_profiles ? 10 : 9,
                   .n_outputs = 1,
                   .needs_neighbors = false},
        [bulk_profiles, kernel_name](const LevelMeta &level, int32_t block,
           std::span<const ChunkBuffer> inputs, const NeighborViews &,
           std::span<ChunkBuffer> outputs,
           const KernelParamsIR &kernel_params) {
          const auto &params =
              require_kernel_params<Params>(kernel_params, kernel_name);

          const bool use_temperature_bins = params.temperature_bins.size() >= 2;
          const std::size_t num_temperature_bins =
              use_temperature_bins ? params.temperature_bins.size() - 1 : 1;
          const std::size_t width = bulk_profiles ? 10 : 4;
          if (outputs.empty()) {
            return hpx::make_ready_future();
          }
          auto output_storage_bytes = outputs[0].mutable_byte_view();
          std::fill(output_storage_bytes.begin(), output_storage_bytes.end(),
                    std::uint8_t{0});
          if (inputs.size() < 9 ||
              (bulk_profiles && !use_temperature_bins) ||
              (use_temperature_bins && inputs.size() < 10) ||
              params.radii.empty() ||
              params.radius_indices.size() != params.radii.size() ||
              params.num_radii == 0 ||
              !std::isfinite(params.gamma) || params.gamma <= 1.0) {
            return hpx::make_ready_future();
          }
          const bool use_latitude_bins = params.latitude_bins.size() >= 2;
          if (use_latitude_bins) {
            // Edges must increase from -90 to 90 so the bins cover the sphere.
            const auto &edges = params.latitude_bins;
            if (params.octants || edges.front() != -90.0 ||
                edges.back() != 90.0) {
              return hpx::make_ready_future();
            }
            for (std::size_t i = 1; i < edges.size(); ++i) {
              if (!(edges[i] > edges[i - 1])) {
                return hpx::make_ready_future();
              }
            }
          }
          // Octants or latitude bins split each radius into sectors.
          const std::size_t num_sectors =
              params.octants ? 8
                             : (use_latitude_bins
                                    ? params.latitude_bins.size() - 1
                                    : 1);
          const std::size_t required_bytes =
              params.num_radii * num_sectors * 2 * num_temperature_bins * width *
              sizeof(double);
          if (output_storage_bytes.size() < required_bytes) {
            return hpx::make_ready_future();
          }
          if (use_temperature_bins) {
            for (double edge : params.temperature_bins) {
              if (!std::isfinite(edge)) {
                return hpx::make_ready_future();
              }
            }
            for (std::size_t i = 1; i < params.temperature_bins.size(); ++i) {
              if (params.temperature_bins[i] <=
                  params.temperature_bins[i - 1]) {
                return hpx::make_ready_future();
              }
            }
          }
          std::vector<double> radii2;
          radii2.reserve(params.radii.size());
          for (std::size_t radius_idx = 0; radius_idx < params.radii.size();
               ++radius_idx) {
            const double radius = params.radii[radius_idx];
            const int32_t output_idx = params.radius_indices[radius_idx];
            if (!std::isfinite(radius) || radius <= 0.0) {
              return hpx::make_ready_future();
            }
            if (output_idx < 0 ||
                static_cast<std::size_t>(output_idx) >= params.num_radii) {
              return hpx::make_ready_future();
            }
            radii2.push_back(radius * radius);
          }
          if (block < 0 ||
              static_cast<std::size_t>(block) >= level.boxes.size()) {
            return hpx::make_ready_future();
          }

          const auto &box = level.boxes.at(static_cast<std::size_t>(block));
          const int nx = box.hi.x - box.lo.x + 1;
          const int ny = box.hi.y - box.lo.y + 1;
          const int nz = box.hi.z - box.lo.z + 1;
          if (nx <= 0 || ny <= 0 || nz <= 0) {
            return hpx::make_ready_future();
          }

          auto logical_index = [&](int i, int j, int k) -> std::size_t {
            return (static_cast<std::size_t>(i) * static_cast<std::size_t>(ny) +
                    static_cast<std::size_t>(j)) *
                       static_cast<std::size_t>(nz) +
                   static_cast<std::size_t>(k);
          };
          std::vector<std::uint8_t> covered_mask;
          if (params.covered_boxes && !params.covered_boxes->empty()) {
            const std::size_t block_cells = static_cast<std::size_t>(nx) *
                                            static_cast<std::size_t>(ny) *
                                            static_cast<std::size_t>(nz);
            for (const auto &b : *params.covered_boxes) {
              const int gx0 = std::max(box.lo.x, b.lo[0]);
              const int gy0 = std::max(box.lo.y, b.lo[1]);
              const int gz0 = std::max(box.lo.z, b.lo[2]);
              const int gx1 = std::min(box.hi.x, b.hi[0]);
              const int gy1 = std::min(box.hi.y, b.hi[1]);
              const int gz1 = std::min(box.hi.z, b.hi[2]);
              if (gx0 > gx1 || gy0 > gy1 || gz0 > gz1) {
                continue;
              }
              if (covered_mask.empty()) {
                covered_mask.assign(block_cells, 0);
              }
              for (int gx = gx0; gx <= gx1; ++gx) {
                const int i = gx - box.lo.x;
                for (int gy = gy0; gy <= gy1; ++gy) {
                  const int j = gy - box.lo.y;
                  for (int gz = gz0; gz <= gz1; ++gz) {
                    const int k = gz - box.lo.z;
                    covered_mask[logical_index(i, j, k)] = 1;
                  }
                }
              }
            }
          }
          std::array<RealGridAccessor, 10> input_views{};
          auto bind_inputs = [&](auto... typed_inputs) {
            std::size_t input_index = 0;
            ((input_views[input_index++] =
                  make_real_grid_accessor(typed_inputs.grid())),
             ...);
          };
          if (use_temperature_bins) {
            visit_real_buffers_exact<10>(inputs.first(10), bind_inputs);
          } else {
            visit_real_buffers_exact<9>(inputs.first(9), bind_inputs);
          }
          auto cell_edge = [&](int axis, int global_idx) -> double {
            return level.geom.x0[axis] +
                   (static_cast<double>(global_idx -
                                        level.geom.index_origin[axis]) *
                    level.geom.dx[axis]);
          };

          const double gamma_minus_one = params.gamma - 1.0;
          auto box_lo_axis = [&](int axis) -> int32_t {
            if (axis == 0) {
              return box.lo.x;
            }
            return axis == 1 ? box.lo.y : box.lo.z;
          };
          auto box_hi_axis = [&](int axis) -> int32_t {
            if (axis == 0) {
              return box.hi.x;
            }
            return axis == 1 ? box.hi.y : box.hi.z;
          };
          auto axis_band = [&](int axis, double lo, double hi) {
            return cells_intersecting_axis_band(
                lo, hi, level.geom.x0[axis], level.geom.dx[axis],
                level.geom.index_origin[axis], box_lo_axis(axis),
                box_hi_axis(axis));
          };

          auto accumulate_cell = [&](std::size_t radius_idx, int i, int j,
                                     int k, double x0, double x1, double y0,
                                     double y1, double z0, double z1) {
            if (!sphere_may_intersect_cell(radii2[radius_idx], x0, x1, y0, y1,
                                           z0, z1)) {
              return;
            }

            const auto idx = logical_index(i, j, k);
            if (!covered_mask.empty() && covered_mask[idx] != 0) {
              return;
            }

            const double x = 0.5 * (x0 + x1);
            const double y = 0.5 * (y0 + y1);
            const double z = 0.5 * (z0 + z1);
            if (params.excluded_cylinder) {
              // Same cell-center test as the projection kernels.
              const auto &disk = *params.excluded_cylinder;
              if (std::abs(z - disk.center[2]) <= disk.half_height &&
                  std::hypot(x - disk.center[0], y - disk.center[1]) <=
                      disk.radius) {
                return;
              }
            }
            const double r = std::sqrt(x * x + y * y + z * z);
            // Like the cylinder, octants own whole cells by their centers.
            std::size_t sector =
                params.octants ? (x >= 0.0 ? 1 : 0) + (y >= 0.0 ? 2 : 0) +
                                     (z >= 0.0 ? 4 : 0)
                               : 0;
            if (use_latitude_bins && r > 0.0) {
              const double latitude =
                  std::asin(std::clamp(z / r, -1.0, 1.0)) * (180.0 / std::numbers::pi);
              const auto upper =
                  std::upper_bound(params.latitude_bins.begin(),
                                   params.latitude_bins.end(), latitude);
              // Only latitude 90 reaches the end; it joins the top bin.
              sector = upper == params.latitude_bins.end()
                           ? params.latitude_bins.size() - 2
                           : static_cast<std::size_t>(std::distance(
                                 params.latitude_bins.begin(), upper) - 1);
            }

            const double rho = static_cast<double>(input_views[0](i, j, k));
            if (r <= 0.0 || rho <= 0.0 || !std::isfinite(rho)) {
              return;
            }

            const double momx = static_cast<double>(input_views[1](i, j, k));
            const double momy = static_cast<double>(input_views[2](i, j, k));
            const double momz = static_cast<double>(input_views[3](i, j, k));
            const double energy_density =
                static_cast<double>(input_views[4](i, j, k));
            const double scalar_density =
                static_cast<double>(input_views[5](i, j, k));
            const double bx = static_cast<double>(input_views[6](i, j, k));
            const double by = static_cast<double>(input_views[7](i, j, k));
            const double bz = static_cast<double>(input_views[8](i, j, k));
            double temperature = 0.0;
            if (use_temperature_bins) {
              temperature = static_cast<double>(input_views[9](i, j, k));
            }
            if (!std::isfinite(momx) || !std::isfinite(momy) ||
                !std::isfinite(momz) || !std::isfinite(energy_density) ||
                !std::isfinite(scalar_density) || !std::isfinite(bx) ||
                !std::isfinite(by) || !std::isfinite(bz) ||
                (use_temperature_bins && !std::isfinite(temperature))) {
              return;
            }
            std::size_t temperature_bin = 0;
            if (use_temperature_bins) {
              const auto upper =
                  std::upper_bound(params.temperature_bins.begin(),
                                   params.temperature_bins.end(), temperature);
              if (upper == params.temperature_bins.begin() ||
                  upper == params.temperature_bins.end()) {
                if (temperature != params.temperature_bins.back()) {
                  return;
                }
                temperature_bin = params.temperature_bins.size() - 2;
              } else {
                temperature_bin = static_cast<std::size_t>(
                    std::distance(params.temperature_bins.begin(), upper) - 1);
              }
            }
            if (temperature_bin >= num_temperature_bins) {
              return;
            }

            const double vx = momx / rho;
            const double vy = momy / rho;
            const double vz = momz / rho;
            const double vr = (x * momx + y * momy + z * momz) / (rho * r);
            const double rhat_x = x / r;
            const double rhat_y = y / r;
            const double rhat_z = z / r;

            const double kinetic =
                0.5 * (momx * momx + momy * momy + momz * momz) / rho;
            const double emag = 0.5 * (bx * bx + by * by + bz * bz);
            const double ehydro = energy_density - emag;
            const double pgas = gamma_minus_one * (ehydro - kinetic);
            if (!std::isfinite(vr) || !std::isfinite(pgas)) {
              return;
            }

            const double area = spherical_section_area_in_intersecting_cell(
                params.radii[radius_idx], x0, x1, y0, y1, z0, z1);
            if (area <= 0.0) {
              return;
            }

            const double bdotv = vx * bx + vy * by + vz * bz;
            const double br = rhat_x * bx + rhat_y * by + rhat_z * bz;
            const double mass_flux = rho * vr * area;
            const double hydro_energy_flux = (ehydro + pgas) * vr * area;
            const double mhd_energy_flux =
                ((energy_density + pgas + emag) * vr - bdotv * br) * area;
            const double scalar_flux = scalar_density * vr * area;
            const std::array<double, 4> fluxes{mass_flux, hydro_energy_flux,
                                               mhd_energy_flux, scalar_flux};
            // In profile mode slots 4-9 are additive surface moments,
            // normalized only after all AMR blocks and localities have been
            // reduced. For these six slots, index 0 is all fluid and index 1 is
            // strictly outward (vr > 0).
            const auto add = [&](std::size_t group, std::size_t col,
                                 double value) {
              const auto idx =
                  (((static_cast<std::size_t>(
                         params.radius_indices[radius_idx]) *
                         num_sectors +
                     sector) *
                        2 +
                    group) *
                       num_temperature_bins +
                   temperature_bin) *
                      width +
                  col;
              store_buffer_scalar(
                  output_storage_bytes.data(), idx,
                  load_buffer_scalar<double>(output_storage_bytes.data(), idx) +
                      value);
            };
            for (std::size_t c = 0; c < fluxes.size(); ++c) {
              add(fluxes[c] < 0.0 ? 0 : 1, c, fluxes[c]);
            }
            if (bulk_profiles) {
              const std::array<double, 6> moments{
                  area,
                  rho * area,
                  mass_flux,
                  rho * area * temperature,
                  vr * area,
                  temperature * area,
              };
              for (std::size_t c = 0; c < moments.size(); ++c) {
                add(0, 4 + c, moments[c]);
                if (vr > 0.0) {
                  add(1, 4 + c, moments[c]);
                }
              }
            }
          };

          for (std::size_t radius_idx = 0; radius_idx < params.radii.size();
               ++radius_idx) {
            const double radius = params.radii[radius_idx];
            const double radius2 = radii2[radius_idx];
            const auto i_range = axis_band(0, -radius, radius);
            if (i_range.empty()) {
              continue;
            }

            for (int i = i_range.first; i <= i_range.last; ++i) {
              const int gi = box.lo.x + i;
              const double x0 = cell_edge(0, gi);
              const double x1 = x0 + level.geom.dx[0];
              const double min_x = min_dist_sq_to_interval(x0, x1);
              if (min_x > radius2) {
                continue;
              }

              const double y_extent = std::sqrt(std::max(0.0, radius2 - min_x));
              const auto j_range = axis_band(1, -y_extent, y_extent);
              if (j_range.empty()) {
                continue;
              }

              const double max_x = max_dist_sq_to_interval(x0, x1);
              for (int j = j_range.first; j <= j_range.last; ++j) {
                const int gj = box.lo.y + j;
                const double y0 = cell_edge(1, gj);
                const double y1 = y0 + level.geom.dx[1];
                const double min_xy = min_x + min_dist_sq_to_interval(y0, y1);
                if (min_xy > radius2) {
                  continue;
                }

                const double max_xy = max_x + max_dist_sq_to_interval(y0, y1);
                const double near_z =
                    std::sqrt(std::max(0.0, radius2 - min_xy));
                const double far_z2 = radius2 - max_xy;

                std::array<CellIndexRange, 2> k_ranges{};
                int num_k_ranges = 0;
                if (far_z2 <= 0.0) {
                  k_ranges[0] = axis_band(2, -near_z, near_z);
                  num_k_ranges = 1;
                } else {
                  const double far_z = std::sqrt(far_z2);
                  k_ranges[0] = axis_band(2, -near_z, -far_z);
                  k_ranges[1] = axis_band(2, far_z, near_z);
                  num_k_ranges = 2;
                }

                int last_k = -1;
                for (int range_idx = 0; range_idx < num_k_ranges; ++range_idx) {
                  auto k_range = k_ranges[static_cast<std::size_t>(range_idx)];
                  if (k_range.empty()) {
                    continue;
                  }
                  k_range.first = std::max(k_range.first, last_k + 1);
                  if (k_range.empty()) {
                    continue;
                  }
                  for (int k = k_range.first; k <= k_range.last; ++k) {
                    const int gk = box.lo.z + k;
                    const double z0 = cell_edge(2, gk);
                    const double z1 = z0 + level.geom.dx[2];
                    accumulate_cell(radius_idx, i, j, k, x0, x1, y0, y1, z0,
                                    z1);
                  }
                  last_k = k_range.last;
                }
              }
            }
          }
          return hpx::make_ready_future();
        });
  }
  {
    using Params = CylindricalFluxParams;
    struct HiMassFraction {
      amrexpr::Parser parser;
      amrexpr::ParserExecutor<3> evaluate;

      explicit HiMassFraction(const std::string &expression) {
        define_field_expression(parser, expression);
        parser.registerVariables({"rho", "eint", "temp"});
        evaluate = parser.compileHost<3>();
      }
    };
    struct HiMassFractionCache {
      hpx::mutex mutex;
      std::unordered_map<std::string, std::shared_ptr<const HiMassFraction>> by_expression;

      std::shared_ptr<const HiMassFraction> get(const std::string &expression) {
        std::lock_guard<hpx::mutex> lock(mutex);
        if (const auto it = by_expression.find(expression); it != by_expression.end()) {
          return it->second;
        }
        auto compiled = std::make_shared<const HiMassFraction>(expression);
        by_expression.emplace(expression, compiled);
        return compiled;
      }
    };
    const auto hi_cache = std::make_shared<HiMassFractionCache>();

    /**
     * @brief Accumulates fluxes through concentric cylindrical surfaces.
     * @par Chunk inputs Real block grids ordered as density, momentum x/y/z,
     * total energy, passive scalar, and magnetic field x/y/z; optional inputs
     * are temperature (binning or H I flux) and volumetric internal energy
     * (H I flux only). One optional signed H I mass-flux scalar follows each
     * surface's ordinary sign/temperature/section/component bins.
     * @par Typed parameters `radii`, `radius_indices`, `heights`,
     * `height_indices`, `num_radii`, `num_heights`, `temperature_bins`,
     * `gamma`, and `covered_boxes` select the cylinder sections, output slots,
     * thermodynamic bins, equation of state, and AMR mask.
     * @par Chunk outputs `outputs[0]` is an f64 tensor of signed mass, hydro
     * and MHD energy, passive-scalar, radial and vertical L_z, and separate
     * kinetic, thermal enthalpy, and Poynting fluxes.
     */
    registry.register_typed_kernel<Params>(
        KernelDesc{.name = "cylindrical_flux_surface_integral_accumulate",
                   .n_inputs = 9,
                   .n_outputs = 1,
                   .needs_neighbors = false},
        [hi_cache](const LevelMeta &level, int32_t block,
           std::span<const ChunkBuffer> inputs, const NeighborViews &,
           std::span<ChunkBuffer> outputs,
           const KernelParamsIR &kernel_params) {
          const auto &params = require_kernel_params<Params>(
              kernel_params, "cylindrical_flux_surface_integral_accumulate");

          const bool use_temperature_bins = params.temperature_bins.size() >= 2;
          const std::size_t num_temperature_bins =
              use_temperature_bins ? params.temperature_bins.size() - 1 : 1;
          const bool with_hi = !params.hi_mass_fraction_expression.empty();
          constexpr std::size_t num_geometric_sections = 2;
          // Keep the component order in sync with CYLINDRICAL_FLUX_COMPONENTS.
          constexpr std::size_t num_components = 11;
          constexpr auto temperature_stride = num_geometric_sections * num_components;
          const auto bulk_size = checked_multiply(num_temperature_bins, 2 * temperature_stride);
          const auto surface_stride = bulk_size + (with_hi ? 1 : 0);
          constexpr std::size_t endcaps_section = 0;
          constexpr std::size_t walls_section = 1;
          if (outputs.empty()) {
            return hpx::make_ready_future();
          }
          auto output_storage_bytes = outputs[0].mutable_byte_view();
          const auto expected_output_bytes = checked_multiply(
              checked_multiply(std::max(params.num_radii, params.num_heights), surface_stride),
              sizeof(double));
          if (output_storage_bytes.size() != expected_output_bytes) {
            throw std::runtime_error("cylindrical flux output size does not match its bins and H I option");
          }
          std::fill(output_storage_bytes.begin(), output_storage_bytes.end(),
                    std::uint8_t{0});
          const std::size_t required_inputs = with_hi ? 11 : (use_temperature_bins ? 10 : 9);
          if (inputs.size() < required_inputs || params.radii.empty() ||
              params.radius_indices.size() != params.radii.size() ||
              params.heights.empty() ||
              params.height_indices.size() != params.heights.size() ||
              (params.num_radii > 1 && params.num_heights > 1) ||
              !std::isfinite(params.gamma) || params.gamma <= 1.0) {
            return hpx::make_ready_future();
          }
          if (use_temperature_bins) {
            for (double edge : params.temperature_bins) {
              if (!std::isfinite(edge)) {
                return hpx::make_ready_future();
              }
            }
            for (std::size_t i = 1; i < params.temperature_bins.size(); ++i) {
              if (params.temperature_bins[i] <=
                  params.temperature_bins[i - 1]) {
                return hpx::make_ready_future();
              }
            }
          }
          for (std::size_t radius_idx = 0; radius_idx < params.radii.size();
               ++radius_idx) {
            const double radius = params.radii[radius_idx];
            const int32_t output_idx = params.radius_indices[radius_idx];
            if (!std::isfinite(radius) || radius <= 0.0 || output_idx < 0 ||
                static_cast<std::size_t>(output_idx) >= params.num_radii) {
              return hpx::make_ready_future();
            }
          }
          for (std::size_t height_idx = 0; height_idx < params.heights.size();
               ++height_idx) {
            const double height = params.heights[height_idx];
            const int32_t output_idx = params.height_indices[height_idx];
            if (!std::isfinite(height) || height <= 0.0) {
              return hpx::make_ready_future();
            }
            if (output_idx < 0 ||
                static_cast<std::size_t>(output_idx) >= params.num_heights) {
              return hpx::make_ready_future();
            }
          }
          if (block < 0 ||
              static_cast<std::size_t>(block) >= level.boxes.size()) {
            return hpx::make_ready_future();
          }

          const auto &box = level.boxes.at(static_cast<std::size_t>(block));
          const int nx = box.hi.x - box.lo.x + 1;
          const int ny = box.hi.y - box.lo.y + 1;
          const int nz = box.hi.z - box.lo.z + 1;
          if (nx <= 0 || ny <= 0 || nz <= 0) {
            return hpx::make_ready_future();
          }

          auto logical_index = [&](int i, int j, int k) -> std::size_t {
            return (static_cast<std::size_t>(i) * static_cast<std::size_t>(ny) +
                    static_cast<std::size_t>(j)) *
                       static_cast<std::size_t>(nz) +
                   static_cast<std::size_t>(k);
          };
          std::vector<std::uint8_t> covered_mask;
          if (params.covered_boxes && !params.covered_boxes->empty()) {
            const std::size_t block_cells = static_cast<std::size_t>(nx) *
                                            static_cast<std::size_t>(ny) *
                                            static_cast<std::size_t>(nz);
            for (const auto &b : *params.covered_boxes) {
              const int gx0 = std::max(box.lo.x, b.lo[0]);
              const int gy0 = std::max(box.lo.y, b.lo[1]);
              const int gz0 = std::max(box.lo.z, b.lo[2]);
              const int gx1 = std::min(box.hi.x, b.hi[0]);
              const int gy1 = std::min(box.hi.y, b.hi[1]);
              const int gz1 = std::min(box.hi.z, b.hi[2]);
              if (gx0 > gx1 || gy0 > gy1 || gz0 > gz1) {
                continue;
              }
              if (covered_mask.empty()) {
                covered_mask.assign(block_cells, 0);
              }
              for (int gx = gx0; gx <= gx1; ++gx) {
                const int i = gx - box.lo.x;
                for (int gy = gy0; gy <= gy1; ++gy) {
                  const int j = gy - box.lo.y;
                  for (int gz = gz0; gz <= gz1; ++gz) {
                    const int k = gz - box.lo.z;
                    covered_mask[logical_index(i, j, k)] = 1;
                  }
                }
              }
            }
          }
          std::array<RealGridAccessor, 10> input_views{};
          auto bind_inputs = [&](auto... typed_inputs) {
            std::size_t input_index = 0;
            ((input_views[input_index++] =
                  make_real_grid_accessor(typed_inputs.grid())),
             ...);
          };
          if (use_temperature_bins) {
            visit_real_buffers_exact<10>(inputs.first(10), bind_inputs);
          } else {
            visit_real_buffers_exact<9>(inputs.first(9), bind_inputs);
          }
          auto cell_edge = [&](int axis, int global_idx) -> double {
            return level.geom.x0[axis] +
                   (static_cast<double>(global_idx -
                                        level.geom.index_origin[axis]) *
                    level.geom.dx[axis]);
          };

          const double gamma_minus_one = params.gamma - 1.0;
          auto box_lo_axis = [&](int axis) -> int32_t {
            if (axis == 0) {
              return box.lo.x;
            }
            return axis == 1 ? box.lo.y : box.lo.z;
          };
          auto box_hi_axis = [&](int axis) -> int32_t {
            if (axis == 0) {
              return box.hi.x;
            }
            return axis == 1 ? box.hi.y : box.hi.z;
          };
          auto axis_band = [&](int axis, double lo, double hi) {
            return cells_intersecting_axis_band(
                lo, hi, level.geom.x0[axis], level.geom.dx[axis],
                level.geom.index_origin[axis], box_lo_axis(axis),
                box_hi_axis(axis));
          };

          // Use the same EOS expression as the H I projection and evaluate it
          // only in cells that contribute to the surface integral.
          std::shared_ptr<const HiMassFraction> hi_mass_fraction;
          RealGridAccessor hi_temperature, hi_eint;
          if (with_hi) {
            hi_temperature = use_temperature_bins ? input_views[9] : make_real_grid_accessor(inputs[9]);
            hi_eint = make_real_grid_accessor(inputs[10]);
            hi_mass_fraction = hi_cache->get(params.hi_mass_fraction_expression);
          }
          const auto sign_stride = bulk_size / 2;
          const auto add_flux = [&](std::size_t index, double value) {
            auto *data = output_storage_bytes.data();
            store_buffer_scalar(data, index, load_buffer_scalar<double>(data, index) + value);
          };

          auto accumulate_flux = [&](std::size_t surface_idx, double radius,
                                     int i, int j,
                                     int k, double nx, double ny, double nz,
                                     double area, std::size_t geometric_section,
                                     double cap_x_moment, double cap_y_moment) {
            if (area <= 0.0 || geometric_section >= num_geometric_sections) {
              return;
            }
            const auto idx = logical_index(i, j, k);
            if (!covered_mask.empty() && covered_mask[idx] != 0) {
              return;
            }

            const double rho = static_cast<double>(input_views[0](i, j, k));
            if (rho <= 0.0 || !std::isfinite(rho)) {
              return;
            }

            const double momx = input_views[1](i, j, k);
            const double momy = input_views[2](i, j, k);
            const double momz = input_views[3](i, j, k);
            if (!std::isfinite(momx) || !std::isfinite(momy) || !std::isfinite(momz)) {
              return;
            }
            const double vx = momx / rho;
            const double vy = momy / rho;
            const double vz = momz / rho;
            const double vnormal = vx * nx + vy * ny + vz * nz;
            if (!std::isfinite(vnormal)) return;
            const double mass_flux = rho * vnormal * area;
            const auto surface_base = surface_idx * surface_stride;
            const double temperature = use_temperature_bins ? input_views[9](i, j, k) :
                                       (with_hi ? hi_temperature(i, j, k) : 0.0);
            // The net H I flux is independent of bulk temperature bins and of
            // the validity of fields not used by the H I calculation.
            if (with_hi && std::isfinite(temperature) && temperature > 0.0) {
              const double eint = hi_eint(i, j, k);
              if (std::isfinite(eint) && eint > 0.0) {
                const double fraction = hi_mass_fraction->evaluate(rho, eint, temperature);
                const double hi_flux = mass_flux * fraction;
                if (fraction > 0.0 && fraction <= 1.0 && std::isfinite(hi_flux)) {
                  add_flux(surface_base + bulk_size, hi_flux);
                }
              }
            }
            const double energy_density = input_views[4](i, j, k);
            const double scalar_density = input_views[5](i, j, k);
            const double bx = input_views[6](i, j, k);
            const double by = input_views[7](i, j, k);
            const double bz = input_views[8](i, j, k);
            if (!std::isfinite(energy_density) || !std::isfinite(scalar_density) ||
                !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz) ||
                (use_temperature_bins && !std::isfinite(temperature))) {
              return;
            }
            std::size_t temperature_bin = 0;
            if (use_temperature_bins) {
              const auto upper =
                  std::upper_bound(params.temperature_bins.begin(),
                                   params.temperature_bins.end(), temperature);
              if (upper == params.temperature_bins.begin() ||
                  upper == params.temperature_bins.end()) {
                if (temperature != params.temperature_bins.back()) {
                  return;
                }
                temperature_bin = params.temperature_bins.size() - 2;
              } else {
                temperature_bin = static_cast<std::size_t>(
                    std::distance(params.temperature_bins.begin(), upper) - 1);
              }
            }
            if (temperature_bin >= num_temperature_bins) {
              return;
            }

            const double kinetic =
                0.5 * (momx * momx + momy * momy + momz * momz) / rho;
            const double emag = 0.5 * (bx * bx + by * by + bz * bz);
            const double ehydro = energy_density - emag;
            const double pgas = gamma_minus_one * (ehydro - kinetic);
            if (!std::isfinite(pgas)) {
              return;
            }

            const double bdotv = vx * bx + vy * by + vz * bz;
            const double bnormal = nx * bx + ny * by + nz * bz;
            const double kinetic_energy_flux = kinetic * vnormal * area;
            const double thermal_enthalpy_flux = (ehydro - kinetic + pgas) * vnormal * area;
            const double poynting_flux = (2.0 * emag * vnormal - bdotv * bnormal) * area;
            const double hydro_energy_flux = kinetic_energy_flux + thermal_enthalpy_flux;
            const double mhd_energy_flux = hydro_energy_flux + poynting_flux;
            const double scalar_flux = scalar_density * vnormal * area;
            // These two components measure radial L_z transport only.
            // The lever arm is the requested cylinder radius, not cell radius.
            // Horizontal endcaps have nx=ny=0, hence zero radial contribution.
            const double advective_angular_momentum_flux =
                radius * (nx * momy - ny * momx) * vnormal * area;
            // Magnetic fields use the existing B^2/2 energy convention.
            const double maxwell_angular_momentum_flux =
                -radius * (nx * by - ny * bx) * bnormal * area;
            // First moments integrate the lever arm over the clipped disk
            // footprint exactly for the piecewise-constant cell state.
            // Accepted sign-bin approximation: bin this integrated footprint,
            // allowing opposing local L_z fluxes to cancel within a cell.
            // This affects separate sign bins, not their net sum; footprints
            // are intentionally not split along their zero-flux lines.
            const double vertical_advective_angular_momentum_flux =
                (cap_x_moment * momy - cap_y_moment * momx) * vnormal;
            const double vertical_maxwell_angular_momentum_flux =
                -(cap_x_moment * by - cap_y_moment * bx) * bnormal;
            const std::array<double, num_components> fluxes{
                mass_flux,
                hydro_energy_flux,
                mhd_energy_flux,
                scalar_flux,
                advective_angular_momentum_flux,
                maxwell_angular_momentum_flux,
                vertical_advective_angular_momentum_flux,
                vertical_maxwell_angular_momentum_flux,
                kinetic_energy_flux,
                thermal_enthalpy_flux,
                poynting_flux};
            for (std::size_t component = 0; component < fluxes.size(); ++component) {
              const std::size_t sign_bin = fluxes[component] < 0.0 ? 0 : 1;
              const auto index = surface_base + sign_bin * sign_stride +
                                 temperature_bin * temperature_stride +
                                 geometric_section * num_components + component;
              add_flux(index, fluxes[component]);
            }
          };

          for (std::size_t radius_idx = 0; radius_idx < params.radii.size();
               ++radius_idx) {
          const double radius = params.radii[radius_idx];
          const double radius2 = radius * radius;
          const auto i_range = axis_band(0, -radius, radius);
          if (!i_range.empty()) {
            for (int i = i_range.first; i <= i_range.last; ++i) {
              const int gi = box.lo.x + i;
              const double x0 = cell_edge(0, gi);
              const double x1 = x0 + level.geom.dx[0];
              const double min_x = min_dist_sq_to_interval(x0, x1);
              if (min_x > radius2) {
                continue;
              }

              const double y_extent = std::sqrt(std::max(0.0, radius2 - min_x));
              const auto j_range = axis_band(1, -y_extent, y_extent);
              if (j_range.empty()) {
                continue;
              }

              for (int j = j_range.first; j <= j_range.last; ++j) {
                const int gj = box.lo.y + j;
                const double y0 = cell_edge(1, gj);
                const double y1 = y0 + level.geom.dx[1];
                const double min_xy = min_x + min_dist_sq_to_interval(y0, y1);
                const double max_xy = max_dist_sq_to_interval(x0, x1) +
                                      max_dist_sq_to_interval(y0, y1);
                if (min_xy > radius2) {
                  continue;
                }

                for (std::size_t height_idx = 0;
                     height_idx < params.heights.size(); ++height_idx) {
                  const double height = params.heights[height_idx];
                  const std::size_t surface_idx = params.num_radii > 1
                      ? static_cast<std::size_t>(params.radius_indices[radius_idx])
                      : static_cast<std::size_t>(params.height_indices[height_idx]);
                  const auto k_range = axis_band(2, -height, height);
                  if (k_range.empty()) {
                    continue;
                  }
                  for (int k = k_range.first; k <= k_range.last; ++k) {
                    const int gk = box.lo.z + k;
                    const double z0 = cell_edge(2, gk);
                    const double z1 = cell_edge(2, gk + 1);
                    if (max_xy >= radius2 &&
                        cylinder_may_intersect_cell(radius2, height, x0, x1, y0,
                                                    y1, z0, z1)) {
                      const double x = 0.5 * (x0 + x1);
                      const double y = 0.5 * (y0 + y1);
                      const double rxy = std::sqrt(x * x + y * y);
                      if (rxy > 0.0) {
                        const double area =
                            cylindrical_section_area_in_intersecting_cell(
                                radius, height, x0, x1, y0, y1, z0, z1);
                        accumulate_flux(surface_idx, radius, i, j, k, x / rxy,
                                        y / rxy, 0.0, area, walls_section, 0.0,
                                        0.0);
                      }
                    }
                    // Take the cell on the cylinder's interior side when a
                    // cap coincides with a grid face, counting it only once.
                    const bool upper_cap = z0 < height && height <= z1;
                    const bool lower_cap = z0 <= -height && -height < z1;
                    if (upper_cap || lower_cap) {
                      const auto cap =
                          disk_rectangle_moments(radius, x0, x1, y0, y1);
                      if (upper_cap) {
                        accumulate_flux(surface_idx, radius, i, j, k, 0.0, 0.0,
                                        1.0, cap.area, endcaps_section, cap.x,
                                        cap.y);
                      }
                      if (lower_cap) {
                        accumulate_flux(surface_idx, radius, i, j, k, 0.0, 0.0,
                                        -1.0, cap.area, endcaps_section, cap.x,
                                        cap.y);
                      }
                    }
                  }
                }
              }
            }
          }
          }
          return hpx::make_ready_future();
        });
  }
}

} // namespace kangaroo
