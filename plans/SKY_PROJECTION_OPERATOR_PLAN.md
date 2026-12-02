# Sky Projection Operator for MW Phase3

## Goal

Make synthetic all-sky Hα and H I maps for a mock observer inside an MW
Phase3 simulation. Trace rays through the original 3D AMReX plotfile: the
existing Cartesian maps integrate along parallel sightlines and no longer
retain the depth information needed for an observer-centered view. Store the
result in HEALPix; use Mollweide only for display.

The first version computes intrinsic, optically thin Hα surface brightness and
H I column density. Dust extinction, 21 cm radiative transfer, and
velocity-resolved maps are out of scope.

## Operator interface

Add a tracer-agnostic `Pipeline.sky_projection` method, following the field or
fused-expression interface of `Pipeline.uniform_projection` in
[`analysis/pipeline.py`](../analysis/pipeline.py). Proposed usage:

```python
integral = pipe.sky_projection(
    expression=tracer_expression,
    variables=tracer_fields,
    observer=observer_xyz_cm,
    toward_center=galactic_center_direction,
    north=disk_normal_direction,
    nside=128,
    distance_bounds=(0.0, None),
    out="tracer_los_integral",
)
```

A precomputed cell field can be passed instead of `expression` and
`variables`. The return value is a field handle for a single `float64` array of
length `12 * nside**2`, in HEALPix RING order. The implementation accepts
integer `nside` values from 1 to 8192, though memory limits practical use
well before that upper bound. The
operator returns a path integral in input-field units times cm, without tracer
normalization. Validate the HEALPix resolution, the finite observer position
and frame vectors, and monotonically increasing, nonnegative distance bounds.
`None` for the upper bound means integrate to the edge of the plotfile. Do
not wrap rays periodically.

The observer is in plotfile coordinates (cm). Normalize `north` to get the sky
pole, project `toward_center` onto the plane perpendicular to that pole, and
normalize it to get the longitude-zero direction. Reject degenerate frames.
Define increasing longitude along `north × longitude_zero`. Use this frame
to transform each HEALPix direction into a unit vector in simulation
coordinates. Keep the observer location and disk frame explicit rather than
hard-coding a Solar-circle position for all snapshots.

## AMR ray integration

Treat each valid cell value as constant over its cell. For direction `d`, the
ray is `observer + s*d` and the integral is the sum of `value * Δs` over all
intersected, uncovered cells. Because `d` is a unit vector, the interval
length `Δs` is a physical path length in cm.

1. **Lower over AMR levels and blocks.** Use `covered_volume_boxes` from
   [`analysis/amr_coverage.py`](../analysis/amr_coverage.py) to identify cells
   covered by finer levels. Use those masks so a ray counts only the finest
   available data at each position. Cull blocks wholly outside the distance
   shell before requesting data or encoding the refinement masks. Build
   physical block and cell bounds from each level's `x0`, `dx`, and
   `index_origin`, not from level-zero spacing.
2. **Find candidate rays per block.** Query HEALPix directions inside a
   conservative angular cap enclosing the block as seen by the observer. A
   bounding sphere around the block gives a simple cap for an observer outside
   that sphere; fall back to all directions for blocks whose bounding sphere
   contains the observer. The cull must never drop a true hit. Use an exact
   ray–box slab intersection to reject false positives and clip each hit to
   the requested distance interval. Avoid testing every ray against every
   block.
3. **Walk the intersected cells.** Use 3D voxel traversal (DDA) from the entry
   point to the exit point. Skip covered cells, and evaluate the input field
   or fused expression only where it contributes. Use consistent half-open
   cell and block bounds, handle zero direction components, and advance all
   tied axes at an edge or corner so grazing rays do not double count.
4. **Accumulate and reduce.** Deposit `value * Δs` into the angular pixel.
   Reuse the streaming worker-local accumulation pattern in
   [`analysis/ops.py`](../analysis/ops.py) and
   [`cpp/src/runtime.cpp`](../cpp/src/runtime.cpp): block tasks do not emit
   maps, and a dependent finalization stage sums across workers and HPX
   localities. Keep plan parameters specific to sky geometry rather than
   overloading the Cartesian projection parameters.

Start with one ray per HEALPix pixel center. This is a directional sample,
not a solid-angle average; a compact Hα source can fall between rays. If a
resolution study shows poor convergence, average rays through equal-area
HEALPix subpixels. For dense accumulation, budget `8 * 12 * nside**2` bytes
per active worker per tracer (about 1.5 MiB at `nside=128`, 24 MiB at
`nside=512`). Use angular tiles if the target resolution makes this too
expensive. Keep tracer expressions separate from geometry so a future
multi-tracer kernel can share ray traversal if profiling warrants it.

## Tracer recipes and products

| Map | Cell input and line-of-sight integral | Saved units |
| --- | --- | --- |
| Intrinsic Hα | Case-B volume emissivity `j_Hα` from [`scripts/plotfile_halpha.py`](../scripts/plotfile_halpha.py), using explicit electron and proton densities or the script's EOS approximation. Convert `∫ j_Hα ds / (4π)` from per steradian to per square arcsecond by dividing by `ARCSEC_PER_RAD**2`. | `erg s^-1 cm^-2 arcsec^-2` |
| H I column | Atomic hydrogen number density `n_HI` from the continuous EOS weighting in [`scripts/plotfile_hi_column.py`](../scripts/plotfile_hi_column.py). Save `∫ n_HI ds` directly. | `cm^-2` |

Reuse the existing tracer expressions, including their input checks and Hα
cuts. Extract the H I expression from the Cartesian wrapper so both paths use
one definition. Do not apply a Cartesian pixel-area division or an extra
`1/s²` factor: these are line integrals for surface brightness and column,
not flux from a finite volume element.

Save the HEALPix array and metadata together: `nside`, ordering, ray sampling,
observer position, sky frame, distance limits, units, plotfile and simulation
time, input fields, and tracer model and cuts. Use [`scripts/plotfile_sky_projection.py`](../scripts/plotfile_sky_projection.py)
to write the maps and metadata to an NPZ. The optional `--mollweide` PNG is
only a preview; its pixels do not replace the native sky map.

## Implementation and validation

1. **Validate geometry in isolation.** For a uniform rectangular box, compare
   each ray against the analytic chord length times the field value. Include
   an off-center observer, axis-aligned rays, rays on shared faces or through
   corners, truncated distance ranges, and rays that miss. Compare angular
   culling with an exhaustive ray–box check on a small sky grid. Verify that
   the center direction and disk north land at the intended sky coordinates.
2. **Validate AMR and streaming.** Use a two-level box with different coarse
   and fine values and known intersection lengths. Assert that the refined
   segment replaces, rather than adds to, the coarse contribution. Split the
   same box into different block layouts and compare field and equivalent
   fused-expression results. Compare single- and multi-locality sums within a
   floating-point tolerance.
3. **Run a Phase3 pilot.** Run both tracers for one snapshot with a fixed
   observer and distance range at two angular resolutions. Check the sky
   orientation and units, compare maps on a common HEALPix grid, and record
   runtime and peak memory. Use the changes in compact Hα structure and
   extended H I features to decide whether finer angular resolution or
   subpixel sampling is needed before processing more snapshots.

### Phase3 pilot results

Snapshot `noCGM_1uG/Phase3_EMEF/plt0840000` was run on one HPX locality with
12 threads. The observer was at `(8.2, 0, 0)` kpc, looking toward `−x` with
`+z` north, and rays were limited to 1 kpc. Both tracers used the EOS recipes.
The native NPZ arrays and Mollweide previews are in the local output directory
`results/noCGM_1uG_Phase3/plt0840000/sky/`.

| `nside` | Wall time (including plotfile open and plots) | Peak process RSS |
| --- | ---: | ---: |
| 32 | 9 min 59 s | 4.08 GiB |
| 64 | 48 s | 2.98 GiB |

The runs had different filesystem cache conditions, and the second used the
shell-pruned refinement masks. These timings are not a scaling comparison.
Both maps were finite and nonnegative. From `nside=32` to `64`, the all-sky
mean changed by +0.75% for H I and −0.52% for Hα. After averaging the four
fine samples in each coarse pixel, the brightest quartile of nonzero pixels
had a median absolute relative difference of about 1.9% for H I and 1.8% for
Hα (90th percentile about 9.6% for both). This supports `nside=64` as a
starting point for this short local view, not a convergence guarantee for
longer rays or compact sources. Multi-locality execution was not exercised;
the `pixi-hpx` build used for validation has networking disabled.
