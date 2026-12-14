# AMR operators

This page covers every high-level operation currently available on a mesh field
returned by `ds["field"]`.

Kangaroo has two useful kinds of mesh array:

- An **AMR field** covers the dataset's hierarchy of levels and blocks. Its
  `shape` is `None`.
- A **regular array** is a bounded rectangular result, such as a slice or
  projection. It has a concrete `shape` and materializes as one NumPy array.

Most element-wise operations work on either kind. Geometry-aware operations
such as slicing, projecting, vorticity, flux surfaces, and Toomre-Q start from
an AMR field.

## Operator overview

| Operation | Called on | Result |
|---|---|---|
| `+`, `-`, `*`, `/`, `**`, unary `-` | AMR or regular numeric array | Lazy `Array` with the same domain |
| `<`, `<=`, `>`, `>=`, `==`, `!=` | AMR or regular numeric array | Lazy boolean `MeshMask` |
| `mask1 & mask2` | Two matching mesh masks | Combined `MeshMask` |
| `rename(name)` | AMR or regular array | Same calculation with a new display name |
| `astype(dtype)` | AMR or regular numeric array | Lazy float32 or float64 `Array` |
| `slice(...)` | AMR field | Regular two-dimensional `Array` |
| `project(...)` | AMR field | Regular two-dimensional `Array` |
| `histogram(...)` | AMR or regular array | `Histogram` |
| `histogram2d(...)` | Two matching AMR or regular arrays | `Histogram2D` |
| `vorticity(y, z)` | Three AMR velocity fields | AMR vorticity-magnitude `Array` |
| `flux_surface_integral(...)` | Density AMR field plus MHD fields | `FluxSurfaceIntegral` |
| `cylindrical_flux_surface_integral(...)` | Density AMR field plus MHD fields | `CylindricalFluxSurfaceIntegral` |
| `toomre_q_profile(...)` | Density AMR field plus disk fields | `ToomreQProfile` |
| `iter_chunks()` | AMR or regular array | Iterator over NumPy arrays |

## Arithmetic and derived fields

Mesh arrays support normal Python arithmetic with finite numeric scalars and
with other arrays:

```python
density = ds["density"]
momentum_x = ds["xmom"]

velocity_x = (momentum_x / density).rename("velocity_x")
density_squared = density**2
shifted = 1.0 + density
negative = -density
```

The available operators are addition, subtraction, multiplication, division,
power, and unary negation. Scalars can appear on either side of addition,
subtraction, multiplication, and division; exponentiation uses
`array ** exponent`. Array-to-array expressions must use fields from the same
dataset view and the same physical domain. This prevents, for example,
accidentally adding two same-shaped slices taken at different coordinates.

Use `astype()` to choose floating-point precision:

```python
density_f32 = density.astype(kr.float32)
density_f64 = density_f32.astype("float64")
```

Mesh conversion currently supports only `float32` and `float64`.

## Comparisons and masks

Comparisons are lazy and return a `kr.MeshMask`:

```python
interesting = (ds["density"] > 1.0e-24) & (ds["temperature"] < 1.0e5)
mask_chunks = interesting.compute()
```

The available comparisons are `<`, `<=`, `>`, `>=`, `==`, and `!=`. Combine
two masks with `&`. Both masks must describe the same dataset and physical
domain. Mesh masks are materialized as boolean NumPy arrays, either inside an
`AMRChunkedArray` or as one bounded array.

At present, masks are useful as outputs and diagnostics; mesh-array indexing by
a mask is not part of the high-level API.

## Slices

`slice()` samples an AMR field on a plane perpendicular to `axis`:

```python
image = ds["density"].slice(
    axis="z",
    coord=0.0,
    resolution=(1024, 768),
    zoom=2.0,
)

pixels = image.compute()
```

Parameters:

- `axis`: `"x"`, `"y"`, `"z"`, or the corresponding index `0`, `1`, `2`.
- `coord`: physical coordinate along that axis. If omitted, Kangaroo chooses a
  cell-centered coordinate near the middle of the selected level.
- `resolution`: `(width, height)` or the string `"width,height"`. If omitted,
  the selected level's in-plane cell counts are used. The resulting NumPy shape
  is `(height, width)`.
- `zoom`: zoom around the center of the default view. Values greater than one
  show a smaller region.
- `rect`: optional physical in-plane bounds `(u_min, v_min, u_max, v_max)` in
  the two displayed axes. It replaces the rectangle chosen from `zoom`.

The output is a regular two-dimensional array. Arithmetic, comparisons, casts,
and histograms can be applied to it, but it cannot be sliced or projected again.

## Projections

`project()` integrates a field along an axis and places the result on a regular
two-dimensional grid:

```python
column_density = ds["density"].project(
    axis="z",
    bounds=(-2.0e21, 2.0e21),
    resolution=(1024, 1024),
    zoom=1.5,
)
```

Parameters:

- `axis`: projection direction, as `"x"`, `"y"`, `"z"`, `0`, `1`, or `2`.
- `bounds`: physical lower and upper limits along the projection direction. The
  full axis is used when omitted.
- `resolution`, `zoom`, and `rect`: control the output plane in the same way as
  `slice()`.
- `amr_cell_average`: keeps the default AMR cell-average treatment when `True`.

Projection results use `float64` and materialize as NumPy arrays.

## One-dimensional histograms

`histogram()` counts values in evenly spaced bins:

```python
hist = ds["density"].histogram(
    bins=128,
    range=(1.0e-30, 1.0e-20),
)
result = hist.compute()

counts = result.counts
edges = result.edges
```

Set `weights` to another array from the same dataset and domain for a weighted
histogram:

```python
mass_by_temperature = ds["temperature"].histogram(
    bins=100,
    range=(1.0, 1.0e8),
    weights=ds["cell_mass"],
)
```

Histograms over an AMR hierarchy leave out coarse cells covered by finer data,
so refined regions are not counted twice. Histograms on a slice or projection
operate on that bounded result only.

The lazy `Histogram` exposes `edges` before execution. `compute()` returns
`kr.HistogramResult` with `counts` and `edges` arrays.

## Two-dimensional histograms

`histogram2d()` bins two arrays together:

```python
phase = ds["density"].histogram2d(
    ds["temperature"],
    bins=(256, 256),
    range=((1.0e-30, 1.0e-20), (1.0, 1.0e8)),
    weights=ds["cell_mass"],
)

result = phase.compute()
counts, density_edges, temperature_edges = (
    result.counts,
    result.x_edges,
    result.y_edges,
)
```

The first array supplies the x values and the second supplies the y values.
`bins` and `range` contain one entry per axis. `weights` is optional. All input
arrays must share one dataset view and physical domain.

To restrict either AMR histogram to a spherical shell, pass `radial_range` in
**dataset length units**. For example, for a dataset whose coordinates are in
cm, this bins density and temperature only between 10 and 50 kpc:

```python
kpc = 3.085677581e21  # cm
phase = ds["density"].histogram2d(
    ds["temperature"],
    bins=(256, 256),
    range=((1.0e-30, 1.0e-20), (1.0, 1.0e8)),
    radial_range=(10 * kpc, 50 * kpc),
    center=(0.0, 0.0, 0.0),  # optional; defaults to the coordinate origin
)
```

A cell contributes only if its center satisfies `r_min < r < r_max`; cells
on either boundary are excluded. As with an unrestricted histogram, covered
coarse cells do not contribute, and `weights` can be supplied independently.
For `histogram2d()`, `exclude_cylinder=(radius, half_height)` drops cell
centers with cylindrical `R <= radius` and `|z| <= half_height` relative to
`center`, also in dataset length units. It can be used alone or with the
spherical shell. These spatial selections are not available on slices or
projections.

## Vorticity magnitude

Call `vorticity()` on the x velocity component and pass the y and z components:

```python
vorticity = ds["velocity_x"].vorticity(
    ds["velocity_y"],
    ds["velocity_z"],
)
```

The result is an AMR field containing the magnitude of the curl of the velocity
vector. It can feed directly into slices, projections, histograms, arithmetic,
or chunk-wise processing:

```python
vorticity_image = vorticity.slice(axis="z", resolution=(1024, 1024))
```

All three velocity components must come from the same dataset view.

## Spherical flux surfaces

`flux_surface_integral()` calculates inward and outward fluxes through one or
more spheres centered at the physical origin. Call it on density and supply the
other hydrodynamic and magnetic fields:

```python
flux = ds["density"].flux_surface_integral(
    momentum=(ds["xmom"], ds["ymom"], ds["zmom"]),
    energy=ds["Etot"],
    passive_scalar=ds["metal_density"],
    magnetic_field=(ds["Bx"], ds["By"], ds["Bz"]),
    radius=(1.0e21, 2.0e21, 4.0e21),
    gamma=5.0 / 3.0,
)

result = flux.compute()
```

`radius` may be one positive radius or a sequence. The result identifies its
radii and component names alongside the `values` array. Components cover mass,
hydrodynamic energy, MHD energy, and passive-scalar flux, each split into
negative (inward) and positive (outward) contributions.

To split each contribution into temperature intervals, provide both a
temperature field and increasing bin edges:

```python
flux_by_temperature = ds["density"].flux_surface_integral(
    momentum=(ds["xmom"], ds["ymom"], ds["zmom"]),
    energy=ds["Etot"],
    passive_scalar=ds["metal_density"],
    magnetic_field=(ds["Bx"], ds["By"], ds["Bz"]),
    radius=2.0e21,
    temperature=ds["temperature"],
    temperature_bins=(0.0, 1.0e4, 1.0e6, 1.0e9),
)
```

Add `bulk_profiles=True` to the temperature-binned call to compute surface
means. The four signed fluxes in `result.values` keep the same shape.
`result.bulk_profiles` is `None` unless requested; otherwise it contains one
profile per radius, even for a single radius. For example, after enabling
profiles in the call above:

```python
result = flux_by_temperature.compute()
profile = result.bulk_profiles[0]
mean_density = profile["all"]["density_area_g_cm3"]
first_bin = profile["outward"]["by_temperature"][0]
mean_velocity = first_bin["radial_velocity_density_weighted_kms"]
```

`all` includes all selected gas; `outward` includes only positive radial
velocities. Both report area, area-weighted density, and area- and
density-weighted means of radial velocity (km/s) and temperature (K).
Totals use the combined weights across bins. Empty selections have zero
area and `None` means.

The Python operators leave fluxes unbinned by default. The spherical and
cylindrical batch jobs use edges `(0, 930, 3775, 7068, 2e4, 5e5, 1e9)` K.
For Quokka's `CloudyData_UVB=HM2012_resampled.h5` with photoelectric heating,
930 and 3775 K mark the main pressure minimum and maximum along the C++
source term's thermal equilibrium curve. At 7068 K the inferred electron
abundance reaches `n_e/n_H = 0.5` on that curve. These three edges are
rounded to the nearest kelvin. The 20,000 and 500,000 K cuts are conventional.

Radii must intersect the mesh. `gamma` must be greater than one.

## Cylindrical flux surfaces

`cylindrical_flux_surface_integral()` measures flux through a cylinder aligned
with the z axis. It reports the endcaps and cylindrical walls separately:

```python
flux = ds["density"].cylindrical_flux_surface_integral(
    momentum=(ds["xmom"], ds["ymom"], ds["zmom"]),
    energy=ds["Etot"],
    passive_scalar=ds["metal_density"],
    magnetic_field=(ds["Bx"], ds["By"], ds["Bz"]),
    radius=8.0e21,
    height=(1.0e21, 2.0e21, 4.0e21),
)

result = flux.compute()
print(result.geometric_sections)  # ("endcaps", "walls")
```

`radius` is one fixed positive value. `height` may be one positive half-height
or a sequence of half-heights. Temperature bins and `gamma` work as they do for
spherical flux surfaces. The returned result also carries `radius`, `heights`,
component names, and temperature-bin edges.

### Angular-momentum transport

The cylinder is centered at the coordinate origin and aligned with the z axis.
Eight components are returned, in order: mass, hydrodynamic energy, MHD energy,
passive scalar, **advective radial angular momentum**, **Maxwell radial angular
momentum**, **advective vertical angular momentum**, and **Maxwell vertical
angular momentum**. The first six components retain their previous order; raw
output arrays now have eight entries per geometric section. Rebuild the native
extension together with Python. The transported quantity is `L_z = x p_y - y p_x`.

For a cylinder wall, the integrated fluxes are

- advective: `integral R * rho * v_R * v_phi dA`;
- Maxwell: `-integral R * B_R * B_phi dA`.

Magnetic fields use the existing convention `magnetic_energy_density = B^2/2`
(i.e. Gaussian fields divided by `sqrt(4*pi)`). Positive flux carries positive
`L_z` outward. Each component is binned by **its own flux sign**, not by the
sign of radial velocity: retrograde inflow can carry positive outward `L_z`
flux. Sum the negative and positive bins to obtain a net flux. The two new
radial components are zero on horizontal endcaps; the two vertical components
are zero on walls. For the endcaps the vertical fluxes are

- advective: `integral (x*p_y - y*p_x) * v_z * n_z dA`;
- Maxwell: `-integral (x*B_y - y*B_x) * B_z * n_z dA`.

Here `n_z=+1` on the upper cap and `n_z=-1` on the lower cap. The `endcaps`
section sums both outward-oriented caps, not both fluxes in the +z direction.
For example, a prograde bipolar wind contributes positive advective flux on
both caps. Uniform upward throughflow contributes oppositely signed fluxes
and can have zero net flux despite nonzero transport through each cap.
There is no isotropic pressure contribution on the ideal cylindrical surface.

**Accepted approximation for endcap sign bins:** each cell's clipped cap
footprint is integrated before its contribution is assigned to the negative or
positive bin. Even with piecewise-constant fields, the lever-arm factors
`x*p_y - y*p_x` and `x*B_y - y*B_x` can change sign within that footprint.
Opposing contributions then cancel within the cell: for example, `+5` and `-3`
are recorded as `+2`, rather than separately. The signed bins therefore can
underestimate the magnitudes of the separately integrated positive and negative
fluxes. Their sum, the net endcap flux, is unaffected by this binning approximation.
The effect is expected to be small when the relevant spatial variation is well
resolved; this is not a quantitative error bound. Splitting footprints at their
zero-flux lines is intentionally not implemented.

```python
import numpy as np

nt = 1 if result.temperature_bins is None else len(result.temperature_bins) - 1
# Logical axes: half-height, flux sign, temperature, section, component.
values = np.asarray(result.values).reshape(len(result.heights), 2, nt, 2, 11)
net = values.sum(axis=(1, 2))
radial_advective = net[:, 1, 4]   # section 1 is walls
radial_maxwell = net[:, 1, 5]
radial_total = radial_advective + radial_maxwell
vertical_advective = net[:, 0, 6]  # section 0 combines both endcaps
vertical_maxwell = net[:, 0, 7]
vertical_total = vertical_advective + vertical_maxwell
```

Cylindrical flux JSON also includes `kinetic_energy_flux_cylinder`,
`thermal_enthalpy_flux_cylinder`, and `poynting_flux_cylinder` (indices 8–10).
Each is an integrated power in erg/s for cgs input and is tabulated by its
own sign, geometric section, and temperature bin when requested. Net kinetic
plus net enthalpy equals net hydro energy flux; adding net Poynting gives
net MHD energy flux. These identities do not generally hold separately within
positive and negative sign bins, because the channels are binned independently.

The angular-momentum channels are angular momentum per time (`g cm^2 s^-2` for cgs inputs), not flux
per area and not a time-integrated change. No gravitational torque is included.
The existing geometry approximates the curved wall by tangent-plane sections
of intersecting AMR cells and uses piecewise-constant states. The wall lever
arm is the requested `radius`. Check spatial convergence for the radii used.
Endcap footprints are clipped to the circular disk. Their areas and first
moments (`integral x dA`, `integral y dA`) are integrated analytically, so the
lever arm is integrated over each footprint, not fixed to the cylinder rim.
Fluid and magnetic fields are still piecewise constant within each cell.
On a grid-aligned cap, the cell on the cylinder's interior side supplies the
state, with that face counted once. A wall tangent plane coincident with a cell
face likewise belongs only to the interior-side cell. AMR coverage excludes
superseded cells.

This also corrects pre-existing endcap mass/energy/scalar integration: blocks
inside the radius are included, boundary footprints are clipped, and coincident
cell faces are not counted twice. Consequently those endcap results can change;
the existing wall geometry and radial angular-momentum definition are unchanged.
This is a plotfile reconstruction, not the simulation's Riemann-solver flux.

The existing CLI emits both new components in each flux dictionary, plus net
advective, Maxwell, and total fluxes under
`derived.radial_angular_momentum_flux_by_height[i].by_geometric_section.walls`
and
`derived.vertical_angular_momentum_flux_by_height[i].by_geometric_section.endcaps`:

```bash
pixi run -e pixi-hpx python scripts/plotfile_cylindrical_flux_surface.py PLOTFILE \
    --radius-kpc 8 --height-kpc 2 --output-json cylinder_R8_H2.json
```

Run once per desired radius for a radial profile. The existing input requirements
(including energy, passive scalar, and all magnetic components) are unchanged.

## Gas Toomre-Q profiles

`toomre_q_profile()` accumulates the radial information needed to calculate gas
Toomre-Q profiles in a disk centered on `center` and oriented in the xy plane:

```python
profile = ds["density"].toomre_q_profile(
    momentum=(ds["xmom"], ds["ymom"]),
    internal_energy=ds["gasInternalEnergy"],
    magnetic_field=(ds["Bx"], ds["By"], ds["Bz"]),
    potential=ds["gpot"],
    z_bounds=(-4.0e21, 4.0e21),
    radial_range=(0.5e21, 16.0e21),
    bins=64,
    center=(0.0, 0.0, 0.0),
    gamma=5.0 / 3.0,
)

result = profile.compute()
```

The operator accepts either evenly spaced bins through `radial_range` plus
`bins`, or an explicit sequence of `radial_edges`:

```python
profile = ds["density"].toomre_q_profile(
    momentum=(ds["xmom"], ds["ymom"]),
    internal_energy=ds["gasInternalEnergy"],
    magnetic_field=(ds["Bx"], ds["By"], ds["Bz"]),
    potential=ds["gpot"],
    z_bounds=(-4.0e21, 4.0e21),
    radial_edges=(0.5e21, 1.0e21, 2.0e21, 4.0e21, 8.0e21),
)
```

Do not combine `radial_edges` with `radial_range` or `bins`.

The result contains the accumulated `moments`, their component names, the
actual radial edges, the vertical bounds, center, and gamma. The seven moment
components are mass, internal energy, magnetic-field-squared volume term, radial
momentum, radial-velocity second moment, radial gravity, and sampled volume.
These are the ingredients used by the plotting workflow to derive the final
thermal, turbulent, and magnetic Toomre-Q curves; the result is intentionally
more reusable than a single precomputed Q array.

## Materializing AMR data safely

An unbounded AMR field returns `kr.AMRChunkedArray`:

```python
hierarchy = ds["density"].compute()

for chunk in hierarchy:
    print(chunk.level, chunk.block, chunk.box)
    consume(chunk.values)
```

There is no `gather=True` mode for an AMR hierarchy because refinement levels
may overlap and blocks do not have a single linear ordering. Use one of these
approaches instead:

- `array.iter_chunks()` for block-wise processing;
- `array.slice(...)` for a regular plane;
- `array.project(...)` for an axis-integrated regular image;
- `array.histogram(...)` or `array.histogram2d(...)` for global distributions.
