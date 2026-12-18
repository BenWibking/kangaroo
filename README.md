# Kangaroo [experimental]

![Kangaroo logo](docs/src/logo.webp)

Kangaroo is a prototype distributed analysis runtime with:
- a lazy scientific Python API in `kangaroo/`
- compatibility and advanced low-level interfaces in `analysis/`
- an HPX/C++ runtime in `cpp/`
- plotfile-focused workflows in `scripts/plotfile_*.py`

Use the `kangaroo` CLI for the batch workflows below. For custom Python
analyses, `import kangaroo as kr`, open a dataset, build expressions from named
fields, and call `compute()` at the desired local materialization boundary.
Explicit clients and the advanced IR/runtime modules remain available for launchers, kernel development, and direct chunk access.

## Requirements

- Python 3.13 (Pixi environment)
- CMake + C++ toolchain (installed by Pixi)
- On macOS, Apple Command Line Tools (`xcode-select --install`) for the system SDK
- HPX (Pixi-managed by default)

## Setup and Build

If you do not have [Pixi](https://pixi.sh/) installed, install it on Linux or
macOS with the [official installer](https://pixi.sh/latest/installation/):

```bash
curl -fsSL https://pixi.sh/install.sh | sh
export PATH="$HOME/.pixi/bin:$PATH"
pixi --version
```

The installer adds Pixi to your shell startup configuration. The `export` above
makes it available in the current shell; new terminals pick it up automatically.

Then, from the Kangaroo repository root:

The `pixi-hpx` environment installs HPX 1.11.0 and the matching compiler,
Boost, HDF5, and Python dependencies. No separate HPX installation is needed.

```bash
pixi install -e pixi-hpx
pixi run -e pixi-hpx configure
pixi run -e pixi-hpx build
pixi run -e pixi-hpx install
```

These tasks configure and build in `.pixi/build-pixi-hpx`, then install Kangaroo
into `.pixi/envs/pixi-hpx`. Use this same environment for Python API commands.
The plain `pixi install` command installs the separate `default`
environment, which does not include HPX.

Verify the installed Python API:

```bash
pixi run -e pixi-hpx python -c "import kangaroo; from analysis import _core, _plotfile; print('Kangaroo ready')"
```

Run tests:

```bash
pixi run -e pixi-hpx test
```

If `analysis._core` fails to import, install the extension module with `pixi run -e pixi-hpx install`.

On macOS, if the linker reports `libSystem.tbd: unknown architecture` with a
newer Apple SDK, select a compatible installed SDK before configuring. For
example, with the macOS 26.5 SDK installed:

```bash
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export KANGAROO_BUILD_DIR=.pixi/build-pixi-hpx-sdk26
pixi run -e pixi-hpx install
```

Use a fresh build directory when changing SDKs or compiler environments.

## Documentation

The HTML documentation is built with [mdBook](https://rust-lang.github.io/mdBook/):

```bash
mdbook serve docs --open
```

Use `mdbook build docs` for a one-off build. The generated site is written to
`docs/book/` and is published at <https://benwibking.github.io/kangaroo/> after
changes land on `main`.

## Plotfile Workflows with the CLI

Add the checkout's launcher to `PATH` from the repository root (repeat this in
new shells, or add the absolute path to your shell configuration):

```bash
export PATH="$PWD/scripts:$PATH"
kangaroo --help
```

The CLI submits the existing analysis jobs through Slurm. Submission requires
`sbatch` and `srun`. By default, batch jobs use the same `.pixi/envs/pixi-hpx`
Python and HPX installation as the build above, with one node and one task.
No compiler modules or Spack installation are needed for this mode. Account and
partition defaults in `batch/*.submit` are cluster-specific; override them after
`--` as needed.

The vendored HPX has networking disabled. Multi-node MPI jobs require the
separate Spack build and its matching Python environment:

```bash
KANGAROO_HPX_BACKEND=spack-hpx kangaroo spherical-flux /path/to/plt000100 -- --nodes=4
```

This opt-in mode retains the cluster GCC module, Spack HPX/MPI launcher, and
library paths. Install Kangaroo with the `install-spack-hpx` task before using it.
Pixi mode rejects allocations containing multiple nodes or tasks to avoid
launching independent analyses against the same output files.

Run these examples from the repository root so submission outputs and plotting
inputs share `results/<campaign>/<plotfile>/<analysis>/`. Set a campaign once:

```bash
export KANGAROO_CAMPAIGN=noCGM_0.1uG_Phase0
```

Alternatively, supply `--campaign NAME` on each command.

### Submit analyses

Each command takes one full plotfile directory. Preview a submission with
`--dry-run`, and pass Slurm options after `--`:

```bash
kangaroo toomre-q /path/to/plt000100
kangaroo enclosed-sfr /path/to/plt000100 -- --time=01:00:00
kangaroo cylindrical-flux /path/to/plt000100 --dry-run
kangaroo cylindrical-flux /path/to/plt000100
kangaroo cylindrical-radial-flux /path/to/plt000100
kangaroo spherical-flux /path/to/plt000100
kangaroo projection /path/to/plt000100
kangaroo jobs
```

`kangaroo jobs` lists pending and running Kangaroo jobs with their job ID,
name, state, elapsed time, node count, and assigned nodes or pending reason.
Relative plotfile paths are resolved before submission; jobs run from the
repository root. Outputs and Slurm logs go under `results/`. Existing batch
settings control scientific parameters and overwrite behavior. Set
`KANGAROO_PROGRESS=1` to show a progress bar in the Slurm output without a JSONL
file. Set `KANGAROO_EVENT_LOG=auto` separately to save a trace (the diagnostic
flux profile defaults to saving one). For example:

```bash
R_MIN_KPC=0.5 R_MAX_KPC=16 Z_MAX_KPC=4 kangaroo toomre-q /path/to/plt000100
```

`toomre-q` writes a shared-axis PNG and a CSV with thermal + magnetic,
thermal + resolved radial turbulence, and thermal + resolved radial turbulence
+ magnetic gas stability measures. Its batch defaults are `0 <= R <= 17.5 kpc`,
`0.25 kpc` bins, and `|z| <= 1 kpc`. Full plotfiles must contain momentum,
internal energy, magnetic fields, and `gpot`.

`projection` uses the stellar yz-map settings in `batch/make_projection.submit`
and writes `stellar_projection_yz.png`.

`temperature-density` sums gas mass (`density × cell volume`) into logarithmic
bins, excluding coarse cells covered by finer AMR grids. Specify positive ranges
in g/cm³ and K; cells outside either range are omitted. Density and temperature
fields are inferred from plotfile metadata, or can be set with `--density FIELD`
and `--temperature FIELD`. `histogram` is an alias for `temperature-density`.
Pass `--radial-range-kpc MIN MAX` to include only cells whose centers satisfy
`MIN < r < MAX` about the origin (or `--center-kpc X Y Z`). Omit the option to
include the full volume. Use `--exclude-cylinder-kpc 25 0.25` to drop cells
whose centers have cylindrical radius `R <= 25 kpc` and `|z| <= 0.25 kpc`.
The cylinder is aligned with the z-axis and shares `--center-kpc` with the shell;
you can use either selection on its own or combine them. The command assumes
plotfile lengths are in cm.

```bash
kangaroo histogram /path/to/plt000100 --campaign my_run \
  --density-range 1e-30 1e-20 --temperature-range 10 1e9 --radial-range-kpc 10 50 \
  -- --time=02:00:00
kangaroo plot-temperature-density plt000100 --campaign my_run
```

To make an **ejecta-mass weighted** diagram for the same shell:

```bash
kangaroo histogram /path/to/plt000100 --campaign my_run \
  --density-range 1e-30 1e-20 --temperature-range 10 1e9 \
  --radial-range-kpc 10 50 --ejecta-density scalar_0
```

Pass the plotfile field holding the ejecta **partial density** in g/cm³, not a
mass fraction. The axes are still gas density and temperature, but each cell
contributes `ejecta_density × cell volume`. This writes
`temperature_density_ejecta_histogram.json` alongside the gas histogram without
replacing it. `kangaroo plot-temperature-density` plots each available histogram;
the ejecta image is `temperature_density_ejecta.png`. When both histograms are
present, it also writes `temperature_density_ejecta_fraction.png`, showing ejecta
mass divided by total gas mass in each bin. Bins with no gas mass are left blank.
The two histograms must use the same plotfile, fields, bin edges, and spatial
selection. To retain an existing pair, use a different `--campaign` when
running the gas and ejecta histograms with a new exclusion.

`temperature_density/temperature_density_histogram.json` stores the physical
bin edges, mass per bin in solar masses (density index first), and total in-range
mass. The plotting command writes `temperature_density.png` beside it and
requires only the JSON. On large plotfiles, increase bin counts cautiously:
partial histograms use memory proportional to blocks per level × bins per plot.

### Cylindrical H I mass flux by height

Set `hi_mass_flux=True` on `cylindrical_flux_surface_integral` and pass
`temperature` and volumetric `internal_energy`, or use `--hi-mass-flux`
with a fixed radius in the plotfile script:

```bash
pixi run -e pixi-hpx python scripts/plotfile_cylindrical_flux_surface.py /path/to/plt000100 \
  --radius-kpc 8 --zmin-kpc 0.1 --zmax-kpc 10 --nbins 32 \
  --hi-mass-flux --output-json flux_hi.json
```

The script recognizes `temperature` and `gasInternalEnergy` by default;
`--temperature` and `--internal-energy` override the fields. Set
`KANGAROO_HI_MASS_FLUX=1` for the `cylindrical-flux` batch command.

The diagnostic uses the same equilibrium EOS as the H I column map to
estimate `rho_HI = X_H * rho * clip(1 − n_e/n_H, 0, 1)`. It computes one
net flux per half-height, summing walls and both endcaps with outward
normals (positive means net outflow). It skips cells with invalid EOS inputs
and is independent of the optional bulk temperature bins. All ordinary
bulk flux outputs remain unchanged; there are no H I/non-H I splits.

The curve is `result.hi_mass_flux_g_s` in Python, ordered like `result.heights`.
In JSON, each `fluxes_by_height` row adds a `hi_mass_flux_g_s` scalar. A
single-height run also has a top-level scalar.

### Spherical bulk profiles on the flux surfaces

Pass `bulk_profiles=True` on `flux_surface_integral` (with `temperature` and
`temperature_bins`), or use `--bulk-profiles` with `--temperature-bins` in the
plotfile script:

```bash
pixi run -e pixi-hpx python scripts/plotfile_flux_surface.py /path/to/plt0840000 \
  --rmin-kpc 0.1 --rmax-kpc 50 --nbins 50 \
  --temperature-bins 0 20000 1e9 --bulk-profiles \
  --output-json spherical_flux_bulk_plt0840000.json
```

In Python, `result = flux.compute()` keeps the four signed fluxes in
`result.values`. With `bulk_profiles=True`, `result.bulk_profiles[i]` is the
same dictionary as `fluxes_by_radius[i]["bulk_profiles"]` in JSON, in
`result.radii` order. Use index `0` for a single radius. Without profiles,
`result.bulk_profiles` is `None`.

```python
for radius, profile in zip(result.radii, result.bulk_profiles, strict=True):
    outflow = profile["outward"]
    print(radius, outflow["radial_velocity_density_weighted_kms"])
```

Each `fluxes_by_radius` entry retains the usual four signed fluxes and adds
`bulk_profiles.all` and `bulk_profiles.outward` (strictly positive radial
velocity). Each has a total across the selected temperatures and a
`by_temperature` array ordered by the supplied edges. For the example, the
second bin is 20,000–1e9 K. Density is `∫ρ dA / ∫dA`; density-weighted
(mass-weighted) radial velocity and temperature are `∫ρ v_r dA / ∫ρ dA` and
`∫ρ T dA / ∫ρ dA`; area-weighted (thin-shell volume-weighted, since `dV = dA dr`)
radial velocity and temperature are `∫v_r dA / ∫dA` and `∫T dA / ∫dA`. These are
means over the selected spherical surface area, not finite-thickness
volume-shell or mass-flux-weighted means. `area_cm2` lets you track covering
fraction. Empty selections have zero area and null means. Without
`--bulk-profiles` the flux result layout is unchanged.

To remove the disk from every shell, pass `--exclude-cylinder-kpc RADIUS
HALF_HEIGHT` (or `exclude_cylinder=(radius, half_height)` in dataset length units
on `flux_surface_integral`). All gas in cells whose centers lie inside or on the
origin-centered, z-aligned cylinder is dropped from the fluxes and bulk profiles,
using the same cell-center test as the projections. The JSON records
`exclude_cylinder_kpc`, and each `fluxes_by_radius` row adds `kept_area_fraction`,
the geometric fraction of that sphere outside the cylinder. To submit with Slurm:

```bash
kangaroo spherical-flux /path/to/plt0840000 --rmin-kpc 0.1 --rmax-kpc 50 --nbins 50 \
  --temperature-bins 0,2e4,1e9 --bulk-profiles --exclude-cylinder-kpc 25 2
```

This writes `spherical_flux/flux_surface_bulk_nodisk_R25_H2_<hash>.json`. The name
records every option above: `--bulk-profiles` adds `_bulk`, the cut adds
`_nodisk_R25_H2`, and the radial and temperature settings add a short hash of
their values, so runs with different settings do not overwrite each other.
Settings left at the batch defaults (including `RMIN_KPC`, `RMAX_KPC` and
`NBINS` from the environment) are not hashed. To plot that run, pass the same
options:

```bash
kangaroo plot-spherical-flux plt0840000 --rmin-kpc 0.1 --rmax-kpc 50 --nbins 50 \
  --temperature-bins 0,2e4,1e9 --bulk-profiles --exclude-cylinder-kpc 25 2
```

To estimate the scatter around each shell, add `--octants` (or `octants=True` on
`flux_surface_integral`). Every `fluxes_by_radius` row then gains an `octants`
list of eight entries with the same `fluxes`, `flux_bins`,
`flux_bins_by_temperature` and `bulk_profiles` as the full sphere, plus
`signs_xyz`, the signs of x, y and z in that octant. Cells belong to the octant
that contains their centers (a center at zero counts as positive). The octant
fluxes and `area_cm2` sum to the full-sphere values, up to rounding. Octants
split at the z = 0 plane and the excluded cylinder is symmetric, so
`kept_area_fraction` applies to each octant too. In Python, `result.octants` is a
tuple of eight results in `kangaroo.results.OCTANT_SIGNS` order. The output file
name gains `_octants`.

To see how the flow changes with latitude, add instead `--latitude-bins
-90,-60,-30,0,30,60,90` (or `latitude_bins=...` on `flux_surface_integral`):
signed latitude edges in degrees, increasing from -90 to 90. Every row then gains
a `latitude_bins` list, south to north, with the same entries as the full sphere
plus `latitude_deg`, the band's edges. Cells belong to the band of their
centers' latitude, asin(z / r); a center on an edge belongs to the band above
it. The bands sum to the full sphere. Unlike octants, bands lose different
shares of their area to the excluded cylinder, so with `--exclude-cylinder-kpc`
each band also gets its own `kept_area_fraction`. In Python, `result.latitudes`
is a tuple of one result per band. A run takes octants or latitude bins, not
both. The output file name gains `_lat` and the edges join its hash.

### Edge-on H I column density

On a compute node, run the H I projection directly in `pixi-hpx`:

```bash
pixi run -e pixi-hpx python scripts/plotfile_hi_column.py /path/to/plt000100 \
  --axis x --rect-kpc -18 -6 18 6 --los-kpc -20 20 \
  --resolution 256 64 --output-prefix results/hi_edge_on --progress
```

The line of sight is `x` (image axes `y, z`) or `y` (image axes `x, z`),
with `z` assumed to be the disk normal. If the crop and LOS bounds are omitted,
the full plotfile domain is used. The streaming executor evaluates H I inside
each block task and accumulates directly into one reusable image per HPX worker.
There is no derived H I grid or partial image per AMR block. The sum can vary
slightly with task scheduling; it is not bitwise reproducible. A full line of
sight runs as a single projection by default.

This follows [QED VI §2.3](https://arxiv.org/abs/2610.35115): it infers the
cell's electron abundance from the equilibrium EOS using `gasDensity`,
`gasInternalEnergy` (thermal energy **per volume**), and `temperature` in cgs.
It projects `n_H × clip(1 − x_e, 0, 1)`, not the paper's binary neutral-phase
cut. Helium electrons can make this estimate slightly low. The calculation
inherits the snapshot's equilibrium and shielding assumptions; it does not
recalculate the ionization state with a different cooling table or model 21 cm
radiative transfer.

`PREFIX.npz` stores the linear H I column in cm⁻² (z index first, horizontal
index second), the pixel edges, and the LOS bounds. `PREFIX.png` shows the same
map on a logarithmic color scale.

### Intrinsic Hα surface brightness

```bash
pixi run -e pixi-hpx python scripts/plotfile_halpha.py /path/to/plt000100 \
  --eos --axis x --rect-kpc -18 -18 18 18 --los-kpc -20 20 \
  --resolution 2048 2048 --output-prefix results/halpha_edge_on --progress
```

The streaming projection integrates `hν × α_eff(T) × n_e × n_p` using the
case-B fit in [Hu et al. (2024), §2.2](https://doi.org/10.1093/mnras/stae2241).
It excludes `T < 1000 K` and densities above the paper's `10 ρ_crit` (about
`1.67e-20 g/cm³`; override with `--max-density`). The NPZ stores intrinsic
luminosity per pixel in erg/s and unattenuated surface brightness in
`erg s^-1 cm^-2 arcsec^-2`, with the vertical pixel index first. The PNG is a
logarithmic preview. No dust, collisional excitation, or SFR calibration is
applied.

For a plotfile with explicit electron and proton number densities in cm⁻³,
use `--species NE_FIELD NP_FIELD`. With `--eos`, the same equilibrium EOS as
for H I estimates `n_e`, and `n_p ≈ min(n_e, n_H)` assumes hydrogen ionizes
before helium. This is an approximation; it cannot recover stellar H II
regions missing from a snapshot's ionization state. The paper's correction
for lagged species updates in its own photoionization algorithm is not applied.

### All-sky Hα and H I from inside the disk

Run on a compute node. This example puts the observer at `(8.2, 0, 0)` kpc,
sets longitude zero toward the origin, and integrates up to 1 kpc in every
sky direction. Increase `--distance-max-kpc` for a deeper map, or omit it to
trace to the plotfile boundary. A short distance cut reduces the data read by
the projection, but opening a large Phase3 plotfile still checks its FAB files.

```bash
pixi run -e pixi-hpx python scripts/plotfile_sky_projection.py /path/to/plt0840000 \
  --observer-kpc 8.2 0 0 --toward-center -1 0 0 --north 0 0 1 \
  --distance-max-kpc 1 --nside 64 --mollweide --progress \
  --output-prefix results/phase3_sky --hpx:threads=16
```

`PREFIX.npz` contains HEALPix RING arrays `hi_column_density_cm2` and
`halpha_surface_brightness_erg_s_cm2_arcsec2`, together with the observer
frame, distance range, and tracer configuration. `--mollweide` optionally
writes separate PNG previews. Both tracers use the EOS by default; pass
`--halpha-species NE_FIELD NP_FIELD` if the plotfile provides those number
densities, or `--tracer halpha` / `--tracer hi` for only one map.

`Pipeline.sky_projection` can integrate any cell field or fused expression
using the streaming executor and finest available AMR cells. It samples one
ray per angular pixel center; check resolution convergence for compact sources.
See the [operator design](plans/SKY_PROJECTION_OPERATOR_PLAN.md).

### Plot completed results

Plotting commands use NumPy and Matplotlib from the same `pixi-hpx` environment
installed above.

After the corresponding analysis jobs finish:

```bash
kangaroo plot-cylindrical-flux plt000100
kangaroo plot-cylindrical-radial-flux /path/to/plt000100
kangaroo plot-spherical-flux plt000100
kangaroo plot-radial-flux-to-sfr plt000100
kangaroo plot-wind-disk-angular-momentum-flux plt000100
```

Plot commands accept an existing plotfile directory or its basename and read
`$PWD/results/<campaign>/<plotfile>/`. Single-analysis plots are written beside
their JSON. The wind/disk comparison is written in the plotfile's result
directory. The flux-to-SFR plot requires both cylindrical radial flux and
enclosed-SFR outputs; the wind/disk comparison also requires cylindrical wind
flux and Toomre-Q outputs.

## Lazy Python API Example (Recommended)

```python
import kangaroo as kr

ds = kr.open_dataset("/path/to/plotfile")
image = ds["density"].slice(axis="z", resolution=(512, 512))
array = image.compute()
```

Use `kr.compute(image, histogram, progress=True)` to materialize multiple outputs
through one shared graph execution. Unbounded AMR fields return an
`AMRChunkedArray` whose blocks retain their level, box, and geometry; use
`iter_chunks()`, `slice()`, or `project()` rather than concatenating the
hierarchy. Particle arrays remain linearly chunked and support explicit dense
gathering with `compute(gather=True, max_bytes=...)`.

For explicit runtime configuration, construct `kr.Client(hpx_args=[...])` or use
`kr.Client.from_parsed_args(...)`, then call `client.open_dataset(...)`.

## Histogram API

Lazy arrays also support global histogram reductions:

```python
hist1 = ds["density"].histogram(
    bins=128,
    range=(1.0e-30, 1.0e-20),
)

hist2 = ds["density"].histogram2d(
    ds["temperature"],
    bins=(256, 256),
    range=((1.0e-30, 1.0e-20), (1.0, 1.0e8)),
    weights=ds["cell_mass"],
)

hist1_result, hist2_result = kr.compute(hist1, hist2)
```

Histogram accumulation is AMR-aware and uses global graph reductions across all blocks/levels.

## Data Sources

`open_dataset(...)` resolves these forms:
- AMReX plotfile directory paths (auto-resolved to `amrex://...`)
- `amrex://...`
- `openpmd://...`
- `parthenon://...` (including `.phdf/.h5/.hdf5` files)
- `memory://...` (for synthetic/in-memory testing)

## Tracing (Perfetto UI)

Kangaroo can emit Perfetto traces for runtime execution. Set `KANGAROO_PERFETTO_TRACE`
to a trace output path before running your workflow, then open the generated trace in
Perfetto UI (`https://ui.perfetto.dev`).

```bash
KANGAROO_PERFETTO_TRACE=run.pftrace kangaroo toomre-q /path/to/plt000100
```

In distributed runs, each locality writes its own trace file (for example
`run.loc000.pftrace`, `run.loc001.pftrace`).

## Development Notes

- Python tests live in `tests/` and run with `pytest -q`.
- Main implementation areas:
  - recommended Python API: `kangaroo/`
  - compatibility and low-level Python API: `analysis/`
  - runtime/bindings: `cpp/`
- Additional design context: `PLAN.md` and `TRACKED_GAPS.md`.
