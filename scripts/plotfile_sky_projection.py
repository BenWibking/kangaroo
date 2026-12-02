#!/usr/bin/env python3
"""Trace H-alpha and H I all-sky maps through an AMReX plotfile."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from analysis.sky import ring_pixel_indices, sky_distance_bounds, sky_frame, sky_nside, vector3
from scripts.plotfile_halpha import (
    INTENSITY_DIVISOR,
    INTENSITY_UNITS,
    MIN_T_K,
    PAPER_DOI,
    PAPER_MAX_RHO,
    halpha_recipe,
)
from scripts.plotfile_hi_column import hi_expression
from scripts.utils.hydrogen_eos import KPC_CM


def _write_mollweide(path: Path, values: np.ndarray, nside: int, title: str, units: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    lon = np.linspace(-math.pi, math.pi, 721)
    lat = np.linspace(-math.pi / 2, math.pi / 2, 361)
    lon_mid = (lon[:-1] + lon[1:]) / 2
    lat_mid = (lat[:-1] + lat[1:])[:, None] / 2
    # Astronomical convention: increasing Galactic longitude is to the left.
    surface = values[ring_pixel_indices(nside, -lon_mid, lat_mid)]
    surface = np.ma.masked_where(~np.isfinite(surface) | (surface <= 0), surface)
    norm = None
    if surface.count():
        vmin, vmax = float(surface.min()), float(surface.max())
        norm = LogNorm(vmin=vmin if vmin < vmax else vmax / 10, vmax=vmax)

    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained", subplot_kw={"projection": "mollweide"})
    im = ax.pcolormesh(lon, lat, surface, cmap="magma", norm=norm, shading="flat", rasterized=True)
    ax.set_xticks(np.radians(np.arange(-150, 180, 30)))
    ax.set_xticklabels([f"{(-deg) % 360}°" for deg in range(-150, 180, 30)])
    ax.grid(alpha=0.35)
    ax.set(title=title, xlabel="Galactic longitude", ylabel="Galactic latitude")
    fig.colorbar(im, ax=ax, orientation="horizontal", label=units, shrink=0.6)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plotfile")
    parser.add_argument("--observer-kpc", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--toward-center", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"))
    parser.add_argument("--north", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"))
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--distance-min-kpc", type=float, default=0.0)
    parser.add_argument("--distance-max-kpc", type=float, help="default: stop at the plotfile boundary")
    parser.add_argument("--tracer", choices=("both", "halpha", "hi"), default="both")
    parser.add_argument("--density", default="gasDensity")
    parser.add_argument("--temperature", default="temperature")
    parser.add_argument("--internal-energy", default="gasInternalEnergy", help="volumetric EOS energy field")
    parser.add_argument("--halpha-species", nargs=2, metavar=("NE_FIELD", "NP_FIELD"),
                        help="electron and proton densities in cm^-3; default: use the equilibrium EOS")
    parser.add_argument("--halpha-max-density", type=float, default=PAPER_MAX_RHO, help="H-alpha cutoff in g/cm^3")
    parser.add_argument("--output-prefix", type=Path, default=Path("sky_projection"))
    parser.add_argument("--mollweide", action="store_true", help="also write a PNG for each tracer")
    parser.add_argument("--progress", action="store_true")
    args, unknown = parser.parse_known_args()

    try:
        nside = sky_nside(args.nside)
        observer = vector3([v * KPC_CM for v in args.observer_kpc], "observer")
        zero, east, north = sky_frame(args.toward_center, args.north)
        bounds = (args.distance_min_kpc * KPC_CM,
                  None if args.distance_max_kpc is None else args.distance_max_kpc * KPC_CM)
        saved_bounds = sky_distance_bounds(bounds)
        recipes = {}
        if args.tracer in ("both", "hi"):
            recipes["hi"] = (hi_expression(), {"rho": args.density, "temp": args.temperature,
                                               "eint": args.internal_energy})
        if args.tracer in ("both", "halpha"):
            electron, proton = args.halpha_species or (None, None)
            recipes["halpha"] = halpha_recipe(
                density=args.density, temperature=args.temperature,
                internal_energy=None if args.halpha_species else args.internal_energy,
                electron_density=electron, proton_density=proton, max_density=args.halpha_max_density,
            )
    except ValueError as exc:
        parser.error(str(exc))

    from analysis import Runtime, run_console_main
    from analysis.dataset import open_dataset
    from analysis.pipeline import pipeline

    os.environ.setdefault("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        if args.progress:
            print(f"Opening {args.plotfile} for HEALPix RING nside={nside}", flush=True)
        ds = open_dataset(args.plotfile, level=0, runtime=rt)
        available = ds.metadata["var_names"]
        missing = sorted({name for _, fields in recipes.values() for name in fields.values()} - set(available))
        if missing:
            parser.error(f"missing plotfile fields: {', '.join(missing)}")
        pipe = pipeline(runtime=rt, runmeta=ds.get_runmeta(), dataset=ds)
        outputs = {
            tracer: pipe.sky_projection(
                expression=expression, variables={symbol: pipe.field(name) for symbol, name in fields.items()},
                observer=observer, toward_center=args.toward_center, north=args.north,
                nside=nside, distance_bounds=bounds, out=f"{tracer}_sky_integral",
            )
            for tracer, (expression, fields) in recipes.items()
        }
        pipe.run(progress_bar=args.progress)
        metadata = dict(
            nside=nside, ordering="RING", sampling="one ray per pixel center", observer_xyz_cm=observer,
            longitude_zero_xyz=zero, east_xyz=east, north_xyz=north, distance_bounds_cm=saved_bounds,
            plotfile=args.plotfile, time_s=ds.metadata.get("time", np.nan),
        )
        prefix = args.output_prefix
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for tracer, out in outputs.items():
            values = rt.get_task_chunk_array(step=ds.step, level=ds.level, field=out.field, block=0, dataset=ds)
            _, fields = recipes[tracer]
            metadata[f"{tracer}_input_fields"] = tuple(fields.items())
            if tracer == "halpha":
                values = values / INTENSITY_DIVISOR
                units, title = INTENSITY_UNITS, "Intrinsic Hα surface brightness"
                metadata.update(
                    halpha_surface_brightness_erg_s_cm2_arcsec2=values, halpha_units=units,
                    halpha_ionization_model="species" if args.halpha_species else "eos_hydrogen_first",
                    halpha_min_temperature_k=MIN_T_K, halpha_max_density_g_cm3=args.halpha_max_density,
                    halpha_paper_doi=PAPER_DOI,
                )
            else:
                units, title = "cm^-2", "H I column density"
                metadata.update(hi_column_density_cm2=values, hi_units=units,
                                hi_model="QED VI (arXiv:2610.35115), EOS fractional atomic H")
            if args.mollweide:
                _write_mollweide(Path(f"{prefix}_{tracer}.png"), values, nside, title, units)
        np.savez_compressed(f"{prefix}.npz", **metadata)
        print(f"Wrote {prefix}.npz (HEALPix RING, nside={nside})")
        return 0

    return int(run_console_main(rt, compute))


if __name__ == "__main__":
    raise SystemExit(main())
