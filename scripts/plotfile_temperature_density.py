#!/usr/bin/env python3
"""Compute a mass-weighted density–temperature phase diagram from an AMReX plotfile."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


KPC_CM = 3.0856775814913673e21


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plotfile")
    parser.add_argument("--density-range", nargs=2, type=float, required=True, metavar=("MIN", "MAX"))
    parser.add_argument("--temperature-range", nargs=2, type=float, required=True, metavar=("MIN", "MAX"))
    parser.add_argument("--bins", nargs=2, type=int, default=(128, 128), metavar=("DENSITY", "TEMPERATURE"))
    parser.add_argument("--radial-range-kpc", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="Only bin cells with MIN < spherical radius < MAX (kpc).")
    parser.add_argument("--exclude-cylinder-kpc", nargs=2, type=float, metavar=("RADIUS", "HALF_HEIGHT"),
                        help="Skip cells with cylindrical R <= RADIUS and |z| <= HALF_HEIGHT (kpc).")
    parser.add_argument("--center-kpc", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Shell and cylinder center in kpc (default: coordinate origin).")
    parser.add_argument("--density")
    parser.add_argument("--temperature")
    parser.add_argument("--ejecta-density", metavar="FIELD",
                        help="Weight by ejecta mass using a passive scalar partial density (g/cm^3).")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help=argparse.SUPPRESS)
    args, unknown = parser.parse_known_args()
    for name, (lo, hi) in (("density", args.density_range), ("temperature", args.temperature_range)):
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi
                and math.log10(lo) < math.log10(hi)):
            parser.error(f"--{name}-range requires two finite, positive, increasing bounds")
    if not all(0 < n <= 2**31 - 1 for n in args.bins):
        parser.error("--bins requires two positive 32-bit integers")
    if args.radial_range_kpc is not None:
        lo, hi = args.radial_range_kpc
        if not (0 <= lo < hi and math.isfinite(hi * KPC_CM)):
            parser.error("--radial-range-kpc requires finite radii with 0 <= MIN < MAX")
    if args.exclude_cylinder_kpc is not None:
        if not all(v > 0 and math.isfinite(v * KPC_CM) for v in args.exclude_cylinder_kpc):
            parser.error("--exclude-cylinder-kpc requires a finite, positive radius and half-height")
    if args.center_kpc is not None:
        if args.radial_range_kpc is None and args.exclude_cylinder_kpc is None:
            parser.error("--center-kpc requires --radial-range-kpc or --exclude-cylinder-kpc")
        if not all(math.isfinite(v * KPC_CM) for v in args.center_kpc):
            parser.error("--center-kpc requires three finite coordinates")
    if unknown and args.validate_only:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if args.ejecta_density is not None and not args.ejecta_density.strip():
        parser.error("--ejecta-density requires a passive scalar field name")
    if args.output_json is None:
        stem = "temperature_density_ejecta" if args.ejecta_density else "temperature_density"
        args.output_json = Path(f"{stem}_histogram.json")
    return args, unknown


def main() -> int:
    args, unknown = parse_args()
    if args.validate_only:
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np

    from analysis import Runtime, run_console_main
    from analysis.dataset import open_dataset
    from analysis.pipeline import pipeline
    from analysis.runtime import trace_phase
    from scripts.plotfile_flux_surface import MSUN_G, TEMPERATURE_CANDIDATES, _pick_field

    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        with trace_phase("python_open_plotfile"):
            ds = open_dataset(args.plotfile, runtime=rt)
        with trace_phase("python_load_plotfile_metadata"):
            bundle = ds.metadata_bundle()
            available = bundle.dataset["var_names"]
            density = _pick_field("density", args.density, available)
            temperature = _pick_field(
                "temperature", args.temperature, available, candidates=TEMPERATURE_CANDIDATES
            )
            ejecta_density = None
            if args.ejecta_density is not None:
                ejecta_density = _pick_field("ejecta-density", args.ejecta_density, available)
        with trace_phase("python_build_temperature_density_plan"):
            pipe = pipeline(runtime=rt, runmeta=bundle.runmeta, dataset=ds)
            hist = pipe.histogram2d(
                pipe.field(density), pipe.field(temperature),
                x_range=tuple(args.density_range), y_range=tuple(args.temperature_range),
                bins=tuple(args.bins), log_bins=True,
                weights=pipe.field(ejecta_density) if ejecta_density is not None else None,
                weight_mode="density_times_volume" if ejecta_density is not None else "cell_mass",
                radial_range=(tuple(r * KPC_CM for r in args.radial_range_kpc)
                              if args.radial_range_kpc is not None else None),
                exclude_cylinder=(tuple(v * KPC_CM for v in args.exclude_cylinder_kpc)
                                  if args.exclude_cylinder_kpc is not None else None),
                center=(tuple(x * KPC_CM for x in args.center_kpc)
                        if args.center_kpc is not None else None),
            )
        pipe.run(progress_bar=args.progress)
        counts = rt.get_task_chunk_array(
            step=ds.step, level=ds.level, field=hist.counts.field, block=0, dataset=ds
        )
        mass = np.asarray(counts, dtype=np.float64) / MSUN_G
        density_edges, temperature_edges = hist.edges
        payload = {
            "plotfile": args.plotfile,
            "time": bundle.dataset.get("time"),
            "density_field": density,
            "temperature_field": temperature,
            "density_units": "g/cm^3",
            "temperature_units": "K",
            "mass_units": "Msun",
            "weighting": "ejecta_mass" if ejecta_density is not None else "gas_mass",
            "weight_density_field": ejecta_density if ejecta_density is not None else density,
            "axis_order": ["density", "temperature"],
            "density_edges": density_edges,
            "temperature_edges": temperature_edges,
            "mass_msun": mass.tolist(),
            "total_mass_msun": float(mass.sum(dtype=np.float64)),
        }
        if args.radial_range_kpc is not None:
            payload["radial_range_kpc"] = args.radial_range_kpc
        if args.exclude_cylinder_kpc is not None:
            payload["exclude_cylinder_kpc"] = args.exclude_cylinder_kpc
        if args.radial_range_kpc is not None or args.exclude_cylinder_kpc is not None:
            payload["center_kpc"] = args.center_kpc or [0.0, 0.0, 0.0]
        args.output_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {args.output_json} (in-range mass {payload['total_mass_msun']:.6g} Msun)")
        return 0

    return run_console_main(rt, compute)


if __name__ == "__main__":
    raise SystemExit(main())
