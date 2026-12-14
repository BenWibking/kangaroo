#!/usr/bin/env python3
"""Map mass in a selected temperature band by cylindrical radius and |z|."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import Runtime, run_console_main
from analysis.dataset import open_dataset
from analysis.pipeline import pipeline
from scripts.plotfile_flux_surface import MSUN_G, TEMPERATURE_CANDIDATES, _pick_field
from scripts.plotfile_temperature_density import KPC_CM


def plot_mass_map(output, r_edges, z_edges, mass, temperature_range, exclude_cylinder) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    ax.set(xlabel="Cylindrical radius R [kpc]", ylabel="Absolute height |z| [kpc]",
           xlim=(0, r_edges[-1]), ylim=(0, z_edges[-1]),
           title=f"Gas mass at {temperature_range[0]:g} ≤ T < {temperature_range[1]:g} K")
    ax.set_yscale("symlog", linthresh=0.25)
    ax.set_facecolor("0.92")
    selected = np.ma.masked_less_equal(mass.T, 0)
    if selected.count():
        mesh = ax.pcolormesh(r_edges, z_edges, selected, norm=LogNorm(), shading="flat")
        fig.colorbar(mesh, ax=ax, label=r"Gas mass per bin [$M_\odot$]")
    if exclude_cylinder is not None:
        ax.add_patch(Rectangle((0, 0), *exclude_cylinder, fill=False, ls="--", ec="0.3"))
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plotfile")
    p.add_argument("--temperature-range", nargs=2, type=float, default=(1e3, 1e4))
    p.add_argument("--density-range", nargs=2, type=float, default=(1e-30, 1e-20))
    p.add_argument("--radial-range-kpc", nargs=2, type=float, default=(10, 50))
    p.add_argument("--exclude-cylinder-kpc", nargs=2, type=float, metavar=("RADIUS", "HALF_HEIGHT"))
    p.add_argument("--density")
    p.add_argument("--temperature")
    p.add_argument("--progress", action="store_true")
    p.add_argument("--output-prefix", type=Path, default=Path("temperature_cylindrical_mass"))
    args, unknown = p.parse_known_args()
    for name in ("temperature_range", "density_range", "radial_range_kpc"):
        lo, hi = getattr(args, name)
        if not (0 <= lo < hi and np.isfinite(hi)):
            p.error(f"{name} must be finite, nonnegative and increasing")
    if args.exclude_cylinder_kpc and not all(np.isfinite(v) and v > 0 for v in args.exclude_cylinder_kpc):
        p.error("the excluded cylinder radius and half-height must be finite and positive")

    rmax = args.radial_range_kpc[-1]
    r_edges = list(np.linspace(0, rmax, 51))
    z_edges = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, rmax]
    if args.exclude_cylinder_kpc:
        r_edges.append(args.exclude_cylinder_kpc[0])
        z_edges.append(args.exclude_cylinder_kpc[1])
    r_edges, z_edges = (sorted({float(v) for v in axis if v <= rmax}) for axis in (r_edges, z_edges))
    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        print(f"Opening {args.plotfile}", flush=True)
        ds = open_dataset(args.plotfile, runtime=rt)
        bundle = ds.metadata_bundle()
        available = bundle.dataset["var_names"]
        density = _pick_field("density", args.density, available)
        temperature = _pick_field("temperature", args.temperature, available, candidates=TEMPERATURE_CANDIDATES)
        pipe = pipeline(runtime=rt, runmeta=bundle.runmeta, dataset=ds)
        print(f"Building {len(r_edges) - 1} × {len(z_edges) - 1} cylindrical histogram", flush=True)
        hist = pipe.histogram2d(
            pipe.field(density), pipe.field(temperature),
            x_range=tuple(args.density_range), y_range=tuple(args.temperature_range),
            bins=(len(r_edges) - 1, len(z_edges) - 1), weight_mode="cell_mass",
            cylindrical_edges=([v * KPC_CM for v in r_edges], [v * KPC_CM for v in z_edges]),
            radial_range=tuple(v * KPC_CM for v in args.radial_range_kpc),
            exclude_cylinder=(tuple(v * KPC_CM for v in args.exclude_cylinder_kpc)
                              if args.exclude_cylinder_kpc is not None else None),
        )
        pipe.run(progress_bar=args.progress)
        mass = np.asarray(rt.get_task_chunk_array(
            step=ds.step, level=ds.level, field=hist.counts.field, block=0, dataset=ds,
        ), dtype=float) / MSUN_G
        output = args.output_prefix
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "plotfile": args.plotfile,
            "time": bundle.dataset.get("time"),
            "density_field": density,
            "temperature_field": temperature,
            "density_range_g_cm3": args.density_range,
            "temperature_range_k": args.temperature_range,
            "radial_range_kpc": args.radial_range_kpc,
            "exclude_cylinder_kpc": args.exclude_cylinder_kpc,
            "center_kpc": [0, 0, 0],
            "radial_edges_kpc": r_edges,
            "height_edges_kpc": z_edges,
            "axis_order": ["cylindrical_radius", "absolute_height"],
            "mass_msun": mass.tolist(),
            "total_mass_msun": float(mass.sum()),
        }
        output.with_suffix(".json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {output.with_suffix('.json')}: {mass.sum():.6g} M_sun", flush=True)
        plot_mass_map(output.with_suffix(".png"), r_edges, z_edges, mass,
                      args.temperature_range, args.exclude_cylinder_kpc)
        print(f"Wrote {output.with_suffix('.png')}", flush=True)
        return 0

    return run_console_main(rt, compute)


if __name__ == "__main__":
    raise SystemExit(main())
