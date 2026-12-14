#!/usr/bin/env python3
"""Project the gas column in a temperature band, excluding a disk cylinder."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import Runtime, run_console_main
from analysis.dataset import open_dataset
from analysis.pipeline import pipeline
from scripts.plotfile_flux_surface import MSUN_G, TEMPERATURE_CANDIDATES, _pick_field
from scripts.plotfile_temperature_density import KPC_CM


def plot_column(output, column, edge, transverse_label, args) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    ax.set_facecolor("#16131b")
    positive = column[column > 0]
    if positive.size:
        vmax = positive.max()
        vmin = max(positive.min(), vmax * 1e-5)
        if vmin == vmax:
            vmin = vmax / 10
        mesh = ax.imshow(np.ma.masked_less_equal(column, 0), origin="lower",
                         extent=(-edge, edge, -edge, edge), interpolation="nearest",
                         cmap="magma", norm=LogNorm(vmin=vmin, vmax=vmax))
        fig.colorbar(mesh, ax=ax, label=r"Gas column [$M_\odot\,\mathrm{pc}^{-2}$]")
    for z in (-args.exclude_cylinder_kpc[1], args.exclude_cylinder_kpc[1]):
        ax.axhline(z, ls="--", lw=0.7, color="0.6", alpha=0.55)
    width, height = args.view_kpc
    tlo, thi = args.temperature_range
    ax.set(xlim=(-width, width), ylim=(-height, height), aspect="equal",
           xlabel=f"{transverse_label} [kpc]", ylabel="z [kpc]",
           title=f"Edge-on gas column: {tlo:g} ≤ T < {thi:g} K (along {args.axis})")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plotfile")
    p.add_argument("--axis", choices=("x", "y"), default="y")
    p.add_argument("--temperature-range", nargs=2, type=float, default=(1e3, 1e4))
    p.add_argument("--density-range", nargs=2, type=float, default=(1e-30, 1e-20))
    p.add_argument("--radial-range-kpc", nargs=2, type=float, default=(10, 50))
    p.add_argument("--exclude-cylinder-kpc", nargs=2, type=float, default=(25, 2),
                   metavar=("RADIUS", "HALF_HEIGHT"))
    p.add_argument("--view-kpc", nargs=2, type=float, default=(30, 10),
                   metavar=("HALF_WIDTH", "HALF_HEIGHT"), help="PNG zoom; the NPZ saves the full projection.")
    p.add_argument("--resolution", type=int, default=2048, help="Pixels per axis on the full projection.")
    p.add_argument("--density")
    p.add_argument("--temperature")
    p.add_argument("--progress", action="store_true")
    p.add_argument("--output-prefix", type=Path, default=Path("temperature_column"))
    args, unknown = p.parse_known_args()
    for name in ("temperature_range", "density_range", "radial_range_kpc"):
        lo, hi = getattr(args, name)
        if not (0 <= lo < hi and np.isfinite(hi)):
            p.error(f"{name} must be finite, nonnegative and increasing")
    if not all(np.isfinite(v) and v > 0 for v in (*args.exclude_cylinder_kpc, *args.view_kpc)):
        p.error("cylinder and view sizes must be finite and positive")
    if args.resolution <= 0:
        p.error("--resolution must be positive")
    os.environ.setdefault("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        print(f"Opening {args.plotfile}", flush=True)
        ds = open_dataset(args.plotfile, runtime=rt)
        bundle = ds.metadata_bundle()
        available = bundle.dataset["var_names"]
        density = _pick_field("density", args.density, available)
        temperature = _pick_field("temperature", args.temperature, available, candidates=TEMPERATURE_CANDIDATES)
        # Pad the full projection so no cell with a selected center is clipped.
        dx_max = max(max(level.geom.dx) for level in bundle.runmeta.steps[ds.step].levels)
        edge = args.radial_range_kpc[-1] + dx_max / (2 * KPC_CM)
        bounds = (-edge * KPC_CM, edge * KPC_CM)
        rho_min, rho_max = args.density_range
        t_min, t_max = args.temperature_range
        expression = (f"if(rho >= {rho_min:.17g}, if(rho <= {rho_max:.17g}, "
                      f"if(tmp >= {t_min:.17g}, if(tmp < {t_max:.17g}, rho, 0), 0), 0), 0)")
        pipe = pipeline(runtime=rt, runmeta=bundle.runmeta, dataset=ds)
        print(f"Building {args.resolution} × {args.resolution} projection", flush=True)
        handle = pipe.uniform_projection(
            axis=args.axis, axis_bounds=bounds, rect=(bounds[0], bounds[0], bounds[1], bounds[1]),
            resolution=(args.resolution, args.resolution), worker_local=True,
            expression=expression, variables={"rho": pipe.field(density), "tmp": pipe.field(temperature)},
            radial_range=tuple(v * KPC_CM for v in args.radial_range_kpc),
            exclude_cylinder=tuple(v * KPC_CM for v in args.exclude_cylinder_kpc),
        )
        pipe.run(progress_bar=args.progress)
        mass_msun = np.asarray(rt.get_task_chunk_array(
            step=ds.step, level=ds.level, field=handle.field, block=0, dataset=ds,
        ), dtype=float) / MSUN_G
        pixel_width_pc = 2000 * edge / args.resolution
        column = mass_msun / pixel_width_pc**2
        transverse_label = "x" if args.axis == "y" else "y"
        metadata = {
            "plotfile": args.plotfile, "time": bundle.dataset.get("time"), "los_axis": args.axis,
            "axis_order": ["z", transverse_label], "column_units": "Msun/pc^2",
            "density_field": density, "temperature_field": temperature,
            "temperature_range_k": args.temperature_range, "density_range_g_cm3": args.density_range,
            "radial_range_kpc": args.radial_range_kpc, "exclude_cylinder_kpc": args.exclude_cylinder_kpc,
            "total_mass_msun": float(mass_msun.sum()),
        }
        output = args.output_prefix
        output.parent.mkdir(parents=True, exist_ok=True)
        edges = np.linspace(-edge, edge, args.resolution + 1)
        np.savez_compressed(output.with_suffix(".npz"), column_msun_pc2=column, edges_kpc=edges,
                            metadata=json.dumps(metadata, allow_nan=False))
        print(f"Wrote {output.with_suffix('.npz')}: {mass_msun.sum():.8g} M_sun", flush=True)
        plot_column(output.with_suffix(".png"), column, edge, transverse_label, args)
        print(f"Wrote {output.with_suffix('.png')}", flush=True)
        return 0

    return run_console_main(rt, compute)


if __name__ == "__main__":
    raise SystemExit(main())
