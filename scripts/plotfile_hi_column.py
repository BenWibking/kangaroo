#!/usr/bin/env python3
"""Make an edge-on H I column map using the equilibrium EOS (arXiv:2610.35115)."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from analysis.dataset import Dataset
    from analysis.runmeta import RunMeta

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.utils.hydrogen_eos import KPC_CM, M_U_G, X_H, hi_fraction_expression


def hi_expression() -> str:
    """Atomic H number density (cm^-3) from the continuous EOS weighting."""
    # QED VI §2.3: epsilon = eint/rho, then infer mu and x_e from the EOS.
    # Use the paper's continuous atomic weighting, not its x_e < 0.05 phase cut.
    return (f"if(rho > 0 and temp > 0 and eint > 0, "
            f"rho * {X_H / M_U_G!r} * {hi_fraction_expression()}, 0)")


def project_hi_column(
    ds: Dataset,
    *,
    axis: str,
    rect: tuple[float, float, float, float],
    bounds: tuple[float, float],
    resolution: tuple[int, int],
    density: str = "gasDensity",
    temperature: str = "temperature",
    internal_energy: str = "gasInternalEnergy",
    los_chunks: int = 1,
    progress: bool = False,
) -> np.ndarray:
    """Project fractional atomic H onto a (z, horizontal) grid, in cm^-2.

    Geometry is in cm. Inputs are density in g/cm^3, temperature in K, and
    *volumetric* thermal internal energy in erg/cm^3, from the same EOS.
    With multiple slabs, use a dedicated runtime: retained outputs are cleared
    after each slab has been copied into the image.
    """
    import numpy as np

    if axis not in ("x", "y"):
        raise ValueError("edge-on axis must be x or y (z is the disk normal)")
    if los_chunks < 1:
        raise ValueError("los_chunks must be positive")

    runmeta = ds.get_runmeta()
    fields = (density, temperature, internal_energy)
    edges = np.linspace(*bounds, los_chunks + 1)
    nx, ny = resolution
    atom_count = np.zeros((ny, nx), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), 1):
        if progress and los_chunks > 1:
            print(f"LOS slab {i}/{los_chunks}: [{lo / KPC_CM:.3f}, {hi / KPC_CM:.3f}] kpc", flush=True)
        atom_count += _project_slab(ds, runmeta, axis, rect, (lo, hi), resolution, fields, progress)
        if los_chunks > 1:
            ds.runtime.release_outputs()

    u0, z0, u1, z1 = rect
    return atom_count / (((u1 - u0) / nx) * ((z1 - z0) / ny))


def _project_slab(
    ds: Dataset,
    runmeta: RunMeta,
    axis: str,
    rect: tuple[float, float, float, float],
    bounds: tuple[float, float],
    resolution: tuple[int, int],
    fields: tuple[str, str, str],
    progress: bool,
) -> np.ndarray:
    from analysis.pipeline import pipeline

    pipe = pipeline(runtime=ds.runtime, runmeta=runmeta, dataset=ds)
    out = pipe.uniform_projection(
        axis=axis, axis_bounds=bounds, rect=rect, resolution=resolution,
        expression=hi_expression(),
        variables={var: pipe.field(name) for var, name in zip(("rho", "temp", "eint"), fields, strict=True)},
        worker_local=True, out="hi_pixel_atom_count",
    )
    pipe.run(progress_bar=progress)
    return ds.runtime.get_task_chunk_array(
        step=ds.step, level=ds.level, field=out.field, block=0, dataset=ds,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plotfile")
    parser.add_argument("--axis", choices=("x", "y"), default="x", help="line of sight (default: x)")
    parser.add_argument("--rect-kpc", nargs=4, type=float, metavar=("UMIN", "ZMIN", "UMAX", "ZMAX"))
    parser.add_argument("--los-kpc", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--los-chunks", type=int, default=1, help="optionally break the LOS into independent runs")
    parser.add_argument("--resolution", nargs=2, type=int, default=(256, 64), metavar=("NX", "NZ"))
    parser.add_argument("--density", default="gasDensity")
    parser.add_argument("--temperature", default="temperature")
    parser.add_argument("--internal-energy", default="gasInternalEnergy")
    parser.add_argument("--output-prefix", type=Path, default=Path("hi_column"), help="write PREFIX.npz and PREFIX.png")
    parser.add_argument("--progress", action="store_true")
    args, unknown = parser.parse_known_args()
    if args.rect_kpc is not None:
        u0, z0, u1, z1 = args.rect_kpc
        if not (all(map(math.isfinite, args.rect_kpc)) and u0 < u1 and z0 < z1):
            parser.error("--rect-kpc requires finite, increasing bounds on each axis")
    if args.los_kpc is not None:
        lo, hi = args.los_kpc
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            parser.error("--los-kpc requires finite, increasing bounds")
    if any(n < 1 for n in args.resolution):
        parser.error("--resolution requires positive dimensions")
    if args.los_chunks < 1:
        parser.error("--los-chunks must be positive")

    import numpy as np

    from analysis import Runtime, run_console_main
    from analysis.dataset import open_dataset

    os.environ.setdefault("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        ds = open_dataset(args.plotfile, level=0, runtime=rt)
        metadata = ds.metadata
        for name in (args.density, args.temperature, args.internal_energy):
            if name not in metadata["var_names"]:
                parser.error(f"field {name!r} not found: {', '.join(metadata['var_names'])}")
        resolution = tuple(args.resolution)
        view = ds.plane_geometry(axis=args.axis, resolution=resolution)
        rect = tuple(x * KPC_CM for x in args.rect_kpc) if args.rect_kpc else view["rect"]
        bounds = tuple(x * KPC_CM for x in args.los_kpc) if args.los_kpc else view["axis_bounds"]
        column = project_hi_column(
            ds, axis=args.axis, rect=rect, bounds=bounds, resolution=resolution,
            density=args.density, temperature=args.temperature,
            internal_energy=args.internal_energy, los_chunks=args.los_chunks, progress=args.progress,
        )
        u0, z0, u1, z1 = np.asarray(rect) / KPC_CM
        horizontal = view["labels"][0]
        prefix = args.output_prefix
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            f"{prefix}.npz", column_density_cm2=column,
            horizontal_axis=horizontal, vertical_axis="z", los_axis=args.axis,
            horizontal_edges_kpc=np.linspace(u0, u1, resolution[0] + 1),
            z_edges_kpc=np.linspace(z0, z1, resolution[1] + 1),
            los_bounds_kpc=np.asarray(bounds) / KPC_CM,
            plotfile=args.plotfile, time_s=metadata.get("time", np.nan),
            density_field=args.density, temperature_field=args.temperature,
            internal_energy_field=args.internal_energy,
            model="QED VI (arXiv:2610.35115), EOS electron abundance, fractional atomic H",
        )

        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        masked = np.ma.masked_where(~np.isfinite(column) | (column <= 0), column)
        vmax = float(masked.max()) if masked.count() else 1.0
        vmin = float(masked.min()) if masked.count() else 0.1
        if vmin == vmax:
            vmin = vmax / 10
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(
            masked, origin="lower", extent=(u0, u1, z0, z1), cmap="magma",
            norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest",
        )
        ax.set(xlabel=f"{horizontal} [kpc]", ylabel="z [kpc]", title=f"Edge-on H I (LOS: {args.axis})")
        fig.colorbar(im, ax=ax, label=r"$N_{\mathrm{HI}}$ [cm$^{-2}$]")
        fig.tight_layout()
        fig.savefig(f"{prefix}.png", dpi=180)
        plt.close(fig)
        print(f"Wrote {prefix}.npz and {prefix}.png")
        return 0

    return int(run_console_main(rt, compute))


if __name__ == "__main__":
    raise SystemExit(main())
