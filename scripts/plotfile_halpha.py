#!/usr/bin/env python3
"""Project intrinsic case-B H-alpha emission from an AMReX plotfile (Hu et al. 2024)."""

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

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.utils.hydrogen_eos import KPC_CM, M_U_G, X_H, Y_HE, electron_abundance_expression

PLANCK_ERG_S = 6.62607015e-27
HALPHA_HZ = 457e12
ALPHA_EFF_1E4 = 1.17e-13
M_H_G = 1.6735575e-24
PAPER_MAX_RHO = 1e4 * M_H_G  # 10 times the paper's SF threshold of 1000 m_H cm^-3.
MIN_T_K = 1000.0
ARCSEC_PER_RAD = 180 * 3600 / math.pi
INTENSITY_DIVISOR = 4 * math.pi * ARCSEC_PER_RAD**2
INTENSITY_UNITS = "erg s^-1 cm^-2 arcsec^-2"
PAPER_DOI = "10.1093/mnras/stae2241"


def halpha_expression(*, eos: bool, max_density: float = PAPER_MAX_RHO) -> str:
    """Case-B luminosity per volume; species inputs ne and np are in cm^-3."""
    if not math.isfinite(max_density) or max_density <= 0:
        raise ValueError("max_density must be finite and positive in g/cm^3")
    log_t4 = "log(temp / 10000)"
    coefficient = (f"{ALPHA_EFF_1E4 * PLANCK_ERG_S * HALPHA_HZ!r} * "
                   f"exp((-0.942 - 0.031 * {log_t4}) * {log_t4})")
    valid = f"rho > 0 and rho <= {max_density!r} and temp >= {MIN_T_K!r}"
    if eos:
        # The EOS gives the total free electrons, not the individual ion abundances.
        # Attribute electrons to H first, then cap n_p at n_H while still counting
        # helium electrons in n_e. This is not equivalent to explicit chemistry.
        x_e = f"max(0, min({1 + Y_HE / (2 * X_H)!r}, {electron_abundance_expression()}))"
        n_h = f"(rho * {X_H / M_U_G!r})"
        densities = f"({n_h} * {x_e}) * ({n_h} * min(1, {x_e}))"
        valid += " and eint > 0"
    else:
        densities = "ne * np"
        valid += " and ne > 0 and np > 0"
    return f"if({valid}, {coefficient} * {densities}, 0)"


def halpha_recipe(
    *,
    density: str,
    temperature: str,
    internal_energy: str | None = None,
    electron_density: str | None = None,
    proton_density: str | None = None,
    max_density: float = PAPER_MAX_RHO,
) -> tuple[str, dict[str, str]]:
    """Return the H-alpha emissivity expression and its plotfile field bindings."""
    source_fields = {"rho": density, "temp": temperature}
    if internal_energy is not None and electron_density is None and proton_density is None:
        source_fields["eint"] = internal_energy
    elif internal_energy is None and electron_density is not None and proton_density is not None:
        source_fields.update(ne=electron_density, np=proton_density)
    else:
        raise ValueError("specify internal energy or both electron and proton densities")
    return halpha_expression(eos=internal_energy is not None, max_density=max_density), source_fields


def project_halpha(
    ds: Dataset,
    *,
    axis: str,
    rect: tuple[float, float, float, float],
    bounds: tuple[float, float],
    resolution: tuple[int, int],
    density: str = "gasDensity",
    temperature: str = "temperature",
    internal_energy: str | None = None,
    electron_density: str | None = None,
    proton_density: str | None = None,
    max_density: float = PAPER_MAX_RHO,
    progress: bool = False,
) -> np.ndarray:
    """Return intrinsic H-alpha luminosity per pixel in erg/s (geometry in cm).

    Use electron/proton number density fields in cm^-3, or explicitly supply
    volumetric internal energy (erg/cm^3) to approximate them with the EOS.
    """
    from analysis.pipeline import pipeline

    expression, source_fields = halpha_recipe(
        density=density, temperature=temperature, internal_energy=internal_energy,
        electron_density=electron_density, proton_density=proton_density, max_density=max_density,
    )
    available = ds.metadata["var_names"]
    missing = sorted(set(source_fields.values()) - set(available))
    if missing:
        raise ValueError(f"missing plotfile fields: {', '.join(missing)}")
    pipe = pipeline(runtime=ds.runtime, runmeta=ds.get_runmeta(), dataset=ds)
    out = pipe.uniform_projection(
        axis=axis, axis_bounds=bounds, rect=rect, resolution=resolution,
        expression=expression,
        variables={symbol: pipe.field(name) for symbol, name in source_fields.items()},
        worker_local=True, out="halpha_pixel_luminosity_erg_s",
    )
    pipe.run(progress_bar=progress)
    return ds.runtime.get_task_chunk_array(
        step=ds.step, level=ds.level, field=out.field, block=0, dataset=ds,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plotfile")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="x", help="line of sight (default: x)")
    parser.add_argument("--rect-kpc", nargs=4, type=float, metavar=("UMIN", "VMIN", "UMAX", "VMAX"))
    parser.add_argument("--los-kpc", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--resolution", nargs=2, type=int, default=(2048, 2048), metavar=("NU", "NV"))
    parser.add_argument("--density", default="gasDensity")
    parser.add_argument("--temperature", default="temperature")
    ionization = parser.add_mutually_exclusive_group(required=True)
    ionization.add_argument("--eos", action="store_true", help="infer n_e and n_p from the QED VI EOS")
    ionization.add_argument("--species", nargs=2, metavar=("NE_FIELD", "NP_FIELD"),
                            help="use electron and proton number densities in cm^-3")
    parser.add_argument("--internal-energy", help="EOS energy density field (default: gasInternalEnergy)")
    parser.add_argument("--max-density", type=float, default=PAPER_MAX_RHO,
                        help="exclude higher densities [g/cm^3]; default: Hu et al.'s 10 rho_crit")
    parser.add_argument("--output-prefix", type=Path, default=Path("halpha"), help="write PREFIX.npz and PREFIX.png")
    parser.add_argument("--progress", action="store_true")
    args, unknown = parser.parse_known_args()
    if args.internal_energy and not args.eos:
        parser.error("--internal-energy requires --eos")
    if args.rect_kpc is not None:
        u0, v0, u1, v1 = args.rect_kpc
        if not (all(map(math.isfinite, args.rect_kpc)) and u0 < u1 and v0 < v1):
            parser.error("--rect-kpc requires finite, increasing bounds on each axis")
    if args.los_kpc is not None:
        lo, hi = args.los_kpc
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            parser.error("--los-kpc requires finite, increasing bounds")
    if any(n < 1 for n in args.resolution):
        parser.error("--resolution requires positive dimensions")
    if not math.isfinite(args.max_density) or args.max_density <= 0:
        parser.error("--max-density must be finite and positive")

    import numpy as np

    from analysis import Runtime, run_console_main
    from analysis.dataset import open_dataset

    os.environ.setdefault("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime.from_parsed_args(args, unknown_args=unknown)

    def compute() -> int:
        ds = open_dataset(args.plotfile, level=0, runtime=rt)
        resolution = tuple(args.resolution)
        view = ds.plane_geometry(axis=args.axis, resolution=resolution)
        rect = tuple(c * KPC_CM for c in args.rect_kpc) if args.rect_kpc else view["rect"]
        bounds = tuple(c * KPC_CM for c in args.los_kpc) if args.los_kpc else view["axis_bounds"]
        eint = (args.internal_energy or "gasInternalEnergy") if args.eos else None
        electron, proton = args.species or (None, None)
        luminosity = project_halpha(
            ds, axis=args.axis, rect=rect, bounds=bounds, resolution=resolution,
            density=args.density, temperature=args.temperature, internal_energy=eint,
            electron_density=electron, proton_density=proton,
            max_density=args.max_density, progress=args.progress,
        )
        pixel_area = ((rect[2] - rect[0]) / resolution[0]) * ((rect[3] - rect[1]) / resolution[1])
        # Isotropic unattenuated emission: integrate j/(4*pi) along the LOS, then
        # convert intensity per steradian to per square arcsecond (local source).
        brightness = luminosity / (pixel_area * INTENSITY_DIVISOR)
        u0, v0, u1, v1 = np.asarray(rect) / KPC_CM
        horizontal, vertical = view["labels"]
        model = "eos_hydrogen_first" if args.eos else "species"
        prefix = args.output_prefix
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            f"{prefix}.npz", luminosity_erg_s=luminosity,
            surface_brightness_erg_s_cm2_arcsec2=brightness, pixel_area_cm2=pixel_area,
            horizontal_axis=horizontal, vertical_axis=vertical, los_axis=args.axis,
            horizontal_edges_kpc=np.linspace(u0, u1, resolution[0] + 1),
            vertical_edges_kpc=np.linspace(v0, v1, resolution[1] + 1),
            los_bounds_kpc=np.asarray(bounds) / KPC_CM,
            plotfile=args.plotfile, time_s=ds.metadata.get("time", np.nan),
            density_field=args.density, temperature_field=args.temperature,
            internal_energy_field=eint or "", electron_density_field=electron or "",
            proton_density_field=proton or "", ionization_model=model,
            min_temperature_k=MIN_T_K, max_density_g_cm3=args.max_density, paper_doi=PAPER_DOI,
        )

        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        masked = np.ma.masked_where(~np.isfinite(brightness) | (brightness <= 0), brightness)
        norm = LogNorm() if masked.count() else LogNorm(vmin=1e-20, vmax=1e-19)
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        im = ax.imshow(masked, origin="lower", extent=(u0, u1, v0, v1), cmap="magma",
                       norm=norm, interpolation="nearest")
        label = "equilibrium EOS estimate" if args.eos else "species densities"
        ax.set(xlabel=f"{horizontal} [kpc]", ylabel=f"{vertical} [kpc]",
               title=fr"Intrinsic H$\alpha$ ({label})")
        fig.colorbar(im, ax=ax, label=r"erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$")
        fig.savefig(f"{prefix}.png", dpi=180)
        plt.close(fig)
        print(f"Wrote {prefix}.npz and {prefix}.png (L_Halpha = {luminosity.sum():.6g} erg/s)")
        return 0

    return int(run_console_main(rt, compute))


if __name__ == "__main__":
    raise SystemExit(main())
