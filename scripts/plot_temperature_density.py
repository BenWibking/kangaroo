#!/usr/bin/env python3
"""Plot a saved density–temperature histogram without opening the plotfile."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
import numpy as np


def histogram_arrays(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    density = np.asarray(data["density_edges"], dtype=float)
    temperature = np.asarray(data["temperature_edges"], dtype=float)
    mass = np.asarray(data["mass_msun"], dtype=float)
    if mass.shape != (density.size - 1, temperature.size - 1):
        raise ValueError("mass array shape does not match the bin edges")
    return density, temperature, mass


def set_phase_axes(ax, density: np.ndarray, temperature: np.ndarray, title: str) -> None:
    ax.set(xscale="log", yscale="log", xlim=(density[0], density[-1]),
           ylim=(temperature[0], temperature[-1]), xlabel=r"Gas density [g cm$^{-3}$]",
           ylabel="Temperature [K]", title=title)


def plot_histogram(input_path: Path, output: Path) -> None:
    data = json.loads(input_path.read_text())
    density, temperature, mass = histogram_arrays(data)
    material = "Ejecta" if data.get("weighting") == "ejecta_mass" else "Gas"
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    try:
        set_phase_axes(ax, density, temperature, f"{material} mass-weighted density–temperature phase diagram")
        positive = mass[mass > 0]
        if positive.size:
            lo, hi = float(positive.min()), float(positive.max())
            if lo == hi:
                lo, hi = lo / 10.0, hi * 10.0
            mesh = ax.pcolormesh(density, temperature, np.ma.masked_less_equal(mass.T, 0),
                                 norm=LogNorm(vmin=lo, vmax=hi), shading="flat")
            fig.colorbar(mesh, ax=ax, label=rf"{material} mass per bin [$M_\odot$]")
        else:
            ax.text(0.5, 0.5, f"No {material.lower()} mass in the selected range", ha="center", transform=ax.transAxes)
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)


def ejecta_mass_fraction(gas: dict, ejecta: dict) -> tuple[np.ndarray, np.ndarray, np.ma.MaskedArray]:
    """Divide the bin masses, masking bins without a positive denominator."""
    if gas.get("weighting", "gas_mass") != "gas_mass" or ejecta.get("weighting") != "ejecta_mass":
        raise ValueError("expected a gas-mass histogram and an ejecta-mass histogram")
    density, temperature, gas_mass = histogram_arrays(gas)
    ejecta_density, ejecta_temperature, ejecta_mass = histogram_arrays(ejecta)
    if not (np.array_equal(density, ejecta_density) and np.array_equal(temperature, ejecta_temperature)):
        raise ValueError("gas and ejecta histograms have different bin edges")
    for key in ("plotfile", "time", "density_field", "temperature_field", "radial_range_kpc",
                "exclude_cylinder_kpc", "center_kpc", "axis_order", "density_units", "temperature_units", "mass_units"):
        if gas.get(key) != ejecta.get(key):
            raise ValueError(f"gas and ejecta histograms have different {key}")
    has_gas = gas_mass > 0
    fraction = np.divide(ejecta_mass, gas_mass, out=np.zeros_like(gas_mass), where=has_gas)
    return density, temperature, np.ma.array(fraction, mask=~has_gas)


def plot_ejecta_mass_fraction(gas_path: Path, ejecta_path: Path, output: Path) -> None:
    gas = json.loads(gas_path.read_text())
    ejecta = json.loads(ejecta_path.read_text())
    density, temperature, fraction = ejecta_mass_fraction(gas, ejecta)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    try:
        set_phase_axes(ax, density, temperature, "Ejecta mass fraction by density and temperature")
        ax.set_facecolor("0.9")
        valid = fraction.compressed()
        if valid.size:
            nonzero = np.abs(valid[valid != 0])
            if nonzero.size:
                norm = SymLogNorm(linthresh=nonzero.min(), vmin=min(0, valid.min()), vmax=max(0, valid.max()))
            else:
                norm = Normalize(vmin=0, vmax=1)
            mesh = ax.pcolormesh(density, temperature, fraction.T, norm=norm, shading="flat")
            fig.colorbar(mesh, ax=ax, label="Ejecta mass / total gas mass")
        else:
            ax.text(0.5, 0.5, "No gas mass in the selected range", ha="center", transform=ax.transAxes)
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--ejecta-histogram", type=Path, metavar="JSON",
                        help="Plot the binwise ratio of this ejecta histogram to the input gas histogram.")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        if args.ejecta_histogram is None:
            output = args.output or Path("temperature_density.png")
            plot_histogram(args.input, output)
        else:
            output = args.output or Path("temperature_density_ejecta_fraction.png")
            plot_ejecta_mass_fraction(args.input, args.ejecta_histogram, output)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
