from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.utils.hydrogen_eos import GAMMA, K_B_CGS, KPC_CM, M_U_G, X_H, Y_HE


def _write_plotfile(
    root: Path,
    fields: tuple[str, ...],
    coarse: tuple[np.ndarray, ...],
    fine: tuple[np.ndarray, ...],
) -> None:
    """One coarse block and a fine block replacing just the first coarse cell."""
    root.mkdir()
    coarse_box = "((0,0,0) (1,3,1) (0,0,0))"
    fine_box = "((0,0,0) (1,1,1) (0,0,0))"
    ncomp = len(fields)
    root.joinpath("Header").write_text(
        f"HyperCLaw-V1.1\n{ncomp}\n" + "\n".join(fields) + "\n"
        f"3\n0.0\n1\n0 0 0\n{2*KPC_CM} {4*KPC_CM} {2*KPC_CM}\n2\n"
        f"{coarse_box} ((0,0,0) (3,7,3) (0,0,0))\n0 0\n"
        f"{KPC_CM} {KPC_CM} {KPC_CM}\n{KPC_CM/2} {KPC_CM/2} {KPC_CM/2}\n0\n0\n"
        f"0 1 0.0\n0\n0 {2*KPC_CM}\n0 {4*KPC_CM}\n0 {2*KPC_CM}\nLevel_0/Cell\n"
        f"1 1 0.0\n0\n0 {KPC_CM}\n0 {KPC_CM}\n0 {KPC_CM}\nLevel_1/Cell\n"
    )
    for level, box, data in ((0, coarse_box, coarse), (1, fine_box, fine)):
        directory = root / f"Level_{level}"
        directory.mkdir()
        desc = "((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))"
        payload = b"".join(f.astype("<f8").tobytes(order="F") for f in data)
        (directory / "Cell_D_00000").write_bytes(f"FAB {desc}{box} {ncomp}\n".encode() + payload)
        stats = f"1,{ncomp}\n" + "0," * ncomp + "\n"
        (directory / "Cell_H").write_text(
            f"1\n1\n{ncomp}\n0\n(1 0\n{box}\n)\n1\nFabOnDisk: Cell_D_00000 0\n"
            f"\n{stats}\n{stats}"
        )


def _energy(rho: np.ndarray, temperature: np.ndarray, x_e: np.ndarray) -> np.ndarray:
    mu_inv = (1 + x_e) * X_H + Y_HE / 4
    return rho * K_B_CGS * temperature * mu_inv / ((GAMMA - 1) * M_U_G)


def _equilibrium_fields(x_e: np.ndarray, n_h: float) -> tuple[np.ndarray, ...]:
    rho = np.full_like(x_e, n_h * M_U_G / X_H)
    temperature = np.full_like(x_e, 1e4)
    return rho, temperature, _energy(rho, temperature, x_e)


@pytest.mark.parametrize("los_chunks", [1, 3])
def test_edge_on_hi_column_from_equilibrium_plotfile(tmp_path: Path, los_chunks: int) -> None:
    plotfile = tmp_path / "plt000001"
    electron = np.zeros((2, 4, 2))
    electron[1] = 0.25
    electron[1, 2:, 1] = 1.15  # Fully ionized after clipping.
    _write_plotfile(
        plotfile, ("gasDensity", "temperature", "gasInternalEnergy"),
        _equilibrium_fields(electron, 2.0),
        _equilibrium_fields(np.full((2, 2, 2), -0.03), 4.0),
    )
    prefix = tmp_path / "output" / "hi"
    script = Path(__file__).resolve().parents[1] / "scripts/plotfile_hi_column.py"
    result = subprocess.run(
        [sys.executable, str(script), str(plotfile), "--rect-kpc", "0", "0", "4", "2",
         "--los-kpc", "0.25", "1.75", "--los-chunks", str(los_chunks),
         "--resolution", "2", "2", "--output-prefix", str(prefix), "--hpx:threads=2"],
        env=dict(os.environ, MPLBACKEND="Agg", KANGAROO_EVENT_LOG=""),
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with np.load(prefix.with_suffix(".npz")) as data:
        assert data["los_axis"] == "x"
        assert data["horizontal_axis"] == "y"
        np.testing.assert_allclose(data["horizontal_edges_kpc"], [0.0, 2.0, 4.0])
        np.testing.assert_allclose(data["z_edges_kpc"], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(data["los_bounds_kpc"], [0.25, 1.75])
        # Each coarse cell spans 1 kpc. Each half of the slab contributes 0.75
        # kpc of depth. The fine block covers only half of the first pixel.
        expected = np.array([[3.375, 2.625], [2.625, 1.5]]) * KPC_CM
        np.testing.assert_allclose(data["column_density_cm2"], expected, rtol=1e-12)
    assert prefix.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_sky_tracer_products(tmp_path: Path) -> None:
    from scripts.plotfile_halpha import ALPHA_EFF_1E4, HALPHA_HZ, INTENSITY_DIVISOR, PLANCK_ERG_S

    plotfile = tmp_path / "plt000001"
    _write_plotfile(
        plotfile, ("gasDensity", "temperature", "gasInternalEnergy"),
        _equilibrium_fields(np.full((2, 4, 2), 0.25), 2.0),
        _equilibrium_fields(np.full((2, 2, 2), 0.75), 4.0),
    )
    prefix = tmp_path / "sky"
    script = Path(__file__).resolve().parents[1] / "scripts/plotfile_sky_projection.py"
    result = subprocess.run(
        [sys.executable, str(script), str(plotfile), "--observer-kpc", "0.25", "0.25", "0.25",
         "--toward-center", "1", "0", "0", "--north", "0", "0", "1", "--nside", "1",
         "--distance-min-kpc", "0.25", "--distance-max-kpc", "1.25", "--mollweide",
         "--output-prefix", str(prefix), "--hpx:threads=2"],
        env=dict(os.environ, MPLBACKEND="Agg", KANGAROO_EXECUTOR_MODE="streaming", KANGAROO_EVENT_LOG=""),
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with np.load(prefix.with_suffix(".npz")) as data:
        assert data["ordering"] == "RING"
        assert data["nside"] == 1
        assert data["halpha_ionization_model"] == "eos_hydrogen_first"
        np.testing.assert_allclose(data["observer_xyz_cm"], np.full(3, 0.25 * KPC_CM))
        np.testing.assert_allclose(data["distance_bounds_cm"], np.array([0.25, 1.25]) * KPC_CM)
        # RING pixel 4 points along +x and traverses 0.5 kpc in each level.
        assert data["hi_column_density_cm2"].shape == (12,)
        assert data["hi_column_density_cm2"][4] == pytest.approx(0.5 * (1.5 + 1) * KPC_CM)
        brightness = 0.5 * (0.25 + 9) * KPC_CM * ALPHA_EFF_1E4 * HALPHA_HZ * PLANCK_ERG_S / INTENSITY_DIVISOR
        assert data["halpha_surface_brightness_erg_s_cm2_arcsec2"][4] == pytest.approx(brightness, rel=1e-12, abs=0)
    for tracer in ("hi", "halpha"):
        assert prefix.with_name(f"sky_{tracer}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("valid_eos", [True, False])
def test_cylindrical_flux_cli_net_hi_profile(tmp_path: Path, valid_eos: bool) -> None:
    speed = 3e6

    def flux_fields(shape, x_e, n_h, *, valid=True):
        rho, temperature, eint = _equilibrium_fields(np.broadcast_to(x_e, shape), n_h)
        zero = np.zeros(shape)
        return (rho, zero, zero, rho * speed, eint + 0.5 * rho * speed**2,
                zero, zero, zero, zero, temperature, eint if valid else np.full(shape, np.nan))

    plotfile = tmp_path / "plt"
    _write_plotfile(
        plotfile,
        ("gasDensity", "x-GasMomentum", "y-GasMomentum", "z-GasMomentum", "gasEnergy",
         "scalar_0", "x-BField", "y-BField", "z-BField", "temperature", "gasInternalEnergy"),
        flux_fields((2, 4, 2), 0.05, 2.),
        flux_fields((2, 2, 2), (0.20, 0.60), 4., valid=valid_eos),
    )
    script = Path(__file__).resolve().parents[1] / "scripts/plotfile_cylindrical_flux_surface.py"
    output = tmp_path / "flux.json"
    result = subprocess.run(
        [sys.executable, str(script), str(plotfile), "--radius-kpc", "0.5",
         "--zmin-kpc", "0.25", "--zmax-kpc", "0.75", "--nbins", "2",
         "--hi-mass-flux", "--temperature-bins", "0", "8000", "20000", "--output-json", str(output),
         "--hpx:threads=2"],
        env=dict(os.environ, KANGAROO_EXECUTOR_MODE="streaming", KANGAROO_EVENT_LOG=""),
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(output.read_text())
    assert data["fields"]["internal_energy"] == "gasInternalEnergy"
    assert data["heights_kpc"] == pytest.approx([0.25, 0.75])
    assert "ism_phases" not in data and "flux_bins_by_ism_phase" not in data
    # Each upper cap is a quarter disk lying wholly within the refined region.
    # The caps sample the two different fine-cell fractions, not the coarse one.
    cap_area = np.pi * (0.5 * KPC_CM)**2 / 4
    total_mass = (4. * M_U_G / X_H) * speed * cap_area
    rows = data["fluxes_by_height"]
    for row, fraction in zip(rows, (0.80, 0.40), strict=True):
        assert row["fluxes"]["mass_flux_cylinder"] == pytest.approx(total_mass)
        assert row["fluxes"]["kinetic_energy_flux_cylinder"] == pytest.approx(0.5 * speed**2 * total_mass)
        assert row["hi_mass_flux_g_s"] == pytest.approx(valid_eos * X_H * fraction * total_mass)
        assert "flux_bins_by_ism_phase" not in row
        temp_row = row["flux_bins_by_temperature"]["positive"][1]
        assert temp_row["fluxes"]["mass_flux_cylinder"] == pytest.approx(total_mass)
        assert "fluxes_by_ism_phase" not in temp_row


@pytest.mark.parametrize("mode", ["eos", "species"])
def test_halpha_case_b_projection(tmp_path: Path, mode: str) -> None:
    from scripts.plotfile_halpha import HALPHA_HZ, INTENSITY_DIVISOR, PAPER_MAX_RHO, PLANCK_ERG_S

    plotfile = tmp_path / "plt"
    fields = ("gasDensity", "temperature", "gasInternalEnergy", "electrons", "protons")
    n_h = np.full((2, 4, 2), 2.0)
    n_h[:, 3, 1] = 1e6  # Above the density cut.
    rho = n_h * M_U_G / X_H
    temperature = np.full_like(rho, 1e4)
    temperature[:, :2, 1] = 500  # Below the temperature cut.
    temperature[:, 2, 1] = 2000  # Keep and evaluate the nonconstant coefficient.
    electron_fraction = np.full_like(rho, 0.5)
    electrons = n_h * electron_fraction
    # Species and EOS differ in a controlled way due to electrons from helium.
    coarse = (rho, temperature, _energy(rho, temperature, electron_fraction),
              electrons, np.full_like(rho, 0.75))
    rho_f = np.full((2, 2, 2), 4 * M_U_G / X_H)
    temp_f = np.full_like(rho_f, 1e4)
    frac_f = np.full_like(rho_f, 1.15)
    fine = (rho_f, temp_f, _energy(rho_f, temp_f, frac_f), 4 * frac_f, np.full_like(rho_f, 4))
    _write_plotfile(plotfile, fields, coarse, fine)

    prefix = tmp_path / "halpha"
    script = Path(__file__).resolve().parents[1] / "scripts/plotfile_halpha.py"
    ionization = ["--eos"] if mode == "eos" else ["--species", "electrons", "protons"]
    result = subprocess.run(
        [sys.executable, str(script), str(plotfile), *ionization,
         "--rect-kpc", "0", "0", "4", "2", "--los-kpc", "0.25", "1.75",
         "--resolution", "2", "2", "--output-prefix", str(prefix), "--hpx:threads=2"],
        env=dict(os.environ, MPLBACKEND="Agg", KANGAROO_EXECUTOR_MODE="streaming", KANGAROO_EVENT_LOG=""),
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    bulk = 1.0 if mode == "eos" else 0.75  # n_e n_p at 10^4 K.
    refined = 4.6 * 4
    factor_t = 0.2 ** (-0.942 - 0.031 * np.log(0.2))
    expected = np.array([[1.125 * bulk + 0.375 * refined, 1.5 * bulk],
                         [0.0, 0.75 * bulk * factor_t]])
    expected *= 2 * KPC_CM**3 * 1.17e-13 * PLANCK_ERG_S * HALPHA_HZ
    with np.load(prefix.with_suffix(".npz")) as data:
        np.testing.assert_allclose(data["luminosity_erg_s"], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(data["surface_brightness_erg_s_cm2_arcsec2"],
                                   expected / (2 * KPC_CM**2 * INTENSITY_DIVISOR), rtol=1e-12, atol=0)
        assert data["ionization_model"] == ("eos_hydrogen_first" if mode == "eos" else "species")
        assert data["max_density_g_cm3"] == PAPER_MAX_RHO
    assert prefix.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
