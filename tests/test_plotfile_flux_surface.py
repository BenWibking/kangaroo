from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest

from kangaroo.results import OCTANT_SIGNS, FluxSurfaceIntegralResult
from scripts.plotfile_flux_surface import (
    _add_latitude_rows,
    _add_octant_rows,
    _attach_negative_values,
    _kept_band_area_fraction,
    _parse_latitude_bins,
    _flux_rows_and_derived,
    _intersecting_validation_blocks,
    _parse_temperature_bins,
    _pick_field,
    _validate_selected_fields,
)
from scripts.plotfile_cylindrical_flux_surface import (
    _flux_rows_and_derived as _cylindrical_flux_rows_and_derived,
)
from scripts.plot_cylindrical_flux_surface_energy_flux import _energy_budget_lines, _load_energy_flux
from scripts.plot_cylindrical_flux_surface_mass_flux import main as _plot_cylindrical_main
from scripts.plot_flux_surface_passive_scalar_flux import (
    main as _plot_scalar_flux_main,
)


@dataclass(frozen=True)
class _Box:
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]


@dataclass(frozen=True)
class _Geom:
    dx: tuple[float, float, float]
    x0: tuple[float, float, float]
    index_origin: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class _Level:
    geom: _Geom
    boxes: list[_Box]


@dataclass(frozen=True)
class _Step:
    levels: list[_Level]


@dataclass(frozen=True)
class _RunMeta:
    steps: list[_Step]


@dataclass(frozen=True)
class _Dataset:
    step: int = 0
    metadata: dict | None = None

    def __post_init__(self) -> None:
        if self.metadata is None:
            object.__setattr__(
                self,
                "metadata",
                {"var_names": ["rho", "E"]},
            )


def _runmeta_with_intersecting_and_far_levels() -> _RunMeta:
    return _RunMeta(
        steps=[
            _Step(
                levels=[
                    _Level(
                        geom=_Geom(dx=(1.0, 1.0, 1.0), x0=(0.0, -0.5, -0.5)),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    ),
                    _Level(
                        geom=_Geom(dx=(0.5, 0.5, 0.5), x0=(0.0, -0.5, -0.5)),
                        boxes=[
                            _Box((10, 0, 0), (10, 0, 0)),
                            _Box((0, 0, 0), (0, 0, 0)),
                        ],
                    ),
                    _Level(
                        geom=_Geom(dx=(0.25, 0.25, 0.25), x0=(100.0, 100.0, 100.0)),
                        boxes=[_Box((0, 0, 0), (8, 8, 8))],
                    ),
                ]
            )
        ]
    )


def test_flux_surface_validation_samples_only_intersecting_levels() -> None:
    ds = _Dataset()
    runmeta = _runmeta_with_intersecting_and_far_levels()

    assert _intersecting_validation_blocks(ds, runmeta, radius=0.5) == [(0, 0), (1, 1)]

    _validate_selected_fields(
        ds,
        runmeta,
        {
            "density": ("rho", 1),
            "energy": ("E", 2),
        },
        radii=[0.5],
    )


def test_flux_surface_validation_rejects_fields_using_metadata_only() -> None:
    ds = _Dataset()
    runmeta = _runmeta_with_intersecting_and_far_levels()

    with pytest.raises(RuntimeError, match="metadata"):
        _validate_selected_fields(
            ds,
            runmeta,
            {
                "density": ("rho", 1),
                "energy": ("missing", 2),
            },
            radii=[0.5],
        )


def test_flux_surface_explicit_field_must_exist_in_metadata() -> None:
    with pytest.raises(RuntimeError, match="--list-fields"):
        _pick_field("density", "missing", ["rho", "E"])


def test_flux_surface_temperature_bins_accept_commas_and_spaces() -> None:
    np.testing.assert_allclose(
        _parse_temperature_bins(["0,930,3775", "7068", "2.0e4,5.0e5,1.0e9"]),
        np.array([0.0, 930.0, 3775.0, 7068.0, 2.0e4, 5.0e5, 1.0e9]),
    )


def test_flux_surface_json_includes_negative_and_positive_bins() -> None:
    radii = np.array([1.0, 2.0], dtype=np.float64)
    values = np.array(
        [
            [[-2.0, -3.0, -4.0, -5.0], [7.0, 11.0, 13.0, 17.0]],
            [[-19.0, -23.0, -29.0, -31.0], [37.0, 41.0, 43.0, 47.0]],
        ],
        dtype=np.float64,
    )

    rows, derived = _flux_rows_and_derived(radii, values, pc_cm=1.0)

    assert rows[0]["flux_bins"]["negative"]["mass_flux_sphere"] == -2.0
    assert rows[0]["flux_bins"]["positive"]["mass_flux_sphere"] == 7.0
    assert rows[0]["fluxes"]["mass_flux_sphere"] == 5.0
    assert rows[1]["flux_bins"]["negative"]["mhd_energy_flux_sphere"] == -29.0
    assert rows[1]["flux_bins"]["positive"]["mhd_energy_flux_sphere"] == 43.0
    assert rows[1]["fluxes"]["mhd_energy_flux_sphere"] == 14.0
    assert derived["mass_flux_msun_per_yr"] is None
    assert derived["mass_flux_msun_per_yr_bins"] is None
    assert "mass_flux_msun_per_yr_bins" in derived["mass_flux_msun_per_yr_by_radius"][0]


def test_flux_surface_json_includes_temperature_bins() -> None:
    radii = np.array([1.0], dtype=np.float64)
    temperature_bins = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    values = np.array(
        [
            [
                [[-2.0, -3.0, -4.0, -5.0], [-7.0, -11.0, -13.0, -17.0]],
                [[19.0, 23.0, 29.0, 31.0], [37.0, 41.0, 43.0, 47.0]],
            ]
        ],
        dtype=np.float64,
    )

    rows, derived = _flux_rows_and_derived(
        radii,
        values,
        pc_cm=1.0,
        temperature_bins=temperature_bins,
    )

    assert rows[0]["flux_bins"]["negative"]["mass_flux_sphere"] == -9.0
    assert rows[0]["flux_bins"]["positive"]["mass_flux_sphere"] == 56.0
    assert rows[0]["flux_bins_by_temperature"]["negative"][0]["temperature_min"] == 0.0
    assert rows[0]["flux_bins_by_temperature"]["negative"][0]["temperature_max"] == 10.0
    assert (
        rows[0]["flux_bins_by_temperature"]["positive"][1]["fluxes"]["mhd_energy_flux_sphere"]
        == 43.0
    )
    assert derived["mass_flux_msun_per_yr_bins_by_temperature"]["negative"][0][
        "mass_flux_msun_per_yr"
    ] < 0.0
    assert "mass_flux_msun_per_yr_bins_by_temperature" in derived["mass_flux_msun_per_yr_by_radius"][0]


def test_cylindrical_flux_surface_json_includes_geometric_sections() -> None:
    heights = np.array([1.0], dtype=np.float64)
    temperature_bins = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    values = np.zeros((1, 2, 2, 2, 11), dtype=np.float64)
    values[0, 0, 0, 0, :4] = np.array([-2.0, -3.0, -4.0, -5.0])
    values[0, 0, 1, 1, :4] = np.array([-7.0, -11.0, -13.0, -17.0])
    values[0, 1, 0, 0, :4] = np.array([19.0, 23.0, 29.0, 31.0])
    values[0, 1, 1, 1, :4] = np.array([37.0, 41.0, 43.0, 47.0])

    values[0, 0, 0, 0, 7] = -3.0
    values[0, 1, 0, 0, 6] = 9.0
    values[0, 0, 1, 1, 5] = -8.0
    values[0, 1, 1, 1, 4] = 12.0
    values[0, 1, 1, 1, 8:10] = [12.0, 29.0]
    values[0, 0, 1, 1, 10] = -6.0
    values[0, 1, 1, 1, 10] = 8.0

    rows, derived = _cylindrical_flux_rows_and_derived(
        heights,
        values,
        pc_cm=1.0,
        temperature_bins=temperature_bins,
    )

    assert rows[0]["flux_bins"]["negative"]["mass_flux_cylinder"] == -9.0
    assert (
        rows[0]["flux_bins_by_geometric_section"]["negative"]["endcaps"][
            "mass_flux_cylinder"
        ]
        == -2.0
    )
    assert (
        rows[0]["flux_bins_by_geometric_section"]["positive"]["walls"][
            "mhd_energy_flux_cylinder"
        ]
        == 43.0
    )
    temp_row = rows[0]["flux_bins_by_temperature"]["positive"][1]
    assert temp_row["temperature_min"] == 10.0
    assert temp_row["fluxes"]["mass_flux_cylinder"] == 37.0
    assert temp_row["fluxes_by_geometric_section"]["walls"]["mass_flux_cylinder"] == 37.0
    assert temp_row["fluxes"]["kinetic_energy_flux_cylinder"] == 12.0
    assert temp_row["fluxes"]["thermal_enthalpy_flux_cylinder"] == 29.0
    assert temp_row["fluxes_by_geometric_section"]["walls"]["poynting_flux_cylinder"] == 8.0
    assert rows[0]["flux_bins"]["negative"]["poynting_flux_cylinder"] == -6.0
    assert rows[0]["fluxes"]["poynting_flux_cylinder"] == 2.0

    payload = {"fluxes_by_height": rows}
    mhd = _load_energy_flux(payload, "walls", "mhd")
    breakdown = [_load_energy_flux(payload, "walls", term) for term in ("kinetic", "enthalpy", "poynting")]
    for temperature_bin in (None, 1):
        lines = {label: series for series, label, _ in _energy_budget_lines(mhd, breakdown, temperature_bin)}
        assert lines["kinetic energy flux (net)"][0] * 3.828e33 == pytest.approx(12.0)
        assert lines["thermal enthalpy flux (net)"][0] * 3.828e33 == pytest.approx(29.0)
        assert lines["Poynting flux (net)"][0] * 3.828e33 == pytest.approx(2.0)
    assert derived["mass_flux_msun_per_yr_by_height"][0][
        "mass_flux_msun_per_yr_bins_by_geometric_section"
    ]["positive"]["walls"] > 0.0

    assert temp_row["fluxes_by_geometric_section"]["walls"][
        "advective_radial_angular_momentum_flux_cylinder"
    ] == 12.0
    assert derived["radial_angular_momentum_flux_by_height"][0][
        "by_geometric_section"
    ]["walls"] == {"advective": 12.0, "maxwell": -8.0, "total": 4.0}
    assert derived["vertical_angular_momentum_flux_by_height"][0][
        "by_geometric_section"
    ]["endcaps"] == {"advective": 9.0, "maxwell": -3.0, "total": 6.0}


def test_cylindrical_flux_surface_mass_flux_plot_writes_section_sets(
    tmp_path, monkeypatch
) -> None:
    input_json = tmp_path / "cylindrical_flux_surface.json"
    output = tmp_path / "mass_flux_vs_height.png"
    payload = {
        "time": None,
        "heights_kpc": [1.0, 2.0],
        "derived": {
            "mass_flux_msun_per_yr_by_height": [
                {
                    "height": 1.0,
                    "height_kpc": 1.0,
                    "mass_flux_msun_per_yr": 4.0,
                    "mass_flux_msun_per_yr_bins_by_geometric_section": {
                        "negative": {"walls": -1.0, "endcaps": -2.0},
                        "positive": {"walls": 5.0, "endcaps": 8.0},
                    },
                },
                {
                    "height": 2.0,
                    "height_kpc": 2.0,
                    "mass_flux_msun_per_yr": 6.0,
                    "mass_flux_msun_per_yr_bins_by_geometric_section": {
                        "negative": {"walls": -3.0, "endcaps": -4.0},
                        "positive": {"walls": 9.0, "endcaps": 12.0},
                    },
                },
            ],
        },
    }
    input_json.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_cylindrical_flux_surface_mass_flux.py",
            str(input_json),
            "-o",
            str(output),
        ],
    )

    assert _plot_cylindrical_main() == 0
    assert (tmp_path / "mass_flux_vs_height_walls.png").exists()
    assert (tmp_path / "mass_flux_vs_height_endcaps.png").exists()


def test_flux_surface_passive_scalar_flux_plot_writes_temperature_sets(
    tmp_path, monkeypatch
) -> None:
    input_json = tmp_path / "flux_surface.json"
    output = tmp_path / "passive_scalar_flux_vs_radius.png"
    payload = {
        "time": None,
        "fields": {"scalar": "scalar_0"},
        "fluxes_by_radius": [
            {
                "radius_kpc": 1.0,
                "fluxes": {"passive_scalar_flux_sphere": 4.0},
                "flux_bins": {
                    "negative": {"passive_scalar_flux_sphere": -1.0},
                    "positive": {"passive_scalar_flux_sphere": 5.0},
                },
                "flux_bins_by_temperature": {
                    "negative": [
                        {
                            "temperature_min": 0.0,
                            "temperature_max": 10.0,
                            "fluxes": {"passive_scalar_flux_sphere": -1.0},
                        }
                    ],
                    "positive": [
                        {
                            "temperature_min": 0.0,
                            "temperature_max": 10.0,
                            "fluxes": {"passive_scalar_flux_sphere": 5.0},
                        }
                    ],
                },
            },
            {
                "radius_kpc": 2.0,
                "fluxes": {"passive_scalar_flux_sphere": 6.0},
                "flux_bins": {
                    "negative": {"passive_scalar_flux_sphere": -3.0},
                    "positive": {"passive_scalar_flux_sphere": 9.0},
                },
                "flux_bins_by_temperature": {
                    "negative": [
                        {
                            "temperature_min": 0.0,
                            "temperature_max": 10.0,
                            "fluxes": {"passive_scalar_flux_sphere": -3.0},
                        }
                    ],
                    "positive": [
                        {
                            "temperature_min": 0.0,
                            "temperature_max": 10.0,
                            "fluxes": {"passive_scalar_flux_sphere": 9.0},
                        }
                    ],
                },
            },
        ],
    }
    input_json.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_flux_surface_passive_scalar_flux.py",
            str(input_json),
            "-o",
            str(output),
        ],
    )

    assert _plot_scalar_flux_main() == 0
    assert output.exists()
    assert (
        tmp_path / "passive_scalar_flux_vs_radius_inflows_by_temperature.png"
    ).exists()
    assert (
        tmp_path / "passive_scalar_flux_vs_radius_outflows_by_temperature.png"
    ).exists()
    assert (
        tmp_path / "passive_scalar_flux_vs_radius_net_by_temperature.png"
    ).exists()


def test_bulk_profiles_normalizes_density_and_area_weighted_means() -> None:
    edges = np.array([0.0, 2.0e4, 1.0e9], dtype=np.float64)
    # Two bins:
    # bin 0: area=1, rho=1, vr=2e5 cm/s, T=1e4 K
    # bin 1: area=3, rho=5, vr=6e5 cm/s, T=1e6 K
    moments = np.array(
        [
            [
                [1.0, 1.0, 2.0e5, 1.0e4, 2.0e5, 1.0e4],
                [3.0, 15.0, 90.0e5, 15.0e6, 18.0e5, 3.0e6],
            ],
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 15.0, 90.0e5, 15.0e6, 18.0e5, 3.0e6],
            ],
        ],
        dtype=np.float64,
    )
    packed = np.concatenate([np.zeros((2, 2, 4)), moments], axis=-1)
    result = FluxSurfaceIntegralResult(packed, (1.0,), (), tuple(edges))
    assert result.values.shape == (2, 2, 4)
    assert result.bulk_profiles is not None
    (out,) = json.loads(json.dumps(result.bulk_profiles, allow_nan=False))
    assert out["all"]["area_cm2"] == pytest.approx(4.0)
    assert out["all"]["density_area_g_cm3"] == pytest.approx(4.0)
    assert out["all"]["radial_velocity_density_weighted_kms"] == pytest.approx(92.0 / 16.0)
    assert out["all"]["temperature_density_weighted_K"] == pytest.approx(15.01e6 / 16.0)
    assert out["all"]["radial_velocity_area_weighted_kms"] == pytest.approx(20.0 / 4.0)
    assert out["all"]["temperature_area_weighted_K"] == pytest.approx(3.01e6 / 4.0)
    assert out["outward"]["by_temperature"][0]["density_area_g_cm3"] is None
    assert out["outward"]["by_temperature"][0]["radial_velocity_area_weighted_kms"] is None
    assert out["outward"]["by_temperature"][0]["temperature_area_weighted_K"] is None
    assert out["outward"]["radial_velocity_area_weighted_kms"] == pytest.approx(6.0)
    assert out["outward"]["temperature_area_weighted_K"] == pytest.approx(1.0e6)

    with pytest.raises(ValueError, match="bulk profiles require temperature bins"):
        FluxSurfaceIntegralResult(packed, (1.0,), ())


@pytest.mark.parametrize("edges", [None, (0.0, 2.0e4, 1.0e9)])
@pytest.mark.parametrize("radii", [(1.0,), (1.0, 2.0)])
def test_flux_surface_json_octants_sum_to_the_sphere(radii, edges) -> None:
    rng = np.random.default_rng(0)
    bulk = edges is not None
    packed = rng.random((8 * len(radii), 2, *((2, 10) if bulk else (4,))))
    result = FluxSurfaceIntegralResult(packed, radii, (), edges, has_octants=True)
    bins = None if edges is None else np.array(edges)
    shape = (len(radii), 2, 2, 4) if bulk else (len(radii), 2, 4)
    rows, _ = _flux_rows_and_derived(radii, result.values.reshape(shape), pc_cm=1.0, temperature_bins=bins)
    _add_octant_rows(rows, result.octants, pc_cm=1.0, temperature_bins=bins)
    rows = json.loads(json.dumps(rows, allow_nan=False))
    for i, row in enumerate(rows):
        assert [o["signs_xyz"] for o in row["octants"]] == [list(s) for s in OCTANT_SIGNS]
        for name, total in row["fluxes"].items():
            assert sum(o["fluxes"][name] for o in row["octants"]) == pytest.approx(total)
        mass = [o["flux_bins"]["negative"]["mass_flux_sphere"] for o in row["octants"]]
        raw = packed[8 * i:8 * i + 8, 0].reshape(8, -1, packed.shape[-1])[..., 0].sum(axis=1)
        assert mass == pytest.approx(raw)
        assert all(("bulk_profiles" in o) == bulk for o in row["octants"])
        if bulk:
            area = [o["bulk_profiles"]["all"]["area_cm2"] for o in row["octants"]]
            assert sum(area) == pytest.approx(result.bulk_profiles[i]["all"]["area_cm2"])


@pytest.mark.parametrize("cylinder", [None, (1.5, 0.4)])
@pytest.mark.parametrize("edges", [None, (0.0, 2.0e4, 1.0e9)])
def test_flux_surface_json_latitude_bins_sum_to_the_sphere(edges, cylinder) -> None:
    rng = np.random.default_rng(1)
    radii, lats = (1.0, 2.0), (-90.0, -30.0, 0.0, 30.0, 90.0)
    bulk = edges is not None
    packed = rng.random((4 * len(radii), 2, *((2, 10) if bulk else (4,))))
    result = FluxSurfaceIntegralResult(packed, radii, (), edges, latitude_bins=lats)
    assert result.octants is None
    bins = None if edges is None else np.array(edges)
    shape = (len(radii), 2, 2, 4) if bulk else (len(radii), 2, 4)
    rows, _ = _flux_rows_and_derived(radii, result.values.reshape(shape), pc_cm=1.0, temperature_bins=bins)
    _add_latitude_rows(rows, result.latitudes, lats, pc_cm=1.0, temperature_bins=bins, radii=radii, cylinder=cylinder)
    rows = json.loads(json.dumps(rows, allow_nan=False))
    for i, row in enumerate(rows):
        assert [b["latitude_deg"] for b in row["latitude_bins"]] == [[-90, -30], [-30, 0], [0, 30], [30, 90]]
        for name, total in row["fluxes"].items():
            assert sum(b["fluxes"][name] for b in row["latitude_bins"]) == pytest.approx(total)
        mass = [b["flux_bins"]["positive"]["mass_flux_sphere"] for b in row["latitude_bins"]]
        raw = packed[4 * i:4 * i + 4, 1].reshape(4, -1, packed.shape[-1])[..., 0].sum(axis=1)
        assert mass == pytest.approx(raw)
        assert all(("kept_area_fraction" in b) == (cylinder is not None) for b in row["latitude_bins"])
        if bulk:
            area = [b["bulk_profiles"]["all"]["area_cm2"] for b in row["latitude_bins"]]
            assert sum(area) == pytest.approx(result.bulk_profiles[i]["all"]["area_cm2"])


@pytest.mark.parametrize("radius", [0.3, 1.5, 4.0, 25.0, 25.05, 30.0])
def test_kept_band_area_fraction_matches_the_sphere_and_sampling(radius) -> None:
    import math

    from scripts.plotfile_flux_surface import _kept_area_fraction

    cyl = (25.0, 2.0)
    lats = (-90.0, -60.0, -10.0, -2.0, 0.0, 3.0, 45.0, 90.0)
    # Band areas are proportional to the change in sin(latitude); they add up to the sphere.
    weights = [(math.sin(math.radians(b)) - math.sin(math.radians(a))) / 2 for a, b in zip(lats, lats[1:])]
    kept = [_kept_band_area_fraction(radius, a, b, *cyl) for a, b in zip(lats, lats[1:])]
    assert sum(w * k for w, k in zip(weights, kept)) == pytest.approx(_kept_area_fraction(radius, *cyl))
    # Points uniform on the sphere.
    rng = np.random.default_rng(2)
    p = rng.normal(size=(400_000, 3))
    p *= radius / np.linalg.norm(p, axis=1)[:, None]
    lat = np.degrees(np.arcsin(p[:, 2] / radius))
    outside = ~((np.abs(p[:, 2]) <= cyl[1]) & (np.hypot(p[:, 0], p[:, 1]) <= cyl[0]))
    for (a, b), k in zip(zip(lats, lats[1:]), kept):
        sel = (lat >= a) & (lat < b)
        assert k == pytest.approx(outside[sel].mean(), abs=4 / math.sqrt(sel.sum()) + 1e-12)


def test_negative_latitude_edges_parse_as_a_value() -> None:
    import argparse

    argv = ["plt", "--latitude-bins", "-90,-30,0,30,90", "--octants"]
    p = argparse.ArgumentParser()
    p.add_argument("plotfile")
    p.add_argument("--latitude-bins")
    p.add_argument("--octants", action="store_true")
    a = p.parse_args(_attach_negative_values(argv, ("--latitude-bins",)))
    assert (a.latitude_bins, a.octants) == ("-90,-30,0,30,90", True)
    assert _parse_latitude_bins([a.latitude_bins]) == (-90.0, -30.0, 0.0, 30.0, 90.0)


def test_kept_area_fraction_matches_cylinder_geometry() -> None:
    import math

    from scripts.plotfile_flux_surface import _kept_area_fraction

    # Inside the cylinder radius only the |z| <= h band is removed: fraction h / r.
    assert math.isclose(_kept_area_fraction(4.0, 25.0, 2.0), 0.5)
    assert _kept_area_fraction(1.5, 25.0, 2.0) == 0.0
    # Beyond sqrt(R^2 + h^2) the cylinder misses the sphere.
    assert _kept_area_fraction(30.0, 25.0, 2.0) == 1.0
    # Between R and sqrt(R^2 + h^2): z from sqrt(r^2 - R^2) to h is removed.
    r = 25.05
    expected = 1.0 - (2.0 - math.sqrt(r * r - 25.0 ** 2)) / r
    assert math.isclose(_kept_area_fraction(r, 25.0, 2.0), expected)
