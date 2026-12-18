from pathlib import Path
import hashlib
import re
import shutil
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
KANGAROO = REPO_ROOT / "scripts" / "kangaroo"


def run_kangaroo(
    *args: str,
    campaign: str = "test-campaign",
    executable: Path = KANGAROO,
    cwd: Path = REPO_ROOT,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {"KANGAROO_CAMPAIGN": campaign}
    if extra_env is not None:
        env.update(extra_env)
    return subprocess.run(
        [str(executable), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_lists_plot_commands() -> None:
    result = run_kangaroo("--help")

    assert result.returncode == 0
    assert "plot-cylindrical-flux" in result.stdout
    assert "plot-cylindrical-radial-flux" in result.stdout
    assert "plot-spherical-flux" in result.stdout
    assert "plot-radial-flux-to-sfr" in result.stdout
    assert "plot-wind-disk-angular-momentum-flux" in result.stdout


def test_plot_command_reports_missing_result_directory() -> None:
    result = run_kangaroo("plot-spherical-flux", "plt-does-not-exist")

    assert result.returncode == 2
    assert "result directory does not exist" in result.stderr


def test_symlinked_command_resolves_repository_root(tmp_path: Path) -> None:
    symlink = tmp_path / "kangaroo"
    symlink.symlink_to(KANGAROO)

    result = run_kangaroo(
        "plot-spherical-flux", "plt-does-not-exist", executable=symlink
    )

    assert result.returncode == 2
    assert str(REPO_ROOT / "results") in result.stderr
    assert str(tmp_path / "results") not in result.stderr


def test_copied_command_resolves_current_worktree(tmp_path: Path) -> None:
    copied_launcher = tmp_path / "kangaroo"
    shutil.copy2(KANGAROO, copied_launcher)

    result = run_kangaroo(
        "plot-spherical-flux", "plt-does-not-exist", executable=copied_launcher
    )

    assert result.returncode == 2
    assert str(REPO_ROOT / "results") in result.stderr
    assert str(tmp_path / "results") not in result.stderr


def test_plot_command_rejects_nonexistent_plotfile_path() -> None:
    result = run_kangaroo("plot-spherical-flux", "missing/plt000100")

    assert result.returncode == 2
    assert "plotfile directory does not exist" in result.stderr


def test_plot_command_looks_for_results_in_current_directory(tmp_path: Path) -> None:
    result = run_kangaroo(
        "plot-spherical-flux",
        "plt-does-not-exist",
        cwd=tmp_path,
        extra_env={"KANGAROO_REPO_ROOT": str(REPO_ROOT)},
    )

    assert result.returncode == 2
    assert str(tmp_path / "results") in result.stderr


@pytest.mark.parametrize("sbatch_options", [[], ["--", "--time=01:00:00"]])
def test_submission_dry_run(tmp_path: Path, sbatch_options: list[str]) -> None:
    plotfile = tmp_path / "plt000100"
    plotfile.mkdir()

    result = run_kangaroo("toomre-q", str(plotfile), "--dry-run", *sbatch_options)

    assert result.returncode == 0, result.stderr
    assert "sbatch " in result.stdout
    assert "make_toomre_q.submit" in result.stdout
    assert "KANGAROO_HPX_BACKEND=pixi-hpx" in result.stdout
    assert f"KANGAROO_REPO_ROOT={REPO_ROOT}" in result.stdout
    assert str(plotfile) in result.stdout
    if sbatch_options:
        assert "--time=01:00:00" in result.stdout
    assert not (REPO_ROOT / "results" / "test-campaign" / plotfile.name).exists()


def test_temperature_density_submission_options(tmp_path: Path) -> None:
    plotfile = tmp_path / "plt000100"
    plotfile.mkdir()
    result = run_kangaroo(
        "temperature-density", str(plotfile), "--density-range", "1e-30", "1e-20",
        "--temperature-range", "10", "1e9", "--bins", "64", "48", "--temperature", "T",
        "--dry-run", "--", "--time=02:00:00",
    )
    assert result.returncode == 0, result.stderr
    assert "make_temperature_density.submit" in result.stdout
    assert "temperature_density_histogram.json" in result.stdout
    assert "--time=02:00:00" in result.stdout
    assert "--bins 64 48 --temperature T" in result.stdout

    result = run_kangaroo("temperature-density", str(plotfile), "--density-range", "0", "1",
                          "--temperature-range", "10", "100", "--dry-run")
    assert result.returncode == 2
    assert "positive" in result.stderr


@pytest.mark.parametrize("command", ["histogram", "temperature-density"])
def test_histogram_shell_submission(tmp_path: Path, command: str) -> None:
    result = run_kangaroo(
        command, str(tmp_path), "--density-range", "1e-30", "1e-20",
        "--temperature-range", "10", "1e9", "--radial-range-kpc", "10", "50",
        "--center-kpc", "-2", "0", "1", "--ejecta-density", "scalar_0", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert "make_temperature_density.submit" in result.stdout
    assert "--radial-range-kpc 10 50 --center-kpc -2 0 1 --ejecta-density scalar_0" in result.stdout
    assert "temperature_density_ejecta_histogram.json" in result.stdout


@pytest.mark.parametrize("options", [
    ["--radial-range-kpc", "50", "10"], ["--radial-range-kpc", "0", "nan"],
    ["--center-kpc", "0", "0", "0"],
])
def test_histogram_rejects_invalid_shell_before_submission(tmp_path: Path, options: list[str]) -> None:
    result = run_kangaroo(
        "histogram", str(tmp_path), "--density-range", "1", "10",
        "--temperature-range", "1", "10", "--dry-run", *options,
    )
    assert result.returncode == 2
    assert "--radial-range-kpc" in result.stderr


def test_histogram_cylinder_exclusion_submission(tmp_path: Path) -> None:
    result = run_kangaroo(
        "histogram", str(tmp_path), "--density-range", "1", "10",
        "--temperature-range", "1", "10", "--exclude-cylinder-kpc", "25", "0.25",
        "--center-kpc", "0", "0", "1", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert "--exclude-cylinder-kpc 25 0.25 --center-kpc 0 0 1" in result.stdout


@pytest.mark.parametrize("radius,half_height", [("0", "0.25"), ("25", "-1"), ("25", "nan")])
def test_histogram_rejects_invalid_cylinder(tmp_path: Path, radius: str, half_height: str) -> None:
    result = run_kangaroo(
        "histogram", str(tmp_path), "--density-range", "1", "10",
        "--temperature-range", "1", "10", "--exclude-cylinder-kpc", radius, half_height, "--dry-run",
    )
    assert result.returncode == 2
    assert "--exclude-cylinder-kpc" in result.stderr


def test_submission_preserves_spack_selection(tmp_path: Path) -> None:
    plotfile = tmp_path / "plt000100"
    plotfile.mkdir()
    result = run_kangaroo(
        "spherical-flux", str(plotfile), "--dry-run", "--", "--nodes=4",
        extra_env={"KANGAROO_HPX_BACKEND": "spack-hpx"},
    )
    assert result.returncode == 0, result.stderr
    assert "KANGAROO_HPX_BACKEND=spack-hpx" in result.stdout
    assert "--nodes=4" in result.stdout


def test_spherical_flux_forwards_disk_cut_and_bulk_options(tmp_path: Path) -> None:
    plotfile = tmp_path / "plt0840000"
    plotfile.mkdir()
    result = run_kangaroo(
        "spherical-flux", str(plotfile), "--campaign", "test-campaign",
        "--rmin-kpc", "0.1", "--rmax-kpc", "50", "--nbins", "50",
        "--temperature-bins", "0,2e4,1e9", "--bulk-profiles",
        "--exclude-cylinder-kpc", "25", "2", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert re.search(r"spherical_flux/flux_surface_bulk_nodisk_R25_H2_[0-9a-f]{8}\.json", out)
    tail = out.split("make_spherical_flux.submit", 1)[1]
    for token in ("--rmin-kpc 0.1", "--rmax-kpc 50", "--nbins 50", "--temperature-bins 0\\,2e4\\,1e9",
                  "--bulk-profiles", "--exclude-cylinder-kpc 25 2"):
        assert token in tail, token


@pytest.mark.parametrize(("radius", "half_height"), [("0", "2"), ("25", "-1"), ("nan", "2"), ("x", "2")])
def test_spherical_flux_rejects_invalid_cylinder(tmp_path: Path, radius: str, half_height: str) -> None:
    result = run_kangaroo(
        "spherical-flux", str(tmp_path), "--campaign", "c",
        "--exclude-cylinder-kpc", radius, half_height, "--dry-run",
    )
    assert result.returncode == 2
    assert "--exclude-cylinder-kpc" in result.stderr


def test_bulk_profiles_is_spherical_flux_only(tmp_path: Path) -> None:
    result = run_kangaroo("cylindrical-flux", str(tmp_path), "--campaign", "c", "--bulk-profiles", "--dry-run")
    assert result.returncode == 2


SPHERICAL_OPTIONS = (
    "--rmin-kpc", "0.1", "--rmax-kpc", "50", "--nbins", "50",
    "--temperature-bins", "0,2e4,1e9", "--bulk-profiles", "--exclude-cylinder-kpc", "25", "2",
)


def spherical_flux_output(tmp_path: Path, *options: str) -> str:
    plotfile = tmp_path / "plt0840000"
    plotfile.mkdir(exist_ok=True)
    result = run_kangaroo("spherical-flux", str(plotfile), *options, "--dry-run")
    assert result.returncode == 0, result.stderr
    match = re.search(r"OUTPUT_JSON=\S*/spherical_flux/(flux_surface\S*\.json)", result.stdout)
    assert match, result.stdout
    return match.group(1)


def test_spherical_flux_default_output_name_is_unchanged(tmp_path: Path) -> None:
    assert spherical_flux_output(tmp_path) == "flux_surface.json"


def test_spherical_flux_octants_are_forwarded_and_named(tmp_path: Path) -> None:
    assert spherical_flux_output(tmp_path, "--octants") == "flux_surface_octants.json"
    plain, octants = (spherical_flux_output(tmp_path, *SPHERICAL_OPTIONS, *extra) for extra in ((), ("--octants",)))
    assert octants == plain.replace("_nodisk_R25_H2_", "_nodisk_R25_H2_octants_")
    result = run_kangaroo("spherical-flux", str(tmp_path / "plt0840000"), "--octants", "--dry-run")
    assert "--octants" in result.stdout.split("make_spherical_flux.submit", 1)[1]
    assert run_kangaroo("projection", str(tmp_path / "plt0840000"), "--octants", "--dry-run").returncode == 2


def test_spherical_flux_latitude_bins_are_forwarded_and_named(tmp_path: Path) -> None:
    lat = ("--latitude-bins", "-90,-60,-30,0,30,60,90")
    other = ("--latitude-bins", "-90,0,90")
    plain = spherical_flux_output(tmp_path, *SPHERICAL_OPTIONS)
    named = spherical_flux_output(tmp_path, *SPHERICAL_OPTIONS, *lat)
    assert named.startswith("flux_surface_bulk_nodisk_R25_H2_lat_") and named != plain.replace("_H2_", "_H2_lat_")
    assert spherical_flux_output(tmp_path, *SPHERICAL_OPTIONS, *other) != named
    assert spherical_flux_output(tmp_path, *lat).startswith("flux_surface_lat_")
    # Without latitude bins the hash is the same as before the option existed.
    old = hashlib.sha1(b"rmin=;rmax=;nbins=50;tbins=").hexdigest()[:8]
    assert spherical_flux_output(tmp_path, "--nbins", "50") == f"flux_surface_{old}.json"
    result = run_kangaroo("spherical-flux", str(tmp_path / "plt0840000"), *lat, "--dry-run")
    # The dry run prints shell-quoted arguments.
    assert " ".join(lat) in result.stdout.split("make_spherical_flux.submit", 1)[1].replace("\\,", ",")
    both = run_kangaroo("spherical-flux", str(tmp_path / "plt0840000"), "--octants", *lat, "--dry-run")
    assert both.returncode != 0 and "not both" in both.stderr


def test_spherical_flux_output_name_records_radial_and_temperature_settings(tmp_path: Path) -> None:
    names = {
        spherical_flux_output(tmp_path, *options)
        for options in (
            (),
            ("--nbins", "50"),
            ("--nbins", "8", "--rmax-kpc", "20"),
            ("--temperature-bins", "0,2e4,1e9"),
            ("--temperature-bins", "0,1e4,1e9"),
        )
    }
    assert len(names) == 5
    # Equal values spelled differently, in any order, share a name.
    assert spherical_flux_output(tmp_path, "--rmax-kpc", "20", "--nbins", "8") == spherical_flux_output(
        tmp_path, "--nbins", "8", "--rmax-kpc", "20.0"
    )


def test_spherical_flux_rejects_non_numeric_settings(tmp_path: Path) -> None:
    result = run_kangaroo("spherical-flux", str(tmp_path), "--nbins", "2.5", "--dry-run")
    assert result.returncode == 2
    assert "--nbins" in result.stderr


def test_plot_spherical_flux_reads_the_matching_output(tmp_path: Path) -> None:
    expected = spherical_flux_output(tmp_path, *SPHERICAL_OPTIONS)
    (tmp_path / "results" / "test-campaign" / "plt0840000" / "spherical_flux").mkdir(parents=True)
    result = run_kangaroo(
        "plot-spherical-flux", "plt0840000", *SPHERICAL_OPTIONS,
        cwd=tmp_path, extra_env={"KANGAROO_REPO_ROOT": str(REPO_ROOT)},
    )
    assert result.returncode == 2
    assert f"batch output does not exist: {tmp_path}/results/test-campaign/plt0840000/spherical_flux/{expected}" in (
        result.stderr
    )
