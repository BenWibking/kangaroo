from __future__ import annotations

import numpy as np

from analysis import Runtime, cdf_from_histogram, cdf_from_samples
from analysis.dataset import open_dataset
from analysis.pipeline import Pipeline
from analysis.runmeta import BlockBox, LevelGeom, LevelMeta, RunMeta, StepMeta


def _set_block_double(ds, *, step: int, level: int, field: int, block: int, values: np.ndarray) -> None:
    arr = np.ascontiguousarray(values)
    dtype = "f32" if arr.dtype == np.float32 else "f64"
    ds._h.set_chunk_ref(
        step,
        level,
        field,
        0,
        block,
        arr.tobytes(order="C"),
        dtype,
        list(arr.shape),
    )


def _runmeta_with_step_index(step: int, levels: list[LevelMeta]) -> RunMeta:
    steps: list[StepMeta] = []
    for idx in range(step + 1):
        steps.append(StepMeta(step=idx, levels=levels))
    return RunMeta(steps=steps)


def test_histogram1d_runtime_unweighted_and_weighted() -> None:
    rt = Runtime()
    step = 10
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (1, 1, 1))],
        )
    ]
    runmeta = _runmeta_with_step_index(
        step,
        levels,
    )
    ds = open_dataset("memory://local", runmeta=runmeta, step=step, level=0, runtime=rt)

    scalar = 21001
    weights = 21002
    ds.register_field("scalar", scalar)
    ds.register_field("weights", weights)
    vals = np.array(
        [
            [[0.1, 0.2], [0.6, 0.7]],
            [[0.9, 0.4], [0.3, 0.8]],
        ],
        dtype=np.float64,
    )
    wts = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ],
        dtype=np.float64,
    )
    _set_block_double(ds, step=step, level=0, field=scalar, block=0, values=vals)
    _set_block_double(ds, step=step, level=0, field=weights, block=0, values=wts)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    scalar_h = pipe.field(scalar)
    weights_h = pipe.field(weights)
    h_unweighted = pipe.histogram1d(scalar_h, hist_range=(0.0, 1.0), bins=5, out="hist1d_u")
    h_weighted = pipe.histogram1d(
        scalar_h,
        hist_range=(0.0, 1.0),
        bins=5,
        weights=weights_h,
        out="hist1d_w",
    )
    pipe.run()

    raw_u = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=h_unweighted.counts.field,
        shape=(5,),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    raw_w = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=h_weighted.counts.field,
        shape=(5,),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )

    assert np.allclose(raw_u, np.array([1.0, 2.0, 1.0, 2.0, 2.0]))
    assert np.allclose(raw_w, np.array([1.0, 9.0, 6.0, 7.0, 13.0]))


def test_histogram2d_runtime_unweighted() -> None:
    rt = Runtime()
    step = 20
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (1, 1, 1))],
        )
    ]
    runmeta = _runmeta_with_step_index(
        step,
        levels,
    )
    ds = open_dataset("memory://local", runmeta=runmeta, step=step, level=0, runtime=rt)

    x_field = 22001
    y_field = 22002
    ds.register_field("x", x_field)
    ds.register_field("y", y_field)
    x_vals = np.array(
        [
            [[0.1, 0.1], [0.9, 0.9]],
            [[1.1, 1.1], [1.9, 1.9]],
        ],
        dtype=np.float64,
    )
    y_vals = np.array(
        [
            [[0.1, 1.1], [0.1, 1.1]],
            [[0.1, 1.1], [0.1, 1.1]],
        ],
        dtype=np.float64,
    )
    _set_block_double(ds, step=step, level=0, field=x_field, block=0, values=x_vals)
    _set_block_double(ds, step=step, level=0, field=y_field, block=0, values=y_vals)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    x_h = pipe.field(x_field)
    y_h = pipe.field(y_field)
    hist = pipe.histogram2d(
        x_h,
        y_h,
        x_range=(0.0, 2.0),
        y_range=(0.0, 2.0),
        bins=(2, 2),
        out="hist2d",
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=hist.counts.field,
        shape=(2, 2),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    assert np.allclose(raw, np.array([[2.0, 2.0], [2.0, 2.0]]))


def test_histogram2d_runtime_cell_volume_weight_mode() -> None:
    rt = Runtime()
    step = 21
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(2.0, 2.0, 2.0), x0=(0.0, 0.0, 0.0), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (1, 1, 1))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://local", runmeta=runmeta, step=step, level=0, runtime=rt)

    x_field = 22011
    y_field = 22012
    ds.register_field("x", x_field)
    ds.register_field("y", y_field)

    x_vals = np.full((2, 2, 2), 0.5, dtype=np.float64)
    y_vals = np.full((2, 2, 2), 0.5, dtype=np.float64)
    _set_block_double(ds, step=step, level=0, field=x_field, block=0, values=x_vals)
    _set_block_double(ds, step=step, level=0, field=y_field, block=0, values=y_vals)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    hist = pipe.histogram2d(
        pipe.field(x_field),
        pipe.field(y_field),
        x_range=(0.0, 1.0),
        y_range=(0.0, 1.0),
        bins=(1, 1),
        weight_mode="cell_volume",
        out="hist2d_vol",
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=hist.counts.field,
        shape=(1, 1),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    # 8 cells each with cell volume 8.
    assert np.allclose(raw, np.array([[64.0]]))


def test_histogram2d_mixed_input_and_weight_dtypes() -> None:
    rt = Runtime()
    step = 22
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (1, 1, 1))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://mixed-histogram", runmeta=runmeta, step=step, level=0, runtime=rt)
    x_field, y_field, weight_field = 22021, 22022, 22023
    for name, field in (("x", x_field), ("y", y_field), ("weight", weight_field)):
        ds.register_field(name, field)
    x = np.array([0.1, 0.2, 0.6, 0.7, 1.1, 1.2, 1.6, 1.7], dtype=np.float32).reshape(2, 2, 2)
    y = np.array([0.1, 1.1, 0.1, 1.1, 0.1, 1.1, 0.1, 1.1], dtype=np.float64).reshape(2, 2, 2)
    weights = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    _set_block_double(ds, step=step, level=0, field=x_field, block=0, values=x)
    _set_block_double(ds, step=step, level=0, field=y_field, block=0, values=y)
    _set_block_double(ds, step=step, level=0, field=weight_field, block=0, values=weights)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    hist = pipe.histogram2d(
        pipe.field(x_field),
        pipe.field(y_field),
        x_range=(0.0, 2.0),
        y_range=(0.0, 2.0),
        bins=(2, 2),
        weights=pipe.field(weight_field),
        out="mixed_hist2d",
    )
    pipe.run()
    got = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=hist.counts.field,
        block=0,
        dataset=ds,
    )
    expected, _, _ = np.histogram2d(x.ravel(), y.ravel(), bins=(2, 2), range=((0, 2), (0, 2)), weights=weights.ravel())
    assert got.dtype == np.float64
    assert np.allclose(got, expected)


def test_histogram1d_amr_covered_boxes_masking() -> None:
    rt = Runtime()
    step = 30
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), ref_ratio=2),
            boxes=[BlockBox((0, 0, 0), (3, 3, 3))],
        ),
        LevelMeta(
            geom=LevelGeom(dx=(0.5, 0.5, 0.5), x0=(0.0, 0.0, 0.0), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (3, 7, 7))],
        ),
    ]
    runmeta = _runmeta_with_step_index(
        step,
        levels,
    )
    ds0 = open_dataset("memory://local", runmeta=runmeta, step=step, level=0, runtime=rt)
    scalar = 23001
    ds0.register_field("scalar", scalar)

    coarse_vals = np.full((4, 4, 4), 0.5, dtype=np.float64)
    fine_vals = np.full((4, 8, 8), 0.5, dtype=np.float64)
    _set_block_double(ds0, step=step, level=0, field=scalar, block=0, values=coarse_vals)
    _set_block_double(ds0, step=step, level=1, field=scalar, block=0, values=fine_vals)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds0)
    scalar_h = pipe.field(scalar)
    hist = pipe.histogram1d(scalar_h, hist_range=(0.0, 1.0), bins=1, out="hist_amr")
    shell = pipe.histogram1d(
        scalar_h, hist_range=(0.0, 1.0), bins=1, radial_range=(0.0, 1.0), out="shell"
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=hist.counts.field,
        shape=(1,),
        dtype=np.float64,
        dataset=ds0,
        block=0,
    )
    assert np.allclose(raw, np.array([288.0]))
    # Only fine cells in the first octant contribute. The coarse center at
    # (0.5, 0.5, 0.5) is inside the shell but covered by the fine block.
    shell_counts = rt.get_task_chunk_array(
        step=step, level=0, field=shell.counts.field, dataset=ds0, block=0
    )
    np.testing.assert_array_equal(shell_counts, [4])


def test_log_temperature_density_histogram_weights_uncovered_amr_cells(monkeypatch) -> None:
    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    levels = [
        LevelMeta(LevelGeom(dx=(2.0, 2.0, 2.0), x0=(0.0, 0.0, 0.0), ref_ratio=2),
                  [BlockBox((0, 0, 0), (3, 0, 0))]),
        LevelMeta(LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), ref_ratio=1),
                  [BlockBox((0, 0, 0), (1, 1, 1))]),
    ]
    runmeta = _runmeta_with_step_index(0, levels)
    rt = Runtime()
    ds = open_dataset("memory://phase-diagram", runmeta=runmeta, runtime=rt)
    coarse_density = np.array([100., 10., 100., 1.]).reshape(4, 1, 1)
    coarse_temp = np.array([1000., 100., 1000., np.nan]).reshape(4, 1, 1)
    fine_density = np.array([1., 3., 0., -1., 11., 12., 101., np.inf]).reshape(2, 2, 2)
    fine_temp = np.array([10., 15., 20., 25., 25., 0., 30., 40.]).reshape(2, 2, 2)
    for level, (density, temperature) in enumerate(
        [(coarse_density, coarse_temp), (fine_density, fine_temp)]
    ):
        for field, values in enumerate((density, temperature), start=1):
            _set_block_double(ds, step=0, level=level, field=field, block=0, values=values)
        # The tracer is below the first density bin on both levels. It must
        # affect the weight, never the (total density, temperature) bin.
        tracer = np.full(density.shape, 0.25 if level == 0 else 0.125, dtype=np.float32)
        _set_block_double(ds, step=0, level=level, field=3, block=0, values=tracer)
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    ejecta = pipe.histogram2d(1, 2, x_range=(1., 100.), y_range=(10., 1000.),
                              bins=(2, 2), weights=3, weight_mode="density_times_volume", log_bins=True)
    hist = pipe.histogram2d(1, 2, x_range=(1., 100.), y_range=(10., 1000.),
                            bins=(2, 2), weight_mode="cell_mass", log_bins=True)
    spatial_edges = ((0., 1., 2., 4., 8.), (0., 1., 2.))
    spatial = pipe.histogram2d(
        1, 2, x_range=(1., 100.), y_range=(10., 1000.), bins=(4, 2),
        weight_mode="cell_mass", cylindrical_edges=spatial_edges,
        radial_range=(0., 7.), exclude_cylinder=(1., 0.5),
    )
    pipe.run()
    density_edges, temperature_edges = hist.edges
    np.testing.assert_allclose(density_edges, [1., 10., 100.])
    np.testing.assert_allclose(temperature_edges, [10., 100., 1000.])
    density = np.r_[coarse_density[1:].ravel(), fine_density.ravel()]
    temperature = np.r_[coarse_temp[1:].ravel(), fine_temp.ravel()]
    weights = density * np.r_[np.full(3, 8.0), np.ones(8)]
    valid = np.isfinite(density) & np.isfinite(temperature)
    expected, _, _ = np.histogram2d(density[valid], temperature[valid],
                                     bins=hist.edges, weights=weights[valid])
    actual = rt.get_task_chunk_array(step=0, level=0, field=hist.counts.field, block=0, dataset=ds)
    np.testing.assert_allclose(actual, expected)
    assert actual.sum() == 895.0
    tracer_mass = np.r_[np.full(3, 0.25 * 8.0), np.full(8, 0.125)]
    expected, _, _ = np.histogram2d(density[valid], temperature[valid], bins=hist.edges,
                                     weights=tracer_mass[valid])
    actual = rt.get_task_chunk_array(step=0, level=0, field=ejecta.counts.field, block=0, dataset=ds)
    np.testing.assert_allclose(actual, expected)

    # Density and temperature now select samples, not their bin coordinates.
    xyz = np.concatenate(([[3., 1., 1.], [5., 1., 1.], [7., 1., 1.]],
                          np.indices((2, 2, 2)).reshape(3, -1).T + 0.5))
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    z = xyz[:, 2]
    selected = (1 <= density) & (density <= 100) & (10 <= temperature) & (temperature < 1000)
    selected &= (np.hypot(r, z) < 7) & ((r > 1) | (z > 0.5))
    expected, _, _ = np.histogram2d(r[selected], z[selected], bins=spatial_edges, weights=weights[selected])
    actual = rt.get_task_chunk_array(step=0, level=0, field=spatial.counts.field, block=0, dataset=ds)
    assert spatial.edges == tuple(map(list, spatial_edges))
    np.testing.assert_allclose(actual, expected)
    assert actual.sum() == 94.0


def test_histogram_cdf_helpers() -> None:
    cdf = cdf_from_histogram([1.0, 2.0, 3.0])
    assert np.allclose(cdf, np.array([1.0 / 6.0, 3.0 / 6.0, 1.0]))

    xs, ys = cdf_from_samples([3.0, 1.0, 2.0, 2.0])
    assert xs == [1.0, 2.0, 2.0, 3.0]
    assert np.allclose(ys, np.array([0.25, 0.5, 0.75, 1.0]))
