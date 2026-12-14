from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest


def _make_amr_runmeta():
    from analysis.runmeta import BlockBox, LevelGeom, LevelMeta, RunMeta, StepMeta

    coarse_geom = LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, 0.0, 0.0), index_origin=(0, 0, 0), ref_ratio=2)
    fine_geom = LevelGeom(dx=(0.5, 0.5, 0.5), x0=(0.0, 0.0, 0.0), index_origin=(0, 0, 0), ref_ratio=1)

    coarse_level = LevelMeta(
        geom=coarse_geom,
        boxes=[BlockBox((0, 0, 0), (7, 7, 7))],
    )
    fine_level = LevelMeta(
        geom=fine_geom,
        boxes=[BlockBox((0, 0, 0), (7, 15, 15))],
    )

    return RunMeta(steps=[StepMeta(step=0, levels=[coarse_level, fine_level])])


def test_uniform_projection_amr_covered_boxes() -> None:
    import analysis._core  # type: ignore # noqa: F401

    from analysis import Plan, Runtime
    from analysis.ctx import LoweringContext
    from analysis.dataset import open_dataset
    from analysis.ops import UniformProjection

    try:
        rt = Runtime()
    except Exception:
        pytest.skip("Runtime init failed (likely missing built module)")

    runmeta = _make_amr_runmeta()
    ds = open_dataset("memory://projection-test", runmeta=runmeta, step=0, level=0, runtime=rt)
    field = ds.field_id("scalar")

    op = UniformProjection(
        field=field,
        axis="z",
        axis_bounds=(0.0, 8.0),
        rect=(0.0, 0.0, 8.0, 8.0),
        resolution=(8, 8),
    )

    ctx = LoweringContext(runtime=rt._rt, runmeta=runmeta, dataset=ds)
    plan = Plan(stages=op.lower(ctx))

    templates = [
        tmpl
        for stage in plan.stages
        for tmpl in stage.templates
        if tmpl.kernel == "uniform_projection_accumulate"
    ]
    assert templates

    level0 = [tmpl for tmpl in templates if tmpl.domain.level == 0]
    level1 = [tmpl for tmpl in templates if tmpl.domain.level == 1]
    assert level0
    assert level1

    expected_box = ((0, 0, 0), (3, 7, 7))

    for tmpl in level0:
        assert tmpl.params.axis_bounds == (0.0, 8.0)
        assert expected_box in tmpl.params.covered_boxes

    for tmpl in level1:
        assert tmpl.params.axis_bounds == (0.0, 8.0)
        assert tmpl.params.covered_boxes == ()


def test_worker_projection_matches_reduction_without_block_images(monkeypatch) -> None:
    from analysis import Runtime
    from analysis.dataset import open_dataset
    from analysis.pipeline import pipeline

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime()
    runmeta = _make_amr_runmeta()
    ds = open_dataset("memory://worker-projection", runmeta=runmeta, runtime=rt)
    field = ds.field_id("scalar")
    ds.register_field("scalar", field)
    for level, shape, value in ((0, (8, 8, 8), 1.0), (1, (8, 16, 16), 3.0)):
        data = np.full(shape, value)
        ds._h.set_chunk_ref(0, level, field, 0, 0, data.tobytes(), "f64", list(shape))

    pipe = pipeline(runtime=rt, dataset=ds, runmeta=runmeta)
    geom = dict(axis="z", axis_bounds=(0.25, 7.75), rect=(0., 0., 8., 8.), resolution=(8, 8))
    reference = pipe.uniform_projection(field, **geom)
    worker = pipe.uniform_projection(field, worker_local=True, **geom)
    fused = pipe.uniform_projection(expression="2 * a", variables={"a": field},
                                    worker_local=True, **geom)
    empty = pipe.uniform_projection(field, worker_local=True,
                                    **dict(geom, rect=(12., 12., 20., 20.)))
    templates = [tmpl for stage in pipe.plan().stages for tmpl in stage.templates]
    deposits = [t for t in templates if t.kernel == "uniform_projection_worker_accumulate"]
    assert len(deposits) == 4  # two AMR levels each for the native and fused projections
    assert all(not t.outputs for t in deposits)
    assert len([t for t in templates if t.kernel == "uniform_projection_worker_finalize"]) == 3

    pipe.run()

    def image(handle):
        return rt.get_task_chunk_array(step=0, level=0, field=handle.field, block=0, dataset=ds)

    expected = np.full((8, 8), 7.5)
    expected[:, :4] *= 3
    np.testing.assert_allclose(image(reference), expected)
    np.testing.assert_allclose(image(worker), expected)
    np.testing.assert_allclose(image(fused), 2 * expected)
    np.testing.assert_array_equal(image(empty), np.zeros_like(expected))


def test_fused_projection_selects_temperature_shell_and_excludes_disk(monkeypatch) -> None:
    from analysis import Runtime
    from analysis.dataset import open_dataset
    from analysis.pipeline import pipeline

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    rt = Runtime()
    runmeta = _make_amr_runmeta()
    ds = open_dataset("memory://warm-column", runmeta=runmeta, runtime=rt)
    rho = ds.field_id("rho")
    temp = ds.field_id("temp")
    expected = np.zeros((8, 8))
    for level, shape, dx, density in ((0, (8, 8, 8), 1., 1.), (1, (8, 16, 16), 0.5, 3.)):
        x, y, z = (np.indices(shape) + 0.5) * dx
        temperature = np.where(y < 1, 10000., 1000.)
        for fid, data in ((rho, np.full(shape, density)), (temp, temperature)):
            ds._h.set_chunk_ref(0, level, fid, 0, 0, data.tobytes(), "f64", list(shape))
        r = np.hypot(x, y)
        dist = np.hypot(r, z)
        keep = (1 < dist) & (dist < 7) & ((r > 3) | (z > 2)) & (y >= 1)
        if level == 0:
            keep &= x > 4  # The finer block covers the other half of the coarse grid.
        np.add.at(expected, (z[keep].astype(int), x[keep].astype(int)), density * dx**3)

    pipe = pipeline(runtime=rt, dataset=ds, runmeta=runmeta)
    handle = pipe.uniform_projection(
        axis="y", axis_bounds=(0., 8.), rect=(0., 0., 8., 8.), resolution=(8, 8),
        expression="if(t >= 1000, if(t < 10000, rho, 0), 0)", variables={"rho": rho, "t": temp},
        worker_local=True, radial_range=(1., 7.), exclude_cylinder=(3., 2.),
    )
    pipe.run()
    actual = rt.get_task_chunk_array(step=0, level=0, field=handle.field, block=0, dataset=ds)
    np.testing.assert_array_equal(actual, expected)
    assert actual.sum() > 0


@pytest.mark.parametrize("mode", ["eager", "streaming"])
def test_per_block_projection_releases_intermediate_images(mode, tmp_path, monkeypatch) -> None:
    from analysis import Runtime
    from analysis.dataset import open_dataset
    from analysis.pipeline import pipeline
    from analysis.plan import FieldRef
    from analysis.runmeta import BlockBox

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", mode)
    runmeta = _make_amr_runmeta()
    runmeta.steps[0].levels[0].boxes = [BlockBox((0, 0, z), (7, 7, z)) for z in range(8)]
    # Rebuild the native metadata after changing the block layout.
    runmeta = type(runmeta)(steps=runmeta.steps)
    rt = Runtime()
    ds = open_dataset("memory://projection-release", runmeta=runmeta, runtime=rt)
    field = ds.field_id("scalar")
    ds.register_field("scalar", field)
    for block in range(8):
        data = np.ones((8, 8, 1))
        ds._h.set_chunk_ref(0, 0, field, 0, block, data.tobytes(), "f64", list(data.shape))
    fine = np.full((8, 16, 16), 3.0)
    ds._h.set_chunk_ref(0, 1, field, 0, 0, fine.tobytes(), "f64", list(fine.shape))
    pipe = pipeline(runtime=rt, dataset=ds, runmeta=runmeta)
    result = pipe.uniform_projection(field, axis="z", axis_bounds=(0., 8.),
                                     rect=(0., 0., 8., 8.), resolution=(8, 8), reduce_fan_in=2)
    plan = pipe.plan()
    temps = {out.field.field for stage in plan.stages for tmpl in stage.templates
             for out in tmpl.outputs if out.release_after_last_use}
    assert len(temps) == 6  # two levels, three block reduction rounds, one level merge

    # Add a second, independently scheduled consumer of the last intermediate.
    final = plan.stages[-1]
    template = final.templates[0]
    copy_field = rt.alloc_field_id("projection_copy")
    copy = replace(template, outputs=[replace(template.outputs[0], field=FieldRef(copy_field))])
    plan.stages.append(replace(final, name="projection_copy", templates=[copy]))
    log = tmp_path / "evictions.jsonl"
    rt.set_event_log_path(str(log))
    try:
        rt.run(plan, runmeta=runmeta, dataset=ds)
    finally:
        rt.set_event_log_path("")
    evictions = [event for line in log.read_text().splitlines()
                 if (event := json.loads(line)).get("op") == "chunk_evict"]
    released = [event for event in evictions if event["field"] in temps]
    assert len(released) == 17  # 9 block images, 4+2+1 block reductions, 1 level merge
    assert len({(e["level"], e["field"], e["block"]) for e in released}) == len(released)
    assert {e["field"] for e in released} == temps
    assert all(e["bytes"] == 8 * 8 * 8 and e["field"] != result.field for e in released)

    expected = np.full((8, 8), 8.0)
    expected[:, :4] = 24.0
    for fid in (result.field, copy_field):
        got = rt.get_task_chunk_array(step=0, level=0, field=fid, block=0, dataset=ds)
        np.testing.assert_array_equal(got, expected)
    with pytest.raises(RuntimeError, match="not available"):
        rt.get_task_chunk_array(step=0, level=0, field=min(temps), block=0, dataset=ds)
