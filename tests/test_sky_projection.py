from __future__ import annotations

import math

import numpy as np
import pytest

from analysis.sky import ring_pixel_indices, sky_frame


def ring_angles(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent pixel-index to (lon, lat) reference, in HEALPix RING order."""
    total, polar = 12 * n**2, 2 * n * (n - 1)
    longitude, latitude = [], []
    for pixel in range(total):
        if polar <= pixel < total - polar:
            ring, az = divmod(pixel - polar, 4 * n)
            z = 2 * (n - ring) / (3 * n)
            phi = (az + (0.5 if ring % 2 == 0 else 0)) * math.pi / (2 * n)
        else:
            north = pixel < polar
            from_pole = pixel if north else total - 1 - pixel
            ring = (1 + math.isqrt(1 + 2 * from_pole)) // 2
            start = 2 * ring * (ring - 1) if north else total - 2 * ring * (ring + 1)
            z = (1 - ring**2 / (3 * n**2)) * (1 if north else -1)
            phi = (pixel - start + 0.5) * math.pi / (2 * ring)
        longitude.append(phi)
        latitude.append(math.asin(z))
    return np.asarray(longitude), np.asarray(latitude)


def _directions(nside, zero, north):
    lon, lat = ring_angles(nside)
    sky = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    rays = sky @ sky_frame(zero, north)
    rays[np.abs(rays) < 1e-15] = 0
    return rays


def _chord(observer, directions, lo, hi, bounds):
    """Exhaustive independent slab calculation for every direction."""
    parallel = directions == 0
    miss = np.any(parallel & ((observer < lo) | (observer >= hi)), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (np.asarray(lo) - observer) / directions
        b = (np.asarray(hi) - observer) / directions
    enter = np.maximum(bounds[0], np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1))
    leave = np.minimum(bounds[1] if bounds[1] is not None else np.inf,
                       np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1))
    return np.where(miss, 0, np.maximum(0, leave - enter))


def _pipeline(levels, values, name):
    from analysis import RunMeta, Runtime, StepMeta, open_dataset
    from analysis.pipeline import pipeline

    rt = Runtime()
    meta = RunMeta(steps=[StepMeta(step=0, levels=levels)])
    ds = open_dataset(f"memory://{name}", runmeta=meta, runtime=rt)
    fid = ds.field_id("scalar")
    ds.register_field("scalar", fid)
    for level, blocks in enumerate(values):
        for block, array in enumerate(blocks):
            dtype = {np.dtype("float64"): "f64", np.dtype("float32"): "f32"}[array.dtype]
            ds._h.set_chunk_ref(0, level, fid, 0, block, array.tobytes(), dtype, list(array.shape))
    return pipeline(runtime=rt, runmeta=meta, dataset=ds), fid


@pytest.mark.parametrize("nside", [1, 3, 8])
def test_ring_display_indices_round_trip(nside):
    lon, lat = ring_angles(nside)
    np.testing.assert_array_equal(ring_pixel_indices(nside, lon, lat), np.arange(12 * nside**2))
    np.testing.assert_array_equal(ring_pixel_indices(nside, lon - 2 * np.pi, lat), np.arange(12 * nside**2))
    np.testing.assert_allclose(sky_frame((0, 2, 1), (0, 0, 3)), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize("nside", [1, 7, 16])
def test_sky_projection_chords_and_cull(monkeypatch, nside):
    from analysis import BlockBox, LevelGeom, LevelMeta

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    geom = LevelGeom(dx=(0.5, 0.25, 1.0), x0=(-2.0, -1.5, -3.0), index_origin=(-2, 3, 7), ref_ratio=1)
    whole = LevelMeta(geom=geom, boxes=[BlockBox((-2, 3, 7), (5, 14, 12))])
    split = LevelMeta(geom=geom, boxes=[BlockBox((-2, 3, 7), (0, 14, 12)), BlockBox((1, 3, 7), (5, 14, 12))])
    zero, north = (-1.0, 0.2, -0.1), (0.1, -0.1, 1.0)
    rays = _directions(nside, zero, north)
    for name, meta, nx in (("whole", whole, (8,)), ("split", split, (3, 5))):
        pipe, fid = _pipeline([meta], [[np.full((x, 12, 6), 2.5, dtype=np.float32) for x in nx]], f"sky-{name}")
        for observer, bounds in (((0.1, 0.2, 0.3), (0.0, None)),
                                 ((3.1, -3.2, 4.3), (0.75, 8.0)),
                                 ((0.1, 0.2, 0.3), (100.0, 101.0))):
            out = pipe.sky_projection(fid, observer=observer, toward_center=zero, north=north,
                                      distance_bounds=bounds, nside=nside)
            expected = 2.5 * _chord(np.array(observer), rays, (-2, -1.5, -3), (2, 1.5, 3), bounds)
            np.testing.assert_allclose(out.compute(), expected, rtol=2e-13, atol=2e-13)


def test_sky_projection_finest_cells_and_fused_expression(monkeypatch):
    from analysis import BlockBox, LevelGeom, LevelMeta

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    coarse = LevelMeta(geom=LevelGeom(dx=(1., 1., 1.), x0=(0., 0., 0.), ref_ratio=2),
                       boxes=[BlockBox((0, 0, 0), (3, 3, 3))])
    fine = LevelMeta(geom=LevelGeom(dx=(0.5, 0.5, 0.5), x0=(0., 0., 0.), ref_ratio=1),
                     boxes=[BlockBox((4, 2, 2), (7, 5, 5))])
    coarse_values = np.ones((4, 4, 4))
    fine_values = np.arange(2., 66.).reshape(4, 4, 4)
    pipe, fid = _pipeline([coarse, fine], [[coarse_values], [fine_values]], "sky-amr")
    origin = np.array((0.4, 1.47, 1.65))
    bounds = (0.15, 3.3)
    zero, north = (1., 0., 0.), (0., 0., 1.)
    nside = 5
    geom = dict(observer=tuple(origin), toward_center=zero, north=north, nside=nside, distance_bounds=bounds)
    out = pipe.sky_projection(fid, **geom)
    doubled = pipe.sky_projection(expression="a+b", variables={"a": fid, "b": fid}, **geom)
    rays = _directions(nside, zero, north)
    refined_lo = np.array((2., 1., 1.))
    expected = (_chord(origin, rays, (0, 0, 0), (4, 4, 4), bounds)
                - _chord(origin, rays, refined_lo, (4, 3, 3), bounds))
    for cell, value in np.ndenumerate(fine_values):
        lo = refined_lo + 0.5 * np.asarray(cell)
        expected += value * _chord(origin, rays, lo, lo + 0.5, bounds)
    assert expected.max() > 10  # At least some rays hit the refined region.
    templates = [t for stage in pipe.plan().stages for t in stage.templates]
    assert all(not t.outputs for t in templates if t.kernel == "sky_projection_worker_accumulate")
    np.testing.assert_allclose(out.compute(), expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(doubled.compute(), 2 * expected, rtol=2e-13, atol=2e-13)

    # The fine region is outside this shell: no fine reads or masks are needed.
    near_bounds = (0.15, 0.8)
    near = pipe.sky_projection(fid, **(geom | {"distance_bounds": near_bounds}))
    deposits = pipe.plan().stages[-2].templates
    assert [t.domain.level for t in deposits] == [0]
    assert not deposits[0].params.covered_boxes
    np.testing.assert_allclose(near.compute(), _chord(origin, rays, (0, 0, 0), (4, 4, 4), near_bounds))


def test_half_open_shared_face_and_voxel_corner(monkeypatch):
    from analysis import BlockBox, LevelGeom, LevelMeta

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    meta = LevelMeta(geom=LevelGeom(dx=(1., 1., 1.), x0=(0., -2., 0.), ref_ratio=1),
                     boxes=[BlockBox((0, 0, 0), (1, 1, 1)), BlockBox((0, 2, 0), (1, 3, 1))])
    high = np.full((2, 2, 2), 17.)
    high[0, 0, :] = 2.
    high[1, 0, :] = 3.
    high[1, 1, :] = 5.
    pipe, fid = _pipeline([meta], [[np.full((2, 2, 2), 500.), high]], "sky-face")
    # nside=1, pixel 4 points exactly toward l=b=0.
    params = dict(observer=(0., 0., 0.5), north=(0., 0., 1.), nside=1)
    face = pipe.sky_projection(fid, toward_center=(1., 0., 0.), **params)
    corner = pipe.sky_projection(fid, toward_center=(1., 1., 0.), **params)
    assert face.compute()[4] == pytest.approx(2. + 3.)
    assert corner.compute()[4] == pytest.approx(math.sqrt(2.) * (2. + 5.))


def test_sky_projection_rejects_invalid_geometry(monkeypatch):
    from analysis import BlockBox, LevelGeom, LevelMeta

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", "streaming")
    meta = LevelMeta(geom=LevelGeom(dx=(1., 1., 1.), x0=(0., 0., 0.), ref_ratio=1),
                     boxes=[BlockBox((0, 0, 0), (0, 0, 0))])
    pipe, fid = _pipeline([meta], [[np.ones((1, 1, 1))]], "sky-validation")
    defaults = dict(observer=(0., 0., 0.), toward_center=(1., 0., 0.), north=(0., 0., 1.), nside=1)
    for overrides, match in ((dict(north=(2., 0., 0.)), "parallel"), (dict(nside=1.5), "nside"),
                             (dict(observer=(np.nan, 0., 0.)), "observer"),
                             (dict(distance_bounds=(3., 3.)), "distance_bounds")):
        with pytest.raises(ValueError, match=match):
            pipe.sky_projection(fid, **(defaults | overrides))
    with pytest.raises(ValueError, match="instead of a field"):
        pipe.sky_projection(fid, expression="a", variables={"a": fid}, **defaults)
