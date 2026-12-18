from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest

from analysis import Runtime
from analysis.buffer import FixedShape, numpy_dtype
from analysis.dataset import open_dataset
from analysis.kernel_params import NoKernelParams
from analysis.pipeline import Pipeline
from analysis.runmeta import BlockBox, LevelGeom, LevelMeta, RunMeta, StepMeta


def _output_bytes(template) -> int:
    spec = template.outputs[0].buffer
    assert isinstance(spec.shape, FixedShape)
    return int(np.prod(spec.shape.extents)) * numpy_dtype(spec.dtype).itemsize


class _FakeCoreRuntime:
    def __init__(self) -> None:
        self._next_field = 1000
        self.persistent: dict[int, str] = {}

    def alloc_field_id(self, name: str) -> int:
        fid = self._next_field
        self._next_field += 1
        return fid

    def mark_field_persistent(self, fid: int, name: str) -> None:
        self.persistent[fid] = name

    def num_localities(self) -> int:
        return 1


class _FakeRuntime:
    def __init__(self) -> None:
        self._rt = _FakeCoreRuntime()

    def alloc_field_id(self, name: str) -> int:
        return self._rt.alloc_field_id(name)


class _FakeDataset:
    def __init__(self, runtime: _FakeRuntime, *, step: int = 0, level: int = 0) -> None:
        self.runtime = runtime
        self.step = step
        self.level = level


@dataclass(frozen=True)
class _Box:
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]


@dataclass(frozen=True)
class _Geom:
    dx: tuple[float, float, float]
    x0: tuple[float, float, float]
    index_origin: tuple[int, int, int]
    ref_ratio: int = 1


@dataclass(frozen=True)
class _Level:
    geom: _Geom
    boxes: list[_Box]


@dataclass(frozen=True)
class _Step:
    step: int
    levels: list[_Level]


@dataclass(frozen=True)
class _RunMeta:
    steps: list[_Step]


def _set_block_double(
    ds,
    *,
    step: int,
    level: int,
    field: int,
    block: int,
    values: np.ndarray,
) -> None:
    arr = np.ascontiguousarray(values)
    dtype = "f32" if arr.dtype == np.float32 else "f64"
    ds._h.set_chunk_ref(
        step, level, field, 0, block, arr.tobytes(order="C"), dtype, list(arr.shape)
    )


def _runmeta_with_step_index(step: int, levels: list[LevelMeta]) -> RunMeta:
    return RunMeta(steps=[StepMeta(step=i, levels=levels) for i in range(step + 1)])


def _one_cell_state(*, rho: float, momx: float, energy: float, scalar: float, bz: float) -> dict[int, np.ndarray]:
    return {
        1: np.array([[[rho]]], dtype=np.float64),
        2: np.array([[[momx]]], dtype=np.float64),
        3: np.array([[[0.0]]], dtype=np.float64),
        4: np.array([[[0.0]]], dtype=np.float64),
        5: np.array([[[energy]]], dtype=np.float64),
        6: np.array([[[scalar]]], dtype=np.float64),
        7: np.array([[[0.0]]], dtype=np.float64),
        8: np.array([[[0.0]]], dtype=np.float64),
        9: np.array([[[bz]]], dtype=np.float64),
    }


def test_flux_surface_integral_lowering_wires_accumulate_reduce_and_covered_boxes() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, 0.0, 0.0),
                            index_origin=(0, 0, 0),
                            ref_ratio=2,
                        ),
                        boxes=[_Box((0, 0, 0), (1, 1, 1)), _Box((2, 0, 0), (3, 1, 1))],
                    ),
                    _Level(
                        geom=_Geom(
                            dx=(0.5, 0.5, 0.5),
                            x0=(0.0, 0.0, 0.0),
                            index_origin=(0, 0, 0),
                            ref_ratio=1,
                        ),
                        boxes=[_Box((0, 0, 0), (1, 3, 3))],
                    ),
                ],
            )
        ]
    )
    ds = _FakeDataset(rt)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=2.5,
        out="flux",
        reduce_fan_in=2,
    )
    plan = pipe.plan()

    assert flux.components == (
        "mass_flux_sphere_negative",
        "hydro_energy_flux_sphere_negative",
        "mhd_energy_flux_sphere_negative",
        "passive_scalar_flux_sphere_negative",
        "mass_flux_sphere_positive",
        "hydro_energy_flux_sphere_positive",
        "mhd_energy_flux_sphere_positive",
        "passive_scalar_flux_sphere_positive",
    )
    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum_stages = [
        stage
        for stage in plan.stages
        if any(tmpl.kernel == "flux_surface_integral_accumulate" for tmpl in stage.templates)
    ]
    assert len(accum_stages) == 1
    assert accum_stages[0].after == []

    accum = [tmpl for tmpl in templates if tmpl.kernel == "flux_surface_integral_accumulate"]
    assert len(accum) == 2
    assert accum_stages[0].templates == accum
    assert all(len(tmpl.inputs) == 9 for tmpl in accum)
    assert all(_output_bytes(tmpl) == 64 for tmpl in accum)

    coarse = [tmpl for tmpl in accum if tmpl.domain.level == 0]
    fine = [tmpl for tmpl in accum if tmpl.domain.level == 1]
    assert [tmpl.domain.blocks for tmpl in coarse] == [[0, 1]]
    assert [tmpl.domain.blocks for tmpl in fine] == [[0]]
    assert ((0, 0, 0), (0, 1, 1)) in coarse[0].params.covered_boxes
    assert fine[0].params.covered_boxes == ()

    reducers = [tmpl for tmpl in templates if tmpl.kernel == "uniform_slice_reduce"]
    assert reducers
    assert all(isinstance(tmpl.params, NoKernelParams) for tmpl in reducers)
    assert all(_output_bytes(tmpl) == 64 for tmpl in reducers)
    first_reduce_stages = [
        stage
        for stage in plan.stages
        if stage.plane == "graph"
        and accum_stages[0] in stage.after
        and any(tmpl.kernel == "uniform_slice_reduce" for tmpl in stage.templates)
    ]
    assert first_reduce_stages


def test_flux_surface_integral_lowering_accepts_radius_array() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=np.array([0.25, 0.5, 0.75]),
        out="flux",
    )
    plan = pipe.plan()

    assert flux.radii == (0.25, 0.5, 0.75)
    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum = [tmpl for tmpl in templates if tmpl.kernel == "flux_surface_integral_accumulate"]
    assert len(accum) == 1
    assert accum[0].params.radii == (0.25, 0.5, 0.75)
    assert _output_bytes(accum[0]) == 192
    reducers = [tmpl for tmpl in templates if tmpl.kernel == "uniform_slice_reduce"]
    assert reducers
    assert all(_output_bytes(tmpl) == 192 for tmpl in reducers)


def test_flux_surface_integral_lowering_accepts_temperature_bins() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=np.array([0.5]),
        temperature=10,
        temperature_bins=np.array([1.0, 10.0, 100.0]),
        out="flux",
    )
    plan = pipe.plan()

    assert flux.temperature_bins == (1.0, 10.0, 100.0)
    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum = [tmpl for tmpl in templates if tmpl.kernel == "flux_surface_integral_accumulate"]
    assert len(accum) == 1
    assert len(accum[0].inputs) == 10
    assert accum[0].params.temperature_bins == (1.0, 10.0, 100.0)
    assert _output_bytes(accum[0]) == 128
    reducers = [tmpl for tmpl in templates if tmpl.kernel == "uniform_slice_reduce"]
    assert reducers
    assert all(_output_bytes(tmpl) == 128 for tmpl in reducers)


def test_cylindrical_flux_surface_integral_lowering_accepts_height_array() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -1.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 2))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    flux = pipe.cylindrical_flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        height=np.array([0.5, 1.5]),
        out="flux",
    )
    plan = pipe.plan()

    assert flux.radius == 0.5
    assert flux.heights == (0.5, 1.5)
    assert flux.geometric_sections == ("endcaps", "walls")
    assert flux.components == (
        "mass_flux_cylinder_negative",
        "hydro_energy_flux_cylinder_negative",
        "mhd_energy_flux_cylinder_negative",
        "passive_scalar_flux_cylinder_negative",
        "advective_radial_angular_momentum_flux_cylinder_negative",
        "maxwell_radial_angular_momentum_flux_cylinder_negative",
        "advective_vertical_angular_momentum_flux_cylinder_negative",
        "maxwell_vertical_angular_momentum_flux_cylinder_negative",
        "kinetic_energy_flux_cylinder_negative",
        "thermal_enthalpy_flux_cylinder_negative",
        "poynting_flux_cylinder_negative",
        "mass_flux_cylinder_positive",
        "hydro_energy_flux_cylinder_positive",
        "mhd_energy_flux_cylinder_positive",
        "passive_scalar_flux_cylinder_positive",
        "advective_radial_angular_momentum_flux_cylinder_positive",
        "maxwell_radial_angular_momentum_flux_cylinder_positive",
        "advective_vertical_angular_momentum_flux_cylinder_positive",
        "maxwell_vertical_angular_momentum_flux_cylinder_positive",
        "kinetic_energy_flux_cylinder_positive",
        "thermal_enthalpy_flux_cylinder_positive",
        "poynting_flux_cylinder_positive",
    )
    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum = [
        tmpl
        for tmpl in templates
        if tmpl.kernel == "cylindrical_flux_surface_integral_accumulate"
    ]
    assert len(accum) == 1
    assert accum[0].params.radii == (0.5,)
    assert accum[0].params.radius_indices == (0,)
    assert accum[0].params.heights == (0.5, 1.5)
    assert _output_bytes(accum[0]) == 704
    reducers = [tmpl for tmpl in templates if tmpl.kernel == "uniform_slice_reduce"]
    assert reducers
    assert all(_output_bytes(tmpl) == 704 for tmpl in reducers)


def test_cylindrical_flux_surface_integral_lowering_accepts_radius_array() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (1, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    flux = pipe.cylindrical_flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=np.array([0.5, 1.5]),
        height=0.5,
        out="flux",
    )
    plan = pipe.plan()

    assert flux.radii == (0.5, 1.5)
    assert flux.heights == (0.5,)
    accum = [
        tmpl
        for stage in plan.stages
        for tmpl in stage.templates
        if tmpl.kernel == "cylindrical_flux_surface_integral_accumulate"
    ]
    assert len(accum) == 1
    assert accum[0].params.radii == (0.5, 1.5)
    assert accum[0].params.radius_indices == (0, 1)
    assert _output_bytes(accum[0]) == 704


def test_cylindrical_flux_groups_blocks_by_height_subset() -> None:
    from analysis.fb.Plan import Plan as PackedPlan
    from analysis.plan_codec import encode_plan

    rt = _FakeRuntime()
    runmeta = _RunMeta([
        _Step(0, [_Level(
            geom=_Geom(dx=(1.0, 1.0, 1.0), x0=(0.0, -0.5, 0.0), index_origin=(0, 0, 0)),
            boxes=[_Box((0, 0, z), (0, 0, z)) for z in (0, 2, -1, -3, 5)],
        )]),
    ])
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))
    pipe.cylindrical_flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        height=[0.5, 2.5],
        out="flux",
        reduce_fan_in=4,
    )

    plan = pipe.plan()
    accumulate, reduce, finalize = plan.topo_stages()
    assert [tmpl.domain.blocks for tmpl in accumulate.templates] == [[0, 2], [1, 3]]
    assert [tmpl.params.height_indices for tmpl in accumulate.templates] == [(0, 1), (1,)]
    assert [tmpl.params.heights for tmpl in accumulate.templates] == [(0.5, 2.5), (2.5,)]
    assert reduce.templates[0].graph_reduce.input_blocks == (0, 1, 2, 3)

    packed_bytes = encode_plan(plan)
    assert packed_bytes[4:8] == b"KPL2"
    packed = PackedPlan.GetRootAs(packed_bytes)
    grouped = packed.Stages(0).Templates(0)
    assert [grouped.Domain().Blocks(i) for i in range(grouped.Domain().BlocksLength())] == [0, 2]
    assert all(grouped.Inputs(i).Domain() is None for i in range(grouped.InputsLength()))
    assert finalize.templates[0].inputs[0].domain is not None
    assert packed.Stages(2).Templates(0).Inputs(0).Domain() is not None


def test_cylindrical_flux_surface_integral_rejects_two_dimensional_scan() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (1, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="cannot both contain multiple"):
        pipe.cylindrical_flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=[0.5, 1.5],
            height=[0.5, 1.5],
        )


def test_flux_surface_integral_rejects_temperature_bins_without_temperature_field() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="temperature must be provided"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=0.5,
            temperature_bins=[1.0, 10.0],
        )


def test_flux_surface_integral_lowering_uses_per_block_radius_subsets() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[
                            _Box((0, 0, 0), (0, 0, 0)),
                            _Box((3, 0, 0), (3, 0, 0)),
                        ],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=[0.5, 3.5],
        out="flux",
    )
    plan = pipe.plan()

    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum = [tmpl for tmpl in templates if tmpl.kernel == "flux_surface_integral_accumulate"]
    assert len(accum) == 2
    by_block = {tmpl.domain.blocks[0]: tmpl for tmpl in accum}
    assert by_block[0].params.radii == (0.5,)
    assert by_block[0].params.radius_indices == (0,)
    assert by_block[1].params.radii == (3.5,)
    assert by_block[1].params.radius_indices == (1,)
    assert all(tmpl.params.num_radii == 2 for tmpl in accum)
    assert all(_output_bytes(tmpl) == 128 for tmpl in accum)


def test_flux_surface_integral_lowering_batches_matching_radius_indices() -> None:
    rt = _FakeRuntime()
    near = [_Box((0, y, 0), (0, y, 0)) for y in range(65)]
    far = [_Box((3, y, 0), (3, y, 0)) for y in range(2)]
    missed = _Box((8, 0, 0), (8, 0, 0))
    geom = _Geom(dx=(1.0, 0.01, 1.0), x0=(0.0, 0.0, 0.0), index_origin=(0, 0, 0))
    level = _Level(geom=geom, boxes=[near[0], far[0], *near[1:], far[1], missed])
    runmeta = _RunMeta(steps=[_Step(step=0, levels=[level])])
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    pipe.flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=[3.5, 0.75, 0.9],
    )
    plan = pipe.plan()
    stage = next(stage for stage in plan.stages if stage.name == "flux_surface_integral")
    assert [(tmpl.params.radius_indices, tmpl.domain.blocks) for tmpl in stage.templates] == [
        ((1, 2), [0, *range(2, 65)]),
        ((1, 2), [65]),
        ((0,), [1, 66]),
    ]
    assert [tmpl.params.radii for tmpl in stage.templates] == [(0.75, 0.9), (0.75, 0.9), (3.5,)]
    assert all(tmpl.params.num_radii == 3 for tmpl in stage.templates)

    first_reduce = next(
        tmpl for child in plan.stages if stage in child.after
        for tmpl in child.templates if tmpl.kernel == "uniform_slice_reduce"
    )
    # Grouping must not change the reduction order or include the missed block.
    assert first_reduce.graph_reduce.input_blocks == tuple(range(67))


def test_flux_surface_integral_lowering_normalizes_single_nonzero_block() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[
                            _Box((2, 0, 0), (2, 0, 0)),
                            _Box((0, 0, 0), (0, 0, 0)),
                        ],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        out="flux",
    )
    plan = pipe.plan()

    templates = [tmpl for stage in plan.stages for tmpl in stage.templates]
    accum = [tmpl for tmpl in templates if tmpl.kernel == "flux_surface_integral_accumulate"]
    assert len(accum) == 1
    assert accum[0].domain.blocks == [1]

    reductions = [
        tmpl
        for tmpl in templates
        if tmpl.kernel == "uniform_slice_reduce"
        and tmpl.name == "flux_surface_integral_reduce_single"
    ]
    assert len(reductions) == 1
    assert reductions[0].graph_reduce.input_blocks == (1,)
    assert reductions[0].graph_reduce.output_blocks == (0,)
    assert reductions[0].graph_reduce.group_offsets == (0, 1)


def test_flux_surface_integral_rejects_invalid_radius() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, 0.0, 0.0),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="radius"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=0.0,
        )


def test_flux_surface_integral_rejects_invalid_radius_array_value() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, 0.0, 0.0),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="radius"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=[0.5, 0.0],
        )


def test_flux_surface_integral_rejects_radius_with_no_intersecting_blocks() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, 0.0, 0.0),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="does not intersect any mesh block"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=10.0,
        )


def test_flux_surface_integral_rejects_radius_array_with_missing_intersection() -> None:
    rt = _FakeRuntime()
    runmeta = _RunMeta(
        steps=[
            _Step(
                step=0,
                levels=[
                    _Level(
                        geom=_Geom(
                            dx=(1.0, 1.0, 1.0),
                            x0=(0.0, -0.5, -0.5),
                            index_origin=(0, 0, 0),
                        ),
                        boxes=[_Box((0, 0, 0), (0, 0, 0))],
                    )
                ],
            )
        ]
    )
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=_FakeDataset(rt))

    with pytest.raises(ValueError, match="do not intersect any mesh block"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=[0.5, 10.0],
        )


def test_flux_surface_integral_runtime_one_cell_mhd_energy_term() -> None:
    rt = Runtime()
    step = 4
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-one-cell", runmeta=runmeta, step=step, level=0, runtime=rt)
    for name, fid in {
        "rho": 1,
        "momx": 2,
        "momy": 3,
        "momz": 4,
        "energy": 5,
        "scalar": 6,
        "bx": 7,
        "by": 8,
        "bz": 9,
    }.items():
        ds.register_field(name, fid)

    # Cell edges are x=[0,1], y=[-0.5,0.5], z=[-0.5,0.5].
    # At R=0.5 the Quokka tangent-plane section area is exactly 1.
    for fid, values in _one_cell_state(rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0).items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        pipe.field(1),
        momentum=(pipe.field(2), pipe.field(3), pipe.field(4)),
        energy=pipe.field(5),
        passive_scalar=pipe.field(6),
        magnetic_field=(pipe.field(7), pipe.field(8), pipe.field(9)),
        radius=0.5,
        out="flux",
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    assert np.allclose(raw, np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 87.0, 90.0, 15.0]]))


def test_cylindrical_flux_surface_integral_runtime_outputs_endcaps_and_walls() -> None:
    rt = Runtime()
    step = 19
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset(
        "memory://cylflux-endcaps-walls",
        runmeta=runmeta,
        step=step,
        level=0,
        runtime=rt,
    )
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    state = _one_cell_state(rho=2.0, momx=0.0, energy=21.5, scalar=5.0, bz=0.0)
    state[4] = np.array([[[4.0]]], dtype=np.float64)
    for fid, values in state.items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        height=0.25,
        out="flux",
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 2, 11),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    expected = np.zeros((2, 2, 11), dtype=np.float64)
    expected[0, 0, :4] = np.array([-4.0, -(199.0 / 3.0), -(199.0 / 3.0), -10.0])
    expected[1, 0, :4] = np.array([4.0, 199.0 / 3.0, 199.0 / 3.0, 10.0])
    expected[0, 0, 8:] = [-8.0, -175.0 / 3.0, 0.0]
    expected[1, 0, 8:] = [8.0, 175.0 / 3.0, 0.0]
    expected *= np.pi / 8.0  # cap footprint is a half disk of radius 0.5
    assert np.allclose(raw, expected)


@pytest.mark.parametrize(
    "electron_abundance,neutral_fraction",
    [(-0.1, 1.), (0.25, 0.75), (1.1, 0.), (None, 0.)],
)
@pytest.mark.parametrize("temperature_bins", [None, (0., 5e3, 2e4), (0., 5e3)])
def test_cylindrical_net_hi_flux_by_height(electron_abundance, neutral_fraction, temperature_bins) -> None:
    from analysis.hydrogen_eos import GAMMA, K_B_CGS, M_U_G, X_H, Y_HE

    rt = Runtime()
    level = LevelMeta(
        geom=LevelGeom(dx=(1., 1., 1.), x0=(0., -0.5, 0.), ref_ratio=1),
        boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
    )
    runmeta = _runmeta_with_step_index(0, [level])
    ds = open_dataset("memory://cylflux-hi", runmeta=runmeta, runtime=rt)
    rho, temperature = 2e-24, 1e4
    mu_inv = (1 + (electron_abundance or 0.)) * X_H + Y_HE / 4
    eint = rho * K_B_CGS * temperature * mu_inv / ((GAMMA - 1) * M_U_G)
    momz = -4e-18 if electron_abundance == -0.1 else 4e-18
    bx, by, bz = 1e-6, 2e-6, 3e-6
    energy = eint + 0.5 * (momz**2 / rho + bx**2 + by**2 + bz**2)
    state = _one_cell_state(rho=rho, momx=0., energy=energy, scalar=rho, bz=bz)
    for field, value in ((4, momz), (7, bx), (8, by), (10, temperature)):
        state[field] = np.full((1, 1, 1), value)
    state[11] = np.full((1, 1, 1), eint if electron_abundance is not None else np.nan)
    for fid, values in state.items():
        ds.register_field(f"f{fid}", fid)
        _set_block_double(ds, step=0, level=0, field=fid, block=0, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    geometry = dict(momentum=(2, 3, 4), energy=5, passive_scalar=6,
                    magnetic_field=(7, 8, 9), radius=0.5, height=(0.25, 0.5),
                    temperature=10, temperature_bins=temperature_bins)
    with pytest.raises(ValueError, match="requires temperature and volumetric internal_energy"):
        pipe.cylindrical_flux_surface_integral(1, **geometry, hi_mass_flux=True)
    with pytest.raises(ValueError, match="requires a fixed radius"):
        pipe.cylindrical_flux_surface_integral(
            1, **(geometry | {"radius": (0.4, 0.5), "height": 0.25}),
            hi_mass_flux=True, internal_energy=11,
        )
    plain = pipe.cylindrical_flux_surface_integral(1, **geometry).compute()
    assert plain.hi_mass_flux_g_s is None
    handle = pipe.cylindrical_flux_surface_integral(
        1, **geometry, hi_mass_flux=True, internal_energy=11,
    )
    with_hi = handle.compute()
    assert with_hi.heights == (0.25, 0.5)
    np.testing.assert_array_equal(with_hi.values, plain.values)
    # Both cylinders have only an upper cap in the mesh, a half disk of radius 0.5.
    expected = X_H * neutral_fraction * momz * np.pi / 8
    np.testing.assert_allclose(with_hi.hi_mass_flux_g_s, [expected, expected], rtol=1e-13, atol=0.)
    if temperature_bins is not None and temperature > temperature_bins[-1]:
        np.testing.assert_array_equal(with_hi.values, 0.)

    packed = rt.get_task_chunk_array(step=0, level=0, field=handle.field, block=0, dataset=ds)
    assert packed.shape == (2, plain.values.size // 2 + 1)


def test_cylindrical_flux_surface_integral_runtime_radius_array_matches_scalars() -> None:
    rt = Runtime()
    step = 20
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset(
        "memory://cylflux-radius-array",
        runmeta=runmeta,
        step=step,
        level=0,
        runtime=rt,
    )
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    for fid, values in _one_cell_state(
        rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0
    ).items():
        _set_block_double(
            ds, step=step, level=0, field=fid, block=0, values=values
        )

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    common = dict(
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        height=0.25,
    )
    vectorized = pipe.cylindrical_flux_surface_integral(
        1, radius=[0.25, 0.5], out="vectorized", **common
    )
    scalar_small = pipe.cylindrical_flux_surface_integral(
        1, radius=0.25, out="scalar_small", **common
    )
    scalar_large = pipe.cylindrical_flux_surface_integral(
        1, radius=0.5, out="scalar_large", **common
    )
    pipe.run()

    vectorized_values = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=vectorized.field,
        block=0,
        dtype=np.float64,
        dataset=ds,
    ).reshape(2, 2, 2, 11)
    for radius_idx, scalar in enumerate((scalar_small, scalar_large)):
        scalar_values = rt.get_task_chunk_array(
            step=step,
            level=0,
            field=scalar.field,
            block=0,
            dtype=np.float64,
            dataset=ds,
        ).reshape(2, 2, 11)
        np.testing.assert_allclose(vectorized_values[radius_idx], scalar_values)


def test_flux_surface_integral_runtime_radius_array() -> None:
    rt = Runtime()
    step = 8
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-radius-array", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    for fid, values in _one_cell_state(rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0).items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=[0.25, 0.5, 0.75],
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(3, 2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    expected = np.tile(
        np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 87.0, 90.0, 15.0]]),
        (3, 1, 1),
    )
    assert np.allclose(raw, expected)


def test_cylindrical_flux_surface_integral_runtime_one_cell_mhd_energy_term() -> None:
    rt = Runtime()
    step = 18
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://cylflux-one-cell", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    for fid, values in _one_cell_state(rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0).items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        height=0.5,
        out="flux",
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 2, 11),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    expected = np.zeros((2, 2, 11), dtype=np.float64)
    expected[1, 1, :4] = np.array([6.0, 87.0, 90.0, 15.0])
    expected[1, 1, 8:] = [27.0, 60.0, 3.0]
    assert np.allclose(raw, expected)


def test_flux_surface_integral_runtime_sparse_radius_slots() -> None:
    def run_flux(radii: list[float], *, uri_suffix: str) -> np.ndarray:
        rt = Runtime()
        step = 9
        levels = [
            LevelMeta(
                geom=LevelGeom(
                    dx=(1.0, 1.0, 1.0),
                    x0=(0.0, -0.5, -0.5),
                    ref_ratio=1,
                ),
                boxes=[
                    BlockBox((0, 0, 0), (0, 0, 0)),
                    BlockBox((3, 0, 0), (3, 0, 0)),
                ],
            )
        ]
        runmeta = _runmeta_with_step_index(step, levels)
        ds = open_dataset(
            f"memory://flux-sparse-radius-slots-{uri_suffix}",
            runmeta=runmeta,
            step=step,
            level=0,
            runtime=rt,
        )
        for fid in range(1, 10):
            ds.register_field(f"f{fid}", fid)

        state = _one_cell_state(rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0)
        for block in (0, 1):
            for fid, values in state.items():
                _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)

        pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
        flux = pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=radii,
        )
        pipe.run()
        return rt.get_task_chunk_array(
            step=step,
            level=0,
            field=flux.field,
                dtype=np.float64,
            dataset=ds,
            block=0,
        )

    combined = run_flux([0.5, 3.5], uri_suffix="combined")
    first = run_flux([0.5], uri_suffix="first")
    second = run_flux([3.5], uri_suffix="second")

    assert np.allclose(combined[0], first)
    assert np.allclose(combined[1], second)


def test_flux_surface_integral_runtime_single_nonzero_block() -> None:
    rt = Runtime()
    step = 7
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((2, 0, 0), (2, 0, 0)),
                BlockBox((0, 0, 0), (0, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset(
        "memory://flux-single-nonzero-block",
        runmeta=runmeta,
        step=step,
        level=0,
        runtime=rt,
    )
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    for fid, values in _one_cell_state(rho=2.0, momx=6.0, energy=21.5, scalar=5.0, bz=1.0).items():
        _set_block_double(ds, step=step, level=0, field=fid, block=1, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    assert np.allclose(raw, np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 87.0, 90.0, 15.0]]))


def test_flux_surface_integral_runtime_multiblock_reduction() -> None:
    rt = Runtime()
    step = 5
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(-1.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((0, 0, 0), (0, 0, 0)),
                BlockBox((1, 0, 0), (1, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-two-block", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    left = _one_cell_state(rho=2.0, momx=-6.0, energy=21.0, scalar=5.0, bz=0.0)
    right = _one_cell_state(rho=2.0, momx=6.0, energy=21.0, scalar=5.0, bz=0.0)
    for fid, values in left.items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)
    for fid, values in right.items():
        _set_block_double(ds, step=step, level=0, field=fid, block=1, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        reduce_fan_in=2,
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    assert np.allclose(raw, np.array([[0.0, 0.0, 0.0, 0.0], [12.0, 174.0, 174.0, 30.0]]))


def test_flux_surface_integral_runtime_outputs_negative_and_positive_bins() -> None:
    rt = Runtime()
    step = 10
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(-1.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((0, 0, 0), (0, 0, 0)),
                BlockBox((1, 0, 0), (1, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-sign-bins", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    state = _one_cell_state(rho=2.0, momx=6.0, energy=21.0, scalar=5.0, bz=0.0)
    for block in (0, 1):
        for fid, values in state.items():
            _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        reduce_fan_in=2,
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )

    assert np.allclose(raw, np.array([[-6.0, -87.0, -87.0, -15.0], [6.0, 87.0, 87.0, 15.0]]))
    assert np.allclose(raw.sum(axis=0), np.zeros(4))


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("executor_mode", ["eager", "streaming"])
def test_flux_surface_integral_runtime_outputs_temperature_bins(bulk, executor_mode, monkeypatch) -> None:
    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", executor_mode)
    rt = Runtime()
    step = 10
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(-1.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((0, 0, 0), (0, 0, 0)),
                BlockBox((1, 0, 0), (1, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-temperature-bins", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 11):
        ds.register_field(f"f{fid}", fid)

    state = _one_cell_state(rho=2.0, momx=6.0, energy=21.0, scalar=5.0, bz=0.0)
    for block in (0, 1):
        for fid, values in state.items():
            _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)
    _set_block_double(
        ds,
        step=step,
        level=0,
        field=10,
        block=0,
        values=np.array([[[5.0]]], dtype=np.float64),
    )
    _set_block_double(
        ds,
        step=step,
        level=0,
        field=10,
        block=1,
        values=np.array([[[15.0]]], dtype=np.float64),
    )

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        temperature=10,
        bulk_profiles=bulk,
        temperature_bins=[0.0, 10.0, 20.0],
        reduce_fan_in=2,
    )
    result = flux.compute()
    stage = next(stage for stage in pipe.plan().stages if stage.name == "flux_surface_integral")
    (grouped,) = stage.templates
    assert grouped.domain.blocks == [0, 1]
    # Recreate the previous one-template-per-block plan without changing the
    # reduction tree, then check both the signed fluxes and normalized profiles.
    stage.templates = [
        replace(grouped, name=f"unbatched_{block}", domain=replace(grouped.domain, blocks=[block]))
        for block in grouped.domain.blocks
    ]
    unbatched = flux.compute()
    np.testing.assert_array_equal(result.values, unbatched.values)
    assert result.bulk_profiles == unbatched.bulk_profiles

    values = result.values
    assert values.shape == (2, 2, 4)
    assert values.dtype == np.float64
    assert len(result.components) == 8
    assert result.components == flux.components
    assert not hasattr(flux, "fluxes")

    if bulk:
        assert result.bulk_profiles is not None
        (means,) = result.bulk_profiles
        cool, hot = means["all"]["by_temperature"]
        assert cool["radial_velocity_density_weighted_kms"] == pytest.approx(-3e-5)
        assert hot["radial_velocity_density_weighted_kms"] == pytest.approx(3e-5)
        assert means["all"]["temperature_density_weighted_K"] == 10
        assert means["all"]["temperature_area_weighted_K"] == 10
        assert means["all"]["radial_velocity_density_weighted_kms"] == 0
        assert means["all"]["radial_velocity_area_weighted_kms"] == 0
        assert means["outward"]["density_area_g_cm3"] == 2
        assert means["outward"]["radial_velocity_density_weighted_kms"] == pytest.approx(3e-5)
        assert means["outward"]["radial_velocity_area_weighted_kms"] == pytest.approx(3e-5)
        assert means["outward"]["temperature_density_weighted_K"] == 15
        assert means["outward"]["temperature_area_weighted_K"] == 15
        assert means["outward"]["by_temperature"][0]["density_area_g_cm3"] is None
        assert means["outward"]["by_temperature"][0]["radial_velocity_area_weighted_kms"] is None
        assert means["outward"]["by_temperature"][0]["temperature_area_weighted_K"] is None
    else:
        assert result.bulk_profiles is None
    assert np.allclose(values[0, 0], np.array([-6.0, -87.0, -87.0, -15.0]))
    assert np.allclose(values[0, 1], np.zeros(4))
    assert np.allclose(values[1, 0], np.zeros(4))
    assert np.allclose(values[1, 1], np.array([6.0, 87.0, 87.0, 15.0]))
    assert np.allclose(values.sum(axis=(0, 1)), np.zeros(4))


def test_flux_surface_bulk_profiles_distinguishes_density_and_area_weights() -> None:
    rt = Runtime()
    step = 11
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(-1.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((0, 0, 0), (0, 0, 0)),
                BlockBox((1, 0, 0), (1, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-bulk-weights", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 11):
        ds.register_field(f"f{fid}", fid)

    # Block 0 at x=-0.5 has rhat=(-1,0,0), so momx=-2 gives vr=+2 (outward).
    state_0 = _one_cell_state(rho=1.0, momx=-2.0, energy=10.0, scalar=1.0, bz=0.0)
    # Block 1 at x=+0.5 has rhat=(+1,0,0), so momx=+18 gives vr=+6 (outward).
    state_1 = _one_cell_state(rho=3.0, momx=18.0, energy=80.0, scalar=2.0, bz=0.0)
    for block, state, temp in ((0, state_0, 5.0), (1, state_1, 15.0)):
        for fid, values in state.items():
            _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)
        _set_block_double(
            ds,
            step=step,
            level=0,
            field=10,
            block=block,
            values=np.array([[[temp]]], dtype=np.float64),
        )

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    with pytest.raises(ValueError, match="bulk_profiles requires temperature and temperature_bins"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=0.5,
            temperature=10,
            bulk_profiles=True,
        )
    with pytest.raises(ValueError, match="bulk_profiles requires temperature and temperature_bins"):
        pipe.flux_surface_integral(
            1,
            momentum=(2, 3, 4),
            energy=5,
            passive_scalar=6,
            magnetic_field=(7, 8, 9),
            radius=0.5,
            temperature_bins=[0.0, 10.0, 20.0],
            bulk_profiles=True,
        )

    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=[0.4, 0.5],
        temperature=10,
        temperature_bins=[0.0, 10.0, 20.0],
        bulk_profiles=True,
        reduce_fan_in=2,
    )
    result = flux.compute()
    assert result.values.shape == (2, 2, 2, 4)
    assert result.bulk_profiles is not None
    assert len(result.bulk_profiles) == len(result.radii)
    means = result.bulk_profiles[1]
    for group in ("all", "outward"):
        assert means[group]["area_cm2"] == pytest.approx(2.0)
        assert means[group]["density_area_g_cm3"] == pytest.approx(2.0)
        # Density-weighted: (1*2 + 3*6)/(1+3) = 5.0 cm/s; (1*5 + 3*15)/(1+3) = 12.5 K.
        assert means[group]["radial_velocity_density_weighted_kms"] == pytest.approx(5.0e-5)
        assert means[group]["temperature_density_weighted_K"] == pytest.approx(12.5)
        # Area-weighted (thin-shell volume-weighted): (2 + 6)/2 = 4.0 cm/s; (5 + 15)/2 = 10.0 K.
        assert means[group]["radial_velocity_area_weighted_kms"] == pytest.approx(4.0e-5)
        assert means[group]["temperature_area_weighted_K"] == pytest.approx(10.0)


def test_flux_surface_bulk_profiles_excludes_zero_vr_from_outward() -> None:
    rt = Runtime()
    step = 12
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(-1.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[
                BlockBox((0, 0, 0), (0, 0, 0)),
                BlockBox((1, 0, 0), (1, 0, 0)),
            ],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-bulk-zero-vr", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 11):
        ds.register_field(f"f{fid}", fid)

    state_0 = _one_cell_state(rho=1.0, momx=0.0, energy=10.0, scalar=1.0, bz=0.0)
    state_1 = _one_cell_state(rho=3.0, momx=12.0, energy=50.0, scalar=2.0, bz=0.0)
    for block, state, temp in ((0, state_0, 5.0), (1, state_1, 15.0)):
        for fid, values in state.items():
            _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)
        _set_block_double(
            ds,
            step=step,
            level=0,
            field=10,
            block=block,
            values=np.array([[[temp]]], dtype=np.float64),
        )

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        temperature=10,
        temperature_bins=[0.0, 10.0, 20.0],
        bulk_profiles=True,
        reduce_fan_in=2,
    )
    result = flux.compute()
    assert result.bulk_profiles is not None
    (means,) = result.bulk_profiles
    assert means["all"]["area_cm2"] == pytest.approx(2.0)
    assert means["all"]["radial_velocity_area_weighted_kms"] == pytest.approx(2.0e-5)
    assert means["all"]["temperature_area_weighted_K"] == pytest.approx(10.0)
    assert means["outward"]["area_cm2"] == pytest.approx(1.0)
    assert means["outward"]["radial_velocity_area_weighted_kms"] == pytest.approx(4.0e-5)
    assert means["outward"]["temperature_area_weighted_K"] == pytest.approx(15.0)
    assert means["outward"]["by_temperature"][0]["area_cm2"] == 0.0
    assert means["outward"]["by_temperature"][0]["radial_velocity_area_weighted_kms"] is None


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
@pytest.mark.parametrize("side", [-1, 1], ids=["negative", "positive"])
@pytest.mark.parametrize("bulk", [False, True])
def test_spherical_grid_face_has_single_owner(axis: int, side: int, bulk: bool) -> None:
    """Only the interior cell supplies flux and moments on a shared face."""
    rt = Runtime()
    origin = [-0.5, -0.5, -0.5]
    origin[axis] = 0.0 if side > 0 else -2.0
    neighbor = [0, 0, 0]
    neighbor[axis] = 1
    level = LevelMeta(
        geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=tuple(origin), ref_ratio=1),
        boxes=[
            BlockBox((0, 0, 0), (0, 0, 0)),
            BlockBox(tuple(neighbor), tuple(neighbor)),
        ],
    )
    meta = _runmeta_with_step_index(0, [level])
    ds = open_dataset(
        "memory://sphere-face-owner", runmeta=meta, runtime=rt, step=0, level=0
    )
    for fid in range(1, 11):
        ds.register_field(f"f{fid}", fid)

    # Cool inflow inside the sphere, hot outflow outside it.
    interior = 0 if side > 0 else 1
    for block, rho, vr, temp in [
        (interior, 1.0, -1.0, 5.0),
        (1 - interior, 3.0, 1.0, 15.0),
    ]:
        state = _one_cell_state(rho=rho, momx=0.0, energy=10.0, scalar=1.0, bz=0.0)
        state[2 + axis].fill(side * rho * vr)
        state[10] = np.array([[[temp]]])
        for fid, values in state.items():
            _set_block_double(ds, step=0, level=0, field=fid, block=block, values=values)

    pipe = Pipeline(runtime=rt, runmeta=meta, dataset=ds)
    result = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        # The old per-cell tolerances (5e-12 and 7e-12) left a gap at 6e-12.
        radius=[1.0 - 1e-6, 1.0, 1.0 + 1e-13, 1.0 + 6e-12, 1.0 + 1e-6],
        temperature=10,
        temperature_bins=[0.0, 20.0],
        bulk_profiles=bulk,
    ).compute()

    # The unit patch changes owner only beyond the clipping tolerance.
    assert result.values.shape == (5, 2, 4)
    np.testing.assert_allclose(result.values[:, :, 0], [[-1.0, 0.0]] * 3 + [[0.0, 3.0]] * 2)
    if not bulk:
        assert result.bulk_profiles is None
        return
    assert result.bulk_profiles is not None
    inside, on_face, near_face, just_outside, exterior = result.bulk_profiles
    assert inside == on_face == near_face
    assert just_outside == exterior
    for profile in result.bulk_profiles:
        assert profile["all"]["area_cm2"] == pytest.approx(1.0)
    assert on_face["outward"]["area_cm2"] == 0.0
    assert on_face["all"]["density_area_g_cm3"] == pytest.approx(1.0)
    assert on_face["all"]["temperature_area_weighted_K"] == pytest.approx(5.0)
    assert exterior["outward"]["area_cm2"] == pytest.approx(1.0)
    assert exterior["all"]["density_area_g_cm3"] == pytest.approx(3.0)
    assert exterior["all"]["temperature_area_weighted_K"] == pytest.approx(15.0)


def test_flux_surface_integral_runtime_amr_covered_cells_are_excluded() -> None:
    rt = Runtime()
    step = 6
    levels = [
        LevelMeta(
            geom=LevelGeom(
                dx=(1.0, 1.0, 1.0),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=2,
            ),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
        ),
        LevelMeta(
            geom=LevelGeom(
                dx=(0.5, 0.5, 0.5),
                x0=(0.0, -0.5, -0.5),
                ref_ratio=1,
            ),
            boxes=[BlockBox((0, 0, 0), (1, 1, 1))],
        ),
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-amr-mask", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)

    coarse = _one_cell_state(rho=2.0, momx=6.0, energy=21.0, scalar=5.0, bz=0.0)
    for fid, values in coarse.items():
        _set_block_double(ds, step=step, level=0, field=fid, block=0, values=values)

    fine_zero = np.zeros((2, 2, 2), dtype=np.float64)
    for fid in range(1, 10):
        _set_block_double(ds, step=step, level=1, field=fid, block=0, values=fine_zero)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
    )
    pipe.run()

    raw = rt.get_task_chunk_array(
        step=step,
        level=0,
        field=flux.field,
        shape=(2, 4),
        dtype=np.float64,
        dataset=ds,
        block=0,
    )
    assert np.allclose(raw, np.zeros((2, 4)))


@pytest.mark.parametrize("momx,momy", [(6.0, 4.0), (-6.0, 4.0), (6.0, -4.0), (0.0, 4.0)])
def test_cylindrical_angular_momentum_uses_surface_lever_arm_and_flux_sign(
    momx: float, momy: float,
) -> None:
    rt = Runtime()
    levels = [LevelMeta(
        geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(0.0, -0.5, -0.5), ref_ratio=1),
        boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
    )]
    runmeta = _runmeta_with_step_index(0, levels)
    ds = open_dataset("memory://cyl-angular-cell", runmeta=runmeta,
                      step=0, level=0, runtime=rt)
    state = _one_cell_state(rho=2.0, momx=momx, energy=100.0, scalar=1.0, bz=5.0)
    state[3][...] = momy
    state[7][...] = 2.0
    state[8][...] = 3.0
    state[10] = np.full((1, 1, 1), 15.0)
    for fid, values in state.items():
        ds.register_field(f"f{fid}", fid)
        _set_block_double(ds, step=0, level=0, field=fid, block=0, values=values)
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=0.75, height=[0.25, 0.4],
        temperature=10, temperature_bins=[0.0, 10.0, 20.0],
    )
    pipe.run()
    result = rt.get_task_chunk_array(
        step=0, level=0, field=flux.field, block=0, dtype=np.float64, dataset=ds,
    ).reshape(2, 2, 2, 2, 11)
    assert np.all(result[:, :, 0] == 0.0)
    for height_idx, height in enumerate((0.25, 0.4)):
        area = 2.0 * height  # tangent-plane wall strip in this unit-width cell
        advective = 0.75 * momy * momx / 2.0 * area
        maxwell = -0.75 * 3.0 * 2.0 * area
        expected = np.zeros((2, 2))
        expected[0 if advective < 0.0 else 1, 0] = advective
        expected[0, 1] = maxwell
        np.testing.assert_allclose(result[height_idx, :, 1, 1, 4:6], expected)
        # The wall carries Poynting flux even in the case with zero normal gas velocity.
        b2 = 2.0**2 + 3.0**2 + 5.0**2
        poynting = (b2 * momx / 2.0 - (2.0 * momx + 3.0 * momy)) * area
        np.testing.assert_allclose(
            result[height_idx, :, 1, 1, 10], [min(poynting, 0.0), max(poynting, 0.0)]
        )
        np.testing.assert_allclose(result[height_idx, :, 1, 0, 8:10], 0.0)
        # Integral x dA over x>=0, |y|<0.5 in the radius-0.75 disk.
        cap_moment_x = 23.0 / 96.0
        np.testing.assert_allclose(result[height_idx, :, 1, 0, 6], 0.0)
        np.testing.assert_allclose(
            result[height_idx, :, 1, 0, 7],
            [-15.0 * cap_moment_x, 15.0 * cap_moment_x],
        )
        np.testing.assert_allclose(result[height_idx, :, 1, 1, 6:8], 0.0)
        # Radial transport excludes both caps, even with nonzero Bz.
        np.testing.assert_allclose(result[height_idx, :, 1, 0, 4], 0.0)
        np.testing.assert_allclose(result[height_idx, :, 1, 0, 5], 0.0)


def _cylindrical_analytic_profile(
    n: int, *, refined: bool = False, poison_covered: bool = False,
    radial_velocity: float = 0.3, magnetic: bool = True,
) -> np.ndarray:
    """Sample constant cylindrical components on a Cartesian AMR hierarchy."""
    rt = Runtime()
    dx = 3.0 / n
    levels = [LevelMeta(
        geom=LevelGeom(dx=(dx, dx, 0.375), x0=(-1.5, -1.5, -0.75),
                       ref_ratio=2 if refined else 1),
        boxes=[BlockBox((0, 0, 0), (n // 2 - 1, n - 1, 3)),
               BlockBox((n // 2, 0, 0), (n - 1, n - 1, 3))],
    )]
    if refined:
        levels.append(LevelMeta(
            geom=LevelGeom(dx=(dx / 2, dx / 2, 0.1875),
                           x0=(-1.5, -1.5, -0.75), ref_ratio=1),
            boxes=[BlockBox((n, 0, 0), (2 * n - 1, 2 * n - 1, 7))],
        ))
    runmeta = _runmeta_with_step_index(0, levels)
    ds = open_dataset("memory://cyl-angular-profile", runmeta=runmeta,
                      step=0, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    for lev, meta in enumerate(levels):
        for block, box in enumerate(meta.boxes):
            axes = [meta.geom.x0[a] +
                    (np.arange(box.lo[a], box.hi[a] + 1) + 0.5) * meta.geom.dx[a]
                    for a in range(3)]
            x, y, z = np.meshgrid(*axes, indexing="ij")
            radius = np.hypot(x, y)
            nx, ny = x / radius, y / radius
            rho = np.full_like(x, 2.0)
            if poison_covered and lev == 0:
                rho[x > 0] *= 100.0
            vx = radial_velocity * nx - 1.7 * ny
            vy = radial_velocity * ny + 1.7 * nx
            bx = (0.4 * nx - 0.6 * ny) if magnetic else np.zeros_like(x)
            by = (0.4 * ny + 0.6 * nx) if magnetic else np.zeros_like(x)
            state = [rho, rho * vx, rho * vy, np.zeros_like(z),
                     10.0 + 0.5 * rho * (vx**2 + vy**2) + 0.5 * (bx**2 + by**2),
                     np.ones_like(x), bx, by, np.zeros_like(z)]
            for fid, values in enumerate(state, 1):
                _set_block_double(ds, step=0, level=lev, field=fid, block=block, values=values)
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=0.8, height=0.37,
    )
    pipe.run()
    result = rt.get_task_chunk_array(
        step=0, level=0, field=flux.field, block=0, dtype=np.float64, dataset=ds,
    ).reshape(2, 2, 11)
    return result[:, 1].sum(axis=0)


def test_cylindrical_angular_momentum_surface_converges() -> None:
    expected = 4.0 * np.pi * 0.37 * 0.8**2 * np.array([2.0 * 0.3 * 1.7, -0.4 * 0.6])
    coarse = _cylindrical_analytic_profile(16)[4:6]
    fine = _cylindrical_analytic_profile(64)[4:6]
    np.testing.assert_allclose(fine, expected, rtol=0.01)
    assert np.linalg.norm(fine - expected) < np.linalg.norm(coarse - expected)


def test_cylindrical_angular_momentum_pure_rotation() -> None:
    values = _cylindrical_analytic_profile(24, radial_velocity=0.0, magnetic=False)
    np.testing.assert_allclose(values[[0, 4, 5]], 0.0, atol=1.0e-12)


def test_cylindrical_angular_momentum_masks_covered_coarse_cells() -> None:
    clean = _cylindrical_analytic_profile(32, refined=True)
    poisoned = _cylindrical_analytic_profile(32, refined=True, poison_covered=True)
    np.testing.assert_allclose(poisoned, clean, rtol=1.0e-12, atol=1.0e-12)
    expected = 4.0 * np.pi * 0.37 * 0.8**2 * np.array([2.0 * 0.3 * 1.7, -0.4 * 0.6])
    np.testing.assert_allclose(clean[4:6], expected, rtol=0.01)


@pytest.mark.parametrize(
    "x0,y0,dx,dy,radius,area,x_moment,y_moment",
    [
        (0.0, 0.0, 1.0, 1.0, 0.5, np.pi / 16.0, 1.0 / 24.0, 1.0 / 24.0),
        (-1.0, 0.0, 1.0, 1.0, 0.5, np.pi / 16.0, -1.0 / 24.0, 1.0 / 24.0),
        (0.0, -1.0, 1.0, 1.0, 0.5, np.pi / 16.0, 1.0 / 24.0, -1.0 / 24.0),
        (-1.0, -1.0, 2.0, 2.0, 0.5, np.pi / 4.0, 0.0, 0.0),
        # Entire block is inside the cylinder: only the endcaps intersect it.
        (0.1, 0.2, 0.2, 0.2, 1.0, 0.04, 0.008, 0.012),
    ],
)
def test_cylindrical_endcap_disk_area_and_lever_moments(
    x0, y0, dx, dy, radius, area, x_moment, y_moment,
) -> None:
    rt = Runtime()
    levels = [LevelMeta(
        geom=LevelGeom(dx=(dx, dy, 1.0), x0=(x0, y0, -0.5), ref_ratio=1),
        boxes=[BlockBox((0, 0, 0), (0, 0, 0))],
    )]
    runmeta = _runmeta_with_step_index(0, levels)
    ds = open_dataset("memory://cap-moments", runmeta=runmeta, runtime=rt, step=0, level=0)
    state = _one_cell_state(rho=2.0, momx=1.0, energy=100.0, scalar=1.0, bz=5.0)
    for fid, value in ((3, 3.0), (4, 4.0), (7, 1.0), (8, 2.0)):
        state[fid][...] = value
    for fid, values in state.items():
        ds.register_field(f"f{fid}", fid)
        _set_block_double(ds, step=0, level=0, field=fid, block=0, values=values)
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=radius, height=0.25,
    )
    pipe.run()
    result = rt.get_task_chunk_array(
        step=0, level=0, field=flux.field, block=0, dtype=np.float64, dataset=ds,
    ).reshape(2, 2, 11)
    np.testing.assert_allclose(result[:, 0, 0], [-4.0 * area, 4.0 * area], atol=1.e-14)
    advective = 2.0 * (3.0 * x_moment - y_moment)
    maxwell = -5.0 * (2.0 * x_moment - y_moment)
    np.testing.assert_allclose(result[:, 0, 6], [-abs(advective), abs(advective)], atol=1.e-14)
    np.testing.assert_allclose(result[:, 0, 7], [-abs(maxwell), abs(maxwell)], atol=1.e-14)


def _vertical_analytic_profile(
    n: int, *, refined: bool = False, poison_covered: bool = False,
    bipolar: bool = True, height: float = 0.375,
) -> np.ndarray:
    """Rigid rotation and a vertical flow on a tiled mesh with optional AMR."""
    rt = Runtime()
    dx = 3.0 / n
    tile = n // 8
    levels = [LevelMeta(
        geom=LevelGeom(dx=(dx, dx, 0.1875), x0=(-1.5, -1.5, -0.75),
                       ref_ratio=2 if refined else 1),
        boxes=[BlockBox((i, j, k), (i + tile - 1, j + tile - 1, k + 3))
               for i in range(0, n, tile) for j in range(0, n, tile) for k in (0, 4)],
    )]
    if refined:
        levels.append(LevelMeta(
            geom=LevelGeom(dx=(dx / 2, dx / 2, 0.09375),
                           x0=(-1.5, -1.5, -0.75), ref_ratio=1),
            boxes=[BlockBox((n, 0, 0), (2*n - 1, 2*n - 1, 15))],
        ))
    runmeta = _runmeta_with_step_index(0, levels)
    ds = open_dataset("memory://cap-profile", runmeta=runmeta, runtime=rt, step=0, level=0)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    for lev, meta in enumerate(levels):
        for block, box in enumerate(meta.boxes):
            axes = [meta.geom.x0[a] +
                    (np.arange(box.lo[a], box.hi[a] + 1) + 0.5) * meta.geom.dx[a]
                    for a in range(3)]
            x, y, z = np.meshgrid(*axes, indexing="ij")
            rho = np.full_like(x, 2.0)
            if poison_covered and lev == 0:
                rho[x > 0] *= 100.0
            sign = np.sign(z) if bipolar else np.ones_like(z)
            vx, vy, vz = -1.7*y, 1.7*x, 0.3*sign
            bx, by, bz = -0.6*y*sign, 0.6*x*sign, np.full_like(z, 0.4)
            state = [rho, rho*vx, rho*vy, rho*vz,
                     10.0 + 0.5*rho*(vx**2 + vy**2 + vz**2) + 0.5*(bx**2 + by**2 + bz**2),
                     np.ones_like(x), bx, by, bz]
            for fid, values in enumerate(state, 1):
                _set_block_double(ds, step=0, level=lev, field=fid, block=block, values=values)
    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.cylindrical_flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=0.8, height=height,
    )
    pipe.run()
    return rt.get_task_chunk_array(
        step=0, level=0, field=flux.field, block=0, dtype=np.float64, dataset=ds,
    ).reshape(2, 2, 11)


def test_cylindrical_vertical_flux_converges_and_counts_grid_aligned_caps_once() -> None:
    expected = np.pi * 0.8**4 * np.array([2.0 * 1.7 * 0.3, -0.6 * 0.4])
    coarse = _vertical_analytic_profile(16)[:, 0, 6:8].sum(axis=0)
    fine = _vertical_analytic_profile(64)
    net = fine[:, 0, 6:8].sum(axis=0)
    np.testing.assert_allclose(net, expected, rtol=0.005)
    assert np.linalg.norm(net - expected) < np.linalg.norm(coarse - expected)
    np.testing.assert_allclose(fine[:, 0, 0].sum(), 2.0 * np.pi * 0.8**2 * 2.0 * 0.3,
                               rtol=1.e-12)
    np.testing.assert_allclose(fine[:, 0, 4:6], 0.0, atol=1.e-14)
    np.testing.assert_allclose(fine[:, 1, 6:8], 0.0, atol=1.e-14)
    assert fine[1, 0, 6] > 0.0  # both caps export prograde angular momentum
    assert fine[0, 0, 7] < 0.0  # magnetic stress transports it in the opposite sense


@pytest.mark.parametrize("height", [0.375, 0.75, 0.37])
def test_cylindrical_vertical_flux_lower_normal_cancels_uniform_throughflow(height) -> None:
    result = _vertical_analytic_profile(32, bipolar=False, height=height)
    mass_flux = np.pi * 0.8**2 * 2.0 * 0.3
    np.testing.assert_allclose(result[:, 0, 0], [-mass_flux, mass_flux], rtol=1.e-12)
    assert result[0, 0, 6] < 0.0
    assert result[1, 0, 6] > 0.0
    np.testing.assert_allclose(result[:, 0, 6:8].sum(axis=0), 0.0, atol=1.e-12)


def test_cylindrical_vertical_flux_masks_partial_amr_coverage() -> None:
    clean = _vertical_analytic_profile(32, refined=True)
    poisoned = _vertical_analytic_profile(32, refined=True, poison_covered=True)
    np.testing.assert_allclose(poisoned, clean, rtol=1.e-12, atol=1.e-12)
    expected = np.pi * 0.8**4 * np.array([2.0 * 1.7 * 0.3, -0.6 * 0.4])
    np.testing.assert_allclose(clean[:, 0, 6:8].sum(axis=0), expected, rtol=0.01)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
@pytest.mark.parametrize("side", [-1, 1], ids=["negative", "positive"])
@pytest.mark.parametrize(
    "layout,offset",
    [(layout, offset) for layout in ("single", "split")
     for offset in (-1.e-6, 0.0, 1.e-13, 6.e-12, 1.e-6)] + [("amr", 0.0)],
)
def test_cylindrical_wall_grid_face_has_single_owner(axis, side, layout, offset):
    """A coincident tangent patch uses only the cylinder-interior cell."""
    rt = Runtime()
    origin = [-0.5, -0.5, -0.5]
    origin[axis] = 0.0 if side > 0 else -2.0
    hi = [0, 0, 0]
    hi[axis] = 1
    boxes = [BlockBox((0, 0, 0), tuple(hi))]
    if layout == "split":
        boxes = []
        for i in range(2):
            index = [0, 0, 0]
            index[axis] = i
            boxes.append(BlockBox(tuple(index), tuple(index)))
    levels = [LevelMeta(
        geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=tuple(origin),
                       ref_ratio=3 if layout == "amr" else 1),
        boxes=boxes,
    )]
    if layout == "amr":
        # Refine the exterior cell. Ratio three retains a fine row whose
        # center lies on the coordinate axis, reproducing the shared patch.
        lo, hi = [0, 0, 0], [2, 2, 2]
        lo[axis], hi[axis] = (3, 5) if side > 0 else (0, 2)
        levels.append(LevelMeta(
            geom=LevelGeom(dx=(1.0 / 3.0,) * 3, x0=tuple(origin), ref_ratio=1),
            boxes=[BlockBox(tuple(lo), tuple(hi))],
        ))
    meta = _runmeta_with_step_index(0, levels)
    ds = open_dataset("memory://wall-face-owner", runmeta=meta, runtime=rt,
                      step=0, level=0)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    normal = np.zeros(3)
    normal[axis] = side
    tangent = np.array([-normal[1], normal[0], 0.0])
    momentum = normal + 2.0 * tangent
    magnetic = 3.0 * normal + 4.0 * tangent
    for lev, level in enumerate(levels):
        for block, box in enumerate(level.boxes):
            shape = tuple(box.hi[a] - box.lo[a] + 1 for a in range(3))
            radial_centers = (
                origin[axis] +
                (np.arange(box.lo[axis], box.hi[axis] + 1) + 0.5)
                * level.geom.dx[axis]
            )
            radial_shape = [1, 1, 1]
            radial_shape[axis] = shape[axis]
            exterior = np.broadcast_to(
                (side * radial_centers > 1.0).reshape(radial_shape), shape
            )
            for fid, value in enumerate(
                [1.0, *momentum, 1000.0, 1.0, *magnetic], 1
            ):
                values = np.full(shape, value)
                if abs(offset) < 1.e-12 and fid in (2, 3, 7, 8):
                    # Distinguish correct interior ownership from arbitrarily
                    # choosing one of two identical states on the face.
                    values[exterior] *= 7.0
                _set_block_double(ds, step=0, level=lev, field=fid, block=block,
                                  values=values)
    pipe = Pipeline(runtime=rt, runmeta=meta, dataset=ds)
    radius = 1.0 + offset
    flux = pipe.cylindrical_flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
        magnetic_field=(7, 8, 9), radius=radius, height=0.25,
    )
    pipe.run()
    result = rt.get_task_chunk_array(
        step=0, level=0, field=flux.field, block=0, dtype=np.float64, dataset=ds,
    ).reshape(2, 2, 11)
    # The tangent patch has area 1 * (2 * height) = 0.5.
    expected = np.array([[0.0, 0.0, -6.0 * radius],
                         [0.5, radius, 0.0]])
    np.testing.assert_allclose(result[:, 1, :][:, [0, 4, 5]], expected,
                               rtol=1.e-12, atol=1.e-12)


@pytest.mark.parametrize(
    ("exclude_cylinder", "expected_positive"),
    [
        (None, [12.0, 174.0, 174.0, 30.0]),
        # Both cell centers (x = -0.5, +0.5; y = z = 0) lie inside: the shell is empty.
        ((0.6, 0.1), [0.0, 0.0, 0.0, 0.0]),
        # The cylinder is narrower than the centers' cylindrical radius: nothing removed.
        ((0.4, 0.1), [12.0, 174.0, 174.0, 30.0]),
        # The centers sit on the cylinder wall, which counts as inside.
        ((0.5, 0.1), [0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_flux_surface_integral_runtime_excludes_cylinder(exclude_cylinder, expected_positive) -> None:
    rt = Runtime()
    step = 5
    levels = [
        LevelMeta(
            geom=LevelGeom(dx=(1.0, 1.0, 1.0), x0=(-1.0, -0.5, -0.5), ref_ratio=1),
            boxes=[BlockBox((0, 0, 0), (0, 0, 0)), BlockBox((1, 0, 0), (1, 0, 0))],
        )
    ]
    runmeta = _runmeta_with_step_index(step, levels)
    ds = open_dataset("memory://flux-excluded-cylinder", runmeta=runmeta, step=step, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    left = _one_cell_state(rho=2.0, momx=-6.0, energy=21.0, scalar=5.0, bz=0.0)
    right = _one_cell_state(rho=2.0, momx=6.0, energy=21.0, scalar=5.0, bz=0.0)
    for block, state in enumerate((left, right)):
        for fid, values in state.items():
            _set_block_double(ds, step=step, level=0, field=fid, block=block, values=values)

    pipe = Pipeline(runtime=rt, runmeta=runmeta, dataset=ds)
    flux = pipe.flux_surface_integral(
        1,
        momentum=(2, 3, 4),
        energy=5,
        passive_scalar=6,
        magnetic_field=(7, 8, 9),
        radius=0.5,
        reduce_fan_in=2,
        exclude_cylinder=exclude_cylinder,
    )
    pipe.run()
    raw = rt.get_task_chunk_array(
        step=step, level=0, field=flux.field, shape=(2, 4), dtype=np.float64, dataset=ds, block=0,
    )
    assert np.allclose(raw, np.array([[0.0, 0.0, 0.0, 0.0], expected_positive]))


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (1.0, -1.0), (float("nan"), 1.0), (1.0,)])
def test_flux_surface_integral_rejects_invalid_excluded_cylinder(bounds) -> None:
    from analysis.ops import FluxSurfaceIntegral

    with pytest.raises(ValueError, match="exclude_cylinder"):
        FluxSurfaceIntegral(
            density=1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
            magnetic_field=(7, 8, 9), radius=1.0, exclude_cylinder=bounds,
        )


@pytest.mark.parametrize("executor_mode", ["eager", "streaming"])
@pytest.mark.parametrize("exclude_cylinder", [None, (2.0, 0.5)])
@pytest.mark.parametrize("radius", [1.3, (0.7, 1.3)])
@pytest.mark.parametrize("bulk", [False, True])
def test_flux_surface_integral_runtime_octants_split_the_sphere(
    bulk, radius, exclude_cylinder, executor_mode, monkeypatch
) -> None:
    from kangaroo.results import OCTANT_SIGNS

    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", executor_mode)
    rt = Runtime()
    n, dx = 8, 0.5  # cell faces, not centers, lie on the coordinate planes
    boxes = [BlockBox((i, 0, 0), (i + 3, n - 1, n - 1)) for i in (0, 4)]
    meta = _runmeta_with_step_index(0, [
        LevelMeta(geom=LevelGeom(dx=(dx,) * 3, x0=(-2.0,) * 3, ref_ratio=1), boxes=boxes)
    ])
    ds = open_dataset("memory://flux-octants", runmeta=meta, step=0, level=0, runtime=rt)
    centers = -2.0 + (np.arange(n) + 0.5) * dx
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    octant = (x >= 0) + 2 * (y >= 0) + 4 * (z >= 0)
    # Radial flow with a different density and temperature in each octant; octant 3 flows inward.
    rho = 1.0 + octant
    speed = np.where(octant == 3, -2.0, 2.0) / np.sqrt(x * x + y * y + z * z)
    fields = [rho, rho * speed * x, rho * speed * y, rho * speed * z, np.full_like(x, 1000.0), rho,
              *[np.zeros_like(x)] * 3, np.where(octant < 4, 5.0, 15.0)]
    for fid, values in enumerate(fields, 1):
        ds.register_field(f"f{fid}", fid)
        for block, box in enumerate(boxes):
            _set_block_double(ds, step=0, level=0, field=fid, block=block,
                              values=values[box.lo[0]:box.hi[0] + 1])

    def compute(octants):
        return Pipeline(runtime=rt, runmeta=meta, dataset=ds).flux_surface_integral(
            1, momentum=(2, 3, 4), energy=5, passive_scalar=6, magnetic_field=(7, 8, 9),
            radius=radius, temperature=10, temperature_bins=[0.0, 10.0, 20.0],
            bulk_profiles=bulk, exclude_cylinder=exclude_cylinder, octants=octants,
        ).compute()

    full, split = compute(False), compute(True)
    assert full.octants is None
    assert len(split.octants) == 8
    np.testing.assert_allclose(split.values, full.values, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(sum(o.values for o in split.octants), full.values, rtol=1e-12, atol=1e-9)

    radii = np.atleast_1d(radius)
    # By symmetry every octant keeps the same area, so its mass flux scales with rho * v_r.
    mass = np.array([o.values.reshape(len(radii), 2, 2, 4)[..., 0] for o in split.octants])
    assert (np.abs(mass).sum(axis=(1, 2, 3)) > 0).all()
    unit = mass[0].sum(axis=(1, 2))
    for i, (signs, m) in enumerate(zip(OCTANT_SIGNS, mass, strict=True)):
        assert i == sum((s > 0) << axis for axis, s in enumerate(signs))
        sign, tbin = (0, 0) if i == 3 else (1, int(i >= 4))
        expected = np.zeros_like(m)
        expected[:, sign, tbin] = (1 + i) * unit * (-1 if i == 3 else 1)
        np.testing.assert_allclose(m, expected, rtol=1e-12, atol=1e-12)
    if exclude_cylinder is None:
        # The surface area converges with r / dx; check the larger radius (2.6 cells).
        assert unit[-1] == pytest.approx(2.0 * 4 * np.pi * radii[-1] ** 2 / 8, rel=0.05)
    if bulk:
        for r in range(len(radii)):
            parts = [o.bulk_profiles[r]["all"] for o in split.octants]
            total = full.bulk_profiles[r]["all"]
            assert sum(q["area_cm2"] for q in parts) == pytest.approx(total["area_cm2"])
            assert [q["density_area_g_cm3"] for q in parts] == pytest.approx(range(1, 9))
            assert split.bulk_profiles[r]["all"]["density_area_g_cm3"] == pytest.approx(total["density_area_g_cm3"])
            assert split.bulk_profiles[r]["outward"]["temperature_density_weighted_K"] == pytest.approx(
                full.bulk_profiles[r]["outward"]["temperature_density_weighted_K"])
            assert split.octants[3].bulk_profiles[r]["outward"]["area_cm2"] == 0


def test_flux_surface_integral_octants_count_centers_on_a_plane_as_positive() -> None:
    rt = Runtime()
    meta = _runmeta_with_step_index(0, [
        LevelMeta(geom=LevelGeom(dx=(1.0,) * 3, x0=(-1.0, -0.5, -0.5), ref_ratio=1),
                  boxes=[BlockBox((0, 0, 0), (0, 0, 0)), BlockBox((1, 0, 0), (1, 0, 0))])
    ])
    ds = open_dataset("memory://flux-octant-planes", runmeta=meta, step=0, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    for block, momx in enumerate((-6.0, 6.0)):
        for fid, values in _one_cell_state(rho=2.0, momx=momx, energy=21.0, scalar=5.0, bz=0.0).items():
            _set_block_double(ds, step=0, level=0, field=fid, block=block, values=values)
    result = Pipeline(runtime=rt, runmeta=meta, dataset=ds).flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6, magnetic_field=(7, 8, 9), radius=0.5, octants=True,
    ).compute()
    # Both cells are centered at y = z = 0.
    mass = [o.values[1, 0] for o in result.octants]
    assert mass == pytest.approx([0, 0, 0, 0, 0, 0, 6.0, 6.0])


def _latitude_band(x, y, z, edges):
    """Band of each cell center, as in the kernel: an edge belongs to the band above it."""
    lat = np.degrees(np.arcsin(z / np.sqrt(x * x + y * y + z * z)))
    return np.minimum(np.searchsorted(edges, lat, side="right") - 1, len(edges) - 2)


@pytest.mark.parametrize("executor_mode", ["eager", "streaming"])
@pytest.mark.parametrize("exclude_cylinder", [None, (2.0, 0.5)])
@pytest.mark.parametrize("radius", [1.3, (0.7, 1.3)])
@pytest.mark.parametrize("bulk", [False, True])
def test_flux_surface_integral_runtime_latitude_bins_split_the_sphere(
    bulk, radius, exclude_cylinder, executor_mode, monkeypatch
) -> None:
    monkeypatch.setenv("KANGAROO_EXECUTOR_MODE", executor_mode)
    n, dx = 8, 0.5
    boxes = [BlockBox((i, 0, 0), (i + 3, n - 1, n - 1)) for i in (0, 4)]
    meta = _runmeta_with_step_index(0, [
        LevelMeta(geom=LevelGeom(dx=(dx,) * 3, x0=(-2.0,) * 3, ref_ratio=1), boxes=boxes)
    ])
    centers = -2.0 + (np.arange(n) + 0.5) * dx
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    edges = (-90.0, -40.0, 0.0, 25.0, 90.0)
    band = _latitude_band(x, y, z, np.array(edges))
    # Radial flow with a different density in each band; band 1 flows inward.
    rho = 1.0 + band
    speed = np.where(band == 1, -2.0, 2.0) / np.sqrt(x * x + y * y + z * z)

    def write(keep, name):
        # Cells with zero density contribute nothing, so a mask selects cells.
        # A fresh runtime per dataset, so no data is reused between masks.
        rt = Runtime()
        ds = open_dataset(f"memory://flux-latitudes-{name}", runmeta=meta, step=0, level=0, runtime=rt)
        r = np.where(keep, rho, 0.0)
        fields = [r, r * speed * x, r * speed * y, r * speed * z, np.full_like(x, 1000.0), r,
                  *[np.zeros_like(x)] * 3, np.where(band < 2, 5.0, 15.0)]
        for fid, values in enumerate(fields, 1):
            ds.register_field(f"f{fid}", fid)
            for block, box in enumerate(boxes):
                _set_block_double(ds, step=0, level=0, field=fid, block=block,
                                  values=values[box.lo[0]:box.hi[0] + 1])
        return ds

    def compute(ds, latitude_bins=None):
        return Pipeline(runtime=ds.runtime, runmeta=meta, dataset=ds).flux_surface_integral(
            1, momentum=(2, 3, 4), energy=5, passive_scalar=6, magnetic_field=(7, 8, 9),
            radius=radius, temperature=10, temperature_bins=[0.0, 10.0, 20.0],
            bulk_profiles=bulk, exclude_cylinder=exclude_cylinder, latitude_bins=latitude_bins,
        ).compute()

    everything = write(np.ones_like(x, dtype=bool), "all")
    full, split = compute(everything), compute(everything, edges)
    assert full.latitudes is None and split.octants is None
    assert len(split.latitudes) == len(edges) - 1
    np.testing.assert_allclose(split.values, full.values, rtol=1e-12, atol=1e-9)
    # Each band matches the full sphere with gas only in that band's cells.
    for b, part in enumerate(split.latitudes):
        alone = compute(write(band == b, b))
        # The cylinder empties the 0-25 degree band at these small radii.
        assert (np.abs(part.values).sum() > 0) == (exclude_cylinder is None or b != 2)
        np.testing.assert_allclose(part.values, alone.values, rtol=1e-12, atol=1e-12)
        if bulk:
            for r in range(len(np.atleast_1d(radius))):
                assert part.bulk_profiles[r]["all"]["area_cm2"] == pytest.approx(alone.bulk_profiles[r]["all"]["area_cm2"])
                assert part.bulk_profiles[r]["all"]["density_area_g_cm3"] == pytest.approx(
                    alone.bulk_profiles[r]["all"]["density_area_g_cm3"])
    if bulk:
        for r in range(len(np.atleast_1d(radius))):
            parts = [p.bulk_profiles[r]["all"] for p in split.latitudes]
            assert sum(q["area_cm2"] for q in parts) == pytest.approx(full.bulk_profiles[r]["all"]["area_cm2"])
            assert split.latitudes[1].bulk_profiles[r]["outward"]["area_cm2"] == 0


@pytest.mark.parametrize(
    ("x0", "axis", "expected"),
    [
        # Centers on the equator (latitude 0) belong to the northern band.
        ((-1.0, -0.5, -0.5), 2, [0.0, 12.0]),
        # Centers on the poles: latitude -90 is the first band and 90 the last.
        ((-0.5, -0.5, -1.0), 4, [6.0, 6.0]),
    ],
)
def test_flux_surface_integral_latitude_edges_belong_to_the_band_above(x0, axis, expected) -> None:
    rt = Runtime()
    along = 2 if axis == 4 else 0
    hi = [0, 0, 0]
    hi[along] = 1
    los = [(0, 0, 0), tuple(hi)]
    meta = _runmeta_with_step_index(0, [
        LevelMeta(geom=LevelGeom(dx=(1.0,) * 3, x0=x0, ref_ratio=1), boxes=[BlockBox(lo, lo) for lo in los])
    ])
    ds = open_dataset("memory://flux-latitude-edges", runmeta=meta, step=0, level=0, runtime=rt)
    for fid in range(1, 10):
        ds.register_field(f"f{fid}", fid)
    for block, mom in enumerate((-6.0, 6.0)):
        state = _one_cell_state(rho=2.0, momx=0.0, energy=21.0, scalar=5.0, bz=0.0)
        state[2 if axis == 2 else 4] = np.array([[[mom]]])  # outward along x or z
        for fid, values in state.items():
            _set_block_double(ds, step=0, level=0, field=fid, block=block, values=values)
    result = Pipeline(runtime=rt, runmeta=meta, dataset=ds).flux_surface_integral(
        1, momentum=(2, 3, 4), energy=5, passive_scalar=6, magnetic_field=(7, 8, 9), radius=0.5,
        latitude_bins=(-90.0, 0.0, 90.0),
    ).compute()
    assert [p.values[1, 0] for p in result.latitudes] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"octants": True, "latitude_bins": (-90.0, 0.0, 90.0)}, "not both"),
        ({"latitude_bins": (-80.0, 0.0, 90.0)}, "from -90 to 90"),
        ({"latitude_bins": (-90.0, 10.0, 0.0, 90.0)}, "from -90 to 90"),
        ({"latitude_bins": (-90.0,)}, "from -90 to 90"),
    ],
)
def test_flux_surface_integral_rejects_invalid_latitude_bins(kwargs, message) -> None:
    from analysis.ops import FluxSurfaceIntegral

    with pytest.raises(ValueError, match=message):
        FluxSurfaceIntegral(
            density=1, momentum=(2, 3, 4), energy=5, passive_scalar=6,
            magnetic_field=(7, 8, 9), radius=1.0, **kwargs,
        )
