"""Materialized result types returned by the high-level Kangaroo API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

from analysis.ops import _cylindrical_flux_shape
from analysis.runmeta import BlockBox, LevelGeom


@dataclass(frozen=True)
class AMRChunk:
    """One AMR block together with the geometry needed to locate it."""

    values: np.ndarray
    step: int
    level: int
    block: int
    box: BlockBox
    geometry: LevelGeom


@dataclass(frozen=True)
class AMRChunkedArray:
    """A hierarchy of geometrically located AMR blocks.

    AMR blocks are not a linear sequence: blocks may be disjoint and finer
    levels may overlap coarser levels.  Consequently this type deliberately
    refuses dense concatenation.
    """

    chunks: tuple[AMRChunk, ...]

    def __iter__(self) -> Iterator[AMRChunk]:
        return iter(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def nbytes(self) -> int:
        """Return the total bytes represented by all AMR blocks."""

        return sum(chunk.values.nbytes for chunk in self.chunks)

    def gather(self, *, max_bytes: int | None = None) -> np.ndarray:
        """Reject concatenation because AMR blocks have no dense ordering."""

        raise ValueError(
            "gather is not defined for an AMR hierarchy; use iter_chunks(), "
            "slice(), or project() instead"
        )


@dataclass(frozen=True)
class ChunkedArray:
    """A linearly ordered chunked array, such as a particle field."""

    chunks: tuple[np.ndarray, ...]

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def nbytes(self) -> int:
        """Return the total bytes represented by all local chunks."""

        return sum(chunk.nbytes for chunk in self.chunks)

    def gather(self, *, max_bytes: int | None = None) -> np.ndarray:
        """Concatenate one-dimensional chunks after enforcing an optional limit."""

        if max_bytes is not None and self.nbytes > max_bytes:
            raise MemoryError(
                f"gather would materialize {self.nbytes} bytes, exceeding max_bytes={max_bytes}"
            )
        if not self.chunks:
            return np.empty(0)
        return np.concatenate(self.chunks)


@dataclass(frozen=True)
class HistogramResult:
    """Materialized one-dimensional histogram counts and bin edges."""

    counts: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class Histogram2DResult:
    """Materialized two-dimensional histogram counts and axis edges."""

    counts: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray


def _normalize_bulk_profiles(
    moments: np.ndarray, edges: Sequence[float]
) -> dict[str, dict]:
    """Normalize one radius's reduced surface moments using validated bin edges.

    Sum the moments across temperature bins before computing the overall
    means so each bin contributes its actual area or density weight.
    """
    def summarize(m: np.ndarray) -> dict:
        area, rho_area, rho_vr_area, rho_T_area, vr_area, T_area = map(float, m)
        return {
            "area_cm2": area,
            "density_area_g_cm3": rho_area / area if area else None,
            "radial_velocity_density_weighted_kms": (
                rho_vr_area / rho_area / 1e5 if rho_area else None
            ),
            "temperature_density_weighted_K": rho_T_area / rho_area if rho_area else None,
            "radial_velocity_area_weighted_kms": vr_area / area / 1e5 if area else None,
            "temperature_area_weighted_K": T_area / area if area else None,
        }

    return {
        group: {
            **summarize(moments[g].sum(axis=0)),
            "by_temperature": [
                {
                    "temperature_min": float(lo),
                    "temperature_max": float(hi),
                    **summarize(m),
                }
                for lo, hi, m in zip(edges[:-1], edges[1:], moments[g], strict=True)
            ],
        }
        for g, group in enumerate(("all", "outward"))
    }


# Signs of (x, y, z) in each octant, in output order: index = (x >= 0) + 2 (y >= 0) + 4 (z >= 0).
OCTANT_SIGNS = tuple((x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1))


@dataclass(frozen=True)
class FluxSurfaceIntegralResult:
    """Materialized spherical flux components and their scientific coordinates.

    ``values`` contains only the four signed fluxes, whether or not profiles
    were requested. ``bulk_profiles`` is ``None`` or one normalized profile
    per radius, in ``radii`` order. Each profile has ``all`` and ``outward``
    totals and ``by_temperature`` entries matching the JSON output. Empty
    selections have zero area and ``None`` means.

    With ``has_octants``, ``octants`` holds one such result per octant in
    ``OCTANT_SIGNS`` order, and this result is their sum. With
    ``latitude_bins`` (signed edges in degrees), ``latitudes`` likewise holds
    one result per latitude band, from south to north.
    """

    values: np.ndarray
    radii: tuple[float, ...]
    components: tuple[str, ...]
    temperature_bins: tuple[float, ...] | None = None
    has_octants: bool = False
    latitude_bins: tuple[float, ...] | None = None
    octants: tuple[FluxSurfaceIntegralResult, ...] | None = field(init=False, default=None, repr=False)
    latitudes: tuple[FluxSurfaceIntegralResult, ...] | None = field(init=False, default=None, repr=False)
    bulk_profiles: tuple[dict[str, dict], ...] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.has_octants and self.latitude_bins is not None:
            raise ValueError("a result has octants or latitude bins, not both")
        sectors = len(OCTANT_SIGNS) if self.has_octants else (
            len(self.latitude_bins) - 1 if self.latitude_bins is not None else 0
        )
        if sectors:
            # The leading axis runs over sectors (octants or latitude bands) within radii.
            split = self.values.reshape(len(self.radii), sectors, *self.values.shape[1:])
            if len(self.radii) == 1:
                split = split[0]
            axis = split.ndim - self.values.ndim
            parts = tuple(
                FluxSurfaceIntegralResult(v, self.radii, self.components, self.temperature_bins)
                for v in np.moveaxis(split, axis, 0)
            )
            # Fluxes and bulk moments are both additive, so normalize after summing.
            object.__setattr__(self, "octants" if self.has_octants else "latitudes", parts)
            object.__setattr__(self, "values", split.sum(axis=axis))
        # The bulk kernel appends six additive moments to each four-flux row.
        if self.values.shape[-1] != 10:
            return
        if self.temperature_bins is None:
            raise ValueError("bulk profiles require temperature bins")
        # Restore singleton axes for normalization only, not for the fluxes.
        packed = self.values.reshape(len(self.radii), 2, len(self.temperature_bins) - 1, 10)
        profiles = tuple(
            _normalize_bulk_profiles(moments, self.temperature_bins)
            for moments in packed[..., 4:]
        )
        object.__setattr__(self, "values", self.values[..., :4].copy())
        object.__setattr__(self, "bulk_profiles", profiles)


@dataclass(frozen=True)
class CylindricalFluxSurfaceIntegralResult:
    """Materialized cylindrical flux components and geometric coordinates.

    ``values`` always contains the ordinary bulk flux bins. When requested,
    ``hi_mass_flux_g_s`` contains one signed, net H I flux per half-height,
    in the order of ``heights``.
    """

    values: np.ndarray
    radii: tuple[float, ...]
    heights: tuple[float, ...]
    geometric_sections: tuple[str, ...]
    components: tuple[str, ...]
    temperature_bins: tuple[float, ...] | None = None
    has_hi_mass_flux: bool = False
    hi_mass_flux_g_s: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.has_hi_mass_flux:
            return
        num_surfaces = len(self.heights)
        ntemp = 1 if self.temperature_bins is None else len(self.temperature_bins) - 1
        packed = self.values.reshape(num_surfaces, -1)
        bulk_values = packed[:, :-1].reshape(_cylindrical_flux_shape(num_surfaces, ntemp))
        object.__setattr__(self, "values", bulk_values)
        object.__setattr__(self, "hi_mass_flux_g_s", packed[:, -1])

    @property
    def radius(self) -> float:
        return self.radii[0]


@dataclass(frozen=True)
class ToomreQProfileResult:
    """Materialized annular moments used to derive a gas Toomre-Q profile."""

    moments: np.ndarray
    radial_edges: np.ndarray
    components: tuple[str, ...]
    z_bounds: tuple[float, float]
    center: tuple[float, float, float]
    gamma: float


@dataclass(frozen=True)
class TopKResult:
    """Materialized particle modes and their counts."""

    values: np.ndarray
    counts: np.ndarray
