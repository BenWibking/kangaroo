"""Observer-frame and HEALPix geometry for sky projections."""

from __future__ import annotations

import math
import operator
from typing import Sequence, TypeAlias

import numpy as np

Vector3: TypeAlias = tuple[float, float, float]
MAX_NSIDE = 8192  # Keep RING output sizes bounded; memory usually limits nside sooner.


def vector3(values: Sequence[float], name: str) -> Vector3:
    coords = tuple(map(float, values))
    if len(coords) != 3 or not all(map(math.isfinite, coords)):
        raise ValueError(f"{name} must have three finite components")
    return coords[0], coords[1], coords[2]


def sky_frame(toward_center: Sequence[float], north: Sequence[float]) -> tuple[Vector3, Vector3, Vector3]:
    """Return the orthonormal (longitude zero, increasing longitude, north) frame."""
    def unit(values: Sequence[float], name: str) -> np.ndarray:
        xyz = np.asarray(vector3(values, name))
        scale = max(abs(xyz))
        if scale == 0:
            raise ValueError(f"{name} must be nonzero")
        scaled = xyz / scale
        return scaled / np.linalg.norm(scaled)

    pole = unit(north, "north")
    east = np.cross(pole, unit(toward_center, "toward_center"))
    norm = np.linalg.norm(east)
    if norm <= 16 * np.finfo(float).eps:
        raise ValueError("toward_center and north must not be parallel")
    zero = np.cross(east / norm, pole)
    zero /= np.linalg.norm(zero)
    east = np.cross(pole, zero)
    return vector3(zero, "longitude_zero"), vector3(east, "east"), vector3(pole, "north")


def sky_nside(nside: int) -> int:
    if not isinstance(nside, (bool, np.bool_)):
        try:
            nside = operator.index(nside)
        except TypeError:
            pass
        else:
            if 1 <= nside <= MAX_NSIDE:
                return nside
    raise ValueError(f"nside must be an integer in [1, {MAX_NSIDE}]")


def sky_distance_bounds(bounds: tuple[float, float | None]) -> tuple[float, float]:
    lo, hi = bounds
    lo = float(lo)
    if hi is None and math.isfinite(lo) and lo >= 0.0:
        return lo, math.inf
    if hi is not None and math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi:
        return lo, float(hi)
    raise ValueError("distance_bounds must satisfy 0 <= min < max, or use None for max")


def ring_pixel_indices(nside: int, longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Find the HEALPix RING pixels containing broadcastable angles in radians."""
    n = sky_nside(nside)
    z, turns = np.broadcast_arrays(np.sin(latitude), np.mod(longitude / (math.pi / 2), 4))
    pixels = np.empty(z.shape, dtype=np.int64)
    equator = np.abs(z) <= 2.0 / 3
    t1, t2 = n * (0.5 + turns[equator]), (n * 0.75) * z[equator]
    jp, jm = (t1 - t2).astype(np.int64), (t1 + t2).astype(np.int64)
    ring = n + 1 + jp - jm
    ip = (jp + jm - n + 2 - (ring % 2)) // 2
    pixels[equator] = 2 * n * (n - 1) + (ring - 1) * 4 * n + ip % (4 * n)

    tt, zz = turns[~equator], z[~equator]
    tp = tt - np.floor(tt)
    tmp = n * np.sqrt(3 * (1 - abs(zz)))
    ring = (tp * tmp).astype(np.int64) + ((1 - tp) * tmp).astype(np.int64) + 1
    ip = (tt * ring).astype(np.int64) % (4 * ring)
    pixels[~equator] = np.where(zz > 0, 2 * ring * (ring - 1),
                               12 * n * n - 2 * ring * (ring + 1)) + ip
    return pixels
