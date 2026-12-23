"""Spherical coast distances and arithmetic means of valid linear OC-CCI spectra on a 1/6-degree grid."""

from __future__ import annotations

import datetime
import functools
import hashlib
import logging
import os
import struct
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .qaa import OCCCI, occci

_LOG = logging.getLogger(__name__)
LAT = -90.0 + (np.arange(1080) + 0.5) / 6.0
LON = -180.0 + (np.arange(2160) + 0.5) / 6.0
SHAPE = (1080, 2160)
RAD = 6371.0
WAVES = OCCCI
WORKERS = 3


def rings(land_path):
    with land_path.open("rb") as f:
        f.seek(100)
        while header := f.read(8):
            buf = f.read(2 * struct.unpack(">ii", header)[1])
            kind = struct.unpack_from("<i", buf)[0]
            if kind == 0:
                continue
            if kind != 5:
                raise ValueError(f"Expected polygon records in {land_path}")
            n, m = struct.unpack_from("<ii", buf, 36)
            vertices = np.frombuffer(buf, "<f8", count=m * 2, offset=44 + 4 * n).reshape(m, 2)
            ix = np.r_[np.frombuffer(buf, "<i4", count=n, offset=44), m]
            for i, j in pairwise(ix):
                ring = vertices[i:j]
                if not np.array_equal(ring[0], ring[-1]):
                    raise ValueError(f"Unclosed land polygon in {land_path}")
                yield ring


def sphere(lon, lat):
    x, y = np.radians(lon), np.radians(lat)
    return np.column_stack((np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)))


def dot(x, y):
    return np.sum(x * y, axis=-1)


def norm(x):
    return np.sqrt(dot(x, x))


def unit(x):
    return x / norm(x)[:, None]


def landmask(a, b):
    # Natural Earth land polygons are split at +/-180. Use their closing edges only for
    # the planar winding test, never as artificial coastlines in the distance query.
    x0, y0 = a.T
    x1, y1 = b.T
    if np.max(abs(x1 - x0)) >= 180:
        raise ValueError("Land polygons must be split at the antimeridian")
    mask = np.zeros(SHAPE, dtype=bool)
    for k, y in enumerate(LAT):
        v = (y0 > y) != (y1 > y)
        xs = x0[v] + (y - y0[v]) * (x1[v] - x0[v]) / (y1[v] - y0[v])
        if len(xs) % 2:
            raise ValueError("Invalid land polygon crossings")
        mask[k] = (np.searchsorted(np.sort(xs), LON, side="right") % 2) != 0
    if not 0.2 < mask.mean() < 0.45:
        raise ValueError("Expected a global land mask")
    return mask


def coastline(land_path):
    polys = list(rings(land_path))
    v0 = np.vstack([r[:-1] for r in polys])
    v1 = np.vstack([r[1:] for r in polys])
    land = landmask(v0, v1)
    keep = ~((np.abs(v0[:, 0]) > 179.99999) & (np.abs(v1[:, 0]) > 179.99999))
    a = sphere(*v0[keep].T)
    b = sphere(*v1[keep].T)
    corner = cKDTree(np.unique(np.vstack([a, b]), axis=0))
    seam = cKDTree(sphere(*v0[~keep].T))
    length = np.arctan2(norm(np.cross(a, b)), dot(a, b))
    # Subdivide long arcs on the sphere without changing their geometry.
    parts = np.maximum(1, np.ceil(length * RAD / 8.0).astype(int))
    parent = np.repeat(np.arange(len(a)), parts)
    sub = np.arange(len(parent)) - np.repeat(np.cumsum(parts) - parts, parts)
    t = ((sub + 0.5) / parts[parent]) * length[parent]
    half = 0.5 * length[parent] / parts[parent]
    normal = unit(np.cross(a, b))
    tangent = np.cross(normal, a)
    midpoint = a[parent] * np.cos(t[:, None]) + tangent[parent] * np.sin(t[:, None])
    m = unit(midpoint)
    n = normal[parent]
    u = np.cross(n, m)
    tanhalf = np.tan(half)
    midtree = cKDTree(m)
    coshalf = np.cos(half.max())
    dist = np.full(land.size, np.nan)
    logd = np.full(land.size, np.nan)
    ind = np.flatnonzero(~land.ravel())
    start = time.perf_counter()
    for offset in range(0, len(ind), 32768):
        ii = ind[offset : offset + 32768]
        q = sphere(LON[ii % SHAPE[1]], LAT[ii // SHAPE[1]])
        d0 = corner.query(q, workers=WORKERS)[0]
        # The neural network uses the original vertex set, including the date-line cut vertices.
        dv = np.minimum(d0, seam.query(q, workers=WORKERS)[0])
        logd[ii] = np.log1p(2 * RAD * np.arcsin(np.clip(0.5 * dv, 0, 1)))
        # An interior nearest point at angle d<=d0 from q is at most half an arc
        # from its midpoint. cos(angle(q,mid))=cos(d)*cos(offset) gives a tight,
        # guaranteed search radius. Actual arc endpoints are covered by d0.
        if d0.max() >= np.sqrt(2):
            raise ValueError("Nearest coastline lies outside the local hemisphere")
        radius = np.sqrt(2 * (1.0 - coshalf) + coshalf * d0 * d0 + 1.0e-13)
        candidates = midtree.query_ball_point(q, radius, workers=WORKERS, return_sorted=False)
        counts = np.fromiter(map(len, candidates), dtype=np.int64, count=len(q))
        rows = np.repeat(np.arange(len(q)), counts)
        ids = np.concatenate(candidates).astype(np.intp, copy=False)
        x = q[rows]
        along = dot(x, u[ids])
        inside = np.abs(along) <= dot(x, m[ids]) * tanhalf[ids] + 2.0e-14
        h = np.abs(dot(x[inside], n[ids[inside]]))
        best = 2 * np.arcsin(0.5 * d0)
        np.minimum.at(best, rows[inside], np.arcsin(np.clip(h, 0, 1)))
        dist[ii] = RAD * best
        if offset % (32768 * 10) == 0:
            _LOG.info(
                "Coastline %s/%s after %.1f s",
                offset + len(ii),
                len(ind),
                time.perf_counter() - start,
            )
    return land, dist.reshape(SHAPE), logd.reshape(SHAPE)


def static(paths):
    """Build the coast mask once per input shapefile and cache location."""
    sha = hashlib.sha256(paths.land.read_bytes()).hexdigest()
    return _coast_cache(paths.land, paths.cache, sha)


@functools.lru_cache(maxsize=1)
def _coast_cache(land_path, cache_dir, sha):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "ocean_coast_1deg6_v1.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as q:
            if (
                str(q["sha256"]) == sha
                and np.array_equal(q["lat"], LAT)
                and np.array_equal(q["lon"], LON)
            ):
                return q["land"], q["dist_km"], q["logDistance"]
    land, dist, logd = coastline(land_path)
    if not (np.array_equal(np.isnan(dist), land) and np.array_equal(np.isnan(logd), land)):
        raise ValueError("Invalid ocean distance mask")
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmpdir:
        temp_cache = Path(tmpdir) / cache.name
        np.savez(
            temp_cache, land=land, dist_km=dist, logDistance=logd, sha256=sha, lat=LAT, lon=LON
        )
        os.replace(temp_cache, cache)
    return land, dist, logd


def files(day: datetime.date, paths):
    """Check the input spectrum and land files without loading gridded data."""
    if not isinstance(day, datetime.date):
        raise TypeError("day must be datetime.date")
    spectrum = paths.rrs / f"{day:%Y}" / f"OCCCI_DCT_HYBRID_Rrs_{day:%Y%m%d}.nc"
    for file in (spectrum, paths.land):
        if not file.is_file():
            raise FileNotFoundError(file)
    return [spectrum, paths.land]


def _bands(h, file):
    """Validate band metadata before reading any reflectance pixels."""
    y = h["lat"][:]
    x = h["lon"][:]
    np.testing.assert_allclose(y, 90 - (np.arange(4320) + 0.5) / 24.0, rtol=0, atol=0.0001)
    np.testing.assert_allclose(x, -180 + (np.arange(8640) + 0.5) / 24.0, rtol=0, atol=0.0001)
    bands = [h["Rrs_" + str(w)] for w in WAVES]
    if not all(
        v.shape == (4320, 8640) and not any(k in v.attrs for k in ("scale_factor", "add_offset"))
        for v in bands
    ):
        raise ValueError(f"Expected six unpacked reflectance fields of shape (4320,8640) in {file}")
    return bands


def check(day, paths):
    spectra, land = files(day, paths)
    with h5py.File(spectra, "r") as h:
        _bands(h, spectra)
    with land.open("rb") as f:
        if f.read(4) != struct.pack(">i", 9994):
            raise ValueError(f"Invalid land shapefile header in {land}")
    return [spectra, land]


def aggregate(file):
    """All bands share the same valid subpixels. Native north-to-south rows are reversed."""
    count = np.empty(SHAPE, dtype=np.uint8)
    means = np.full((6, *SHAPE), np.nan, dtype=np.float32)
    with h5py.File(file, "r", rdcc_nbytes=2 * 1024**2) as h:
        bands = _bands(h, file)
        y = h["lat"]
        for start in range(0, len(y), 384):
            stop = min(start + 384, len(y))
            strip = (stop - start) // 4
            dst = slice(1080 - stop // 4, 1080 - start // 4)
            block = [v[start:stop, :] for v in bands]
            ok = np.ones_like(block[0], dtype=bool)
            for v, ds in zip(block, bands):
                ok &= np.isfinite(v) & (v > 0)
                for att in ["_FillValue", "missing_value"]:
                    if att in ds.attrs:
                        for bad in np.ravel(ds.attrs[att]):
                            if np.isfinite(bad):
                                ok &= v != bad
            shape = (strip, 4, 2160, 4)
            n = ok.reshape(shape).sum(axis=(1, 3), dtype=np.uint8)
            count[dst] = n[::-1]
            empty = n == 0
            for j, arr in enumerate(block):
                arr[~ok] = 0.0
                sums = arr.reshape(shape).sum(axis=(1, 3), dtype=np.float64)
                np.divide(sums, n, out=sums, where=~empty)
                sums[empty] = np.nan
                means[j, dst] = sums[::-1]
            del block, arr, v
    return means, count


def load(day: datetime.date, paths):
    """Return 1080 x 2160 fields ordered south-to-north, west-to-east.

    rrs_count counts jointly finite positive 4x4 samples before QAA or the 20 km
    cutoff, and is zero on land. dist_km and logDistance remain available in coastal
    waters. All six log reflectances and five QAA fields are NaN outside 'valid'.
    """
    file, land_path = files(day, paths)
    land, dist, logd = static(paths)
    spectra, num = aggregate(file)
    num[land] = 0
    keep = (num > 0) & (dist > 20.0) & ~land
    ids = np.flatnonzero(keep)
    fields = {
        k: np.full(SHAPE, np.nan, dtype=np.float32)
        for k in ("kd", "la443", "la560", "lb443", "lb560")
    }
    for offset in range(0, len(ids), 32768):
        index = ids[offset : offset + 32768]
        r = spectra.reshape(6, -1)[:, index].T
        u = occci(r)
        values = (u["kd490"], u["at"][:, 1], u["at"][:, 4], u["bbp"][:, 1], u["bbp"][:, 4])
        valid = u["valid"].copy()
        for a in values:
            valid &= np.isfinite(a) & (a > 0)
        keep.flat[index[~valid]] = False
        for k, a in zip(fields, values):
            fields[k].flat[index[valid]] = a[valid] if k == "kd" else np.log(a[valid])
        del u, values, a
    spectra[:, ~keep] = np.nan
    np.log(spectra, out=spectra)
    result = {"r" + str(w): spectra[j] for j, w in enumerate(WAVES)}
    result.update(fields)
    result.update(
        dist_km=dist.copy(),
        logDistance=logd.copy(),
        rrs_count=num,
        land=land.copy(),
        valid=keep,
        files=[str(file), str(land_path), str(paths.cache / "ocean_coast_1deg6_v1.npz")],
    )
    return result
