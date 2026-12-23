"""NetCDF output and read-back checks. Missing cells are never filled with zero."""

import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5netcdf
import h5py
import numpy as np

from .features import DEPTHS
from .sources import LAT, LON

FILL = -9999.0
BUILD_ID = "fixedLog-v1.1_NoXY_space5_1deg6_11z_01"
SHAPE = (len(DEPTHS), len(LAT), len(LON))


def target(day, paths):
    return paths.output / str(day.year) / f"GDPP_Cyrano_{day:%Y%m%d}.nc"


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def check(filename, day, expected=None, model_id=None):
    """Validate the daily grid, units, date, positive support and valid pixel counts."""
    with h5py.File(filename, "r") as f:
        if _text(f.attrs["build_id"]) != BUILD_ID:
            raise ValueError("Unexpected GDPP_Cyrano build")
        if model_id and _text(f.attrs.get("model_sha256", "")) != model_id:
            raise ValueError("Existing product was built with a different model")
        c = f["cyano_chla"]
        if (
            c.shape != (1, *SHAPE)
            or c.attrs["_FillValue"] != FILL
            or _text(c.attrs["units"]) != "mg m-3"
        ):
            raise ValueError("Invalid concentration grid or units")
        np.testing.assert_array_equal(f["time"][:], [(day - date(1970, 1, 1)).days + 0.5])
        for name, expected_coord in (("depth", DEPTHS), ("lat", LAT), ("lon", LON)):
            np.testing.assert_allclose(f[name][:], expected_coord, rtol=0, atol=1e-9)
        counts = []
        previous = None
        for i, z in enumerate(DEPTHS):
            level = c[0, i]
            valid = level != FILL
            if not valid.any() or not np.isfinite(level).all() or np.any(level[valid] <= 0):
                raise ValueError(f"Missing or invalid concentrations at {z:g} m")
            if previous is not None and np.any(valid & ~previous):
                raise ValueError("Unexpected water-column gaps")
            if expected is not None:
                np.testing.assert_array_equal(level, expected[i])
            counts.append(int(valid.sum()))
            previous = valid
        np.testing.assert_array_equal(counts, f["valid_pixel_count"][0])
        if f["rrs_count"].shape != (1, *SHAPE[1:]) or np.max(f["rrs_count"][:]) > 16:
            raise ValueError("Invalid optical sample count")
        return counts


def _write(filename, day, grid, rrs_count, model_id, inputs):
    t = (day - date(1970, 1, 1)).days
    with h5netcdf.File(filename, "w") as f:
        f.attrs.update(
            {
                "Conventions": "CF-1.8",
                "title": "GDPP_Cyrano daily offshore picocyanobacterial chlorophyll a",
                "build_id": BUILD_ID,
                "model_sha256": model_id,
                "source": "OC-CCI reflectance reconstruction, QAA v6, CMEMS, OISST, CERES PAR",
                "input_files": ", ".join(dict.fromkeys(Path(v).name for v in inputs)),
                "reference": "CHEMTAX estimates of Prochlorococcus plus Synechococcus chlorophyll a",
                "model": "Five spatial folds. Direct trees at 0 and 10 m. Equal log weights for trees and predicted changes from 5 m below 10 m.",
                "spatial_mask": "Ocean cell centres more than 20 km offshore with optical and environmental support. No downward extrapolation.",
                "time_coverage_start": day.isoformat() + "T00:00:00Z",
                "time_coverage_end": (day + timedelta(days=1)).isoformat() + "T00:00:00Z",
            }
        )
        f.dimensions = {"nv": 2, "time": 1, "depth": len(DEPTHS), "lat": len(LAT), "lon": len(LON)}
        for key, axis, unit, vals, edges in (
            ("time", "T", "days since 1970-01-01 00:00:00", [t + 0.5], np.array([t, t + 1])),
            ("depth", "Z", "m", DEPTHS, None),
            ("lat", "Y", "degrees_north", LAT, np.linspace(-90, 90, 1081)),
            ("lon", "X", "degrees_east", LON, np.linspace(-180, 180, 2161)),
        ):
            u = f.create_variable(key, (key,), dtype="f8")
            u.attrs.update(
                {
                    "standard_name": {"lat": "latitude", "lon": "longitude"}.get(key, key),
                    "units": unit,
                    "axis": axis,
                }
            )
            u[:] = vals
            if key == "time":
                u.attrs["calendar"] = "proleptic_gregorian"
            if key == "depth":
                u.attrs["positive"] = "down"
            if edges is not None:
                u.attrs["bounds"] = key + "_bnds"
                bounds = f.create_variable(key + "_bnds", (key, "nv"), dtype="f8")
                bounds[:] = np.column_stack([edges[:-1], edges[1:]])
        c = f.create_variable(
            "cyano_chla",
            ("time", "depth", "lat", "lon"),
            dtype="f4",
            fillvalue=np.float32(FILL),
            chunks=(1, 1, 180, 360),
            compression="gzip",
            compression_opts=2,
            shuffle=True,
            fletcher32=True,
        )
        c.attrs.update(
            {
                "long_name": "Chlorophyll a attributed to Prochlorococcus and Synechococcus",
                "units": "mg m-3",
                "valid_min": np.float32(0),
                "cell_methods": "time: mean",
                "ancillary_variables": "rrs_count",
            }
        )
        c[0] = grid
        n = f.create_variable("valid_pixel_count", ("time", "depth"), dtype="i4")
        n.attrs.update({"long_name": "Valid grid cells at each depth", "units": "1"})
        n[0] = np.count_nonzero(grid != FILL, axis=(1, 2))
        q = f.create_variable(
            "rrs_count",
            ("time", "lat", "lon"),
            dtype="u1",
            compression="gzip",
            compression_opts=2,
            shuffle=True,
        )
        q.attrs.update(
            {
                "long_name": "Contributing reflectance pixels before offshore and profile masking",
                "units": "1",
            }
        )
        q[0] = rrs_count


def save(path, day, grid, rrs_count, model_id, inputs):
    """Publish only a complete file. A second writer cannot replace a completed date."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        _write(tmp, day, grid, rrs_count, model_id, inputs)
        counts = check(tmp, day, grid, model_id)
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
        return counts
    finally:
        tmp.unlink(missing_ok=True)
