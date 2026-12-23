"""Read local daily fields for the 1/6 degree cyanobacterial reconstruction.

load(datetime.date(...), paths) returns raw (not transformed) gridded variables.
Use valid_y[:, None] before selecting native fields with iy and ix. All
horizontal axes increase. No vertical interpolation is performed here.
"""

from calendar import monthrange
from datetime import date, datetime, timedelta
from functools import lru_cache

import h5py
import numpy as np

START, END = date(2003, 1, 1), date(2022, 12, 31)
VARS = {
    "TEMP": "thetao_mean",
    "SAL": "so_mean",
    "CHL": "chl",
    "SST": "sst",
    "MLD": "mlotst_mean",
    "SSH": "zos_mean",
    "CERES_PAR": "par",
}
BOUNDS = {
    "TEMP": (-5, 50),
    "SAL": (0, 50),
    "CHL": (0, 1e6),
    "SST": (-5, 50),
    "MLD": (0, 1e10),
    "SSH": (-10, 10),
    "CERES_PAR": (0, np.inf),
}
VOLUMES = ("TEMP", "SAL", "CHL")
LAT = (2 * np.arange(1080, dtype=np.float64) + 1) / 12 - 90
LON = (2 * np.arange(2160, dtype=np.float64) + 1) / 12 - 180
_RAW_Y = np.rint(LAT * 4).astype(np.intp) + 320
VALID_Y = (_RAW_Y >= 0) & (_RAW_Y < 681)
IY = _RAW_Y.clip(0, 680)
IX = (np.rint(LON * 4).astype(np.intp) + 720) % 1440
SY = np.rint((LAT + 89.875) * 4).astype(np.intp).clip(0, 719)
SX = np.rint((LON - 0.125) * 4).astype(np.intp) % 1440
PY = np.floor(LAT).astype(np.intp) + 90
PX = (np.floor(LON).astype(np.intp) + 180) % 360


def _day(d):
    if isinstance(d, datetime):
        d = d.date()
    if not isinstance(d, date) or not START <= d <= END:
        raise ValueError(f"Expected datetime.date in {START} through {END}, got {d!r}")
    return d


def _month(first):
    return first.replace(day=monthrange(first.year, first.month)[1])


@lru_cache(maxsize=24)
def _temp_file(first, thermal):
    files = list(
        (thermal / str(first.year)).glob(f"ensemble_{first:%Y%m%d}_{_month(first):%Y%m%d}_*.nc")
    )
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one monthly TEMP file for {first}, found {files}")
    return files[0]


def _paths(day, roots):
    """Return six daily inputs and all CERES months touching day-30 ... day."""
    first = day.replace(day=1)
    last = _month(first)
    wk = day.replace(day=1 + (day.day - 1) // 7 * 7)
    wk_end = min(last, wk + timedelta(days=6))
    year = str(day.year)
    paths = {"TEMP": _temp_file(first, roots.thermal)}
    for key in ("SAL", "CHL", "MLD", "SSH"):
        a, b = (wk, wk_end) if key in ("SAL", "CHL") else (first, last)
        paths[key] = roots.daily / key / year / f"{key}_{a:%Y%m%d}_{b:%Y%m%d}.nc"
    paths["SST"] = roots.oisst / f"OISST_SST_{year}.nc"
    par = []
    # January 2003 requires PAR from December 2002.
    t = (day - timedelta(days=30)).replace(day=1)
    while t <= day:
        path = (
            roots.daily / "CERES_PAR" / str(t.year) / f"CERES_PAR_{t:%Y%m%d}_{_month(t):%Y%m%d}.nc"
        )
        par.append((t, path))
        t = _month(t) + timedelta(days=1)
    for path in [*paths.values(), *(p for _, p in par)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths, par


def _names(paths, par):
    return [*paths.values(), *(path for _, path in par)]


def files(day, paths):
    """Check the required files and return their paths without reading fields."""
    return _names(*_paths(_day(day), paths))


def _variable(f, key, day):
    """Validate grid and units, and locate the requested calendar day exactly."""
    if key == "CERES_PAR":
        epoch, unit, mult = date(2000, 12, 31), "days", 1
        y, x = np.arange(-89.5, 90), np.arange(-179.5, 180)
    elif key == "SST":
        epoch, unit, mult = date(1800, 1, 1), "days", 1
        y, x = np.arange(720) * 0.25 - 89.875, np.arange(1440) * 0.25 + 0.125
    else:
        epoch = date(1950, 1, 1)
        unit, mult = ("hours", 24) if key == "CHL" else ("seconds", 86400)
        y, x = np.arange(681) * 0.25 - 80, np.arange(1440) * 0.25 - 180
    yname, xname = ("lat", "lon") if key in ("SST", "CERES_PAR") else ("latitude", "longitude")
    if not np.array_equal(f[yname][:], y) or not np.array_equal(f[xname][:], x):
        raise ValueError(f"{key} grid mismatch in {f.filename}")
    t = f["time"]
    if f"{unit} since {epoch}" not in str(t.attrs["units"]):
        raise ValueError(f"{key} time units mismatch in {f.filename}")
    it = np.flatnonzero(t[:] == (day - epoch).days * mult)
    if len(it) != 1:
        raise ValueError(f"{key} missing or duplicate {day} in {f.filename}")
    v = f[VARS[key]]
    nz = (len(f["depth"]),) if key in VOLUMES else ()
    if v.shape != (len(t), *nz, len(y), len(x)) or (nz and nz[0] < 25):
        raise ValueError(f"{key} dimensions mismatch in {f.filename}")
    if "scale_factor" in v.attrs or "add_offset" in v.attrs:
        raise ValueError(f"{key} unexpectedly packed in {f.filename}")
    return v, int(it[0])


def _clean(v, where, key):
    a = np.asarray(v[where], dtype=np.float32)
    lo, hi = BOUNDS[key]
    bad = ~np.isfinite(a)
    bad |= a <= lo if key == "MLD" else a < lo
    bad |= a >= hi if key in ("CHL", "MLD") else a > hi
    for attr in ("_FillValue", "missing_value"):
        if attr in v.attrs:
            for fill in np.ravel(v.attrs[attr]):
                bad |= a == fill
    a[bad] = np.nan
    return a


@lru_cache(maxsize=3)
def _par_month(first, path, mtime):
    with h5py.File(path, "r") as f:
        var, i = _variable(f, "CERES_PAR", first)
        t = f["time"][:]
        if i != 0 or len(t) != _month(first).day or not np.all(np.diff(t) == 1):
            raise ValueError(f"Incomplete PAR month in {path}")
        return _clean(var, np.s_[:], "CERES_PAR")


def _radiation(day, par):
    # float32 daily source. Keep each lag and reject partial histories.
    hist = np.full((31, 180, 360), np.nan, dtype=np.float32)
    for first, path in par:
        a = _par_month(first, path, path.stat().st_mtime_ns)
        lag = (day - first).days - np.arange(len(a))
        ok = (lag >= 0) & (lag <= 30)
        hist[lag[ok]] = a[ok]
    result = {"PAR_W_m2": hist[0].astype(str).astype(np.float64)}
    for n in (7, 30):
        result[f"PAR_prev{n}_W_m2"] = np.round(hist[1 : n + 1].mean(axis=0, dtype=np.float64), 5)
    return result


def _depth(f, depth):
    z = f["depth"][:25].astype(np.float64)
    if not (np.all(np.diff(z) > 0) and z[-2] < 100 < z[-1] and abs(z[4] - 5.14036) < 1e-4):
        raise ValueError(f"Unexpected depth axis in {f.filename}")
    if depth is not None and not np.array_equal(z, depth):
        raise ValueError(f"Inconsistent depth axis in {f.filename}")
    return z


def load(day, paths):
    """Read an actual date, retain native 25-layer arrays and map 2-D fields.

    MLD and SSH are masked outside CMEMS support. A missing complete
    7-day PAR history precludes a daily run. Incomplete 30-day windows
    and local gaps stay NaN. No temporal gap filling.
    """
    day = _day(day)
    fields, par = _paths(day, paths)
    radiation = _radiation(day, par)
    if not np.isfinite(radiation["PAR_prev7_W_m2"]).any():
        raise ValueError(f"{day}: no finite 7-day PAR history. No temporal gap filling.")
    out = {
        "lat": LAT.copy(),
        "lon": LON.copy(),
        "iy": IY.copy(),
        "ix": IX.copy(),
        "valid_y": VALID_Y.copy(),
        "files": list(map(str, _names(fields, par))),
    }
    depth = None
    for key, path in fields.items():
        with h5py.File(path, "r") as f:
            v, i = _variable(f, key, day)
            if key in VOLUMES:
                depth = _depth(f, depth)
                out[key] = _clean(v, np.s_[i, :25, :, :], key)
            else:
                a = _clean(v, np.s_[i, :, :], key)
                if key == "SST":
                    out[key] = a[SY[:, None], SX]
                else:
                    out[key] = a[IY[:, None], IX]
                    out[key][~VALID_Y] = np.nan
    out["depth"] = depth
    for key, a in radiation.items():
        out[key] = a[PY[:, None], PX]
    return out


def check(day, paths):
    """Header and tiny sample test without reading any 3-D global volume."""
    day = _day(day)
    fields, par = _paths(day, paths)
    depth = None
    sample = {}
    for key, path in fields.items():
        with h5py.File(path, "r") as f:
            v, i = _variable(f, key, day)
            if key in VOLUMES:
                depth = _depth(f, depth)
                a = _clean(v, np.s_[i, :25, 320:321, 120:121], key)
            else:
                y, x = (359, 839) if key == "SST" else (320, 120)
                a = _clean(v, np.s_[i, y : y + 1, x : x + 1], key)
            sample[key] = float(a.flat[0])
    for first, path in par:
        with h5py.File(path, "r") as f:
            v, i = _variable(f, "CERES_PAR", first)
            t = f["time"][:]
            if i != 0 or len(t) != _month(first).day or not np.all(np.diff(t) == 1):
                raise ValueError(f"Incomplete PAR month in {path}")
            if (day.year, day.month) == (first.year, first.month):
                sample["PAR_W_m2"] = float(
                    _clean(v, np.s_[day.day - 1, 89:90, 29:30], "CERES_PAR")[0, 0]
                )
    return _names(fields, par), sample
