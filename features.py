"""Vectorized GDPP_Cyrano environmental features. Depth is positive down in metres."""

import numpy as np

DEPTHS = np.arange(0, 101, 10, dtype=np.float64)
WAVES = "r412 r443 r490 r510 r560 r665".split()
SEA = WAVES + "la443 la560 lb443 lb560 logDistance".split()
ENV = "SST SSH PAR_W_m2 PAR_prev7_W_m2".split()


def indices(a, o):
    # Do not extrapolate a missing surface profile into an ocean location.
    lat, lon = a["lat"], a["lon"]
    if (
        (len(lat), len(lon)) != (1080, 2160)
        or not np.allclose(lat, (np.arange(1080) + 0.5) / 6 - 90)
        or not np.allclose(lon, (np.arange(2160) + 0.5) / 6 - 180)
    ):
        raise ValueError("Expected south-to-north, -180..180 cell centres.")
    if not (
        np.all(np.diff(a["depth"]) > 0)
        and abs(a["depth"][4] - 5.14036) < 0.001
        and a["depth"][-1] >= 100
    ):
        raise ValueError("Unexpected vertical grid")
    good = (
        (o["dist_km"] > 20)
        & np.isfinite(o["dist_km"])
        & (o["rrs_count"] > 0)
        & (o["kd"] > 0)
        & np.isfinite(o["kd"])
    )
    for key in SEA:
        good &= np.isfinite(o[key])
    good &= np.asarray(a["valid_y"], dtype=bool)[:, None]
    for k in ["PAR_W_m2", "PAR_prev7_W_m2", "MLD", "SSH"]:
        good &= np.isfinite(a[k])
    good &= (a["MLD"] > 0) & (a["PAR_W_m2"] >= 0) & (a["PAR_prev7_W_m2"] > 0)
    # SST and trailing 30-day PAR can be missing in the training data and are imputed per fold.
    domain = np.ones(a["CHL"].shape[1:], bool)
    for key in ["CHL", "TEMP", "SAL"]:
        domain &= np.all(np.isfinite(a[key][:5]), axis=0)
    domain &= np.all(a["CHL"][:5] > 0, axis=0)
    good &= domain[np.ix_(a["iy"], a["ix"])]
    return np.flatnonzero(good)


def interp(x, z, depth):
    if z <= depth[0]:
        return x[0]
    k = np.searchsorted(depth, z)
    return x[k - 1] + (x[k] - x[k - 1]) * ((z - depth[k - 1]) / (depth[k] - depth[k - 1]))


def interp_cap(x, z, depth, last):
    # Neighbouring features cap at the deepest supported sample. Never for output depths.
    u = np.clip(z, depth[0], depth[last])
    j = np.clip(np.searchsorted(depth, u), 1, len(depth) - 1)
    ii = np.arange(len(last))
    return x[j - 1, ii] + (x[j, ii] - x[j - 1, ii]) * (
        (u - depth[j - 1]) / (depth[j] - depth[j - 1])
    )


def column(x, lon, phase, K, H, history30, depth, chl, sal, temp):
    """Return a depth query and the deepest supported level of each water column.

    Input profiles have shape (25, n). K is Kd(490), H is mixed-layer depth,
    phase is the fractional year in radians. Keep depth queries independent
    so that an unavailable deep layer cannot remove a valid shallow estimate.
    """
    x = dict(x)
    # All arguments are unscaled and in physical units except for the logged optical inputs.
    one = np.ones_like(lon)
    x.update(
        lon1=np.sin(np.radians(lon)),
        lon2=np.cos(np.radians(lon)),
        sin=one * np.sin(phase),
        cos=one * np.cos(phase),
        annual=np.cos(phase - 0.172) * np.sin(np.radians(x["lat"])),
        kd=np.log(K),
        MLD=np.log(H),
        TEMP_ref=temp[4],
        SAL_ref=sal[4],
    )
    prior = x["PAR_prev7_W_m2"]
    J = prior * (-np.expm1(-K * H)) / (K * H)
    x.update(
        blueGreen=np.maximum.reduce([x["r443"], x["r490"], x["r510"]]) - x["r560"],
        violetBlue=x["r412"] - x["r443"],
        mixOptical=np.log1p(K * H),
        PARchange30=prior - history30,
        logPARmix=np.log(J),
        hy_mixed_par=np.log1p(J),
        a443_b443=x["la443"] - x["lb443"],
        b443_b560=x["lb443"] - x["lb560"],
        a443_a560=x["la443"] - x["la560"],
    )
    for pair in ["443_490", "490_510", "510_560", "665_560", "443_560", "490_560"]:
        i, j = pair.split("_")
        x["r" + pair] = x["r" + i] - x["r" + j]
    x.update(logBlueCyan=x["r443_490"], logRedGreen=x["r665_560"], reflectanceTilt=x["r490_510"])
    good = np.isfinite(chl) & (chl > 0)
    last = np.logical_and.accumulate(good, axis=0).sum(axis=0) - 1
    if np.any(last < 4):
        raise ValueError("Missing 5 m reference")
    valid = good & np.isfinite(temp) & np.isfinite(sal)
    if not valid[:5].all():
        raise ValueError("Temperature and salinity must cover the 5 m reference")
    bottom = depth[np.logical_and.accumulate(valid, axis=0).sum(axis=0) - 1]
    # Peak is based on the Chl profile alone; ties go to the shallower depth.
    c5 = interp(chl, 5.0, depth)
    peak = c5.copy()
    zp = 5.0 * one
    for z in range(10, 101, 5):
        v = interp(chl, z, depth)
        update = (depth[last] >= z) & (v > peak)
        peak[update] = v[update]
        zp[update] = z
    x.update(
        log5=np.log(c5),
        maxDepth=zp,
        logMaxOver5=np.log(peak / c5),
        hy_peak_light=np.log1p(K * zp),
        hy_peak_mld=np.arcsinh((zp - H) / 15.0),
        hy_edge_chl=np.log(interp_cap(chl, np.minimum(H, 100.0), depth, last) / c5),
    )

    def layer(z):
        # At the 5 m reference, use the near-surface temperature and salinity with zero gradients.
        v = x.copy()
        if z == 5:
            u = temp[4]
            s = sal[4]
            gt = gs = one * 0.0
        elif z <= depth[0]:
            u = temp[0]
            s = sal[0]
            gt = gs = one * np.nan
        else:
            i = np.searchsorted(depth, z)
            u = interp(temp, z, depth)
            s = interp(sal, z, depth)
            dz = depth[i] - depth[i - 1]
            gt = np.arcsinh((temp[i] - temp[i - 1]) / dz / 0.05)
            gs = np.arcsinh((sal[i] - sal[i - 1]) / dz / 0.01)
        c = interp_cap(chl, z, depth, last)
        left = interp_cap(chl, z - 10.0, depth, last)
        right = interp_cap(chl, z + 10.0, depth, last)
        optical_depth = z * K
        rel = z / H
        light = np.exp(-optical_depth)
        optical = np.minimum(optical_depth, 12.0)
        dz = z - zp
        logc = np.log(c)
        v.update(
            z=z * one,
            TEMP=u,
            SAL=s,
            dt=np.arcsinh((u - temp[4]) / 0.5),
            ds=np.arcsinh((s - sal[4]) / 0.1),
            gt=gt,
            gs=gs,
            tau=np.log1p(optical_depth),
            mix=np.log1p(rel),
            logR=logc - x["log5"],
            logC=logc,
            logChl=logc,
            lightFactor=light,
            belowMLD=np.log1p(np.maximum(0.0, rel - 1)),
            light1=np.exp(-0.5 * ((optical_depth - 1.4) / 0.65) ** 2),
            light2=np.exp(-0.5 * ((optical_depth - 3.3) / 0.85) ** 2),
            logPAR7z=np.log(prior) - optical_depth,
            thetaMLD=np.arcsinh((z - H) / 15),
            optical=optical,
            logPAR_z=np.log1p(prior) - optical,
            distanceToMax=np.arcsinh(dz / 15),
            peakWindow=np.exp(-0.5 * (dz / 15) ** 2),
            localChange=np.log(right / left),
            localBend=np.log(c / np.sqrt(right * left)),
            hy_mld_window=np.exp(-0.5 * ((z - H) / 10) ** 2),
            hy_local_par=np.log1p(prior * light),
            hy_light_anomaly=np.arcsinh((np.log(prior / J) - optical_depth) / 2),
        )
        if z == 5:
            v.update(logR=one * 0.0, logC=x["log5"], logChl=x["log5"])
        return v

    return layer, bottom


def block(a, o, day, idx):
    row, col = np.divmod(idx, 2160)
    y, x = a["iy"][row], a["ix"][col]

    def get(k):
        return np.asarray((o[k] if k in o else a[k])[row, col], dtype="float64")

    data = {k: get(k) for k in SEA + ENV}
    data["lat"] = a["lat"][row].astype(float)
    phase = day.timetuple().tm_yday * 2 * np.pi / 365.25
    return column(
        data,
        a["lon"][col].astype(float),
        phase,
        get("kd"),
        get("MLD"),
        get("PAR_prev30_W_m2"),
        a["depth"].astype(float),
        *[np.ascontiguousarray(a[k][:, y, x], dtype=np.float64) for k in ("CHL", "SAL", "TEMP")],
    )


def predict(engine, layer, bottom):
    """Combine trees and 5 m changes in log space, then average the five folds."""
    base = layer(5.0)
    # Evaluate the same 5 m reference once per pixel, then reuse at all deep output levels.
    offset = np.log10(engine.tree(base, True)) - engine.log(base)
    if offset.shape != (5, len(bottom)) or not np.isfinite(offset).all():
        raise RuntimeError("5 m reference failed")
    vals = np.full((11, len(bottom)), np.nan, dtype="float32")
    for i, z in enumerate(DEPTHS):
        ok = bottom >= z
        if not np.any(ok):
            continue
        u = layer(z)
        if not np.all(ok):
            u = {k: v[ok] for k, v in u.items()}
        L = np.log10(engine.tree(u, z <= 10))
        if z > 10:
            L = 0.5 * (L + offset[:, ok] + engine.log(u))
        vals[i, ok] = np.power(10.0, L.mean(axis=0))
        if not np.isfinite(vals[i, ok]).all() or (vals[i, ok] <= 0).any():
            raise ValueError("Non-positive or non-finite product concentration")
    return vals
