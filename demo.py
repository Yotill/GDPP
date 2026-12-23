"""A fully synthetic example with one complete and one shallow water column."""

import numpy as np

from . import features, qaa


def columns():
    """Use two synthetic spectra and analytic profiles. No files are required."""
    depth = np.array(
        [
            0.50576,
            1.55586,
            2.66768,
            3.85628,
            5.14036,
            6.54303,
            8.09252,
            9.82275,
            11.77368,
            13.99104,
            16.52532,
            19.4298,
            22.75762,
            26.5583,
            30.87456,
            35.7402,
            41.18002,
            47.2119,
            53.85064,
            61.11284,
            69.02168,
            77.61116,
            86.92943,
            97.04131,
            108.03028,
        ]
    )
    rrs = np.array(
        [
            [0.0060, 0.0065, 0.0050, 0.0040, 0.0020, 0.00030],
            [0.0042, 0.0046, 0.0054, 0.0048, 0.0030, 0.00045],
        ]
    )
    optics = qaa.occci(rrs)
    x = dict(
        lat=np.array([18.0, -38.0]),
        SST=np.array([26.0, 17.0]),
        SSH=np.array([0.15, -0.08]),
        PAR_W_m2=np.array([100.0, 83.0]),
        PAR_prev7_W_m2=np.array([102.0, 81.0]),
        logDistance=np.log1p([1500.0, 130.0]),
    )
    for k, band in enumerate(features.WAVES):
        x[band] = np.log(rrs[:, k])
    for k in (1, 4):
        x[f"la{qaa.OCCCI[k]}"] = np.log(optics["at"][:, k])
        x[f"lb{qaa.OCCCI[k]}"] = np.log(optics["bbp"][:, k])
    z = depth[:, None]
    chl = [0.09, 0.42] + np.array([0.22, 0.27]) * np.exp(-0.5 * ((z - [80.0, 25.0]) / 18.0) ** 2)
    temp = x["SST"] - [0.065, 0.045] * np.maximum(z - [24.0, 15.0], 0.0)
    sal = [35.4, 34.6] + z * [0.002, -0.001]
    for profile in (chl, temp, sal):
        profile[19:, 1] = np.nan
    return features.column(
        x,
        np.array([-142.0, 165.0]),
        2 * np.pi * 125 / 365.25,
        optics["kd490"],
        np.array([24.0, 15.0]),
        np.array([99.0, 84.0]),
        depth,
        chl,
        sal,
        temp,
    )


def show(engine):
    values = features.predict(engine, *columns())
    print("Synthetic examples | picocyanobacterial chlorophyll a (mg m^-3)")
    print("depth (m)     column A     column B")
    for z, row in zip(features.DEPTHS, values):
        cells = [f"{v:12.6f}" if np.isfinite(v) else "          NA" for v in row]
        print(f"{z:9.0f}", *cells)
    print("NA = below the available input profile.")
