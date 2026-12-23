"""Six-band QAA-v6 optical predictors used by GDPP_Cyrano.

Based on Z. P. Lee's QAA-v6 (IOCCG) and the 2015 MATLAB implementation by
Jianwei Wei. Only the quantities used in the daily reconstruction are retained.
See docs/inputs.md for spectral conventions and coefficient sources.
"""

import numpy as np

OCCCI = (412, 443, 490, 510, 560, 665)
_WL = np.array(OCCCI, dtype=np.float64)

# Pure-water coefficients in m^-1 at the six fixed wavelengths. These are
# the cubic spline evaluations used in the reference processing pipeline.
_AW = np.array([0.003081149860540326, 0.004928069851393195, 0.0132, 0.0302, 0.0619, 0.429])
_BBW = np.array(
    [0.002826243785393864, 0.0020640683692735914, 0.001335, 0.001125, 0.00075, 0.000357]
)
_AW670, _BBW670 = 0.439, 0.000346


def occci(rrs):
    """Calculate absorption, particle backscattering and screened Kd(490).

    Input is above-water remote-sensing reflectance (sr^-1), with the
    wavelengths in OCCCI on the last axis. Optical coefficients are in m^-1.
    The valid mask applies to Kd(490). The ocean loader also checks the
    443 and 560 nm coefficients before taking logarithms.
    """
    x = np.asarray(rrs, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] != len(OCCCI):
        raise ValueError(f"Expected reflectance at {OCCCI} nm on the last axis.")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sub = x / (0.52 + 1.7 * x)
        u = (-0.089 + np.sqrt(0.089**2 + 4 * 0.1245 * sub)) / (2 * 0.1245)
        blue, cyan, green, red = (sub[..., k] for k in (1, 2, 4, 5))

        # The 665 nm band supplies the red signal. QAA uses the 670 nm
        # pure-water coefficients and reference wavelength for that branch.
        low_red = x[..., 5] < 0.0015
        chi = np.log10((blue + cyan) / (green + 5 * red**2 / cyan))
        a_green = _AW[4] + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi**2)
        a_red = _AW670 + 0.39 * (red / (blue + cyan)) ** 1.14
        a_ref = np.where(low_red, a_green, a_red)
        u_ref = np.where(low_red, u[..., 4], u[..., 5])
        w_ref = np.where(low_red, _WL[4], 670.0)
        bbw_ref = np.where(low_red, _BBW[4], _BBW670)
        bp_ref = u_ref * a_ref / (1 - u_ref) - bbw_ref
        eta = 2 * (1 - 1.2 * np.exp(-0.9 * blue / green))
        bbp = bp_ref[..., None] * (w_ref[..., None] / _WL) ** eta[..., None]
        bb = bbp + _BBW
        absorption = (1 - u) * bb / u
        a490 = absorption[..., 2]
        kd490 = 1.15 * a490 + 4.18 * (1 - 0.52 * np.exp(-10.8 * a490)) * bb[..., 2]
        valid = (
            np.all(np.isfinite(x) & (x > 0), axis=-1)
            & np.isfinite(kd490)
            & (kd490 > 0)
            & (bbp[..., 2] >= 0)
            & (a490 - _AW[2] >= 0)
        )
    return {"at": absorption, "bbp": bbp, "kd490": np.where(valid, kd490, np.nan), "valid": valid}
