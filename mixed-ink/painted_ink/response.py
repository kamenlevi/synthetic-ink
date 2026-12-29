"""What a scan makes of a point of matter.

A CT scan does not show matter as it is. Phase contrast, the Paganin filter,
the detector's blur and the final sharpening all shape it. Together they act
like one fixed linear filter. Its strength at each wave number is

    sharpening  x  phase left over by the Paganin filter  x  blur

Its sum is 1, so mass is kept. All numbers but the blur come from the scan's
own metadata. The blur was measured by comparing two scans of the same papyrus.
"""
import numpy as np

# PHerc 0139, scan 20250728140407: 9.362 um, 113 keV, 1.2 m
DEFAULT_SCAN = dict(
    voxel_um=9.362,          # voxel size of the scan
    distance_m=1.192,        # sample to detector
    energy_kev=113.0,
    paganin=1000.0,          # delta/beta used in the reconstruction
    papyrus=1265.0,          # real delta/beta of papyrus at this energy
    sharpen=4.0,             # strength of the unsharp mask, 0 = none
    sharpen_px=1.2,          # its width in voxels
    blur_px=1.05,            # blur of detector and rotation, in voxels
)
# keyword names of the scan file -> names inside the formula
_KEYS = dict(distance_m="z", energy_kev="E", paganin="db", papyrus="true",
             sharpen="c", sharpen_px="s", blur_px="sb")


def filter_strength(f, sb=1.05, D=9.362e-6, z=1.192, E=113., db=1000., true=1265., c=4., s=1.2):
    """Strength of the scan's filter at wave number f (cycles a voxel)."""
    sharpen = 1 + c - c * np.exp(-2 * np.pi**2 * s * s * f * f)
    wavelength = 12.39842 / E * 1e-10
    x = np.pi * wavelength * z * (f / D)**2
    phase = (1 + true * x) / (1 + db * x)
    return sharpen * phase * np.exp(-2 * np.pi**2 * sb * sb * f * f)


def scan_filter(scan=None):
    """The filter of a scan, given as a dict like DEFAULT_SCAN (missing keys: default)."""
    scan = dict(scan or {})
    unknown = set(scan) - set(DEFAULT_SCAN)
    if unknown:
        raise ValueError(f"unknown scan settings {sorted(unknown)}; known: {sorted(DEFAULT_SCAN)}")
    changes = {_KEYS[k]: float(v) for k, v in scan.items() if k != "voxel_um"}
    if "voxel_um" in scan:
        changes["D"] = float(scan["voxel_um"]) * 1e-6
    return lambda f: filter_strength(f, **changes)


_cache = {}


def kernel(scan=None, r=7):
    """The filter as a cube of (2r+1)^3 voxels with sum 1."""
    key = (tuple(sorted((scan or {}).items())), r)
    if key not in _cache:
        n = 8 * r
        f = np.fft.fftfreq(n)
        R = np.sqrt(f[:, None, None]**2 + f[None, :, None]**2 + f[None, None, :]**2)
        k = np.fft.fftshift(np.fft.ifftn(scan_filter(scan)(R) * (R <= .75)).real)
        c = n // 2
        k = k[c-r:c+r+1, c-r:c+r+1, c-r:c+r+1]
        _cache[key] = (k / k.sum()).astype(np.float32)
    return _cache[key]
