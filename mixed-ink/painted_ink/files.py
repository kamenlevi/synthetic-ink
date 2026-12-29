"""Read and write stacks: .npy, .npz, .tif, a folder of layer images, or OME-Zarr."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "recipes")) if f.endswith(".json"))


def _tiff():
    try:
        import tifffile
    except ImportError:
        raise SystemExit("TIFF files need one more package: pip install tifffile")
    return tifffile


def read(path):
    """-> array; stacks come as [layers, y, x]"""
    low = path.lower().rstrip("/")
    if low.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    if low.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        return z[z.files[0]]
    if low.endswith((".tif", ".tiff")):
        return _tiff().imread(path)
    if low.endswith(".zarr") or os.path.exists(os.path.join(path, ".zattrs")) or os.path.exists(os.path.join(path, "zarr.json")):
        try:
            import zarr
        except ImportError:
            raise SystemExit("Zarr stores need one more package: pip install zarr")
        z = zarr.open(path, mode="r")
        return np.asarray(z["0"] if hasattr(z, "keys") else z)      # level 0 of an OME-Zarr
    if os.path.isdir(path):
        names = sorted(f for f in os.listdir(path) if f.lower().endswith((".tif", ".tiff")))
        if names:
            return np.stack([_tiff().imread(os.path.join(path, f)) for f in names])
    raise SystemExit(f"can't read {path}: give .npy, .npz, .tif, a folder of layer .tif files or an OME-Zarr")


def read_stack(path, layers=None):
    V = read(path)
    if V.ndim != 3:
        raise SystemExit(f"{path}: need a stack [layers, y, x], found shape {V.shape}")
    if layers:
        V = V[layers[0]:layers[1]]
    if V.dtype == np.uint16:
        V = np.where(V > 0, np.maximum(V >> 8, 1), 0).astype(np.uint8)
    if V.dtype != np.uint8:
        raise SystemExit(f"{path}: need 8 or 16 bit greys, found {V.dtype}")
    return V


def write(path, a):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.endswith(".npy"):
        np.save(path, a)
    else:
        _tiff().imwrite(path, a, compression="zlib" if a.ndim == 3 else None)


def recipe(name):
    """A recipe by its name, or from a .json file of your own."""
    path = name if os.path.isfile(name) else os.path.join(HERE, "recipes", name + ".json")
    if not os.path.exists(path):
        raise SystemExit(f"no recipe '{name}'; there are {', '.join(RECIPES)}, or give a .json file")
    with open(path) as f:
        d = json.load(f)
    d = d.get("settings", d)
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
