"""Get one window of a flattened segment from the public Vesuvius Challenge store.

    python examples/fetch_piece.py 20260302000000 3685 304 --size 256 --out piece.tif
    python examples/fetch_piece.py --check          # the four shipped pieces against the public store

Only for segments of PHerc 0139 with the 9.362 um scan. The data are CC BY-NC 4.0.
"""
import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SCAN = "9.362um-1.2m-113keV-volume-20250728140407-t2.zarr/0"
HERE = os.path.dirname(os.path.abspath(__file__))


def web(path):
    with urllib.request.urlopen(HOST + path, timeout=60) as r:
        return r.read()


def store(segment):
    xml = web(f"?list-type=2&prefix=PHerc0139/segments/{segment}&delimiter=/").decode()
    found = re.findall(r"<CommonPrefixes><Prefix>(PHerc0139/segments/.*?/)</Prefix>", xml)
    if not found:
        raise SystemExit(f"segment {segment} is not in the public store")
    return f"{found[0]}surface-volumes/{SCAN}"


def fetch(segment, y, x, size=256, first=6, layers=17):
    """-> uint8 [layers, size, size]"""
    path = store(segment)
    info = json.loads(web(path + "/.zarray"))
    n, h, w = info["chunks"]
    if info["compressor"] is not None or info["dtype"] != "|u1":
        raise SystemExit("this store is packed in another way; read it with the zarr package")
    out = np.zeros((info["shape"][0], size, size), np.uint8)
    blocks = [(a, b) for a in range(y // h, (y + size - 1) // h + 1) for b in range(x // w, (x + size - 1) // w + 1)]
    with ThreadPoolExecutor(8) as pool:
        for (a, b), raw in zip(blocks, pool.map(lambda k: web(f"{path}/0/{k[0]}/{k[1]}"), blocks)):
            c = np.frombuffer(raw, np.uint8).reshape(n, h, w)
            y0, y1, x0, x1 = max(y, a * h), min(y + size, a * h + h), max(x, b * w), min(x + size, b * w + w)
            out[:, y0-y:y1-y, x0-x:x1-x] = c[:len(out), y0-a*h:y1-a*h, x0-b*w:x1-b*w]
    return out[first:first + layers]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segment", nargs="?")
    p.add_argument("y", type=int, nargs="?")
    p.add_argument("x", type=int, nargs="?")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out", default="piece.tif")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        with open(os.path.join(HERE, "pieces/SOURCES.json")) as f:
            for s in json.load(f)["pieces"]:
                V = tifffile.imread(os.path.join(HERE, "pieces", s["file"]))
                W = fetch(s["segment"], s["y"], s["x"], V.shape[1], s["first_layer"], V.shape[0])
                print(s["file"], "same bytes as the public store" if (V == W).all() else f"DIFFERS on {(V != W).mean():.2%}")
    elif a.x is None:
        p.error("give a segment, y and x, or --check")
    else:
        tifffile.imwrite(a.out, fetch(a.segment, a.y, a.x, a.size), compression="zlib")
        print("wrote", a.out)
