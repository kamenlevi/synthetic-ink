"""Build a small library of real ink on your own disk.

Nothing of it is shipped. `places.json` holds addresses only: which segment, which
row and column. From the public Vesuvius Challenge store the program loads

  * the coarse CT layers of that place (about 9 um), and
  * the ink map that was made from a much finer scan of the same papyrus (2.4 um).

The map says where the ink is. The coarse layers are what gets laid on new papyrus.
Scans and maps: CC BY-NC 4.0, see https://scrollprize.org/data
"""
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .cuts import distance
from .realink import BARE, INK, LAYERS, Donor, fibre_direction, sheet_face, smooth_face

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HERE = os.path.dirname(os.path.abspath(__file__))
UM = 9.362                        # every donor is brought to this pixel
SIZE = 160                        # px of a donor's crop
MARGIN = 64                       # px of the ink map read round a crop, to see whole letters
LIMIT = 1.9e9                     # bytes one run may load


class Web:
    """Reads parts of files in the public store and counts the bytes."""

    def __init__(self, limit=LIMIT):
        self.bytes = 0
        self.limit = limit
        self.seen = {}
        self.lock = threading.RLock()

    def get(self, path, a=None, b=None):
        """-> bytes a to b of a file (or all), None if there is no such file"""
        ask = urllib.request.Request(HOST + urllib.parse.quote(path, safe="/?=&"))
        if a is not None:
            ask.add_header("Range", f"bytes={a}-{b - 1}")
        for tries in range(4):
            if self.bytes > self.limit:
                raise SystemExit(f"stopped: {self.bytes / 1e9:.1f} GB loaded, that is the limit")
            try:
                with urllib.request.urlopen(ask, timeout=60) as r:
                    d = r.read()
                self.bytes += len(d)
                return d
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except OSError:
                pass
            time.sleep(1 + tries)
        raise SystemExit(f"the public store does not answer: {path}")

    def once(self, path, make=None):
        """loaded (or made) once, then remembered"""
        with self.lock:
            if path not in self.seen:
                self.seen[path] = make() if make else self.get(path)
            return self.seen[path]

    def folders(self, prefix):
        x = self.once(f"?list-type=2&delimiter=/&prefix={prefix}").decode()
        return re.findall(r"<CommonPrefixes><Prefix>([^<]*)", x)

    def files(self, prefix):
        x = self.once(f"?list-type=2&delimiter=/&prefix={prefix}").decode()
        return re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)", x)


class _Part(io.RawIOBase):
    """A far file that tifffile can open: only the blocks it asks for are loaded."""

    def __init__(self, web, path, size, block=1 << 17):
        self.web, self.path, self.size, self.block = web, path, size, block
        self.at, self.have = 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, how=0):
        self.at = to + (0, self.at, self.size)[how]
        return self.at

    def read(self, n=-1):
        n = max(0, self.size - self.at if n < 0 else min(n, self.size - self.at))
        if not n:
            return b""
        B, out = self.block, b""
        for k in range(self.at // B, (self.at + n - 1) // B + 1):
            if k not in self.have:
                self.have[k] = self.web.get(self.path, k * B, min(self.size, (k + 1) * B))
            out += self.have[k]
        i = self.at % B
        self.at += n
        return out[i:i + n]


# ---------------------------------------------------------------- the coarse layers

def _cubic(f):
    return (-.5*f**3 + f**2 - .5*f, 1.5*f**3 - 2.5*f**2 + 1, -1.5*f**3 + 2*f**2 + .5*f, .5*f**3 - .5*f**2)


def _layer_weights(n, um, first):
    """17 layers of 9.362 um out of n layers of `um`, both counted from the middle of the stack (13.5 of 28)"""
    W = np.zeros((LAYERS, n), np.float64)
    for r, j in enumerate(range(first, first + LAYERS)):
        c = (n - 1) / 2 + (j - 13.5) * UM / um
        a = int(np.floor(c))
        for k, w in zip(range(a - 1, a + 3), _cubic(c - a)):
            W[r, min(max(k, 0), n - 1)] += w
    return W.astype(np.float32)


def _tiles(web, store, meta, y0, y1, x0, x1, threads):
    """all layers of a box -> [layers, y, x]"""
    n, h, w = meta["chunks"]
    if meta["compressor"] is not None or meta["dtype"] != "|u1" or n != meta["shape"][0]:
        raise SystemExit("this store is packed in another way than expected")
    out = np.zeros((n, y1 - y0, x1 - x0), np.uint8)
    boxes = [(a, b) for a in range(max(0, y0) // h, (y1 - 1) // h + 1) for b in range(max(0, x0) // w, (x1 - 1) // w + 1)]
    sep = meta.get("dimension_separator", ".")
    load = lambda k: web.get(f"{store}/" + sep.join(("0", str(k[0]), str(k[1]))))
    with ThreadPoolExecutor(threads) as pool:
        for (a, b), raw in zip(boxes, pool.map(load, boxes)):
            if raw is None:
                continue
            c = np.frombuffer(raw, np.uint8).reshape(n, h, w)
            r0, r1, c0, c1 = max(y0, a*h), min(y1, a*h + h), max(x0, b*w), min(x1, b*w + w)
            out[:, r0-y0:r1-y0, c0-x0:c1-x0] = c[:, r0-a*h:r1-a*h, c0-b*w:c1-b*w]
    return out


def read_layers(web, store, y, x, um, first=6, size=SIZE, threads=8):
    """17 layers at row y, column x (px of 9.362 um) -> uint8 [17, size, size]"""
    meta = json.loads(web.once(store + "/.zarray"))
    if abs(um / UM - 1) < .001:                          # the same pixel: the bytes as they are
        return _tiles(web, store, meta, y, y + size, x, x + size, threads)[first:first + LAYERS]
    place = lambda a: ((a + np.arange(size) + .5) * UM / um - .5)
    ys, xs = place(y), place(x)
    y0, x0 = int(ys[0]) - 2, int(xs[0]) - 2
    A = _tiles(web, store, meta, y0, int(ys[-1]) + 4, x0, int(xs[-1]) + 4, threads)
    W = _layer_weights(len(A), um, first)
    A = (W @ A.reshape(len(A), -1).astype(np.float32)).reshape(LAYERS, *A.shape[1:])
    mx, my = np.meshgrid((xs - x0).astype(np.float32), (ys - y0).astype(np.float32))
    return np.clip(np.rint(np.stack([cv2.remap(a, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT) for a in A])), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the ink map

def open_map(web, folder, name):
    import tifffile
    found = [(k, int(n)) for k, n in web.files(folder + "ink-detection/") if name in k and k.endswith(".tif")]
    if not found:
        raise SystemExit(f"no ink map '{name}' under {folder}")
    path, size = found[0]
    return path, tifffile.TiffFile(_Part(web, path, size)).pages[0]


def read_map(web, ink_map, height, width, y, x, size, threads=4):
    """The fine ink map, brought to the coarse px: rows y to y + size of a render of height x width px."""
    path, page = ink_map
    fy, fx = page.shape[0] / height, page.shape[1] / width
    y0, y1, x0, x1 = (int(round(v)) for v in (y * fy, (y + size) * fy, x * fx, (x + size) * fx))
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    h, w = page.tilelength, page.tilewidth
    across = (page.shape[1] + w - 1) // w
    boxes = [(a, b) for a in range(max(0, y0) // h, (min(y1, page.shape[0]) - 1) // h + 1) for b in range(max(0, x0) // w, (min(x1, page.shape[1]) - 1) // w + 1)]
    boxes = [(a, b) for a, b in boxes if page.databytecounts[a * across + b]]

    def load(k):
        i = k[0] * across + k[1]
        a = page.dataoffsets[i]
        return np.squeeze(page.decode(web.get(path, a, a + page.databytecounts[i]), i)[0])
    with ThreadPoolExecutor(threads) as pool:
        for (a, b), t in zip(boxes, pool.map(load, boxes)):
            r0, r1, c0, c1 = max(y0, a*h), min(y1, a*h + t.shape[0]), max(x0, b*w), min(x1, b*w + t.shape[1])
            out[r0-y0:r1-y0, c0-x0:c1-x0] = t[r0-a*h:r1-a*h, c0-b*w:c1-b*w]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def marks_from_map(t, sure=208):
    """Ink map 0 to 255 -> 1 sure ink, 2 sure bare, 0 not sure.

    Ink: joined px of 128 or more, 120 to 60,000 px, half of them `sure` or more; less 2 px at the rim.
    Bare: 24 px or more from anything over 64."""
    out = np.zeros(t.shape, np.uint8)
    out[distance(t >= 64) >= 24] = BARE
    n, label, stat, _ = cv2.connectedComponentsWithStats((t >= 128).astype(np.uint8), connectivity=8)
    ink = np.zeros(t.shape, bool)
    for i in range(1, n):
        if 120 <= stat[i, 4] <= 60000:
            x, y, w, h = stat[i, :4]
            s = np.s_[y:y + h, x:x + w]
            m = label[s] == i
            if np.median(t[s][m]) >= sure:
                ink[s] |= m
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    out[cv2.erode(ink.astype(np.uint8), cross, iterations=2) > 0] = INK
    return out


# ---------------------------------------------------------------- donors

def make_donor(stack, marks, source=""):
    """-> Donor, or None where there is too little ink, bare papyrus or face to use it"""
    marks = np.where((stack > 0).all(0), marks, 0).astype(np.uint8)
    ink, bare = marks == INK, marks == BARE
    if ink.sum() < 700 or bare.sum() < 2500:
        return None
    f, ok = sheet_face(stack, 8.)
    if ok[ink].mean() < .85 or ok[bare].mean() < .8:
        return None
    f = smooth_face(f, ok)
    return Donor(stack, f, marks, fibre_direction(stack, f, bare), source)


def fetch_donor(web, place, scrolls):
    s = scrolls[place["scroll"]]
    folder = [f for f in web.folders(f"{s['folder']}/segments/{place['segment']}") if place["segment"] in f][0]
    store = f"{folder}surface-volumes/{s['layers']}/0"
    y, x = place["y"], place["x"]
    stack = read_layers(web, store, y, x, s["um"], s["first_layer"])
    ink_map = web.once(("map", folder), lambda: open_map(web, folder, s["ink_map"]))
    _, H, W = json.loads(web.once(store + "/.zarray"))["shape"]
    k = UM / s["um"] if abs(s["um"] / UM - 1) >= .001 else 1.
    # the two renders are a few px apart; `shift` was measured for every place
    t = read_map(web, ink_map, H / k, W / k, y + place["shift"][0] - MARGIN, x + place["shift"][1] - MARGIN, SIZE + 2 * MARGIN)
    marks = marks_from_map(t, s["sure"])[MARGIN:-MARGIN, MARGIN:-MARGIN]
    return make_donor(stack, marks, f"{s['folder']}/{place['segment']}/{y}/{x}")


def own_donors(stack, ink_map, name, most=200):
    """Crops of a stack you have marked yourself, wherever there is enough sure ink and bare papyrus."""
    if stack.shape[0] != LAYERS or stack.shape[1:] != ink_map.shape:
        raise SystemExit(f"{name}: need {LAYERS} layers and an ink map of the same size")
    marks, out, taken = marks_from_map(ink_map), [], []
    points = np.argwhere(marks == INK)
    for y, x in points[np.random.default_rng(0).permutation(len(points))[:4000]]:
        if len(out) >= most:
            break
        if any(max(abs(y - a), abs(x - b)) < 56 for a, b in taken):
            continue
        y0, x0 = (int(np.clip(c - SIZE // 2, 0, n - SIZE)) for c, n in zip((y, x), ink_map.shape))
        s = np.s_[y0:y0 + SIZE, x0:x0 + SIZE]
        d = make_donor(stack[(slice(None),) + s], marks[s], f"{name}/own/{y0}/{x0}")
        if d is not None:
            out.append(d)
            taken.append((y, x))
    return out


def places(path=None):
    with open(path or os.path.join(HERE, "places.json")) as f:
        return json.load(f)


def save(path, donors):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, stack=np.stack([d.stack for d in donors]), face=np.stack([d.face for d in donors]).astype(np.float32),
                        marks=np.stack([d.marks for d in donors]), fibres=np.array([d.fibres for d in donors], np.float32),
                        source=np.array([d.source for d in donors]))


def load(path):
    if not os.path.exists(path):
        raise SystemExit(f"no library at {path}. Build one first: python -m painted_ink bank --out {path}")
    z = np.load(path, allow_pickle=False)
    z = {k: z[k] for k in z.files}
    return [Donor(z["stack"][i], z["face"][i], z["marks"][i], float(z["fibres"][i]), str(z["source"][i])) for i in range(len(z["stack"]))]
