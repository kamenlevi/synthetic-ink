"""Command line. See `python -m painted_ink -h`."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import face as FA
from . import files as FI
from . import ink, library, newshape, realink, strokes


def _common(a):
    r = FI.recipe(a.recipe)
    if a.scan:
        with open(a.scan) as f:
            r["scan"] = json.load(f)
    for k in ("thr", "mid", "side", "face", "strength"):
        if getattr(a, k) is not None:
            r[k] = getattr(a, k)
    return r


def _write(a, folder, **stacks):
    for name, x in stacks.items():
        FI.write(os.path.join(folder, f"{name}.{a.format}"), x)


# ---------------------------------------------------------------- real ink

def _library(a):
    d = library.load(a.bank)
    if a.scroll:
        d = [e for e in d if e.scroll.endswith(a.scroll)]
    if len(d) < 4:
        raise SystemExit("the library holds too little ink for that; build a larger one with `bank -n`")
    return d


def _place(a, path):
    """a bare stack with the written side towards high layers, as the library's stacks are"""
    V = FI.read_stack(path, a.layers)
    if len(V) != realink.LAYERS:
        raise SystemExit(f"{path} has {len(V)} layers; choose {realink.LAYERS} with the sheet near the middle: --layers FROM TO")
    return V[::-1] if a.side == -1 else V


def _turned(a, laid):
    back = (lambda V: V[::-1]) if a.side == -1 else (lambda V: V)
    return dict(inked=back(laid.inked), twin=back(laid.twin), key=laid.key)


def cmd_bank(a):
    book = library.places(a.places)
    rows = [p for p in book["places"] if not a.scroll or p["scroll"].endswith(a.scroll)][:a.n]
    web, donors = library.Web(), []
    with ThreadPoolExecutor(6) as pool:
        for i, d in enumerate(pool.map(lambda p: library.fetch_donor(web, p, book["scrolls"]), rows)):
            if d is not None:
                donors.append(d)
            print(f"\r{i + 1} of {len(rows)} places, {len(donors)} with good ink, {web.bytes / 1e6:.0f} MB loaded", end="", flush=True)
    print()
    for stack, marks in a.own or []:
        V, m = FI.read_stack(stack), FI.read(marks)
        found = library.own_donors(V, m, os.path.basename(stack).split(".")[0])
        donors += found
        print(f"{len(found)} places from {stack}")
    if not donors:
        raise SystemExit("no ink found")
    library.save(a.out, donors)
    n = {s: sum(d.scroll == s for d in donors) for s in sorted({d.scroll for d in donors})}
    print("library:", ", ".join(f"{k} {v}" for k, v in n.items()), "->", a.out)


def cmd_paint(a):
    V, o = _place(a, a.stack), FI.read(a.outline) > 0
    if o.shape != V.shape[1:]:
        raise SystemExit(f"stack {V.shape[1:]} and outline {o.shape} differ in size")
    gone = (V == 0).all(0)
    if gone.any():
        print(f"note: {gone.mean():.1%} of the stack has no data; nothing is laid there, the key is 255")
    laid, used = newshape.paint(V, o, _library(a), np.random.default_rng(a.seed))
    if laid is None:
        raise SystemExit("this outline could not be covered; try another --seed or a larger library")
    _write(a, a.out, **_turned(a, laid))
    with open(os.path.join(a.out, "ink_from.json"), "w") as f:
        json.dump(dict(patches=used), f, indent=1)
    print(f"real ink on {int((laid.key == 1).sum())} of {int(o.sum())} px of the outline, {len(used)} patches")
    print(f"wrote inked, twin, key and ink_from.json to {a.out}")


def cmd_windows(a):
    rng, lib = np.random.default_rng(a.seed), _library(a)
    pieces = [(p, _place(a, p)) for p in a.pieces]
    masks = [FI.read(m) > 0 for m in a.allowed] if a.allowed else [None] * len(pieces)
    if len(masks) != len(pieces):
        raise SystemExit("give one --allowed mask for every piece")
    s = library.SIZE if a.strokes == "moved" else a.size
    if min(min(V.shape[1:]) for _, V in pieces) < s:
        raise SystemExit(f"every piece must be {s} px or more on a side")
    rows, tries = [], 0
    while len(rows) < a.n and tries < 20 * a.n:
        tries += 1
        i = int(rng.integers(len(pieces)))
        name, V = pieces[i]
        y, x = int(rng.integers(0, V.shape[1] - s + 1)), int(rng.integers(0, V.shape[2] - s + 1))
        W = V[:, y:y+s, x:x+s]
        free = W.min(0) > 0
        if masks[i] is not None:
            free &= masks[i][y:y+s, x:x+s]
        if free.mean() < .98 or realink.sheet_face(W)[1].mean() < .6:
            continue
        if a.strokes == "moved":
            laid, used = realink.paint_moved(W, lib, rng)
        else:
            laid, used = newshape.paint(W, strokes.lay_strokes(free, rng, a.share, scale=a.scale), lib, rng)
        if laid is None or (laid.key == 1).sum() < 300:
            continue
        for kind, q in _turned(a, laid).items():
            FI.write(os.path.join(a.out, kind, f"{len(rows):05d}.{a.format}"), q)
        rows.append(dict(window=len(rows), piece=os.path.basename(name.rstrip("/")), y=y, x=x, ink_px=int((laid.key == 1).sum()), ink_from=used))
        print(f"\r{len(rows)} of {a.n}", end="", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "windows.json"), "w") as f:
        json.dump(dict(strokes=a.strokes, seed=a.seed, windows=rows), f, indent=1)
    print(f"\r{len(rows)} windows of {s} px, each inked and as its twin, in {a.out}" + ("" if len(rows) == a.n else f" (asked for {a.n}; not enough room, or no face)"))


# ---------------------------------------------------------------- the calculated film

def cmd_film(a):
    V, o = FI.read_stack(a.stack, a.layers), FI.read(a.outline)
    o = o > 0 if o.dtype != bool else o
    inked, key, film, _ = ink.paint(V, o, _common(a), a.seed)
    _write(a, a.out, inked=inked, twin=V, key=key, film=film.astype(np.float32))
    print(f"film laid on {int((key == 1).sum())} px, no face found on {int((o & (key != 1)).sum())} px of the outline")
    print(f"wrote inked, twin, key and film to {a.out}")


def cmd_look(a):
    V = FI.read_stack(a.stack, a.layers)
    r = ink.settings(_common(a))
    t = FA.grey_threshold(V)
    print(f"stack {V.shape}, no data on {(V == 0).mean():.1%}")
    print("suggested --thr:", "no two clear peaks in the grey histogram, set it by eye" if t is None else f"{t:.1f}")
    prof = [float(l[l > 0].mean()) if (l > 0).any() else 0. for l in V]
    print("mean grey by layer:", " ".join(f"{v:.0f}" for v in prof))
    for kind in ("threshold", "halfway"):
        f = ink.find_face(V, dict(r, face=kind))
        ok = np.isfinite(f)
        q = np.percentile(f[ok], (10, 50, 90)) if ok.any() else (np.nan,) * 3
        print(f"--face {kind:9s} found on {ok.mean():.0%} of the px, at layer {q[1]:.1f} (tenths {q[0]:.1f} to {q[2]:.1f})")


def main():
    p = argparse.ArgumentParser(prog="painted_ink", description="Lay real ink on real bare papyrus of a CT scan, with an exact answer key.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def out(q):
        q.add_argument("--out", required=True)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--format", choices=("tif", "npy"), default="npy")

    def scan(q):
        q.add_argument("--layers", type=int, nargs=2, metavar=("FROM", "TO"), help="use only these layers of the stack")
        q.add_argument("--side", type=int, choices=(1, -1), help="1: written face towards high layers (default), -1: towards low ones")

    def bank(q):
        q.add_argument("--bank", default="bank.npz", help="your library, made by `bank` (default: bank.npz)")
        q.add_argument("--scroll", help="ink of one scroll only: 0139, 0841 or 0009B")

    def film(q):
        q.add_argument("--recipe", default="film", help=f"{', '.join(FI.RECIPES)}, or a .json file (default: film)")
        q.add_argument("--scan", help="a .json file with your scan's numbers (default: PHerc 0139's scan)")
        q.add_argument("--thr", type=float, help="grey half way between air and papyrus")
        q.add_argument("--mid", type=float, help="layer near which the sheet is sought")
        q.add_argument("--strength", type=float, help="1 = as the recipe, .5 = half as strong, 0 = nothing")
        q.add_argument("--face", choices=("threshold", "halfway"), help="how the face is found; halfway for crowded rolls")

    q = sub.add_parser("bank", help="build the library of real ink from public scans and public ink maps")
    q.add_argument("--out", default="bank.npz")
    q.add_argument("-n", type=int, default=10**6, help="only the first n places (default: all)")
    q.add_argument("--scroll", help="one scroll only: 0139, 0841 or 0009B")
    q.add_argument("--places", help="a list of addresses of your own, in the form of painted_ink/places.json")
    q.add_argument("--own", nargs=2, action="append", metavar=("STACK", "INKMAP"), help="add ink you have marked yourself: 17 layers and a map, 0 bare to 255 ink")
    q.set_defaults(run=cmd_bank)

    q = sub.add_parser("paint", help="any outline on a bare stack, with real ink; inked stack, twin without ink and answer key out")
    q.add_argument("stack")
    q.add_argument("outline")
    out(q), scan(q), bank(q)
    q.set_defaults(run=cmd_paint)

    q = sub.add_parser("windows", help="a set of training windows out of bare pieces")
    q.add_argument("pieces", nargs="+")
    q.add_argument("--strokes", choices=("shapes", "moved"), default="shapes", help="shapes: new outlines drawn by lot (default); moved: whole real strokes with their old surroundings")
    q.add_argument("--allowed", nargs="+", help="one mask a piece: windows only where it is not 0")
    q.add_argument("-n", type=int, default=20)
    q.add_argument("--size", type=int, default=192, help="px of a window with new shapes (moved strokes: always 160)")
    q.add_argument("--share", type=float, default=.12, help="share of a window to be inked with new shapes")
    q.add_argument("--scale", type=float, default=1., help="size of new shapes: 9.362 / your voxel size in um")
    out(q), scan(q), bank(q)
    q.set_defaults(run=cmd_windows)

    q = sub.add_parser("film", help="the weaker second choice, for scans without any marked ink: a calculated film")
    q.add_argument("stack")
    q.add_argument("outline")
    out(q), scan(q), film(q)
    q.set_defaults(run=cmd_film)

    q = sub.add_parser("look", help="help to set the tool for your scan: threshold, face, layers")
    q.add_argument("stack")
    scan(q), film(q)
    q.set_defaults(run=cmd_look)

    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
