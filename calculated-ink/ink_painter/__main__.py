"""Command line. See `python -m ink_painter -h`."""
import argparse
import json
import os

import numpy as np

from . import files as FI
from .kinds import Kinds
from .painter import Painter
from .windows import windows


def _painter(a):
    return Painter(Kinds(a.kinds) if a.kinds else None)


def cmd_paint(a):
    V, m = FI.read_stack(a.stack, a.layers, a.side), FI.read(a.outline) > 0
    back = (lambda X: X[::-1]) if a.side == -1 else (lambda X: X)
    P, notes = _painter(a), []
    for n in range(a.n):
        p = P.paint(V, m, a.seed + n, a.strength, scrolls=a.scrolls)
        to = os.path.join(a.out, f"{n:03d}") if a.n > 1 else a.out
        FI.write(os.path.join(to, f"inked.{a.format}"), back(p.inked))
        FI.write(os.path.join(to, f"bare.{a.format}"), back(p.bare))
        FI.write(os.path.join(to, f"key.{a.format}"), p.key)
        notes.append(dict(seed=a.seed + n, **p.info))
    with open(os.path.join(a.out, "ink.json"), "w") as f:
        json.dump(notes, f, indent=1)
    print(f"{a.n} new ink{'s' if a.n > 1 else ''} on {int((p.key == 1).sum())} px; wrote inked, bare, key and ink.json to {a.out}")


def cmd_windows(a):
    stacks = [FI.read_stack(p, a.layers, a.side) for p in a.papyrus]
    maps = [FI.read(p) for p in a.maps] if a.maps else None
    X, B, Y, I = [], [], [], []
    for n, (x, b, y, i) in enumerate(windows(stacks, a.n, a.size, a.seed, maps, a.strength, _painter(a), scale=a.scale, scrolls=a.scrolls)):
        X.append(x), B.append(b), Y.append(y), I.append(i)
        print(f"\r{n + 1} of {a.n}", end="", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, inked=np.stack(X), bare=np.stack(B), key=np.stack(Y), notes=json.dumps(I))
    print(f"\r{a.n} windows of 17 x {a.size} x {a.size} px -> {a.out} (inked, bare, key: 1 ink, 0 bare, 255 not sure)")


def main():
    p = argparse.ArgumentParser(prog="ink_painter", description="Calculated ink on real bare papyrus: every stroke new, with an answer key.")
    sub = p.add_subparsers(dest="do", required=True)

    def common(q):
        q.add_argument("--layers", type=int, nargs=2, metavar=("FROM", "TO"), help="17 layers of a thicker stack, the sheet in the middle")
        q.add_argument("--side", type=int, choices=(1, -1), default=1, help="-1 if the written side looks to low layer numbers")
        q.add_argument("--strength", type=float, help="1 = ordinary ink; without it by lot from .7 to 3.5")
        q.add_argument("--scrolls", nargs="+", help="only kinds of ink from these scrolls: 0139 0009B 0841")
        q.add_argument("--kinds", help="a folder with kinds you measured yourself")
        q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("paint", help="paint one outline on one piece of bare papyrus")
    q.add_argument("stack"), q.add_argument("outline")
    q.add_argument("-n", type=int, default=1, help="that many different inks in the same outline")
    q.add_argument("--out", default="out"), q.add_argument("--format", choices=("npy", "tif"), default="npy")
    common(q), q.set_defaults(run=cmd_paint)
    q = sub.add_parser("windows", help="training windows with an answer key")
    q.add_argument("papyrus", nargs="+", help="stacks of bare papyrus")
    q.add_argument("--maps", nargs="+", help="your label maps (1 ink, 0 bare, 255 not sure) for the outlines")
    q.add_argument("-n", type=int, default=20), q.add_argument("--size", type=int, default=128)
    q.add_argument("--scale", type=float, default=1., help="size of the made-up pen strokes: 9.362 / your voxel size in um")
    q.add_argument("--out", default="windows.npz")
    common(q), q.set_defaults(run=cmd_windows)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
