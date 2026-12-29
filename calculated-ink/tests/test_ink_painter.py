"""Checks with known answers. No download, no network, about a minute:  python tests/test_ink_painter.py"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ink_painter import Kinds, Painter                    # noqa: E402
from ink_painter import core as C                         # noqa: E402
from ink_painter import files as FI                       # noqa: E402
from ink_painter.face import FACE, whole_face             # noqa: E402
from ink_painter.measure import measure                   # noqa: E402
from ink_painter.strokes import lay_strokes               # noqa: E402
from ink_painter.windows import cut_outline, windows      # noqa: E402

PIECES = [FI.read_stack(os.path.join(ROOT, "examples", "papyrus", f"piece{k}.tif")) for k in (1, 2, 3, 4)]
V = PIECES[0][:, 40:200, 40:200]
P = Painter()


def outline(seed=1, share=.2, shape=(160, 160)):
    return lay_strokes(np.ones(shape, bool), np.random.default_rng(seed), share, margin=4)


def fine_along(X, f):
    return C.fine(C.shift_layers(X.astype(np.float32), (FACE - f).astype(np.float32)))


def like(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_no_ink_asked_for_changes_nothing():
    p = P.paint(V, np.zeros((160, 160), bool), 3)
    assert (p.inked == p.bare).all() and (p.key[V.min(0) > 0] == 0).all()


def test_same_seed_same_ink_other_seed_other_ink():
    m = outline()
    a, b, c = (P.paint(V, m, s, 1.).inked for s in (5, 5, 6))
    assert (a == b).all() and (a != c)[:, m].mean() > .3


def test_ink_stays_in_and_near_its_outline():
    m = outline()
    p = P.paint(V, m, 7, 2.)
    far = C.distance(m) > 24
    d = np.abs(p.inked.astype(int) - p.bare)
    assert d[:, far].max() == 0 and d[:, m].mean() > 1
    assert (p.key[m & (V.min(0) > 0)] == 1).all() and not (p.key == 0)[C.distance(m) < 20].any()


def test_the_papyrus_keeps_its_fibres():
    f = whole_face(V)[0]
    a, b = fine_along(V, f), fine_along(P.paint(V, outline(), 8, 1.).bare, f)
    front, back = (like(a[k, 20:-20, 20:-20], b[k, 20:-20, 20:-20]) for k in (slice(1, 8), slice(11, 15)))
    assert .75 < front < .92 and back > .98, (front, back)


def test_the_least_change_gives_the_wanted_statistics():
    H, S = P.kinds.mean_bare["0139"], P.kinds.mean_ink["0009B"]
    A = C.least_change(H, S)
    got = A @ H @ np.conj(np.swapaxes(A, -1, -2))
    w = np.linalg.eigvalsh(S)
    assert np.abs(got - S).max() < 1e-3 * w.max()
    assert np.abs(C.least_change(H, H) - np.eye(17)).max() < 1e-3


def test_kinds():
    K = Kinds()
    assert len(K) == 887 and {s: int((K.scroll == s).sum()) for s in K.scrolls} == {"0139": 556, "0009B": 306, "0841": 25}
    for k in (0, 300, 886):
        a = K.own_change(k)
        assert a.shape == (24, 13, 17, 17) and np.allclose(a, np.conj(np.swapaxes(a, -1, -2)))


def test_layers_there_and_back():
    up = np.full((160, 160), 1.3, np.float32)
    back = C.shift_layers(C.shift_layers(V.astype(np.float32), up), -up)
    assert like(back[4:12], V[4:12]) > .97


def test_what_is_painted_is_measured_again():
    """paint strong ink of one scroll on bare papyrus, measure it like real ink, and find that scroll's change again"""
    pairs, n = [], 0
    for k, W in enumerate(PIECES):
        for y in (0, 96):
            for x in (0, 96):
                X = W[:, y:y + 160, x:x + 160]
                p = P.paint(X, outline(n, .25), n, 3., scrolls=["0009B"])
                pairs.append((p.inked, p.key))
                n += 1
    m = measure(pairs, "again")
    got = Painter(m).mean_change("again")
    want = P.mean_change("0009B")
    a, b = (np.einsum("yxaa->a", q.real)[2:15] for q in (got, want))
    assert len(m) >= 12 and like(a, b) > .6, (len(m), like(a, b))


def test_holes_stay_holes():
    X = V.copy()
    X[:, 60:70, 30:90] = 0
    p = P.paint(X, outline(2), 1, 1.)
    assert not p.inked[:, 60:70, 30:90].any() and (p.key[60:70, 30:90] == 255).all()


def test_windows_and_cut_outlines():
    got = list(windows(PIECES, 3, 128, seed=4))
    assert len(got) == 3 and all(x.shape == (17, 128, 128) and (y == 1).sum() > 300 for x, _, y, _ in got)
    L = np.zeros((600, 600), np.uint8)
    L[100:500, 200:260] = 1
    m = cut_outline([L], np.random.default_rng(0), 160)
    assert m.shape == (160, 160) and .08 < m.mean() < .5


def test_wrong_input_is_named():
    for bad in (V[:16], V.astype(np.float32)):
        try:
            P.paint(bad, outline())
        except ValueError:
            continue
        raise AssertionError("no error")


def test_command_line():
    with tempfile.TemporaryDirectory() as t:
        e = os.path.join(ROOT, "examples")
        subprocess.run([sys.executable, "-m", "ink_painter", "paint", f"{e}/papyrus/piece1.tif", f"{e}/outline.tif", "-n", "2", "--out", t], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        a, b = (np.load(f"{t}/{k:03d}/inked.npy") for k in (0, 1))
        assert a.shape == (17, 256, 256) and (a != b).any()


if __name__ == "__main__":
    T = [(k, f) for k, f in list(globals().items()) if k.startswith("test_")]
    for name, f in T:
        f()
        print("ok  ", name[5:].replace("_", " "), flush=True)
    print(len(T), "checks, all good")
