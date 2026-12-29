"""Known answers. Run: python tests/test_painted_ink.py   (or: pytest)"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from painted_ink import cuts, files, ink, library, newshape, realink  # noqa: E402

FLAT = dict(vary=0, edge=0, soak=0)


def sheet():
    """a flat sheet of grey 115 in air of grey 45, and a square outline"""
    V = np.full((17, 96, 96), 45, np.uint8)
    V[4:10] = 115
    m = np.zeros((96, 96))
    m[30:66, 30:66] = 1
    return V, m


def test_face_lies_where_the_sheet_ends():
    V, m = sheet()
    f = ink.change(V, m, **FLAT)[2]
    assert abs(np.nanmean(f) - (9 + (115 - 78) / 70)) < .15


def test_mass_is_kept():
    V, m = sheet()
    d, M, _ = ink.change(V, m, **FLAT)
    assert abs(d.sum() / M.sum() - 1) < .02


def test_twice_the_mass_is_twice_the_change():
    V, m = sheet()
    a, b = (ink.change(V, m, mass=x, **FLAT)[0] for x in (25., 50.))
    assert np.abs(b - 2 * a).max() < 1e-3


def test_no_ink_changes_no_byte():
    V, m = sheet()
    assert (ink.paint(V, np.zeros((96, 96)))[0] == V).all()
    assert (ink.paint(V, m, mass=0.)[0] == V).all()


def test_ten_px_beside_the_stroke_every_byte_is_kept():
    V, m = sheet()
    far = np.ones((96, 96), bool)
    far[20:76, 20:76] = False
    q, key, _, _ = ink.paint(V, m)
    assert (q[:, far] == V[:, far]).all() and (key[far] == 0).all()


def test_upside_down_gives_the_same_change_upside_down():
    V, m = sheet()
    a = ink.change(V, m, seed=1, vary=0, soak=0)[0]
    b = ink.change(V[::-1], m, seed=1, vary=0, soak=0, side=-1, mid=8.5)[0]
    assert np.abs(a - b[::-1]).max() < .05


def test_key_tells_the_truth_on_real_papyrus():
    V = files.read_stack(os.path.join(ROOT, "examples/pieces/piece1.tif"))
    o = files.read(os.path.join(ROOT, "examples/outline.tif")) > 0
    q, key, _, _ = ink.paint(V, o, files.recipe("film"), 7)
    assert (q[:, key == 0] == V[:, key == 0]).all()      # key 0 = nothing changed
    assert (key[~o] != 1).all()                          # ink is only claimed inside the outline


def test_same_bytes_as_the_program_that_was_tested():
    """tested.json holds check sums made by the older program of the teaching tests."""
    with open(os.path.join(ROOT, "tests/tested.json")) as f:
        cases = json.load(f)
    o = files.read(os.path.join(ROOT, "examples/outline.tif")) > 0
    for c in cases:
        V = files.read_stack(os.path.join(ROOT, "examples/pieces", c["piece"]))
        q = ink.paint(V, o, files.recipe(c["recipe"]), c["seed"])[0]
        same = hashlib.sha256(q.tobytes()).hexdigest() == c["sha256"]
        # another processor or scipy may round a few greys the other way
        d = q.astype(int) - V
        assert same or (np.abs(d.sum((1, 2)) - c["sum_by_layer"]).max() < 50), c
        print("  ", c["piece"], c["recipe"], "same bytes" if same else "same within rounding")


def test_half_the_strength_is_half_the_change():
    V, m = sheet()
    a, b = (ink.change(V, m, files.recipe("film"), 7, strength=s)[0] for s in (1., .5))
    assert np.abs(b - a / 2).max() < .05


# ---- real ink. The library is not shipped, so these tests make a stand-in out of the
# example pieces: a calculated film plays the donor's ink. They test the laying, not the ink.

def stand_ins():
    out = []
    o = files.read(os.path.join(ROOT, "examples/outline.tif")) > 0
    for n in (2, 3, 4):
        V = files.read_stack(os.path.join(ROOT, f"examples/pieces/piece{n}.tif"))
        q, key, _, _ = ink.paint(V, o, files.recipe("film"), n)
        far = cuts.distance(o) > 12
        marks = np.where(key == 1, 1, np.where(far, 2, 0)).astype(np.uint8)
        ys, xs = np.nonzero(o)
        for dy, dx in ((-30, 0), (0, 30), (30, -20)):
            y, x = (int(np.clip(c.mean() + d - 80, 0, 96)) for c, d in ((ys, dy), (xs, dx)))
            w = np.s_[y:y + 160, x:x + 160]
            d = library.make_donor(q[(slice(None),) + w], marks[w], f"stand-in/{n}/{y}/{x}")
            if d is not None:
                d.fibres = 0.
                out.append(d)
    assert len(out) >= 4, len(out)
    return out


def bare_place():
    return files.read_stack(os.path.join(ROOT, "examples/pieces/piece1.tif"))[:, 40:200, 40:200]


def bar():
    m = np.zeros((160, 160), bool)
    m[60:95, 45:115] = True
    return m


def test_the_cut_takes_the_cheapest_line():
    cost = np.full((40, 40), 50.)
    cost[:, 22:24] = 1.                       # a cheap line down the picture
    inner, outer = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
    inner[:, :10], outer[:, 30:] = True, True
    side = cuts.cheapest_cut(cost, inner, outer)
    assert side[:, :22].all() and not side[:, 24:].any()


def test_joining_a_stack_with_itself_changes_nothing():
    V = bare_place().astype(np.float32)
    side = bar()
    assert np.abs(cuts.blend(V, V, side, (.5, .8, 1.6, 3.2), 4.) - V).max() < .01


def test_moved_ink_is_the_donors_own_bytes():
    d = max(stand_ins(), key=lambda d: realink.main_stroke(d.marks).sum())
    laid = realink.move(bare_place(), d)
    deep = cuts.distance(~laid.side) > 30             # far inside the cut
    ink_there = (laid.key == 1) & deep
    assert ink_there.sum() > 300
    assert np.abs(laid.inked.astype(int) - d.stack)[:, ink_there].max() <= 1


def test_twin_and_inked_differ_only_near_the_ink():
    laid, used = newshape.paint(bare_place(), bar(), stand_ins(), np.random.default_rng(1))
    assert laid is not None and used
    d = np.abs(laid.inked.astype(int) - laid.twin).max(0)
    assert d[laid.key == 1].mean() > 5
    assert d[cuts.distance(bar()) > 26].max() <= 1
    assert not (laid.key == 1)[~bar()].any()          # ink is only claimed inside the outline
    assert (laid.key[bar() & (laid.key != 1)] == 255).all()


def test_the_ink_is_scan_not_calculation():
    """most ink px deep inside the outline are bytes of one donor's scan, moved as a whole"""
    lib = stand_ins()
    laid, used = newshape.paint(bare_place(), bar(), lib, np.random.default_rng(1))
    d = next(d for d in lib if d.source == used[0])
    deep = cuts.distance(~bar()) > 6
    best = 0
    for t in range(4):
        S = newshape.turn(d.stack, t)
        for dy in range(-120, 121, 2):
            for dx in range(-120, 121, 2):
                y, x = 77 + dy, 80 + dx                    # one column first, then all
                if 0 <= y < 160 and 0 <= x < 160 and (S[:, y, x] == laid.inked[:, 77, 80]).all():
                    P = realink.put(S, dy, dx, bar().shape)
                    best = max(best, (np.abs(P.astype(int) - laid.inked).max(0) <= 1)[deep].mean())
    assert best > .5


def test_an_empty_border_is_not_taken_for_grain():
    V = np.full((17, 80, 80), 100., np.float32) + np.random.default_rng(0).normal(0, 2, (17, 80, 80)).astype(np.float32)
    k = np.ones((80, 80), bool)
    k[:, 50:] = False
    hole = np.where(k, V, 0)
    m = k & (cuts.distance(~k) > 6)
    grain = lambda A: np.mean([(a[:, m]**2).mean() for a in newshape.bands(A)[0]])
    whole = grain(V)
    assert grain(hole.astype(np.float32)) > 3 * whole
    assert grain(newshape.filled(hole, k)) < 1.3 * whole


def test_the_fitted_papyrus_has_the_greys_of_the_inks_home():
    lib = stand_ins()
    V = np.clip(bare_place().astype(int) - 25, 1, 255).astype(np.uint8)          # a darker place
    laid, used = newshape.paint(V, bar(), lib, np.random.default_rng(1))
    d = next(d for d in lib if d.source == used[0])
    beside = (cuts.distance(d.marks == 1) > 12) & (cuts.distance(d.marks == 1) <= 60)
    ring = (cuts.distance(bar()) > 26) & (cuts.distance(bar()) <= 45)
    at_home = d.stack[4:12][:, beside].mean()
    assert abs(laid.twin[4:12][:, ring].mean() - at_home) < 6 < abs(V[4:12][:, ring].mean() - at_home)


def test_where_there_is_no_data_nothing_is_laid():
    V = bare_place()
    V[:, :, 100:] = 0
    laid, _ = newshape.paint(V, bar(), stand_ins(), np.random.default_rng(1))
    assert (laid.key == 1).any() and (laid.key[:, 100:] == 255).all()
    assert not laid.inked[:, :, 100:].any() and not laid.twin[:, :, 100:].any()


def test_an_outline_that_cannot_be_covered_is_refused():
    lib = [realink.Donor(d.stack, d.face, np.where(d.marks == 1, 0, d.marks).astype(np.uint8), 0., d.source) for d in stand_ins()]
    assert newshape.paint(bare_place(), bar(), lib, np.random.default_rng(1), tries=2)[0] is None


def test_marks_from_a_map():
    t = np.zeros((200, 200), np.uint8)
    t[50:80, 50:80] = 230                     # a sure mark
    t[120:150, 50:80] = 150                   # a weak one
    t[10:16, 150:156] = 240                   # a speck
    m = library.marks_from_map(t)
    assert (m[53:77, 53:77] == 1).all() and not (m == 1)[90:].any() and not (m == 1)[:40].any()
    assert m[65, 90] == 0 and m[65, 110] == 2     # bare only from 24 px on


def test_a_library_survives_the_disk():
    a = stand_ins()
    with tempfile.TemporaryDirectory() as t:
        library.save(os.path.join(t, "bank.npz"), a)
        b = library.load(os.path.join(t, "bank.npz"))
    assert len(a) == len(b) and all((x.stack == y.stack).all() and x.source == y.source for x, y in zip(a, b))


def test_the_list_of_places_is_whole():
    book = library.places()
    assert len(book["places"]) > 30
    assert all(p["scroll"] in book["scrolls"] and len(p["shift"]) == 2 for p in book["places"])


def test_command_line_makes_windows_with_twins():
    with tempfile.TemporaryDirectory() as t:
        library.save(os.path.join(t, "bank.npz"), stand_ins())
        subprocess.run([sys.executable, "-m", "painted_ink", "windows", "examples/pieces/piece1.tif", "-n", "2",
                        "--size", "192", "--bank", os.path.join(t, "bank.npz"), "--out", t], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        a, b, k = (np.load(os.path.join(t, d, "00000.npy")) for d in ("inked", "twin", "key"))
        assert a.shape == (17, 192, 192) and (a[:, k == 1] != b[:, k == 1]).mean() > .5


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name[5:].replace("_", " "))
