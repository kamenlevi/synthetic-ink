"""Draw the figures of the README from the four example pieces. `python figures/make_figures.py`"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402
import numpy as np                                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from ink_painter import Painter                           # noqa: E402
from ink_painter import core as C                         # noqa: E402
from ink_painter import files as FI                       # noqa: E402
from ink_painter.face import FACE, whole_face             # noqa: E402
from ink_painter.painter import DEPTHS                    # noqa: E402
from ink_painter.strokes import lay_strokes               # noqa: E402

INK, PAPER, GREY = "#1f1f1e", "#ffffff", "#6b6a64"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.edgecolor": "#d5d3ca"})


def front(V, f, a=7, b=10):
    """three layers at the written face, laid flat"""
    return C.shift_layers(V.astype(np.float32), (FACE - f).astype(np.float32))[a:b].mean(0)


def many_inks():
    """one papyrus, one outline, six inks"""
    V = FI.read_stack(os.path.join(ROOT, "examples", "papyrus", "piece2.tif"))[:, 30:222, 30:222]
    f = whole_face(V)[0]
    m = lay_strokes(np.ones(V.shape[1:], bool), np.random.default_rng(11), .22, margin=14)
    P = Painter()
    T = [P.paint(V, m, s, 2.) for s in range(21, 27)]
    fig, ax = plt.subplots(3, 6, figsize=(13, 6.9), facecolor=PAPER, gridspec_kw=dict(hspace=.05, wspace=.04))
    base = front(V, f)
    lo, hi = np.percentile(base, [1, 99])
    for k, p in enumerate(T):
        rows = (front(p.bare, f), front(p.inked, f), front(p.inked, f) - front(p.bare, f))
        for r, (a, x) in enumerate(zip(ax[:, k], rows)):
            if r < 2:
                a.imshow(x, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            else:
                a.imshow(x, cmap="RdBu_r", vmin=-18, vmax=18, interpolation="nearest")
            a.contour(m, [.5], colors="#e0912f" if r == 1 else GREY, linewidths=.8 if r else 0)
            a.set_xticks([]), a.set_yticks([])
        ax[0, k].set_title(f"ink {k + 1}", fontsize=11, color=GREY)
    for r, t in enumerate(("bare papyrus", "with ink", "what the ink changed")):
        ax[r, 0].set_ylabel(t, fontsize=11)
    fig.savefig(os.path.join(HERE, "many_inks.png"), dpi=130, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def what_ink_does():
    """the measured change, from the numbers in ink_painter/kinds alone; ranges: the segments drawn again 1,000 times"""
    P = Painter()
    K = P.kinds
    with open(os.path.join(ROOT, "ink_painter", "kinds", "places.csv")) as f:
        seg = np.array([r["segment"] for r in csv.DictReader(f)])
    own = np.array([np.einsum("yxaa->a", (K.own_change(k) + P.mean_change(K.scroll[k])).real) / 312 for k in range(len(K))])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), facecolor=PAPER, gridspec_kw=dict(wspace=.22))
    out = {}
    for s, c in (("0139", BLUE), ("0009B", ORANGE)):
        i = np.flatnonzero(K.scroll == s)
        by = [i[seg[i] == q] for q in np.unique(seg[i])]
        draws = [np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))]) for _ in range(1000)]
        for a, x, v in ((ax[0], DEPTHS, lambda k: K.grey[k].mean(0)),
                        (ax[1], FACE - np.arange(17), lambda k: 100 * (np.exp(own[k].mean(0) / 2) - 1))):
            m, (lo, hi) = v(i), np.percentile([v(d) for d in draws], [2.5, 97.5], 0)
            a.fill_between(x, lo, hi, color=c, alpha=.16, lw=0)
            a.plot(x, m, color=c, lw=2)
            out[f"{s} {'grey' if a is ax[0] else 'pattern'}"] = dict(depth=np.round(x, 1).tolist(), middle=np.round(m, 2).tolist(), low=np.round(lo, 2).tolist(), high=np.round(hi, 2).tolist())
    for a, t in zip(ax, ("Brightness: ink less bare papyrus, greys of 255", "Fine pattern: ink against bare papyrus, %")):
        a.axhline(0, color="#b9b7ae", lw=1)
        a.axvline(0, color="#b9b7ae", lw=1, ls=(0, (3, 3)))
        a.set_xlim(-4.2, 8.2 if a is ax[0] else 9.9)
        a.set_title(t, loc="left", fontsize=11)
        a.set_xlabel("layers under the written face", color=GREY)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#ecebe5", lw=.8)
        a.set_axisbelow(True)
        a.tick_params(colors=GREY)
    for a in ax:
        a.text(.15, a.get_ylim()[0] + .03 * np.ptp(a.get_ylim()), "written face", color=GREY, fontsize=9)
    line = [plt.Line2D([], [], color=c, lw=2.5) for c in (BLUE, ORANGE)]
    fig.legend(line, ["PHerc 0139, 556 strokes", "PHerc 0009B, 306 strokes"], loc="upper left", bbox_to_anchor=(.115, 1.06), ncol=2, frameon=False, fontsize=11)
    fig.savefig(os.path.join(HERE, "what_ink_does.png"), dpi=130, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    with open(os.path.join(HERE, "what_ink_does.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    many_inks()
    what_ink_does()
    print("figures drawn")
