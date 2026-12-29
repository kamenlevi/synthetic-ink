"""Draw figures/does_it_work.png from figures/results.json. `python figures/make_results.py [JSON OUT.png]`"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, PAPER, GREY, LINE = "#1f1f1e", "#ffffff", "#6b6a64", "#d5d3ca"
COLOUR = {"real": "#2a78d6", "painted": "#eb6834", "bare": "#8a8880"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})


def panel(ax, rows, title, sub, lo, hi):
    """one row for every reader or kind of ink: range, score, single starts"""
    n = len(rows)
    for k, r in enumerate(rows):
        y, c = n - 1 - k, COLOUR[r["kind"]]
        ax.plot([r["low"], r["high"]], [y, y], color=c, lw=6, alpha=.28, solid_capstyle="round", zorder=2)
        for s in r.get("starts", []):
            ax.plot([s, s], [y - .17, y + .17], color=c, lw=1.2, zorder=3)
        ax.plot(r["score"], y, "o", ms=9, color=c, mec=PAPER, mew=1.5, zorder=4)
        ax.text(1.03, y, f"{r['score']:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", weight="bold")
    ax.axvline(.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(.5, n - .42, " guessing", color=GREY, fontsize=9.5, ha="left", va="center")
    ax.set(xlim=(lo, hi), ylim=(-.6, n - .2), yticks=range(n), yticklabels=[r["name"] for r in rows][::-1])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.tick_params(axis="x", colors=GREY, length=0)
    ax.xaxis.grid(True, color="#eceae3", lw=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title + "\n", loc="left", fontsize=13, weight="bold", pad=14)
    ax.text(0, 1.035, sub, transform=ax.transAxes, color=GREY, fontsize=10, va="bottom")


def draw(src, out):
    d = json.load(open(src))
    a, b = d["seen"], d["teaches"]
    v = [x for r in a + b for x in (r["low"], r["high"])]
    lo, hi = min(.46, min(v) - .02), max(v) + .02
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 1.9 + .52 * (len(a) + len(b)) + 1.3), facecolor=PAPER,
                           gridspec_kw=dict(height_ratios=[len(a) + .4, len(b) + .4], hspace=.75))
    panel(ax[0], a, "Does an ink reader see it?", d["seen_note"], lo, hi)
    panel(ax[1], b, "Does it teach a new reader?", d["teaches_note"], lo, hi)
    ax[1].set_xlabel("score on ink against bare papyrus (1 = perfect)", color=GREY)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PAPER)
    print("drawn", os.path.basename(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    draw(a[0] if a else os.path.join(HERE, "results.json"), a[1] if len(a) > 1 else os.path.join(HERE, "does_it_work.png"))
