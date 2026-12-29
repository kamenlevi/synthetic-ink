"""Draw the README's three figures from the numbers beside this file (needs matplotlib)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#1c9a6c", "#8c8c8c"
TEXT, SOFT = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "axes.edgecolor": "#c8c8c8"})


def scores():
    s = json.load(open(os.path.join(HERE, "scores.json")))["new_shapes"]
    rows = [("All", s["all"]), ("PHerc 0139", s["0139"]), ("PHerc 0009B", s["0009B"])]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r, (name, v) in enumerate(rows):
        y = -r
        ax.plot([.4, 1], [y, y], color="#e6e6e6", lw=1, zorder=0)
        ax.text(.385, y + .11, name, ha="right", va="center", fontsize=12, weight="bold" if not r else "normal")
        ax.text(.385, y - .17, f"{v['places']} places", ha="right", va="center", fontsize=10, color=SOFT)
        for k, c, dy in (("bare_laid", GREY, 0), ("real", BLUE, 0), ("same_ink_at_home", GREEN, .13), ("ours", ORANGE, -.13)):
            ax.scatter([v[k]], [y + dy], s=120, color=c, edgecolor="white", lw=1.5, zorder=3, label={"bare_laid": "bare papyrus, laid the same way", "real": "real strokes", "same_ink_at_home": "the ink we took, at home", "ours": "that ink, laid by us"}[k] if not r else None)
            ax.text(v[k] + (.016 if k != "bare_laid" else .018), y + dy * 1.25, f"{v[k]:.2f}"[1:] if k == "bare_laid" else f"{v[k]:.3f}"[1:], va="center", fontsize=10.5)
    ax.axvline(.5, color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(.495, -2.52, "guessing", color=SOFT, fontsize=10, ha="right")
    ax.set(xlim=(.4, 1), ylim=(-2.65, .5), yticks=[], xticks=[.4, .5, .6, .7, .8, .9, 1])
    ax.set_xlabel("how often a pixel of ink gets a higher answer than a pixel of bare papyrus", color=SOFT)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=SOFT, length=0)
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(.5, 1.0), handletextpad=.1, columnspacing=1.)
    fig.subplots_adjust(left=.16, right=.98, top=.88, bottom=.15)
    fig.savefig(os.path.join(HERE, "scores.png"), dpi=170)


def all_places():
    """every place of the test: real stroke, our stroke, no ink; nothing left out"""
    z = np.load(os.path.join(HERE, "all_places.npz"))
    book = json.load(open(os.path.join(HERE, "all_places.json")))
    rows, across = book["rows"], 5
    u, gap = 1., .07                                    # one tile, and the gap between groups
    step_x, step_y = 3 * u + 3 * gap + .12, u + .2
    blocks = [(s, [i for i, r in enumerate(rows) if r["scroll"] == s]) for s in ("PHerc0139", "PHerc0009B")]
    wide = across * step_x
    high = 1.25 + sum(.95 + step_y * -(-len(k) // across) for _, k in blocks)
    fig = plt.figure(figsize=(11, 11 * high / wide))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(-.12, wide), ylim=(high, 0))
    ax.axis("off")
    ax.text(0, .35, "Each group of three:  real stroke  |  ink we laid  |  same papyrus without ink", fontsize=14, weight="bold", va="center")
    ax.text(0, .78, "Dark = the model says ink. Orange = the outline. Blue bar = seen (mean answer inside the outline above .5).", fontsize=12.5, color=SOFT, va="center")
    y = 1.25
    for scroll, ids in blocks:
        c = book["counts"][scroll[5:]]
        ax.text(0, y + .35, f"PHerc {scroll[5:]}", fontsize=14, weight="bold", va="center")
        ax.text(2.45, y + .35, f"{c['places']} places. Seen: real {c['real']}, ours {c['ours']}, without ink {c['without_ink']}", fontsize=13, va="center")
        y += .7
        for n, i in enumerate(ids):
            x0, y0 = (n % across) * step_x, y + (n // across) * step_y
            for k in range(3):
                x1 = x0 + k * (u + gap / 2)
                box = (x1, x1 + u, y0 + u, y0)
                ax.imshow(z["answer"][i, k], cmap="gray_r", vmin=0, vmax=255, extent=box, interpolation="bilinear", zorder=1)
                g = (np.arange(96) + .5) / 96 * u
                ax.contour(x1 + g, y0 + g, z["outline"][i].astype(float), [.5], colors=[ORANGE], linewidths=.9, zorder=2)
                if rows[i]["seen"][k]:
                    ax.plot([x1 + .03, x1 + u - .03], [y0 + u + .06] * 2, color=BLUE, lw=3, solid_capstyle="butt", zorder=2)
        y += step_y * -(-len(ids) // across) + .25
    ax.set(xlim=(-.12, wide), ylim=(high, 0))
    ax.set_aspect("auto")
    fig.savefig(os.path.join(HERE, "all_places.png"), dpi=150)


def by_lot():
    z = np.load(os.path.join(HERE, "by_lot.npz"))
    n = len(z["name"])
    fig, axes = plt.subplots(n, 6, figsize=(10.4, 1.72 * n + .8), gridspec_kw=dict(wspace=.05, hspace=.06))
    top = ["real ink\nat home", "ink we laid\non new papyrus", "the same place\nwithout ink"]
    for r in range(n):
        p, a, m = z["picture"][r].astype(float), z["answer"][r].astype(float), z["outline"][r]
        for c in range(3):
            v = p[c]
            lo, hi = np.percentile(p[:2], (1, 99))
            axes[r, c].imshow(v, cmap="gray", vmin=lo, vmax=hi)
            axes[r, c + 3].imshow(a[c], cmap="gray_r", vmin=0, vmax=1)
            if c < 2:
                axes[r, c + 3].contour(m, [.5], colors=[ORANGE], linewidths=1)
        axes[r, 0].set_ylabel(str(z["name"][r]), fontsize=10)
        for ax in axes[r]:
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
    for c in range(6):
        axes[0, c].set_title(top[c % 3], fontsize=10)
    fig.subplots_adjust(left=.085, right=.995, top=.905, bottom=.01)
    for x, t in ((.31, "the CT scan, five layers at the written face"), (.77, "what the First Letters winner's model answers")):
        fig.text(x, .975, t, ha="center", fontsize=11.5, weight="bold")
    fig.savefig(os.path.join(HERE, "by_lot.png"), dpi=130)


if __name__ == "__main__":
    scores()
    all_places()
    by_lot()
