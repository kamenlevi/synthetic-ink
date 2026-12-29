"""results_figure.py OUT.png : the main scores in one picture (numbers typed in from the records; each stands in research/ with its test)"""
import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REAL, MADE, BARE, INK, MUTED, GRID = '#8a8984', '#2a78d6', '#ffffff', '#0b0b0b', '#52514e', '#e4e3df'
# name, score, low, high, kind (r = real ink, m = made ink, b = bare papyrus)
PANELS = [
 ('Mixed ink: does a good reader see it?', 'The First Letters winner\'s reader, 105 places, PHerc 0139 and 0009B', [
   ('real strokes whose outlines we used', .824, None, None, 'r'), ('the ink we laid, in its old place', .892, None, None, 'r'), ('mixed ink', .900, None, None, 'm'), ('bare papyrus laid the same way', .556, None, None, 'b')]),
 ('Calculated ink: does a good reader see it?', 'The same reader, 150 painted strokes, PHerc 0139', [
   ('real ink of the same windings', .844, .795, .883, 'r'), ('calculated, strengths .7 to 3.5', .611, .547, .673, 'm'), ('calculated, ordinary strength', .562, .504, .624, 'm')]),
 ('Mixed ink: does it teach a small reader?', 'PHerc 0211, three judges, 70 pieces of real ink', [
   ('real strokes in their own place', .726, None, None, 'r'), ('the same, turned and bent', .729, None, None, 'r'), ('the same, moved whole', .719, None, None, 'm')]),
 ('Calculated ink: does it teach a small reader?', 'PHerc 0139, judged on 486 real strokes nobody had learned from', [
   ('90 real strokes', .665, .633, .692, 'r'), ('half real, half calculated', .649, .621, .682, 'm'), ('calculated ink alone', .595, .562, .625, 'm'), ('half real, half that papyrus bare', .608, .576, .642, 'b')])]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
fig = plt.figure(figsize=(12.6, 6.3), dpi=150)
for k, (t, sub, rows) in enumerate(PANELS):
    x0 = .012 + .5 * (k % 2); y0 = .565 if k < 2 else .075
    ax = fig.add_axes([x0 + .232, y0, .232, .30])
    n = len(rows); ax.set_xlim(.485, 1.0); ax.set_ylim(-.6, 3.6)
    ax.axvline(.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    for i, (name, v, lo, hi, kd) in enumerate(rows):
        y = 3 - i; c = MADE if kd == 'm' else REAL
        if lo: ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2)
        ax.plot(v, y, 'o', ms=9, mfc=BARE if kd == 'b' else c, mec=c, mew=2, zorder=3)
        ax.text(max(v, hi or 0) + .022, y, f'{v:.3f}'[1:], va='center', color=INK, fontsize=10.5, fontweight='bold' if kd == 'm' else 'normal')
        ax.text(-.04, y, name, transform=ax.get_yaxis_transform(), ha='right', va='center', color=INK, fontsize=10, fontweight='bold' if kd == 'm' else 'normal')
    ax.set_yticks([]); ax.set_xticks([.5, .6, .7, .8, .9, 1.]); ax.set_xticklabels(['.5\nguessing', '.6', '.7', '.8', '.9', '1\nperfect'], color=MUTED, fontsize=9)
    ax.tick_params(length=0); ax.grid(axis='x', color=GRID, lw=.8, zorder=0); ax.set_axisbelow(True)
    for q in ax.spines.values(): q.set_visible(False)
    fig.text(x0, y0 + .365, t, fontsize=12.5, fontweight='bold', color=INK); fig.text(x0, y0 + .325, sub, fontsize=9.5, color=MUTED)
fig.savefig(sys.argv[1], facecolor='white'); print('saved')
