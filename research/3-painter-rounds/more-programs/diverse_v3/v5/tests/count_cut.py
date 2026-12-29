"""count_cut.py: shares of cut-off donors by the painter's own draw weights, per side and stock; donors left; and the same share expected from the component ids in round 0's painted files (r1, ids only). Counts only; donors only."""
import json, os, sys; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, dv
a, b = (np.load(f'{H}/out/DONORS_{s}.npz') for s in 'AB'); print('donor outlines and tables equal on both sides (item host position, columns 7-8, aside):', np.array_equal(a['lab'], b['lab']) and np.array_equal(np.delete(a['I'], (7, 8), 1), np.delete(b['I'], (7, 8), 1)))
lab = a['lab'].astype(np.uint8); I = a['I']; MIN = int(a['MIN']); SM = [q["sample"] for q in json.load(open(sys.argv[1]))["windows"] if q["fold"] == 0 and q["part"] == "train"]; st = np.array([int(SM[i][-4:]) for i in I[:, 3]]); assert set(st) == {139, 814}, set(st); print("items per stock", np.unique(st, return_counts=True))
L1, CUT, c = dv.donor_only(lab, I[:, 9]); print(c); e = lambda k: bool(k[[0, -1]].any() or k[:, [0, -1]].any()); ok0 = dv.usable(lab, MIN); print('usable', ok0.sum(), 'of them cut off', (ok0 & CUT).sum())
U = [i for i in range(len(lab)) if dv.donor_only(lab[i:i + 1], I[i:i + 1, 9])[2]['not_identified']]; assert len(U) == c['not_identified']; print('not identified', len(U), '| of them dropped by Ct (ink on the edge)', int(CUT[U].sum()), '| usable and left after Ct, neighbour ink kept', int((ok0 & ~CUT)[U].sum()))
def W(LAB, ok, bins):
    it, sh = dv.bin_items(LAB, ok & dv.usable(LAB, MIN), bins, I[:, 2]); w = np.zeros(len(LAB)); cw = {}
    for g, s in zip(it, sh):
        for q in g: w[q] += s / len(g) / len(q); u = int(I[q[0], 2]); cw[u] = cw.get(u, 0) + s / len(g)
    v = np.array(list(cw.values())); return w, len(cw), 1 / (v ** 2).sum(), v.max()
for s, h in (('A', 'P4B'), ('B', 'P4A')):
    bins = json.load(open(f'{H}/dials/DIALS_{s}_v4ro1.json'))['dials']['SP']; al = np.ones(len(lab), bool)
    for nm, LAB, ok in (('v4', lab, al), ('Ct', lab, ~CUT), ('Ct+Nb', L1, ~CUT)):
        w, n, ess, mx = W(LAB, ok, bins); print(f'side {s} (loop half {h}) {nm:6s} cut-off share {w[CUT].sum():.3f} | per stock', {f"PHerc{int(u):04d}": f'paint {w[st == u].sum():.3f}, of it cut {w[(st == u) & CUT].sum() / max(w[st == u].sum(), 1e-9):.3f}' for u in np.unique(st)}, f'| components {n}, effective {ess:.0f}, heaviest {mx:.4f} | items {(w > 0).sum()}')
    w, *_ = W(lab, al, bins); f = [p for p in (f'{H}/../v4/r1/PAINT_v4ro1_{h}.npz', f'{H}/../v4/r1/PAINT_v4ro1_{h}_par.npz') if os.path.exists(p) and os.path.getsize(p) > 1e6][0]; cp = np.load(f)['comp']; g = {int(u): (w[(I[:, 2] == u) & CUT].sum() / w[I[:, 2] == u].sum()) if w[I[:, 2] == u].sum() else np.nan for u in np.unique(cp)}; x = np.array([g[int(u)] for u in cp]); print(f'   painted file {os.path.basename(f)}: {len(cp)} letters, {len(np.unique(cp))} donor components, expected cut-off share {np.nanmean(x):.3f} (letters whose component is always cut {np.mean(x > .999):.3f}, never cut {np.mean(x < .001):.3f}, mixed {np.mean((x > .001) & (x < .999)):.3f}; unmatched {np.isnan(x).sum()})')
