"""lab ingredient b5 RE-READ of look 1. AUDIT_RESULT.md: BUG by filed rule b5, so look 1's FINE / MIDDLE lines are void until fixed and refiled.

Uses the SAVED pass-1 scores only (run_p1/P1__T3__RP__1B__s13?.npz). No scoring, no new letter reading.

SUBSET (label-free, fixed before this re-read): the H1A letters whose Km lies 8 px or more from the tile edge (run_audit/AUDIT_PIX.json
'edge_px' >= 8, from amendment 5 step 1). That is 291 of 404 letters, on all 19 places. So b5 (Km within 8 px of the edge) holds for none of them.

read_ingredient.py (8a106445, CHECKED) runs UNCHANGED. This wrapper only:
  (1) masks the H1A items to the subset in read_ingredient.group. The others become nan; ingstats.Boot drops them and weights places by
      the subset's own counts. read_ingredient's header still counts all 404 rows.
  (2) writes the json to run_p1/READ_P1_B5.json. It never writes READ_P1.json, and stops if it would.

Printed first, label-free: b3 on the subset, both ways (the per-letter max, as coded; the mean of per-letter shares, as the text reads).
the judge rules on b3.

Words, bars and controls are exactly read_ingredient's for look 1 (the test rules, (102)). They are read as 'look 1, b5-clear letters'.

"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, read_ingredient as RI, ingstats as ST
EDGE, MIN, RI_MD5 = f'{HERE}/run_audit/AUDIT_PIX.json', 8, '8a1064459c407cf3fef068de6d8a1008'
def main(out, check=False):
    RI.md5(f'{HERE}/read_ingredient.py') == RI_MD5 or sys.exit('read_ingredient.py is not the checked one')
    J = json.load(open(EDGE))['items']; F, Z, M = RI.load(out, 1); rows = [str(int(r)) for r in Z[0]['row_h1a']]
    all(r in J for r in rows) or sys.exit('a look-1 letter has no edge distance'); keep = np.array([J[r]['edge_px'] >= MIN for r in rows])
    comp = Z[0]['comp_h1a'].astype(str)
    print(f'lab ingredient b5 RE-READ of look 1 (saved pass-1 scores; read_ingredient.py unchanged): b5-clear letters (Km 8 px or more from the tile edge) '
          f'{int(keep.sum())} of {len(keep)}, places {len(set(comp[keep]))} of {len(set(comp))} | {RI.TAG}', flush=True)
    for t in ('rm_fine', 'rm_mid', 'bt_fine', 'bt_mid', 'gt_fine', 'gt_mid'):
        c = np.array([J[r][t][0] for r, k in zip(rows, keep) if k and t in J[r]])   # bt_ / gt_ exist only for letters with a same-window target
        print(f'  b3 on the subset, {t} ({len(c)} letters): per-letter clipped share max {c.max():.4f} ({int((c > .01).sum())} letters over .01) | mean of per-letter shares {c.mean():.4f}', flush=True)
    og, od = RI.group, RI.dump; wrote = []
    def group(Zx, k, mask=None):
        if k == 'h1a': mask = keep if mask is None else (np.asarray(mask, bool) & keep)
        return og(Zx, k, mask)
    def dump(R, f):
        os.path.basename(f) == 'READ_P1.json' or sys.exit(f'unexpected write {f}: stopped'); g = f[:-5] + '_B5.json'; g != f or sys.exit('would overwrite READ_P1.json')
        R['b5_reread'] = dict(subset=int(keep.sum()), of=len(keep), edge_min_px=MIN, edge_file=RI.md5(EDGE), wrapper=RI.md5(os.path.abspath(__file__))); wrote.append(g); return od(R, g)
    RI.group, RI.dump = group, dump
    if check:
        S, c2, _, _ = RI.group(Z, 'h1a'); X = np.stack([S[r]['own'] for r in sorted(S)])
        print(f'  CHECK: masked items {int((~np.isfinite(X)).all(0).sum())} (expect {int((~keep).sum())}); finite items {int(np.isfinite(X).all(0).sum())} (expect {int(keep.sum())})')
        g = np.random.default_rng(3); L = g.normal(.1, .05, (4, len(keep))); a = ST.Boot(comp, 4).level(np.where(keep[None], L, np.nan)); b = ST.Boot(comp[keep], 4).level(L[:, keep])
        print(f'  CHECK: Boot on masked = Boot on the subset alone (random numbers): {bool(np.allclose(a, b))}')
        import tempfile; d = tempfile.mkdtemp(dir='TMP'); RI.dump({'t': 1}, f'{d}/READ_P1.json')
        print(f'  CHECK: write goes to {os.path.basename(wrote[-1])}, READ_P1.json not written: {not os.path.exists(f"{d}/READ_P1.json")}'); return
    RI.main(out, 1); print(f'b5 re-read saved {wrote}', flush=True)
if __name__ == '__main__': main(sys.argv[1], '--check' in sys.argv[2:])
