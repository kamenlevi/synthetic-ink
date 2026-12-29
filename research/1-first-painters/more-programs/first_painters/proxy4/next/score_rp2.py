"""
floor: RP pooled on the 33 selection windows, AUC minus measured chance, 97.5 % ends; both rules printed, ADDC decides if the checker confirms the test rules's conditions, else ADD. TWO cells, so this is NOT the test rules's four-cell floor: it is a first look whether the even cut reads real ink at all. 'Real 0814 ink is read' only if 0814's own line leaves out 0."""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import score3d as Q; Q.A.CELLS = ('0B', '1B'); Q.REAL = ('RP',)
def floor(out, sel, sl):
    J, Z = Q.S.real3.sel(sel), json.load(open(sl)); Z['arms'] == ['RP'] or Q.stop('RP only'); f = lambda z: ' | '.join(f"{k.upper()} {100 * z['v']:+.1f} [{100 * (z['v'] - z[k]):+.1f}, {100 * (z['v'] + z[k]):+.1f}] {'ABOVE CHANCE' if z['v'] - z[k] > 0 else 'not shown above chance'}" for k in ('addc', 'add'))
    for sc in [None] + sorted({q['sample'] for q in J['windows'].values()}): X, N = Q.tables(out, J, Z, Q.A.md5f(sel), sc); ok = len(N) >= 5 and (N.sum(0) > 0).all(); print(f"{'DRY. ' if Z['dry'] else ''}{'RP, real ink, all 33 windows' if sc is None else '  report-only, ' + sc}: {int(N.sum())} letters, {len(N)} places, {Z['seeds']} seeds x 2 cells, points over chance, 97.5 %: {f(Q.R59.Rule(X, N).bound('RP', lv=.975)) if ok else 'too few places or a strength class missing'}")
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'seal': Q.seal(sys.argv[2], sys.argv[3], 'RP', sys.argv[4] if len(sys.argv) > 4 else 4)
    elif c == 'floor': floor(*sys.argv[2:5])
    elif c == 'sel33': p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'sel', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); Q.sel33(p.parse_args())
    else: Q.stop('unknown command')
