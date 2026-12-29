"""The reading of PLAN_RESOLUTION.md step 1. Tuning letters: nothing here is a result. Rule (59) through rule59.py: ADDC decides, ADD beside, 95 % ranges (one-sided 97.5 %).
Line 1: U - N > 0. Line 2 counts only if line 1 holds: U - W > 0. Stage 'U' reads N and U; W is run only if line 1 holds; stage 'W' reads all three and repeats line 1 from the same files.
N must be tonight's T2D__RP runs, made by exactly the screen2d.py (and companions) that screen_res.py imports. Report-only, never a claim: U - N by strength class and by scroll.
"""
import io, json, os, sys, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S, screen_res as Q, rule59 as U; A = S.A; SAME = ('steps', 'sel', 'split', 'dry', 'ink')
def load(stage, dn, dr, sel, dry, cells, seeds):
    want = [('N', f'{dn}/T2D__RP__{c}__s{s}', c, s) for c in cells for s in seeds[c]] + [(a, f'{dr}/TRES__{a}__{c}__s{s}', c, s) for a in ('U', 'W')[:1 + (stage == 'W')] for c in cells for s in seeds[c]]; miss = [f for _, f, _, _ in want if not os.path.exists(f + '.zip')]; assert not miss, f'REFUSED: {len(miss)} of {len(want)} runs are missing, nothing was opened'; R, Z = {}, {}
    for a, f, c, s in want:
        with zipfile.ZipFile(f + '.zip') as z: r = np.load(io.BytesIO(z.read(os.path.basename(f) + '.npz')))
        m = json.loads(str(r['meta'])); assert (m['cell'], m['seed'], m['arm']) == (c, s, 'RP' if a == 'N' else a), 'REFUSED: name'; assert m['code'] == (S.code() if a == 'N' else Q.code()), f'REFUSED: {os.path.basename(f)} was made by other code'; assert dry or not m['dry'] and m['steps'] == S.STEPS and m['sel'] == A.md5f(sel), 'REFUSED: a smoke run, another length or list'; R[a, c, s] = {q: r[q] for q in r.files if q != 'meta'}; Z[a, c, s] = m
    for (a, c, s), m in Z.items(): n = Z['N', c, s]; assert all(m[q] == n[q] for q in SAME) and m['real_windows'] == n['real_windows'] and m['real_letters'] == n['real_letters'], 'REFUSED: arms of one seed differ in more than the network'
    return R, Z
def read(R, J, cells, seeds):
    assert len({s for c in cells for s in seeds[c]}) == sum(len(seeds[c]) for c in cells), 'REFUSED: a seed number in two cells'; arms = [a for a in 'NUW' if any(k[0] == a for k in R)]; C = {w: q['comp'] for w, q in J['windows'].items()}; scroll = {q['comp']: q['sample'] for q in J['windows'].values()}; names = sorted({C[str(w)] for r in R.values() for w in r['wins'][np.unique(r['u_win'])]}); ids = {g: i for i, g in enumerate(names)}; X, N0 = {}, None
    for a in arms:
        o = []
        for c in cells:
            for s in seeds[c]: r = R[a, c, s]; g = np.array([ids.get(C[str(w)], -1) for w in r['wins']])[r['u_win']]; b = (r['u_tmed'] >= 208.).astype(int) + (r['u_tmed'] >= 226.); T, N = U.table(r['u_auc'] - r['u_auc0'], g, b, len(ids)); assert N0 is None or np.array_equal(N, N0), 'REFUSED: runs scored on other letters'; N0 = N; o.append(T)
        X[a] = np.array(o).reshape(len(cells), -1, len(ids), 3)
    E = U.Rule(X, N0); D = dict(letters=int(N0.sum()), places=len(N0), over_chance={a: E.bound(a) for a in arms}); d = D['line1'] = E.bound('U', 'N'); D['line1_holds'], D['line1_add'] = bool(d['v'] > d['addc']), bool(d['v'] > d['add']); D['between_cells'] = E.corr('U', 'N')
    if 'W' in arms: d = D['PLACE_C'] = E.bound('U', 'W'); D['PLACE_C_holds'], D['PLACE_C_add'] = bool(D['line1_holds'] and d['v'] > d['addc']), bool(D['line1_holds'] and d['v'] > d['add']); D['wide_minus_native'] = E.bound('W', 'N')
    D['classes'] = {n: E.bound('U', 'N', (i,)) for i, n in enumerate(A.BINS)}; D['scrolls'] = {}
    for q in sorted(set(scroll.values())):
        k = np.array([scroll[n] == q for n in names])
        if k.sum() > 2: G = U.Rule({a: X[a][:, :, k] for a in arms}, N0[k]); D['scrolls'][q] = G.bound('U', 'N') | dict(letters=int(N0[k].sum()), n_places=int(k.sum()))
    return D
POWER = 'This screen sees a true gap of 5 points 51 / 30 / 19 % of the time and one of 10 points 98 / 84 / 63 % (middle / noisier / worst noise), so a smaller gain is not ruled out.'
def words(D):
    """the test rules: every line says 'on tuning letters'; a fail carries the range and the power"""
    own = lambda ok: '' if ok else ' (this rests on the seeds being independent across cells, as the design ensures)'; r = lambda d: f"{100 * d['v']:+.1f} points [{100 * (d['v'] - d['addc']):+.1f}, {100 * (d['v'] + d['addc']):+.1f}]"
    if not D['line1_holds']: return f"No gain was shown on tuning letters: {r(D['line1'])}. {POWER}"
    t = f"The 2D reader reads better at 2x input, on tuning letters: {r(D['line1'])}{own(D['line1_add'])}."
    if 'PLACE_C' in D: t += f" And better than a wider native reader of the same cost, on tuning letters: {r(D['PLACE_C'])}{own(D['PLACE_C_add'])}." if D['PLACE_C_holds'] else f" Not shown better than a wider native reader of the same cost, on tuning letters: {r(D['PLACE_C'])}; extra computing may explain it."
    g = [d['v'] for d in D['scrolls'].values()]
    if len(g) > 1 and min(g) < .25 * max(g): t += ' The gain is carried by one scroll: a weak lead.'
    return t
def show(D, Z):
    f = lambda d: f"{d['v']:+.3f}  ADDC [{d['v'] - d['addc']:+.3f}, {d['v'] + d['addc']:+.3f}]  ADD [{d['v'] - d['add']:+.3f}, {d['v'] + d['add']:+.3f}]"; print(f"2x INPUT, 2D reader. Tuning letters ({D['letters']} letters, {D['places']} places): NOTHING HERE IS A RESULT. One reader, one recipe, letters of two scrolls; nothing about 0211. Ranges 95 %."); print(words(D)); print('line 1, U - N:', f(D['line1']), '  runs', D['line1']['runs'])
    if 'PLACE_C' in D: print('PLACE_C, U - W:', f(D['PLACE_C']), '  runs', D['PLACE_C']['runs']); print('report-only, W - N:', f(D['wide_minus_native']))
    print('Over chance:', {a: round(d['v'], 3) for a, d in D['over_chance'].items()}, '| seed effects between cells, correlation (weak):', round(D['between_cells'], 2)); print('Report-only, U - N by strength class:'); [print(f'  {n:8s} {f(d)}') for n, d in D['classes'].items()]; print('Report-only, U - N by scroll (a gain from one scroll only is a weak lead):'); [print(f"  {n:10s} {f(d)}   {d['letters']} letters, {d['n_places']} places") for n, d in D['scrolls'].items()]; print('Training loss, mean:', {a: round(float(np.mean([m['train_loss'] for k, m in Z.items() if k[0] == a])), 3) for a in D['over_chance']}, '| seconds a run:', {a: round(float(np.mean([m['sec'][0] for k, m in Z.items() if k[0] == a]))) for a in D['over_chance']})
def main():
    a = [x for x in sys.argv[1:] if x != '--dry']; dry = '--dry' in sys.argv; assert a[0] in 'UW'; J = json.load(open(a[3])) if dry else S.real3.sel(a[3]); R, Z = load(a[0], a[1], a[2], a[3], dry, S.CELLS, S.SEEDS); D = read(R, J, S.CELLS, S.SEEDS); show(D, Z); json.dump(D | dict(words=words(D), stage=a[0], code=A.md5f(os.path.abspath(__file__)), rule=A.md5f(U.__file__)), open(a[4] + '.tmp', 'w'), indent=1); os.replace(a[4] + '.tmp', a[4])
if __name__ == '__main__': main()
