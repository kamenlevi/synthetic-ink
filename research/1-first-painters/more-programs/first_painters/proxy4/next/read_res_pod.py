"""
Line 2's words follow the share of U's step time that W's body cost alone on a 4090 (SPEED_RES.json): within 10 % 'of the same cost', otherwise the share is named.

       read_res_pod.py rerun SCORED_DIR SCREEN_DIR LIST_ea1.json OUT.json        report-only, after both readings: N minus the painter screen's RP, 'rerun only'"""
import io, json, os, sys, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S, screen_res as Q, read_res as B, rule59 as U, score_res as C; A = S.A; SAME = ('steps', 'sel', 'split', 'dry', 'ink', 'torch', 'trainer', 'scorer', 'scored_on', 'device', 'real_windows', 'real_letters', 'source_windows')
def one(f):
    with zipfile.ZipFile(f + '.zip') as z: r = np.load(io.BytesIO(z.read(os.path.basename(f) + '.npz')))
    return {q: r[q] for q in r.files if q != 'meta'}, json.loads(str(r['meta']))
def load(stage, d, sel, wide, dry, cells, seeds):
    want = [(a, f'{d}/TRES__{a}__{c}__s{s}', c, s) for a in 'NUW'[:2 + (stage == 'W')] for c in cells for s in seeds[c]]; miss = [f for _, f, _, _ in want if not os.path.exists(f + '.zip')]; assert not miss, f'REFUSED: {len(miss)} of {len(want)} runs are missing, nothing was opened'; R, Z = {}, {}
    for a, f, c, s in want:
        r, m = one(f); assert (m['cell'], m['seed'], m['arm'], m['reader']) == (c, s, a, 'TRES') and m['net'] == dict(N='S', U='S2x', W='WIDE')[a], 'REFUSED: name'; assert m['code'] == Q.code(), f'REFUSED: {os.path.basename(f)} was made by other code'; assert dry or not m['dry'] and m['steps'] == S.STEPS and m['sel'] == A.md5f(sel) and '4090' in m['device'], 'REFUSED: a smoke run, another length, list or machine'; assert a != 'W' or tuple(m['body']) == wide, 'REFUSED: another body for W'; R[a, c, s], Z[a, c, s] = r, m
    assert all(m[q] == Z['N', c, s][q] for (a, c, s), m in Z.items() for q in SAME), 'REFUSED: arms of one seed differ in more than the network'; assert len({(m['torch'], m['trainer'], m['scorer'], m['scored_on']) for m in Z.values()}) == 1, 'REFUSED: pods differ'; return R, Z
def words(D, share):
    t = B.words(D); return t if abs(share - 1) <= .1 else t.replace('a wider native reader of the same cost', f'a wider native reader at {100 * share:.0f} % of its cost')
def main():
    a = [x for x in sys.argv[1:] if x != '--dry']; dry = '--dry' in sys.argv; part = '--incomplete' in sys.argv; a = [x for x in a if x != '--incomplete']; seeds = C.complete({f[:-4] for f in os.listdir(a[1]) if f.startswith('TRES__') and f.endswith('.zip')}, ['N', 'U'] + ['W'] * (a[0] == 'W'), S.CELLS, S.SEEDS) if part else S.SEEDS; sel = lambda f: json.load(open(f)) if dry else S.real3.sel(f)
    if a[0] == 'rerun':
        J = sel(a[3]); R = {}
        for c in S.CELLS:
            for s in S.SEEDS[c]: (R['N', c, s], m), (R['U', c, s], n) = one(f'{a[1]}/TRES__N__{c}__s{s}'), one(f'{a[2]}/T2D__RP__{c}__s{s}'); assert n['code'] == S.code() and m['sel'] == n['sel'] and m['steps'] == n['steps'] and '4090' in n['device'] and m['real_windows'] == n['real_windows'], 'REFUSED: not the same training'
        d = B.read(R, J, S.CELLS, S.SEEDS)['line1']; t = f"RERUN ONLY, no claim, no gate: the painter screen's RP minus this test's N, same code, seeds and windows, both on 4090s, on tuning letters: {100 * d['v']:+.1f} points [{100 * (d['v'] - d['addc']):+.1f}, {100 * (d['v'] + d['addc']):+.1f}]"; print(t); json.dump(dict(words=t, rerun=d), open(a[4], 'w'), indent=1); return
    assert a[0] in 'UW'; wide = tuple(map(int, a[3].split(','))); V = json.load(open(a[4])); assert tuple(V['W_body']) == wide, 'REFUSED: not the body the speed test chose'; R, Z = load(a[0], a[1], a[2], wide, dry, S.CELLS, seeds); D = B.read(R, sel(a[2]), S.CELLS, seeds); w = words(D, V['W_share_of_U']) + (f' READ ON AN INCOMPLETE SET: complete seeds used { {c: list(v) for c, v in seeds.items()} } of 5 in each cell; the chances above were worked out for 5.' if part else ''); B.words = lambda D: w; B.show(D, Z); json.dump(D | dict(words=w, stage=a[0], W_share_of_U=V['W_share_of_U'], code=A.md5f(os.path.abspath(__file__)), read_res=A.md5f(B.__file__), rule=A.md5f(U.__file__)), open(a[5] + '.tmp', 'w'), indent=1); os.replace(a[5] + '.tmp', a[5])
if __name__ == '__main__': main()
