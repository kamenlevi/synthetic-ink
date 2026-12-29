"""blank_big1.py (lab scale128), the test page: the big reader's first step sums how the 17 layers hang together in 32 bit, and where papyrus is blanked the last digits of that sum decide; so card and processor differ there by up to .01 of a chance of ink. No label, no letter, no score, except in `edge`, which reads the finished tables.
  check HOME LOOK NEW OUT511 OUT512 OUT513   the nine CHECK files once more, into the folder NEW: RALLP copied as it is; RALLP_H and HALF_H pass if both passes are equal, crops without one blanked px agree with this processor within .001 in both filed windows (written as `two`, so ready_big1.py 2cae9068 counts them unchanged) and the other crops within .01 (`blank`)
  edge SCROLL.npz PARIS4.npz LOOK            part of the word (the judge 22 Dec 07:29): every 0814 place of the big reader .002 higher, and .002 lower, in all three starts, and the same for the Paris 4 places with a window that holds a crop with blanked px; if that changes a word, the word is OPEN
  test"""
import sys, os, json, shutil, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_big1 as S
BAR, WIDE, MOVE = 1e-3, 1e-2, .002
def crops(v, pap):
    """every crop the mapping looked at: (y, x of its middle, does its 128 px input hold a blanked px)"""
    z = (np.asarray(v) == 0).all(0); return [(y + 32, x + 32, bool(z[y:y + 128, x:x + 128].any())) for y in range(0, 897, 64) for x in range(0, 897, 64) if pap[y + 32:y + 96, x + 32:x + 96].any()]
def gaps(card, here, v, pap):
    """largest difference of a chance of ink: in crops without a blanked px, in the others"""
    f = np.isfinite(card); np.array_equal(f, np.isfinite(here)) or S.stop('other px were looked at'); d = np.where(f, np.abs(S.sig(card.astype(np.float64)) - S.sig(here.astype(np.float64))), 0); o = {False: 0., True: 0.}; seen = np.zeros_like(f)
    for y, x, b in crops(v, pap): o[b] = max(o[b], float(d[y:y + 64, x:x + 64].max())); seen[y:y + 64, x:x + 64] = True
    (f & ~seen).any() and S.stop('an answer lies outside every crop'); return o[False], o[True]
def judge(J, g):
    """the new check file of one big reader: g = window -> (gap without blanked px, gap with)"""
    a, b = {k: x[0] for k, x in g.items()}, {k: x[1] for k, x in g.items()}; ok = len(g) == 2 and J['not_equal'] == [] and max(a.values()) <= BAR and max(b.values()) <= WIDE; return dict(J, ok=ok, two=a, blank=b, first_check=J['ok'], first_two=J['two'], rule='the test page')
def cmd_check(home, lk, new, *outs):
    os.path.exists(new) and S.stop(f'{new} is there already'); K = json.load(open(f'{lk}/KEY.json')); two = S.pick(K); os.makedirs(new); L = {i: (np.load(f'{lk}/w{i:03d}.npy'), np.unpackbits(np.load(f'{lk}/p{i:03d}.npy'), axis=-1).astype(bool)) for i in two}
    for s, o in zip(S.S, outs):
        for a in ('RALLP_H', 'RALLP', 'HALF_H'):
            t = f'{a}__s{s}'; J = json.load(open(f'{home}/CHECK__{t}.json')); J['reader'] == a and J['start'] == s or S.stop(f'{t}: another check file')
            if a == 'RALLP': shutil.copyfile(f'{home}/CHECK__{t}.json', f'{new}/CHECK__{t}.json'); print(f'{t}: as it was, {"PASS" if J["ok"] else "FAIL"}'); continue
            f = f'{o}/LOOK__{t}.npy'; S.md5(f) == J['map'] or S.stop(f'{t}: another map than the checked one'); C, H = (np.load(x, mmap_mode='r') for x in (f, f'{home}/two/LOOK__{t}.npy')); g = {f'{i:03d}': gaps(np.asarray(C[i]), np.asarray(H[i]), *L[i]) for i in two}; J = judge(J, g); json.dump(J, open(f'{new}/CHECK__{t}.json', 'w')); print(f"{'PASS' if J['ok'] else 'FAIL'} {t}: " + '; '.join(f'window {k}: crops without blanked px {x:.1e}, the others {y:.1e}' for k, (x, y) in g.items()))
def touched(lk, clear=None):
    """Paris 4 places with at least one window that holds a crop with a blanked px. The whole place is moved, which is at least what the judge asks for"""
    K = json.load(open(f'{lk}/KEY.json')); C = json.load(open(clear or S.CLEAR)); P = {e['n']: e['place'] for e in C['letters']}; o = {}
    for k, n in K.items():
        if n.startswith('P4_') and any(b for _, _, b in crops(np.load(f'{lk}/w{k}.npy'), np.unpackbits(np.load(f'{lk}/p{k}.npy'), axis=-1).astype(bool))): o[k] = P[n]
    return o
def cmd_edge(scroll, paris, lk, hit=None):
    import read_big1 as RB, tempfile; q = lambda *a: None; W = {}; t = touched(lk) if hit is None else hit; at = dict(SCROLL=None, PARIS4=set(t.values())); print(f'Paris 4 windows that hold a crop with blanked px: {sorted(t)}, {len(at["PARIS4"])} places')
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        for key, f in (('SCROLL', scroll), ('PARIS4', paris)):
            for m in (-MOVE, 0., MOVE): Z = dict(np.load(f)); big = np.array([str(r).startswith('RALLP_H|') for r in Z['reader']]); on = np.array([at[key] is None or str(p) in at[key] for p in Z['place']]); Z['auc'] = Z['auc'] + m * big[:, None] * on[None]; np.savez(f'{d}/x.npz', **Z); r = RB.one(f'{d}/x.npz', key, q); W[key, m] = r[2] if r else 'no word'; print(f'{key:7s} big reader {m:+.3f} at {int(on.sum())} of {len(on)} places: ' + (f'{r[0][0]:+.4f} [{r[0][0] - r[0][1]:+.4f}, {r[0][0] + r[0][1]:+.4f}] {r[2]}' if r else 'no word'))
            print(f'{key}: ' + ('the word doesn\'t hang on the rounding' if len({W[key, m] for m in (-MOVE, 0., MOVE)}) == 1 else 'THE WORD HANGS ON THE ROUNDING: OPEN until the exact maps are read'))
    return W
def cmd_test():
    import tempfile, read_big1 as RB; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); g = np.random.default_rng(3); v = g.integers(1, 255, (17, 1024, 1024)).astype(np.uint8); v[:, 500:700, :300] = 0; pap = (v != 0).any(0); m = np.full((1024, 1024), np.nan, np.float16)
    for y, x, _ in crops(v, pap): m[y:y + 64, x:x + 64] = g.normal(0, 1, (64, 64))
    say('a map against itself: no gap', gaps(m, m, v, pap) == (0., 0.)); c = [q for q in crops(v, pap) if not q[2]][5]; b = [q for q in crops(v, pap) if q[2]][5]; h = m.copy(); h[b[0] + 3, b[1] + 3] += .5; r = gaps(m, h, v, pap); say('a planted gap beside blanked papyrus is booked there only', r[0] == 0 and r[1] > .05); h = m.copy(); h[c[0], c[1]] += .5; r = gaps(m, h, v, pap); say('one in a whole crop is booked there only', r[0] > .05 and r[1] == 0)
    J = dict(reader='RALLP_H', start=511, weights='w', not_equal=[], two={'105': 8e-3, '108': 2e-4}, ok=False, map='m'); say('gap only beside blanks, below .01: passes, and the first answer stays written', (lambda q: q['ok'] and q['first_check'] is False and q['two'] == {'105': 4e-4, '108': 2e-4})(judge(J, {'105': (4e-4, 9e-3), '108': (2e-4, 0.)}))); say('.02 beside blanks: fails', not judge(J, {'105': (4e-4, 2e-2), '108': (2e-4, 0.)})['ok']); say('.002 in a whole crop: fails', not judge(J, {'105': (2e-3, 9e-3), '108': (2e-4, 0.)})['ok']); say('an unequal window: fails', not judge(dict(J, not_equal=['007']), {'105': (4e-4, 9e-3), '108': (2e-4, 0.)})['ok']); say('one window only: fails', not judge(J, {'105': (4e-4, 9e-3)})['ok'])
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        def table(f, gain, P, G): seg, A = RB.fake(np.random.default_rng([4, P]), gain, P, G, .03, .005, .004); np.savez(f'{d}/{f}.npz', auc=np.concatenate(A), reader=np.array([f'{a}|{s}' for a in ('RALLP', 'RALLP_H') for s in RB.S]), place=np.array([f'p{i}' for i in range(P)]), seg=seg); return f'{d}/{f}.npz'
        al = {str(i): f'p{i}' for i in range(85)}; W = cmd_edge(table('a', .08, 39, 9), table('b', .08, 85, 8), None, {'1': 'p3', '2': 'p4'}); say('a large gain keeps its word', len(set(W[k, m] for k in ('SCROLL',) for m in (-MOVE, 0., MOVE))) == 1); Z = dict(np.load(f'{d}/b.npz')); D = (Z['auc'][3:] - Z['auc'][:3]); q = RB.gap(Z['auc'][3:], Z['auc'][:3], Z['seg'], [Z['auc'][:3], Z['auc'][3:]]); Z['auc'][3:] -= (q[0] - q[1]) - .001; np.savez(f'{d}/c.npz', **Z); W = cmd_edge(f'{d}/a.npz', f'{d}/c.npz', None, al); say('a word that hangs by .001 is named OPEN when every place is touched', len({W['PARIS4', m] for m in (-MOVE, 0., MOVE)}) == 2); W = cmd_edge(f'{d}/a.npz', f'{d}/c.npz', None, {'1': 'p3'}); say('one touched place of 85 moves the mean by .002 / 85 and leaves it', len({W['PARIS4', m] for m in (-MOVE, 0., MOVE)}) == 1)
        lk = f'{d}/look'; os.makedirs(lk); json.dump({'000': 'P4_a_1', '001': 'P4_a_2', '002': 'PHerc_x', '003': 'P4_b_1'}, open(f'{lk}/KEY.json', 'w')); full = g.integers(1, 255, (17, 1024, 1024)).astype(np.uint8)
        for k, w in (('000', full), ('001', v), ('002', v), ('003', full)): np.save(f'{lk}/w{k}.npy', w); np.save(f'{lk}/p{k}.npy', np.packbits((w != 0).any(0), axis=-1))
        json.dump(dict(letters=[dict(n='P4_a_1', place='A'), dict(n='P4_a_2', place='A2'), dict(n='P4_b_1', place='B')]), open(f'{d}/clear.json', 'w')); say('only the Paris 4 window with blanked px is named, with its place', touched(lk, f'{d}/clear.json') == {'001': 'A2'})
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(check=cmd_check, edge=cmd_edge, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
