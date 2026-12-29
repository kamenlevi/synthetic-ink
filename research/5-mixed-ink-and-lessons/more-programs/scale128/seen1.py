"""seen1.py (lab scale128): the test page. Does our best reader (RALLP_S) read 0814 better if its first layers take mean and spread from papyrus px only? Same weights, same windows, same crops; only crops that hold a blanked px (all 17 layers zero) are answered again. Processor only.
  map START OUT          label-free: OUT/SEEN__RALLP_S__s<START>.npy (0814's windows in their order) and .json. Proof first: two windows drawn by seed 893999 are also answered as built and must equal the card's map within .001
  read OUT GO            opens the labels, once. GO = a file with one unchanged line of the judge's holding 'SEEN1 MAY BE READ' and this file's md5 -> OUT/<SET>.npz, the word, the prints
  test                   self-checks on made-up maps
Everything else is imported unchanged: score_real1s.py 36fb25fc (labels moved 8 px, sets, tables' px), score_big1.py d994c042 (the measure), read_big1.py 4dd51096 (gap), bigmap.py c94ffe6c (the crops), lab firstink's seenorm.py 3925f44c (the repair)."""
import sys, os; os.environ['DEV'] = 'cpu'; os.environ.setdefault('OMP_NUM_THREADS', '1'); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import re, json, time, numpy as np, score_real1s as N, score_big1 as S, read_big1 as RB
stop, md5 = S.stop, S.md5; FI = 'LABS/firstink/code'; PINS = {f'{H}/score_real1s.py': '36fb25fca7649f462158b6e56cd5519e', f'{H}/bigmap.py': 'c94ffe6c01896c7498ab19456aad4d5e', f'{FI}/seenorm.py': '3925f44ca5a3a016003d7f7d965cb045', **N.PINS}; LK = f'{os.path.dirname(H)}/out/big1/look'; PO = S.B0 + '/first_painters/data/pod_out/c1222-real1s/out/out'; HOME = 'DISK/Prizes/scale128_maps/real1s_home'; NAME = 'READING PAPYRUS ONLY HELPS'
def pins(): [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]; S.pins()
def windows(): return [(int(k), n) for k, n in sorted(json.load(open(f'{LK}/KEY.json')).items()) if not n.startswith('P4_')]
def again(net, torch, SN, v, st, pap, old, seen=True, bs=2):
    """one window: old answers, with every crop that holds a blanked px answered again (seen: mean and spread from its papyrus px only). Returns the new map and the number of such crops"""
    import bigmap as M; hole = (v == 0).all(0); o = old.copy(); at = [(y, x) for y, x in M.AT if pap[y + 32:y + 96, x + 32:x + 96].any() and hole[y:y + 128, x:x + 128].any()]
    for y, x in at:
        k = ~hole[y:y + 128, x:x + 128]; SN.seen(k if seen else None)
        try:
            with torch.no_grad(): u = net((torch.from_numpy(v[:, y:y + 128, x:x + 128].astype(np.float32)) - st[0])[None] / st[1])[0].numpy()
        finally: SN.seen(None)
        o[y + 32:y + 96, x + 32:x + 96] = u[32:96, 32:96]
    return o, len(at)
def cmd_map(start, out):
    pins(); sys.path.append(FI); import seenorm as SN, big1 as B, bigmap as M; s = int(start); R2, px, a2, torch = B.Q.frozen(); torch.set_num_threads(1); M.exact(torch); t0 = time.time(); J = json.load(open(f'{HOME}/CHECK__RALLP_S__s{s}.json')); J['ok'] or stop('the card\'s map is not a checked one'); f = f'{PO}/LOOK__RALLP_S__s{s}.npy'; md5(f) == J['map'] or stop('another map than the checked one'); w = f'{PO}/T3__RALLP_S__0B__s{s}.pt'; md5(w) == J['weights'] or stop('other weights'); net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)); net.eval(); C = np.load(f, mmap_mode='r'); W = windows(); I = json.load(open(f'{LK}/INDEX.json'))['stats']; two = {W[int(q)][0] for q in np.random.default_rng(893999).choice(len(W), 2, replace=False)}; O = np.full((len(W), 1024, 1024), np.nan, np.float16); g = {}; n = 0; os.makedirs(out, exist_ok=True)
    for j, (i, _) in sorted(enumerate(W), key=lambda q: q[1][0] not in two):
        v = np.load(f'{LK}/w{i:03d}.npy'); pap = np.unpackbits(np.load(f'{LK}/p{i:03d}.npy'), axis=-1).astype(bool); old = np.asarray(C[i], np.float32)
        if i in two: a, _ = again(net, torch, SN, v, I[i], pap, old, seen=False); g[f'{i:03d}'] = S.near(a, old); g[f'{i:03d}'] <= 1e-3 or stop(f'window {i}: this processor and the card differ by {g[f"{i:03d}"]:.1e}')
        r, m = again(net, torch, SN, v, I[i], pap, old); n += m; O[j] = r; print(f'{time.time() - t0:.0f}s window {i:03d}: {m} crops with a blanked px answered again', flush=True)
    np.array_equal(np.isfinite(O), np.isfinite(np.asarray(C[[i for i, _ in W]]))) or stop('other px were looked at'); np.save(f'{out}/SEEN__RALLP_S__s{s}.npy', O); json.dump(dict(start=s, windows=[i for i, _ in W], again=n, as_built=g, weights=J['weights'], card=J['map'], map=md5(f'{out}/SEEN__RALLP_S__s{s}.npy'), code=md5(os.path.abspath(__file__)), sec=round(time.time() - t0)), open(f'{out}/SEEN__RALLP_S__s{s}.json', 'w')); print('MAPPED', s, n, 'crops again;', 'as built here against the card', g)
def word(q, left):
    lo, hi = q[0] - q[1], q[0] + q[1]
    if lo > 0: return NAME if min(left.values()) > 0 else 'NOT SETTLED (one piece carries it)'
    return 'READING PAPYRUS ONLY HURTS' if hi < 0 else 'NO GAIN, up to +.01' if hi < .01 else 'NOT SETTLED'
def one(Z, key, carries, say=print):
    R = Z['reader'].astype(str).tolist(); A, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(A).all() and len(set(pl)) == len(pl) or stop('a value is missing, or a place comes twice'); V = {a: np.array([A[R.index(f'{a}|{s}')] for s in N.STARTS]) for a in ('ASBUILT', 'SEEN')}; q = RB.gap(V['SEEN'], V['ASBUILT'], seg, [V['ASBUILT'], V['SEEN']], 1); left = {str(k): round(float((V['SEEN'] - V['ASBUILT']).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; w = ('TOO FEW PLACES FOR A WORD' if len(pl) < 30 or len(set(seg)) < 6 else word(q, left)) if carries else None
    say(f'\n{key}: {len(pl)} places on {len(set(seg))} pieces; how often ink beats bare papyrus (.5 = guessing). A LOOK AT LETTERS USED BEFORE'); [say(f'   {a:7s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}') for a, v in V.items()]; say(f'papyrus only minus as built: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}] (95 %{"" if carries else ", a print"}); better at {int(((V["SEEN"] - V["ASBUILT"]).mean(0) > 0).sum())} of {len(pl)} places; with one piece left out {left}'); carries and say(f'WORD: {w}'); return q, left, w
def allowed(go, me): l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'SEEN1 MAY BE READ' in q and me in q]; len(l) == 1 or stop("not exactly one line of the judge's with SEEN1 MAY BE READ and this file's md5")
def cmd_read(out, go):
    me = md5(os.path.abspath(__file__)); allowed(go, me); pins(); os.path.exists(f'{out}/SCROLL_MOVED.npz') and stop('read already'); W = windows(); V = {}
    for s in N.STARTS:
        J = json.load(open(f'{out}/SEEN__RALLP_S__s{s}.json')); f, c = f'{out}/SEEN__RALLP_S__s{s}.npy', f'{PO}/LOOK__RALLP_S__s{s}.npy'; J['windows'] == [i for i, _ in W] and J['code'] == me and md5(f) == J['map'] and md5(c) == J['card'] == json.load(open(f'{HOME}/CHECK__RALLP_S__s{s}.json'))['map'] and len(J['as_built']) == 2 and max(J['as_built'].values()) <= 1e-3 or stop(f'start {s}: not the maps of this rule'); a, b = np.load(f, mmap_mode='r'), np.load(c, mmap_mode='r'); at = {i: j for j, (i, _) in enumerate(W)}; V[f'SEEN__s{s}'] = lambda i, a=a, at=at: np.asarray(a[at[i]]); V[f'ASBUILT__s{s}'] = lambda i, b=b: np.asarray(b[i])
    T = N.truths({f'{i:03d}': n for i, n in W}); print("SEEN1, 0814's labels moved 8 px onto the ink for both")
    for q in ('SCROLL_MOVED', 'FAINT_MOVED', 'STRONG_MOVED', 'SCROLL_LIE'): r = S.table(V, *T[q]); np.savez(f'{out}/{q}.npz', **r); one(r, q, q == 'SCROLL_MOVED')
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); pins(); sys.path.append(FI); import seenorm as SN, big1 as B, bigmap as M; R2, px, a2, torch = B.Q.frozen(); torch.set_num_threads(1); g = np.random.default_rng(7); torch.manual_seed(4); net = px.build_net(a2.NETS['HS']).eval(); v = g.integers(90, 160, (17, 1024, 1024)).astype(np.uint8); pap = np.zeros((1024, 1024), bool); pap[200:460, 200:460] = True; v[:, 300:380, 300:380] = 0; st = (125., 35.)
    def whole(v): return M.answers(net, v, st, pap, 'cpu', torch, B.KB, bs=2)
    a = whole(v); b, n = again(net, torch, SN, v, st, pap, a, seen=False); say(f'crops answered again as built give the map back (largest gap {S.near(a, b):.1e}, {n} crops)', S.near(a, b) < 1e-5 and n > 0); c, m = again(net, torch, SN, v, st, pap, a); d = np.abs(np.nan_to_num(c - a)); hole = (v == 0).all(0); far = np.ones((1024, 1024), bool); [far.__setitem__((slice(y + 32, y + 96), slice(x + 32, x + 96)), False) for y, x in M.AT if hole[y:y + 128, x:x + 128].any()]; say('the repair changes answers, but only of crops that hold a blanked px', m == n and d.max() > 1e-3 and d[far].max() == 0); v2 = v.copy(); v2[:, 300:380, 300:380] = g.integers(90, 160, (17, 80, 80)); w0 = whole(v2); f = np.isfinite(a) & ~far; ring = f & ~hole; ring[284:396, 284:396] = False; e = lambda z: float(np.abs(z - w0)[ring].mean()); say(f'16 px or more from the hole the repaired answers lie closer to those of the papyrus without a hole ({e(c):.4f} against {e(a):.4f})', e(c) < .6 * e(a)); say('after it nothing stays switched on', np.array_equal(whole(v)[np.isfinite(a)], a[np.isfinite(a)]))
    def halt(f):
        try: f(); return ''
        except SystemExit as x: return str(x)
    q = lambda t: carries(t)
    def carries(gain, seed=3, sp=.03): seg, A = RB.fake(np.random.default_rng(seed), gain, 39, 7, sp, .008, .003, .7); return one(dict(reader=np.array([f'{a}|{s}' for a in ('ASBUILT', 'SEEN') for s in N.STARTS]), auc=np.concatenate(A), place=np.array([f'p{i}' for i in range(39)]), seg=seg), 'made up', True, lambda *a: None)[2]
    say('a planted gain of .06 is named, a loss of .06 too', carries(.06) == NAME and carries(-.06) == 'READING PAPYRUS ONLY HURTS'); r = {t: np.mean([carries(t, k) == NAME for k in range(400)]) for t in (0., .01, .02, .03)}; say('how often HELPS comes at a true gain of 0 / .01 / .02 / .03 (made-up noise): ' + ' / '.join(f'{x:.0%}' for x in r.values()), r[0.] <= .04)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d: me = md5(os.path.abspath(__file__)); L = f'2026-12-22 09:00:00 [the judge] -> lab scale128: SEEN1 MAY BE READ {me}\n'; p = lambda t: (open(f'{d}/GO', 'w').write(t), halt(lambda: allowed(f'{d}/GO', me)))[1]; say("only one unchanged line of the judge's opens it", p(L) == '' and all(p(t) for t in (L.replace(me, '0' * 32), L.replace('[the judge]', '[the lead]'), '', L + L)))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(map=cmd_map, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
