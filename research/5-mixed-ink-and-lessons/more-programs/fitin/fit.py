"""fit.py (lab fitin): agree.py 's lesson for our small reader on 0814's papyrus without labels, one start. No label is opened here except by 'read'.
  time START            20 steps on real papyrus, seconds a step and peak
  fit START HALF        RALLP_S learns norm scales and shifts from the windows of half HALF (128 px crops without any hole) -> out/fit/s<START>__h<HALF>.pt + .json
  map START             0814's 57 windows, each with the numbers learned on the OTHER half -> maps/RALLP_S__s<START>__AGREE/<window>.npy, every 2nd px; parts of MAXSEC (exit 9)
  read START GO         quick check, one start: ranking and marks on bare papyrus against the untouched reader; GO = a file with the judge's line holding 'FITIN AGREE MAY BE READ' and this file's md5"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import bn as B, agree as A
import re, json, time, resource, numpy as np
H, E, F, stop, md5 = B.H, B.E, B.F, B.stop, B.md5; STEPS, N, CROP, LR = 200, 8, 128, 1e-3; AGREE = 'agree.py'
def windows(h): q = B.halves(); return [i for i, _ in E.windows() if q[i] == h]
def food(W, torch):
    """-> (crops(rg, n), held-out crops): 128 px crops without a hole, scaled like their window; two windows drawn by a filed seed are held out"""
    I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; r = np.random.default_rng(870020); out = set(int(x) for x in r.choice(W, 2, replace=False)); V = {}
    for i in W:
        v = np.load(f'{E.LK}/w{i:03d}.npy', mmap_mode='r'); k = (np.asarray(v[8]) == 0) & (np.asarray(v[0]) == 0); c = np.pad(k.cumsum(0).cumsum(1), ((1, 0), (1, 0))); g = np.arange(0, 1024 - CROP + 1, 16); y, x = np.meshgrid(g, g, indexing='ij'); free = c[y + CROP, x + CROP] - c[y, x + CROP] - c[y + CROP, x] + c[y, x] == 0
        if free.any(): V[i] = v, np.argwhere(free) * 16
    def draw(rg, n, who):
        o = []
        for _ in range(n): i = who[int(rg.integers(len(who)))]; v, at = V[i]; y, x = at[int(rg.integers(len(at)))]; o.append((np.asarray(v[:, y:y + CROP, x:x + CROP], np.float32) - I[i][0]) / I[i][1])
        return torch.from_numpy(np.stack(o)), torch.ones(n, CROP, CROP, dtype=torch.bool)
    learn = [i for i in V if i not in out]; held = [i for i in V if i in out] or stop('no window held out'); return (lambda rg, n: draw(rg, n, learn)), draw(np.random.default_rng(870021), 16, held), len(learn), held
def peak(): return f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'
def cmd_time(s): q = B.ready(fast=False); t = q[3]; net = B.net_of(q, 'RALLP_S', int(s)); c, h, *_ = food(windows(0), t); t0 = time.time(); r = A.adapt(net, c, h, t, steps=20, lr=LR, n=N, EVERY=20); print(f'{(time.time() - t0) / 20:.2f} s a step with two looks at the held-out crops; {r["learned"]} of {r["of"]} numbers learn;', peak())
def cmd_fit(s, h):
    f = f'{H}/out/fit/s{s}__h{h}'
    if os.path.exists(f + '.json'): return
    q = B.ready(fast=False); t = q[3]; net = B.net_of(q, 'RALLP_S', int(s)); c, held, n, out = food(windows(int(h)), t); t0 = time.time(); r = A.adapt(net, c, held, t, steps=STEPS, lr=LR, n=N, seed=int(s) * 10 + int(h), say=lambda x: print(x, flush=True)); os.makedirs(f'{H}/out/fit', exist_ok=True); r['ok'] and t.save(net.state_dict(), f + '.pt'); json.dump(dict(r, windows=n, held=out, agree=md5(f'{H}/code/{AGREE}'), code=md5(os.path.abspath(__file__)), sec=round(time.time() - t0)), open(f + '.json', 'w')); print('FIT', s, h, 'OK' if r['ok'] else r['why'], f'{time.time() - t0:.0f}s', peak()); sys.exit(0 if r['ok'] else 6)
def cmd_map(s):
    d = f'{H}/maps/RALLP_S__s{s}__AGREE'; os.makedirs(d, exist_ok=True); h = B.halves(); todo = [i for i, _ in sorted(E.windows(), key=lambda w: h[w[0]]) if not os.path.exists(f'{d}/{i:03d}.npy')]
    if not todo: return
    q = B.ready(); t = q[3]; net = B.net_of(q, 'RALLP_S', int(s)); b = B.base('RALLP_S', int(s)); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; now = None
    for i in todo:
        if time.time() - B.T0 > float(os.environ.get('MAXSEC', 1e9)): print('PART OVER AGREE', s, len(os.listdir(d)), 'of', len(h), flush=True); sys.exit(9)
        if 1 - h[i] != now: now = 1 - h[i]; json.load(open(f'{H}/out/fit/s{s}__h{now}.json'))['ok'] or stop('that half collapsed'); net.load_state_dict(t.load(f'{H}/out/fit/s{s}__h{now}.pt', weights_only=True)); net.eval()
        o = B.seen(q, net, np.load(f'{E.LK}/w{i:03d}.npy'), I[i], np.isfinite(b(i)))[::2, ::2]; np.save(f'{d}/{i:03d}.tmp.npy', o.astype(np.float16)); os.replace(f'{d}/{i:03d}.tmp.npy', f'{d}/{i:03d}.npy')
    print('MAPPED AGREE', s, peak(), flush=True)
def cmd_read(s, go):
    me = md5(os.path.abspath(__file__)); sum(bool(re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q)) and 'FITIN AGREE MAY BE READ' in q and me in q for q in open(go)) == 1 or stop("no line of the judge's for this file"); f = f'{H}/out/AGREE_s{s}.json'; os.path.exists(f) and stop('read already'); W = E.windows(); b = B.base('RALLP_S', int(s)); d = f'{H}/maps/RALLP_S__s{s}__AGREE'; g = lambda i: np.load(f'{d}/{i:03d}.npy'); same = lambda i: b(i)[::2, ::2]; T = B.N.truths({f'{i:03d}': n for i, n in W}); J = {}; print('QUICK CHECK, ONE START, 0814 used windows')
    for k in ('SCROLL_MOVED', 'STRONG_MOVED', 'FAINT_MOVED'): a, m, l, seg, n = B.table(dict(BASE=[same] * 3, NEW=[g] * 3), *T[k]); D = a['NEW'][0] - a['BASE'][0]; M = m['NEW'][0] - m['BASE'][0]; i = np.random.default_rng(870022).integers(0, len(D), (4000, len(D))); iv = lambda v: '%+.4f [%+.4f, %+.4f]' % (v.mean(), *np.percentile(v[i].mean(1), [1.25, 98.75])); J[k] = dict(new=a['NEW'][0].tolist(), base=a['BASE'][0].tolist(), seg=seg.tolist()); print(f"{k}: ranking {a['BASE'][0].mean():.4f} -> {a['NEW'][0].mean():.4f}, {iv(D)} (97.5 %, places only, without the luck of a start), up at {int((D > 0).sum())} of {len(D)}; bare px marked at equal marks {iv(M)}; at the old cut {l['BASE'][0].mean():.4f} -> {l['NEW'][0].mean():.4f}")
    json.dump(J, open(f, 'x'))
if __name__ == '__main__': dict(time=cmd_time, fit=cmd_fit, map=cmd_map, read=cmd_read)[sys.argv[1]](*sys.argv[2:])
