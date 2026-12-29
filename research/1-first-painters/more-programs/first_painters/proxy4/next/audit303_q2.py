"""
QUESTION: does FU5, whose recipe STEP 2 copied, also call bare papyrus ink on the scroll IT pair-trained on (Paris4), away from its pair px? STEP2 did on .9420 of cleared 0211.
DATA: FU5's own kit only (podkit_g2b/p4 = the 180 P4A training windows). No P4B window is in it (asserted). The 21 P4A windows dropped from the kit are not read.
(ii) DECIDES. Px = bare in P4A's real labels: the frozen recipe's own label-0 rule px.allow_of (on papyrus, T <= 64, >= 8 px from T >= 64), missing CT excluded. Input as in FU5's training: the whole 1024 window, px.norm_stats over its papyrus.
     Reader = readers_firstlook0211's FU5 (mean of three seeds, smoothed): the same call that gave STEP2 .9420 and FU5 .2879 on 0211.
  ALL 180 kit windows are pair hosts, so 'host / elsewhere' is by distance to FU5's pair tiles (every 160 px tile in HOSTS_P4; paint and labels never leave a tile): NEAR = inside a tile or within 64 px of one; AWAY = farther than 64 px from every tile.
  64 px = 0211's own host margin, and the net's receptive radius is under 64 px, so an AWAY px never had a painted or labelled px in view. DECIDING GROUP = AWAY, pooled over windows (the judge's words: 'away from its pair px'); NEAR and pooled beside.
  READING, filed by the judge: AWAY share > .5 -> 'the recipe over-fires on the papyrus of the scroll it pair-trains on'; < .2 -> '0211 differs'; else OPEN.
  Beside, no word: STRICT bare = also >= 64 px from every px with T >= 64 (0211's cleared px were chosen >= 64 px from anything a reader saw); median and IQR over windows.

LIMITS: bare = a teacher's T <= 64, faint ink may hide there (raises the share); 0211's cleared px were chosen by readers (a0 / r4 low), these were not, so the two shares are not like for like; in-sample scroll for FU5.
"""
import sys, os, json, runpy, argparse, time, resource, numpy as np
NEXT = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [NEXT, os.path.dirname(NEXT), 'LABS/first_painters/code/proxy4/prep0211']; import audit303_b1 as B1
from scipy import ndimage as ndi
md5f = B1.md5f; die = B1.die; KIT = B1.SIDE['P4'][2]; NS = 3; ME = md5f(os.path.abspath(__file__)); PIN = {f'{NEXT}/audit303_b1.py': 'fae2fea133c281c238bd0ba52acd3534', f'{B1.C}/audit303_b2v2.py': '7e62c2d0deceeefa1962279b11611c95', f'{NEXT}/readers_firstlook0211.py': '4ddf372b693a6a8d405b6147f680deee', f'{KIT}/MANIFEST.json': B1.SIDE['P4'][3]}
def groups(bare, T, pap, tiles):
    """-> masks of the bare px: near / away from the pair tiles, and the strict-bare part of each"""
    m = np.ones(bare.shape, bool)
    for y, x in tiles: m[y:y + 160, x:x + 160] = False
    away = ndi.distance_transform_edt(m) > 64; ink = (T >= 64) & pap; far = ndi.distance_transform_edt(~ink) >= 64 if ink.any() else np.ones_like(away); return dict(near=bare & ~away, away=bare & away, near_strict=bare & ~away & far, away_strict=bare & away & far)
def word(q): return 'the recipe over-fires on the papyrus of the scroll it pair-trains on' if q > .5 else '0211 differs' if q < .2 else 'OPEN'
def selftest():
    b = np.ones((1024, 1024), bool); T = np.full(b.shape, 30, np.uint8); T[900:910, 900:910] = 200; b[892:918, 892:918] = False; g = groups(b, T, np.ones_like(b), [(100, 200)])
    ok = [g['near'][100, 200] and g['near'][100, 200 + 159 + 64] and not g['near'][100, 200 + 159 + 65], g['away'][100, 200 + 159 + 65], not (g['near'] & g['away']).any(), (g['near'] | g['away']).sum() == b.sum(), not g['away_strict'][900, 850] and bool(g['away'][900, 850]) and g['away_strict'][900, 836], word(.6).startswith('the recipe'), word(.1) == '0211 differs', word(.5) == 'OPEN', word(.2) == 'OPEN']
    print('SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(q) for q in ok]); return all(ok)
def pins(): [md5f(p) == h or die(p) for p, h in PIN.items()]
def data():
    import a3data as A; man = json.load(open(f'{KIT}/MANIFEST.json')); [md5f(f'{KIT}/p4/{f}') == man[f'p4/{f}'] or die(f) for f in ('MANIFEST_V5.json', 'SPLIT_P4.json', 'STORES.json', 't_0.npy', 'pap_0.npy', 'miss_0.npy', 'sv_0.npy')]
    D = A.Data(f'{KIT}/p4', 0); W = [w['win'] for w in json.load(open(f'{KIT}/p4/MANIFEST_V5.json'))['windows']]; te = set(json.load(open(f'{KIT}/p4/SPLIT_P4.json'))['cells']['P4B']['test']); len(W) == 180 and sorted(D.names) == sorted(W) and not set(W) & te or die('a P4B test window, or not the 180'); return D, W
def win(shard, out):
    os.path.exists(out) and die('exists'); t0 = time.time(); pins(); D, W = data(); import torch, readers_firstlook0211 as RF; torch.set_num_threads(4); px = RF._env()['px']; f = RF.reader('FU5', device='cpu'); H = np.load(f'{KIT}/g2/HOSTS_P4.npz', allow_pickle=False); MS = np.load(f'{KIT}/p4/miss_0.npy', mmap_mode='r'); h, ty, tx = (H[k] for k in ('host', 'ty', 'tx')); rows = {}
    for i in range(shard, 180, NS):
        n = W[i]; T, pap = D.T(n), D.P(n); miss = np.unpackbits(np.asarray(MS[i]), axis=-1).astype(bool); bare = px.allow_of(T, pap) & ~miss; q = h == n; g = groups(bare, T, pap, list(zip(ty[q].tolist(), tx[q].tolist()))); y = np.asarray(f(np.asarray(D.V(n)), px.norm_stats(D, [n])[0])); y.shape == T.shape and np.isfinite(y).all() or die('output'); rows[n] = {k: [int((y[m] >= .5).sum()), int(m.sum())] for k, m in g.items()}
        if len(rows) % 10 == 0: print(f'shard {shard}: {len(rows)} windows {time.time() - t0:.0f} s', flush=True)      # progress only
    json.dump(dict(kind='win', shard=shard, code=ME, rows=rows), open(out, 'w')); print('PART', out, md5f(out), f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB {time.time() - t0:.0f} s')
def crops(s, out):
    os.path.exists(out) and die('exists'); t0 = time.time(); pins(); import audit303_b2v2 as B2; tr, tm, kit, km, sub, hf, _ = B1.SIDE['P4']; md5f(tr) == tm or die('trainer'); rf, rh = B1.REF['P4'][s]; md5f(rf) == rh or die('steplog'); ref = json.load(open(rf))['batches'][0]; ref['k'] == 0 or die('steplog order')
    D, W = data(); G = runpy.run_path(tr, run_name='q2'); R2, A = G['R2'], G['A']; X15 = R2.X15; cg5, px, a2, _ = A.frozen(); G['stem3'].add(px, a2); import torch, cv2, readers_firstlook0211 as RF; torch.set_num_threads(4); G['stem3'].full_precision(); cv2.setNumThreads(1)
    p, q = RF.W['FU5'][s - 511]; f'__s{s}.pt' in p and md5f(p) == q or die('FU5 weights'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(p, map_location='cpu')); m.eval(); MS = np.load(f'{KIT}/p4/miss_0.npy', mmap_mode='r')
    a = argparse.Namespace(pack=f'{B1.F0}/data/cgen5/pack', split=f'{B1.F0}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='/dev/null', kit=f'{kit}/{sub}', items=f'{kit}/items', hosts=f'{kit}/g2/{hf}', cfile=f'{kit}/g2/C_PUBF.json', steps=19200, dry=False, device='cpu', helpers=0)
    cap = []; o = X15.swapped
    def sw(p_, ink, q_, seed): r = o(p_, ink, q_, seed); cap.append(r); return r
    X15.swapped = sw; z, F, _ = R2.build(a, px, a2, '0B', s, json.load(open(a.split)), 'U4R0'); P = cap[-1]; nl = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; X0, Y0 = z.at(0); B1.same(X0, Y0, ref) == 'md5' or die('batch 0 is not the pod batch'); P.v = [B2.Rec(v, px.TR) for v in P.v]; BR = {}; C = dict(ignored=[0, 0], ignored_bare=[0, 0])
    for k in range(B1.N):
        X, M = np.empty((16, px.NL, px.TR, px.TR), np.float32), []
        for i in range(8):
            r = np.random.default_rng([z.seed, 8686, k, i]); va, vb, la, lb, b, w = P.duo(r); js = r.bit_generator.state; n = w[0]; j = list(P.w).index(n); y, x = P.v[j].at; c = np.s_[y:y + px.TR, x:x + px.TR]; raw = np.asarray(P.v[j].a[(slice(None),) + c]); np.array_equal((raw.astype(np.float32) - P.st[j][0]) / P.st[j][1], b) or die('recorded place is not the crop')
            if n not in BR: BR[n] = (px.allow_of(D.T(n), D.P(n)) & ~np.unpackbits(np.asarray(MS[W.index(n)]), axis=-1).astype(bool), D.P(n))
            for e, (v, l) in enumerate(((va, la), (vb, lb))):
                r.bit_generator.state = js; xv, yl, T = B1.aug(v, l, r, nl); X[2 * i + e] = xv; k or (np.array_equal(xv, X0[16 + 2 * i + e]) and np.array_equal(yl, Y0[16 + 2 * i + e])) or die('batch 0 not rebuilt'); g = (l == 255) & BR[n][1][c] & ~(raw == 0).all(0); M.append((T(g), T(g & BR[n][0][c])))
        with torch.no_grad(): S = torch.sigmoid(m(torch.from_numpy(X))).float().numpy()
        for u, (g, gb) in zip(S, M):
            for nm, q_ in (('ignored', g), ('ignored_bare', gb)): C[nm][0] += int((u[q_] >= .5).sum()); C[nm][1] += int(q_.sum())
    json.dump(dict(kind='crops', seed=s, code=ME, rows=C), open(out, 'w')); print('PART', out, md5f(out), f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB {time.time() - t0:.0f} s')
def join(out, fs):
    os.path.exists(out) and die('exists'); J = [json.load(open(q)) for q in fs]; all(j['code'] == ME for j in J) or die('other code'); w = [j for j in J if j['kind'] == 'win']; c = {j['seed']: j['rows'] for j in J if j['kind'] == 'crops'}; sorted(j['shard'] for j in w) == [0, 1, 2] and set(c) == set(B1.SEEDS) or die('parts'); R = {n: r for j in w for n, r in j['rows'].items()}; len(R) == 180 or die('windows'); o = {}
    print(f'(ii) FU5, share >= .5 on P4A px the real labels call bare, 180 windows\n{"":14s}{"px":>12s}{"share":>8s}{"windows":>9s}{"median":>8s}{"q25":>7s}{"q75":>7s}{"> .5":>7s}')
    for k, ks in (('AWAY', ['away']), ('NEAR', ['near']), ('POOLED', ['near', 'away']), ('AWAY strict', ['away_strict']), ('NEAR strict', ['near_strict'])):
        a = np.array([np.sum([r[q] for q in ks], 0) for r in R.values()], float); s = a.sum(0); v = a[a[:, 1] >= 1000]; v = v[:, 0] / v[:, 1]; q = np.percentile(v, [25, 50, 75]); o[k] = dict(px=int(s[1]), share=s[0] / s[1], windows=len(v), q25_50_75=q.tolist(), windows_above_half=float((v > .5).mean())); print(f'{k:14s}{int(s[1]):12d}{s[0] / s[1]:8.4f}{len(v):9d}{q[1]:8.3f}{q[0]:7.3f}{q[2]:7.3f}{(v > .5).mean():7.3f}')
    wd = word(o['AWAY']['share']); print(f'\nREADING (AWAY {o["AWAY"]["share"]:.4f}): {wd}\n\n(i) beside: ignored px of FU5\'s own training crops, share >= .5 (all | real-bare), per seed 511 512 513'); I = {}
    for nm in ('ignored', 'ignored_bare'): t = np.sum([c[s][nm] for s in B1.SEEDS], 0); I[nm] = dict(px=int(t[1]), share=float(t[0] / t[1]), per_seed=[c[s][nm][0] / c[s][nm][1] for s in B1.SEEDS]); print(f'  {nm:14s}{int(t[1]):12d}{t[0] / t[1]:8.4f}   ' + ' '.join(f'{q:.3f}' for q in I[nm]['per_seed']))
    json.dump(dict(what='(303) Q2, reading filed by the judge 06:15:26', code=ME, parts={q: md5f(q) for q in fs}, ii=o, word=wd, i=I, windows=R), open(out, 'w'), indent=1); print('JSON', out, md5f(out))
if __name__ == '__main__':
    v = sys.argv[1:]
    if v == ['selftest']: sys.exit(0 if selftest() else 1)
    if v[:1] == ['win'] and len(v) == 3 and v[1] in '012': win(int(v[1]), v[2])
    elif v[:1] == ['crops'] and len(v) == 3: crops(int(v[1]), v[2])
    elif v[:1] == ['join'] and len(v) == 8: join(v[1], v[2:])
    else: sys.exit(__doc__)
