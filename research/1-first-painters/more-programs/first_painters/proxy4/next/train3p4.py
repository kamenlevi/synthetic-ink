"""PARIS4 CROSS-SCROLL TRAINER, GROUP 1 (the painter lab; the test rules / (250a) / (255) 04ecce9e section 3 Q2 / (255a) d222dd39). Arms PUBR and PUBQ.
A wrapper around train3mix.py 30d2c4e5 (the trainer that made PUB = MB-0B s511-514), imported UNCHANGED (md5 asserted). MB's recipe is reused as is: T3.world on cell 0B, T3.pool('RP') = MB's real pool,
a2.train, NET, steps, M.ts('0B', s). What is new is ONE object, Union: PUB's batch with its 8 real slots re-drawn from the UNION of MB-0B's real pool and P4A's real pool (kit_P4B), by letter share.
  Union rule ((255) Q2), per batch k and real slot j, all draws from rng([seed, 9393, k, j]):
    class b by px.CMIX (as the cutter); source = P4A with probability nP4[b] / (n0B[b] + nP4[b]) (letter counts of class b in the two restricted pools), else 0B; then a letter uniformly
    within that source's class b, an ink px, and the crop spot, by the cutter's own real-crop lines (re-typed below, class fixed); then the cutter's augmentation lines.
  Blank slots 8-15: a2.Pool.batch(PUB's pool, rng([seed, 7171, k])), byte-identical to PUB's (MB's) blank crops.
  PUBR = P4A's pool on ALL ITEMS3_P4B source windows (180); PUBQ = on sorted(src)[::4] (45), route B's RQ rule.
Thread pins ((241) 6): all five thread variables are set to constants HERE, before numpy is imported, so the dispatcher's inherited values cannot change them.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
TRAIN3MIX_MD5 = '30d2c4e5e0f889f5eaf989d466d620f0'; KIT_MD5 = 'e908172dcc9f0d29e28d5c5d28eb18e3'; ITEMS_MD5 = 'a0627ff32eea662d6c787e30a16570d8'; SEEDS = (511, 512, 513); ARMS = ('PUBR', 'PUBQ')
import hashlib
assert hashlib.md5(open(f'{H}/train3mix.py', 'rb').read()).hexdigest() == TRAIN3MIX_MD5, 'REFUSED: train3mix.py is not 30d2c4e5'
import train3mix as X; L, T3, G, A, C = X.L, X.T3, X.G, X.A, X.C; M, stem3, S = T3.M, T3.stem3, T3.S
def world_p4(kit, items, px, a2, s):
    """P4A's windows (kit_P4B, fold 0, kept train windows only) and the ITEMS3_P4B source windows, as T3.world does for a cell"""
    K = json.load(open(f'{kit}/KIT_P4.json')); assert A.md5f(f'{kit}/KIT_P4.json') == KIT_MD5 and K['cell'] == 'P4B' and K['test_windows_in_kit'] == 0, 'REFUSED: not kit_P4B e908172d'
    assert A.md5f(f'{items}/ITEMS3_P4B.npz') == ITEMS_MD5, 'REFUSED: not ITEMS3_P4B a0627ff3'
    D = A.Data(kit, 0); TU = A.units(px, D, D.names); W = a2.order(D, TU, {D.seg[n] for n in D.names}, s); assert set(W) == set(D.names) and len(W) == K['n_train']
    return D, TU, W, S.sources(D, items, 'P4B', D.names)
def crop_b(p, r, b, px):
    """the cutter's real-crop lines (cutter.py 4cb99e6b make().Pool.one, the 'else' branch), with the class b given instead of drawn; -> crop (normalised), labels"""
    for _ in range(400):
        p.tries += 1; L_ = p.ink[b]; q = r.random() * p.cum[b][-1]; w, pp = L_[int(np.searchsorted(p.cum[b], q, 'right').clip(0, len(L_) - 1))]; a = np.array(divmod(int(pp[r.integers(len(pp))]), px.HW)); lab = p.lab[w]
        c = C.spot(r, a, px.TR, px.HW, lab, p.reach)
        if c is None: continue
        y, x = c; n = px.TR; V = np.array(p.v[w][:, y:y + n, x:x + n]); return (V.astype(np.float32) - p.st[w][0]) / p.st[w][1], lab[y:y + n, x:x + n]
    raise AssertionError('no crop found')
class Union:
    def __init__(s, p0, pP, seed, px, a2):
        s.p0, s.pP, s.seed, s.px, s.a2, s.k = p0, pP, seed, px, a2, 0
        s.n0 = [len(q) for q in p0.ink]; s.nP = [len(q) for q in pP.ink]; s.share = [nP / (n0 + nP) for n0, nP in zip(s.n0, s.nP)]; assert all(s.n0) and all(s.nP), 'REFUSED: a strength class is empty'
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        px = s.px; X_, Y_ = s.a2.Pool.batch(s.p0, np.random.default_rng([s.seed, 7171, k])); z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
        for j in range(8):
            r = np.random.default_rng([s.seed, 9393, k, j]); b = int(np.searchsorted(px.CMIX, r.random(), 'right')); src = s.pP if r.random() < s.share[b] else s.p0; v, l = crop_b(src, r, b, px)
            g, o, tl = r.standard_normal(3) * .1; v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; q = int(r.integers(4)); v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); f = r.random() < .5; X_[j], Y_[j] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
        return X_, Y_
def code(): return {'train3p4.py': A.md5f(os.path.abspath(__file__))} | X.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ARMS and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, _ = T3.world(a, px, a2, c, s, sp, False); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = world_p4(a.kit, a.items, px, a2, s); keep = srcP if arm == 'PUBR' else sorted(srcP)[::4]
    pP = C.make(a2, px, DP, TUP, WP, M.ts(c, s), src=S.real_part(a2, DP, TUP, keep, s, 100))
    u = Union(p0, pP, M.ts(c, s), px, a2); e4 = float(np.dot(np.diff(np.r_[0, px.CMIX, 1])[:3], u.share)); print('UNION', arm, 's', s, 'n0', u.n0, 'nP4', u.nP, 'share by class', [round(x, 4) for x in u.share], 'expected P4A share of real slots', round(e4, 4), 'P4 windows', len(keep), flush=True)
    z = C.Ahead(u, a.helpers, a.steps) if a.helpers else u; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, p4_windows=len(keep), n0=u.n0, nP4=u.nP, share=u.share, expected_p4_share=e4, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), kit=KIT_MD5, items=ITEMS_MD5,
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
