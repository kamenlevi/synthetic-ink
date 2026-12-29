"""lab ingredient look 2 scorer: RP 1A's four readers on 1B's half (the test rules; PF0 amendment 4 items 2 and 10).
'What frozen real-ink readers rely on in faint 0814 letters'. Every number carries the tag: A's test letters (A scored them; A's faint hint came from them).
Imports ingredient.py UNCHANGED (53966049) and reuses its versions(), prepare(), ed() and tile(); every version is scored with YC.score_W
exactly as in pass 1 (mode W). New here, and only this:
  READERS  RP1A_SEAL.json's RP 1A weights (teach/rp1a_set, md5 each; seal md5 given on the command line and printed); the seal names the
           same split as RP_SEAL (SPLIT3 9a50c243); RP_SEAL.json itself must still be 45164a08 (byte for byte); none in DEVLIST.
  LETTERS  PAIRS_P2 rows of set H1B only (521, fold 1); near spots from NEAR_P2 through H1B rows only; every letter's crop equals the list's.
  REFUSAL  every scored window must lie outside 1A's training list (SPLIT3 cell 1A); STOP otherwise.
  VERSIONS pass 1's H1A list on 1B's letters: own ownfill rm_fine rm_mid rm_coarse | target tgtfill bt_* | gt_* | ownnear. No 0139, no
           plants, no mode C (the test rules: no plants for 1A's readers were filed).
  C0_1A    before any letter, per reader, label-free: synthetic disks (as ingredient.dry: no letter, no PAIRS row) on the first 0814 window of
           1A's OWN training list; the W path against fixin.forward on the edited crop; max |d| < 1e-5, else STOP. -> OUT/C0_1A__<reader>.json

       ingredient_1a.py OUT --check      geometry only (no reader, no score): loads the 521 letters and checks counts, windows and refusals
output: OUT/P1A__<reader>.npz: X_h1b (versions x letters), ver_h1b, row_h1b (PAIRS_P2 rows), comp_h1b, bin_h1b, win_h1b, meta"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np, cv2, torch
import ingredient as I, ops as O
YC, FI, T3, A, cg5 = I.YC, I.FI, I.T3, I.A, I.cg5
SEAL1A, W1A = f'{I.TE}/RP1A_SEAL.json', f'{I.TE}/rp1a_set'; TOL1A = 1e-5; N_H1B = 521
def load_h1b(P, tr1a):
    Q = np.load(I.PAIRS); NQ = np.load(I.NEAR); near = {int(b): (int(r[7]), int(r[8])) for s, b, r in zip(NQ['set'], NQ['base'], NQ['rows']) if str(s) == 'H1B'}; H = []
    for i in range(len(Q['set'])):
        if str(Q['set'][i]) != 'H1B': continue
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, Q['rows'][i]); f == 1 or I.stop('an H1B row not of fold 1')
        d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or I.stop('letter differs from the list')
        P.names[w] == str(Q['win'][i]) or I.stop('window differs from the list'); P.names[w] in tr1a and I.stop('a scored window is in 1A training')
        H.append(I.L_(kind='h1a', i=i, j=j, b=b, w=w, at=(y, x), don=(dy, dx), tw=tw, tgt=(ty, tx), K=K, comp=str(Q['comp'][i]), near=near.get(i), same=tw == w))
    len(H) == N_H1B or I.stop(f'{len(H)} H1B letters, not {N_H1B}')
    return H
def c0_1a(a, px, a2, P, Dsh, nm, h, tr1a, m):
    """label-free W-path check on the reader's own training half (synthetic disks; no letter): max |d| against fixin.forward"""
    w = next(i for i in sorted(range(P.N), key=lambda i: P.names[i]) if P.names[i] in tr1a and P.w[i]['sample'] == 'PHerc0814'); nmw = P.names[w]
    st = px.norm_stats(Dsh, [nmw], {})[0]; blank = px.allow_of(P.t[w], P.pap[w]); V, S, G, sb = I.prepare(px, m, P, w, nm + '__C0', f'{a.out}/cache', blank, st)
    g = np.random.default_rng(4243); yy, xx = np.mgrid[:160, :160]; dmax = []
    for k in range(3):
        r = g.uniform(14, 26); K = np.abs(np.hypot(yy - 80, xx - 80) - r) < 4; at = tuple(int(v) for v in g.integers(200, 1024 - 360, 2))
        it = I.L_(kind='h1a', i=-1, j=10 ** 6 + k, b=0, w=w, at=at, don=(at[0] + 170, at[1]), tw=w, tgt=(at[0], at[1] + 170), K=K, comp='c0', near=None, same=True)
        vl, c = I.versions(P, V, it, 1); _, _, e = next(v for v in vl if v[0] == 'rm_mid'); p, s = YC.map_W(m, V, st, S, G, at, e)
        y0, y1, x0, x1, s2 = YC.box(at); cr = np.array(V[:, y0:y1, x0:x1]); wy, wx, val = e; cr[:, wy - y0, wx - x0] = val; dmax.append(float(np.abs(p[s] - FI.forward(m, cr, st, S)[s2]).max()))
    for f in os.listdir(f'{a.out}/cache'):
        if '__C0__' in f: os.remove(f'{a.out}/cache/{f}')
    res = {'pass': bool(max(dmax) < TOL1A), 'max_d': max(dmax), 'per_disk': dmax, 'window': nmw, 'reader': nm, 'weights': h, 'tol': TOL1A, 'at': I.now()}
    json.dump(res, open(f'{a.out}/C0_1A__{nm}.tmp.json', 'w'), indent=1); os.replace(f'{a.out}/C0_1A__{nm}.tmp.json', f'{a.out}/C0_1A__{nm}.json'); return res
def main(a):
    t00 = time.time(); torch.set_num_threads(a.threads); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision()
    for k, f in (('seal', I.SEAL), ('dev', I.DEV), ('pairs', I.PAIRS), ('near', I.NEAR), ('fixin', f'{HERE}/vendor/fixin.py'), ('yard_cause', f'{HERE}/vendor/yard_cause.py')): I.md5(f) == I.FILED[k] or I.stop(f'{k} is not the filed one')
    I.md5(f'{HERE}/ingredient.py') == '53966049ac63bb96fe60f75d3f01705f' or I.stop('ingredient.py is not the released one')
    sp = json.load(open(I.SPLIT)); I.md5(I.SPLIT) == json.load(open(I.SEAL))['split'] or I.stop('other split'); tr1a = set(sp['cells']['1A']['train'])
    P = cg5.Pack(I.PACK, 1, 'train'); Dsh = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    H = load_h1b(P, tr1a); wins = sorted({h.w for h in H})
    print(f'{I.now()} look 2 (RP 1A on 1B\'s half) | H1B {len(H)} (same-window {sum(h.same for h in H)}, near {sum(h.near is not None for h in H)}) | places {len({h.comp for h in H})} | windows {len(wins)} | none in 1A training | {I.TAGLINE}', flush=True)
    if a.check: print('CHECK ONLY (geometry; no reader, no score): passed'); return
    I.md5(SEAL1A) == a.seal_md5 or I.stop('RP1A_SEAL.json is not the one named'); Z = json.load(open(SEAL1A)); Z['split'] == I.md5(I.SPLIT) or I.stop('RP 1A sealed on another split')
    DV = json.load(open(I.DEV)); names = {n: h for n, h in Z['weights'].items() if n.split('__')[2] == '1A' and n.split('__')[3] in a.readers.split(',')}; len(names) == len(a.readers.split(',')) or I.stop('a reader is not sealed')
    for n in names: (n.split('__')[1] == 'RP' and n not in DV['weights']) or I.stop(f'{n}: not a real-ink reader, or a declared paint reader')
    os.makedirs(f'{a.out}/cache', exist_ok=True); st, blank = {}, {}
    code = {f: I.md5(f'{HERE}/{f}') for f in ('ingredient_1a.py', 'ingredient.py', 'ops.py', 'ingstats.py', 'vendor/fixin.py', 'vendor/yard_cause.py')}
    for nm, h in sorted(names.items()):
        fp = f'{a.out}/P1A__{nm}.npz'
        if os.path.exists(fp): print('done already', nm, flush=True); continue
        I.md5(f'{W1A}/{nm}.pt') == h or I.stop(f'{nm} is not the sealed weight'); t = time.time(); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{W1A}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
        c0 = c0_1a(a, px, a2, P, Dsh, nm, h, tr1a, m); print(f'{I.now()} {nm} C0_1A (label-free, {c0["window"]}): W path vs full forward max |d| {c0["max_d"]:.2e} -> {"PASS" if c0["pass"] else "FAIL"}', flush=True)
        c0['pass'] or I.stop('C0_1A misses 1e-5: nothing is scored')
        X = np.full((len(I.V_H1A1), len(H)), np.nan); nv = 0
        for w in wins:
            YC.yield_pc2()
            if w not in st: st[w] = px.norm_stats(Dsh, [P.names[w]], {})[0]; blank[w] = px.allow_of(P.t[w], P.pap[w])
            tw0 = time.time(); V, S, G, sb = I.prepare(px, m, P, w, nm, f'{a.out}/cache', blank[w], st[w]); tp = time.time() - tw0
            for q, it in enumerate(H):
                if it.w != w: continue
                vl, c = I.versions(P, V, it, 1); (c.Km == (I.AS.sdist(it.K) <= I.AS.MPX)).all() or I.stop('Km differs from away_spots')
                for name, at, e in vl: X[I.V_H1A1.index(name), q] = YC.score_W(px, m, V, st[w], S, G, sb, it.K, at, e); nv += 1
            print(f'{I.now()} {nm} window {P.names[w]}: prep {tp:.0f} s, {nv} versions so far, {time.time() - t:.0f} s', flush=True)
            del G
        meta = dict(run=nm, weights=h, look=2, seal1a=a.seal_md5, code=code, filed=I.FILED, split=I.md5(I.SPLIT), threads=a.threads, versions=I.V_H1A1, tag=I.TAGLINE, c0_1a=c0, seconds=round(time.time() - t))
        np.savez(fp[:-4] + '.tmp.npz', meta=json.dumps(meta), X_h1b=X, ver_h1b=np.array(I.V_H1A1), row_h1b=np.array([it.i for it in H]), comp_h1b=np.array([it.comp for it in H]),
                 bin_h1b=np.array([it.b for it in H]), win_h1b=np.array([P.names[it.w] for it in H])); os.replace(fp[:-4] + '.tmp.npz', fp)
        print(f'{I.now()} {nm} saved {fp} | {nv} versions | {time.time() - t:.0f} s | {I.TAGLINE}', flush=True)
    print(f'{I.now()} done | {time.time() - t00:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--readers', default=''); p.add_argument('--seal-md5', default=''); p.add_argument('--threads', type=int, default=4)
    p.add_argument('--check', action='store_true'); main(p.parse_args())
