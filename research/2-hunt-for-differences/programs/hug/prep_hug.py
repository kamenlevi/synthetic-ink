"""lab hug cache prep (no score, no arm, no word): the per-reader, per-window statistics cache that mode-W scoring needs (tplant.prep's arithmetic, unchanged:
efree.wpass on the BARE window; mu / var of the reader's normalisation, the sorted blank-px map 'sb', the window's norm stats 'st'), for the 39 windows of TR2 (i)'s 449 letters.
Writes ONLY hug/out/cache/EFW__<reader>__<w>.npz. Asserts: no window in 1A / 1B training (H1A / H1B), LIST_ea1, V2's TEST segments or the reserve.
"""
import json, os, sys, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/tplant', f'{LB}/efree']
import tr2 as T2
TR, E, np, cg5 = T2.TR, T2.E, T2.np, T2.cg5; T = TR.T; YC = E.YC
CACHE = f'{HERE}/out/cache'
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def cache_file(nm, w): return f'{CACHE}/EFW__{nm}__{w}.npz'
def windows(P):
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); ws = sorted(set(int(w) for w in np.asarray(z['w'])[sel]))
    SP = json.load(open(E.SPLIT)); tr = set(SP['cells']['1B']['train']) | set(SP['cells']['1A']['train']); s33 = set(json.load(open(E.LIST_ea1))['windows'])
    v2 = {w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part'] == 'TEST'}; rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}
    for w in ws: (P.names[w] not in tr and P.names[w] not in s33 and P.segs[w] not in v2 and P.segs[w] not in rs) or stop(f'window {P.names[w]} is excluded')
    return ws
if __name__ == '__main__':
    T2.pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); ws = windows(P)
    rd = [n for n in T.CELLS[0] + T.CELLS[1] if n.split('__')[-1][1:] in os.environ['HUG_READERS'].split(',')]; nms, load = T.readers(px, a2, torch, rd); os.makedirs(CACHE, exist_ok=True)
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); t = time.time()
    print(f'prep_hug {E.md5f(os.path.abspath(__file__))}: {len(ws)} windows, readers {nms}', flush=True)
    for nm in nms:
        m = load(nm)
        for w in ws:
            f = cache_file(nm, w)
            if os.path.exists(f): continue
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G, mp
            np.savez(f + '.tmp.npz', mu=np.stack([x[0].numpy() for x in S]), var=np.stack([x[1].numpy() for x in S]), sb=sb, st=np.array(st)); os.replace(f + '.tmp.npz', f)
        print(f'prep {nm}: {time.time() - t:.0f} s; peak {YC.foot()}', flush=True)
