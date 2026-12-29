"""lab place post hoc check of the test rules ('reversed memory'), report-only: memory-free proxies' AUC - .5 at painted host spots (saved MEMV of place_{c}.npz), the painter lab's swap
design: own = cell 1B's items on 0814 hosts, held-out = cell 1A's items on 0814 hosts (read_swap4.py: OTHER = {'1B': '1A'}). No reader, no new input: ITEMS3 + pack names only.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
def main(pack, ink, out):
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    cg5, px, a2, run = A.frozen(); P = items3.cg5.Pack(pack, 1, 'train'); O = dict(code=HC.md5f(os.path.abspath(__file__)), lines={}); g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; S = {}
    for c in ('1B', '1A'):
        I = np.load(f'{ink}/ink_{c}/ITEMS3_{c}.npz')['items']; Z = np.load(f'LABS/LAB_HALO_0211/place/runs/place_{c}.npz'); sc = np.array([str(P.w[int(r[6])]['sample']) for r in I])
        S[c] = dict(M=Z['MEMV'], hp=Z['hp'].astype(str), sc=sc, RD=[str(r) for r in Z['RD']]); O[f'{c}_place_npz'] = HC.md5f(f'LABS/LAB_HALO_0211/place/runs/place_{c}.npz')
    for s in ('PHerc0814', 'PHerc0139'):
        a, b = S['1B'], S['1A']; ia, ib = a['sc'] == s, b['sc'] == s; Wa, Wb = HC.draws(a['hp'][ia], 2000, 7951), HC.draws(b['hp'][ib], 2000, 7952)
        print(f'=== {s}: own = 1B ({ia.sum()} items, {len(set(a["hp"][ia]))} places), held-out = 1A ({ib.sum()} items, {len(set(b["hp"][ib]))} places)')
        for r in ('G0', 'CTX0.5', 'CTX1', 'CTX2', 'CTX4', 'BLIND', 'MEM1'):
            ka, kb = a['RD'].index(r), b['RD'].index(r); ma, mb = HC.wstats(a['M'][ia][:, [ka]], Wa)[0], HC.wstats(b['M'][ib][:, [kb]], Wb)[0]; d = HC.ci(ma - mb)
            O['lines'][f'{s} {r}'] = dict(own=HC.ci(ma), held=HC.ci(mb), own_minus_held=d)
            print(f'  {r:7s} own (1B) {g(HC.ci(ma))} | held-out (1A) {g(HC.ci(mb))} | own - held {g(d)}' + ('   [MEM1: memory exists only at 1B own-half places, so this line mixes]' if r == 'MEM1' else ''))
    json.dump(O, open(out, 'w'), indent=1)
if __name__ == '__main__': main(*sys.argv[1:4])
