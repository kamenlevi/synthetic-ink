"""redo22.py: the test rules.3: the places where two GPU runs differ, for every reader, on the PROCESSOR. Same weights, letters, scorer; chosen by comparing two runs of the same reader, never by a result.
  redo faint|clear START     score_ft.score / two.score UNCHANGED, handed only the letters of those places, maps by the processor -> redo/<set>_<start>_all.npz
  splice                     puts the new letters into copies of the filed files -> gpu/scores/{R2,C2}_P4A_<s>.npz (and .two.npz), redo/{F2,FC2}_P4A_<s>.npz for the painter lab; prints counts and known answers, no score"""
import sys, os, json, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + '/../twoprints']; import safe_twice as M, numpy as np
F = M.F; G = H + '/../gpu'; G = os.path.realpath(G); CL = F + '/clear'; LST = CL + '/CLEAR2_P4A.json'; ARMS = ('BASE', 'TWIN', 'NONE', 'PUB')
OLD = dict(faint=(F + '/first/scores/F_P4A_%d.npz', G + '/scores/R_P4A_%d.npz'), clear=(CL + '/scores/F_CLEAR_%d.npz', G + '/scores/C_P4A_%d.npz'))
def ld(f): return np.load(f, allow_pickle=False)
def col(z, start): return next(i for i, n in enumerate(map(str, z['names'])) if n.startswith(start))
def places(k, s):
    a, b = (ld(p % s) for p in OLD[k]); (a['place'] == b['place']).all() or M.stop('other letters'); i, j = col(a, 'DVA4_'), col(b, 'DVA4.BASE'); o = (np.abs(a['letter'][i] - b['letter'][j]) > 1e-4) | (np.abs(a['bare'][i] - b['bare'][j]) > 1e-4); return sorted(set(map(str, a['place'][o])))
def redo(k, s):
    s = int(s); pl = set(places(k, s)); os.makedirs(H + '/redo', exist_ok=True); import two as X; C, S, Q = X.C, X.S, X.Q; J = dict(list='', start=s, out='', tags=[]); A = M.ScoreFt.__new__(M.ScoreFt); import inspect; src = inspect.getsource(S.maps); src.count("'mps'") == 1 or M.stop('maps'); g = dict(vars(S)); exec(src.replace("'mps'", "'cpu'"), g); S.maps = g['maps']
    import torch; torch.set_num_threads(2); t0 = torch.nn.Module.to; torch.nn.Module.to = lambda m, *b, **q: m if b and str(b[0]).startswith('mps') else t0(m, *b, **q); torch.mps.set_per_process_memory_fraction = lambda *_: None; M.fmd5(M.LEAN) == '36b05867ad54726ea1ccb730df5aa625' or M.stop('lean3d.py'); sys.path.insert(0, os.path.dirname(M.LEAN)); import lean3d; lean3d.on(); os.chdir(CL); M.lite(Q.imp('read_p4m').R.cg5, M.names_of('P4A' if k == 'faint' else LST))
    rel = os.path.relpath(F + '/first/out', G + '/out')
    for who, wd, tags in (('all', G + '/out', ['START'] + [f'DVA4.{a}_p{s}_b{s}' for a in ARMS] + [f'{rel}/{a}_p{s}_b{s}' for a in ('r4fibre', 'r4sink')]),):   # DVA4 = DVA4.BASE bit for bit
        f = f'{H}/redo/{k}_{s}_{who}.npz'
        if os.path.exists(f) and (k == 'faint' or os.path.exists(f + '.two.npz')): continue
        if k == 'faint': L0 = Q.letters; Q.letters = lambda h: (lambda P, K, c: (P, [e for e in K if e['place'] in pl], c))(*L0(h)); S.score('P4A', s, wd, f, G + '/GO_FTR.txt', *tags); Q.letters = L0
        else: l0 = C.load; C.load = lambda p: (lambda J, K: (J, [e for e in K if e['place'] in pl]))(*l0(p)); L0 = Q.letters; X.score(LST, s, wd, f, G + '/GO_CLEAR_FTR.txt', *tags); C.load = l0; Q.letters = L0
    print('REDONE', k, s, len(pl), 'places')
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; [print(k, s, len(places(k, s)), 'places') for k in OLD for s in (511, 512, 513)] if c == 'count' else redo(*a)
