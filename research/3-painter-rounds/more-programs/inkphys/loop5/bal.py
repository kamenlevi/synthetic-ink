"""lab inkphys loop5/bal.py: the features with balanced 'other ink' masks. For one comparison (letters ia of A against letters ib of B, one repeat): every letter also gets the mask of a random letter of the OTHER class, cut away where it would cover the letter; then all features are computed anew, both classes by the same code. So both classes carry real + painted masks. The CNN does the same exchange on its layers (fitcnn.data).
If a letter has too little papyrus left with its partner's mask, the next random partner is tried (at most 20); a letter that never fits is dropped and counted.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import feat as FE; from common import *; import time
D1, D2 = FE.D1, FE.D2; one = np.ones((96, 96), bool); C_ = {}
def src(f):
    if f not in C_: z = np.load(f); c = np.load(f'{HERE}/{z["src"]}'); md5f(f'{HERE}/{z["src"]}') == str(z['src_md5']) or stop('crops changed: ' + f); ix = z['idx']; C_[f] = dict(X=c['X'][ix], bare=c['bare'][ix].astype(bool), other=c['other'][ix].astype(bool), K=z['K'].astype(bool), win=z['win'], names=z['names'].tolist())
    return C_[f]
def row(D, i, extra, ZW, names):
    K = D['K'][i]; o = (D['other'][i] | extra) & ~K; b = D['bare'][i] & ~o; zo = D2.zc_crop(D['X'][i], K, b, o, one); out = []
    for z in (zo, ZW[str(D['win'][i])]):
        f = D2.feats(D['X'][i], K, b, o, one, z, zo)
        if f is None: return None
        f |= FE.outline(K); out.append([f[k] for k in names])
    return out
def make(t, ZW):
    A, B = src(t['A']), src(t['B']); r = np.random.default_rng([57, t['seed']]); res = {}; nm = A['names']; nm == B['names'] or stop('names'); lost = {}
    for side, P, ip, Q, iq in (('a', A, t['ia'], B, t['ib']), ('b', B, t['ib'], A, t['ia'])):
        rows = np.full((len(ip), 2, len(nm)), np.nan, np.float32); keep = np.zeros(len(ip), bool)
        for u, i in enumerate(ip):
            for j in r.choice(iq, 20):
                q = row(P, i, Q['other'][j], ZW, nm)
                if q is not None: rows[u] = q; keep[u] = True; break
        res |= {f'F{side}_crop': rows[:, 0], f'F{side}_window': rows[:, 1], f'keep_{side}': keep}; lost[side] = int((~keep).sum())
    np.savez(t['X'], **res, A=t['A'], B=t['B'], ia=np.array(t['ia']), ib=np.array(t['ib']), code=md5f(os.path.abspath(__file__))); return lost
def main(tasks, part):
    i, n = map(int, part.split('/')); T = {}; [T.setdefault(t['X'], t) for t in json.load(open(tasks))['tasks'] if 'gbm' in t['fam']]; ZW = FE.winframe(); t0 = time.time()
    for q, (x, t) in enumerate(sorted(T.items())):
        if q % n != i or os.path.exists(x): continue
        print(os.path.basename(x), len(t['ia']), len(t['ib']), 'dropped', make(t, ZW), f'{time.time() - t0:.0f} s', flush=True)
    print('done', flush=True)
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; main(a[0], a[2] if len(a) > 2 else '0/1')
