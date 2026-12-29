"""lab p4method, the test rules the test rules 01de15fb section 4: (242a) 879c00c0 check 3 (ink side / normal direction) on the Paris4 pack, with check 2 (surface index) beside.
The statistic is lab tune's tune.py 6338db2a checks(), copied line for line in substance; only the reader of a window changes (Paris4 pack store instead of the 0211 render):
  window profile = mean over P of each of the 17 layers, P = papyrus & ~missing-CT (pap / miss from the pack's per-window files, unpacked); place = MANIFEST_V5 comp; place profile = mean of its windows;
  pooled = mean over places. C2: s = host.py bf259d46 surface(pooled); PASS if 7.0 <= s <= 9.0 (argmax beside). C3: r = round(s), D = pooled[r-4] - mean(pooled[r+2 .. min(r+8, 16)]);
  95 % interval by 4000 place draws (seed 59): NORMAL if above 0, REVERSED if below 0, AMBIGUOUS otherwise.
Run per segment (places of that segment only) and pooled over all live windows (both halves, P4_INDEX a0669030, dropped windows excluded). Label-free: no hand label, no teacher, no reader.
"""
import os, sys, json, hashlib
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '1'
LB = 'LABS/'; HERE = f'{LB}/fe3host'; sys.path.insert(0, HERE)
import numpy as np
import host as HO
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
IDX = f'{LB}/p4build/P4_INDEX.json'; MAN = 'DISK/paris4_places/build/pack/MANIFEST_V5.json'
PIN = {IDX: 'a06690308c52b2755722f2bf3a5814db', f'{HERE}/host.py': 'bf259d46b0e55d201c82eeaa17cd0319', MAN: '97c52ad476c7b1f4915ec60a7f83a9b4'}
def check(PP, u):
    pooled = PP.mean(0); s = float(HO.surface(pooled)); r = int(round(s)); hi = min(r + 8, 16)
    if not 4 <= r <= 14: return dict(places=len(u), C2=dict(surface=s, argmax=int(np.argmax(pooled)), word='PASS' if 7.0 <= s <= 9.0 else 'FAIL'), C3=dict(r=r, word='AMBIGUOUS', why='r outside 4..14: D undefined (the checker 16:5x)'), pooled_profile=[float(x) for x in pooled])
    def D(x): return float(x[r - 4] - x[r + 2:hi + 1].mean())
    rng = np.random.default_rng(59); d = [D(PP[rng.integers(0, len(u), len(u))].mean(0)) for _ in range(4000)]; lo, up = np.percentile(d, [2.5, 97.5])
    c2 = 'PASS' if 7.0 <= s <= 9.0 else 'FAIL'; c3 = 'NORMAL' if lo > 0 else 'REVERSED' if up < 0 else 'AMBIGUOUS'
    return dict(places=len(u), C2=dict(surface=s, argmax=int(np.argmax(pooled)), word=c2), C3=dict(r=r, offsets=[r - 4, [r + 2, hi]], D=D(pooled), ci95=[float(lo), float(up)], draws=4000, seed=59, word=c3), pooled_profile=[float(x) for x in pooled])
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 10 or sys.exit('run at nice >= 10'); out = sys.argv[1]; os.path.exists(out) and sys.exit('REFUSED: output exists')
    for f, m in PIN.items(): md5f(f) == m or sys.exit(f'{f} is not {m}')
    MF = {q['win']: q['comp'] for q in json.load(open(MAN))['windows']}; W = [w for w in json.load(open(IDX))['windows'] if not w['dropped']]; prof, pl, sg = [], [], []
    for w in W:
        V = np.load(w['sv'], mmap_mode='r'); pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool); miss = np.unpackbits(np.load(w['sv'].replace('_sv.npy', '_miss.npy')), axis=-1).astype(bool)
        V.shape[0] == 17 and pap.shape == V.shape[1:] == miss.shape or sys.exit(f'{w["win"]}: shapes'); P = pap & ~miss
        prof.append(np.array([V[z][P].astype(np.float64).mean() for z in range(17)])); pl.append(MF[w['win']]); sg.append(w['seg'])
    prof = np.array(prof); R = dict(code=md5f(os.path.abspath(__file__)), index=md5f(IDX), windows=len(W), per_segment={}, note='C3 = (242a) check 3; C2 beside')
    def by(sel):
        pls = [p for p, k in zip(pl, sel) if k]; u = sorted(set(pls)); PP = np.array([prof[[i for i, (p, k) in enumerate(zip(pl, sel)) if k and p == q]].mean(0) for q in u]); return PP, u
    for s_ in sorted(set(sg)):
        PP, u = by([g == s_ for g in sg]); R['per_segment'][s_] = dict(windows=sg.count(s_), **check(PP, u)); print(s_, json.dumps({k: v for k, v in R['per_segment'][s_].items() if k != 'pooled_profile'}), flush=True)
    PP, u = by([True] * len(W)); R['all'] = dict(windows=len(W), **check(PP, u)); print('ALL', json.dumps({k: v for k, v in R['all'].items() if k != 'pooled_profile'}), flush=True)
    json.dump(R, open(out, 'w'), indent=1); print(out, md5f(out))
