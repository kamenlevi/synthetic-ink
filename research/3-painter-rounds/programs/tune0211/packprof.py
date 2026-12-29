"""lab tune check for the checker (14:0x): the pack's papyrus depth profile, computed exactly as tune.py checks() does on 0211, for the FWHM / surface / argmax comparison. CT + papyrus mask only
(no label, no teacher, no reader). Windows: fold-0 TRAIN windows of the pack (cg5.Pack(E.PACK, 0, 'train'), host.py's window filter: SPLIT3 cells 0A + 0B train halves, kept by shares,
minus LIST_ea1 / LIST_b0c), PHerc0139 (primary) and all scrolls beside. Per window: mean over papyrus of each of the 17 layers; place (MANIFEST comp) = mean of its windows;
pooled = mean over places. Printed per line: surface (host.surface), argmax, FWHM of (pooled - min) in layers, and the normalised profile (pooled - min) / (max - min); the same normalised
profile for 0211 from private/CHECK_PROFILES.npz (shape only, no level).
"""
import os, sys, json, hashlib
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
import numpy as np
LB = 'LABS/'; FE = f'{LB}/fe3host'
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def fwhm(p):
    y = p - p.min(); hm = y.max() / 2; ab = np.flatnonzero(y >= hm); a0, a1 = ab[0], ab[-1]
    l = a0 - (y[a0] - hm) / (y[a0] - y[a0 - 1]) if a0 > 0 else float(a0); r = a1 + (y[a1] - hm) / (y[a1] - y[a1 + 1]) if a1 < len(p) - 1 else float(a1); return float(r - l)
def summ(H, pooled): return dict(surface=float(H.surface(pooled)), argmax=int(np.argmax(pooled)), fwhm=fwhm(pooled), norm=[round(float(v), 3) for v in (pooled - pooled.min()) / (pooled.max() - pooled.min())])
def main(out):
    md5f(f'{FE}/host.py') == 'bf259d46b0e55d201c82eeaa17cd0319' or sys.exit('host.py md5'); sys.path[:0] = [FE, f'{LB}/tratio2', f'{LB}/tratio']; import host as H, tr2 as T2; E, cg5 = T2.E, T2.cg5
    SP = json.load(open(E.SPLIT)); sel = set(json.load(open(E.LIST_ea1))['windows']); rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}
    SH = json.load(open(E.SHARES)); keep = {n for n in SH['rows'] if n not in SH['dropped']}; tw = (set(SP['cells']['0A']['train']) | set(SP['cells']['0B']['train'])) & keep
    comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; P = cg5.Pack(E.PACK, 0, 'train'); by = {}
    for w, n in enumerate(P.names):
        if n not in tw or n in sel or P.segs[w] in rs: continue
        V = np.asarray(P.sv[w]); M = np.asarray(P.pap[w], bool)
        if M.mean() < .5: continue
        by.setdefault(P.w[w]['sample'], {}).setdefault(comp[n], []).append(V[:, M].astype(np.float64).mean(1))
    R = dict(code=md5f(os.path.abspath(__file__)), lines={})
    for sc in sorted(by):
        PP = np.array([np.mean(L, 0) for L in by[sc].values()]); R['lines'][sc] = dict(places=len(PP), windows=sum(len(L) for L in by[sc].values()), **summ(H, PP.mean(0)))
    allp = np.array([np.mean(L, 0) for d in by.values() for L in d.values()]); R['lines']['ALL'] = dict(places=len(allp), **summ(H, allp.mean(0)))
    Z = np.load(f'{LB}/tune0211/private/CHECK_PROFILES.npz'); R['lines']['PHerc0211 (17 windows, 5 places)'] = dict(places=len(Z['place_profiles']), **summ(H, Z['place_profiles'].mean(0)))
    json.dump(R, open(out, 'w'), indent=1)
    for k, v in R['lines'].items(): print(k, v)
    print(out, md5f(out))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 10 or sys.exit('nice >= 10'); main(sys.argv[1])
