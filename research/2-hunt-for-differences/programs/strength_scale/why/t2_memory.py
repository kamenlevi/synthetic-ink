"""lab why T2: 'memory of unpainted own spots' of D2's own readers at EQUAL strength (CPU inference only; nothing is trained).
Readers: the painter lab d2_set G4__{L,H}__{0B,1B}__s*.pt (read-only, md5 = the run JSON's 'weights'), net = px.build_net(a2.NETS['S']) imported read-only from the painter lab's frozen px.py.
Crops: lab sim2's bank of the SAME cell's training half (0B readers on bank_0B, 1B on bank_1B): X0 unpainted, X_H (.170), X_L (.0678); labels Y; no augmentation (as the readings).
memory = mean over crops of AUC(reader on X0) - .50; own-spot gain = mean of AUC(painted at the reader's own strength) - AUC(X0). Ranges: places redrawn, seeds averaged per crop.
"""
import argparse, importlib.util, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import Bank, auc, boot, boot_diff, md5f, fmt, SCROLL
F = 'LABS/first_painters/'; PX, PX_MD5 = f'{F}/code/proxy/px.py', '67bb90da11c0e5d52b5a8e9c57cb98b3'; A2, A2_MD5 = f'{F}/code/proxy2/a2.py', '6f3058f495949a4b02887a44109d4b4f'
RUNS = os.environ.get('WHY_RUNS', f'{F}/data/teach/d2_set'); SEEDS = {'0B': (201, 202, 203, 204), '1B': (211, 212, 213, 214)}


def net_builder():
    assert md5f(PX) == PX_MD5 and md5f(A2) == A2_MD5, 'the painter lab code changed'
    assert 'NETS = dict(S=(24, 48, 72, 96)' in open(A2).read(), 'net width changed'
    sp = importlib.util.spec_from_file_location('px_frozen_readonly', PX); px = importlib.util.module_from_spec(sp); sp.loader.exec_module(px); return lambda: px.build_net((24, 48, 72, 96))


def run(m, B, X, idx, bs=16):
    import torch
    out = np.empty((len(idx), 128, 128), np.float32)
    with torch.no_grad():
        for a in range(0, len(idx), bs):
            j = idx[a:a + bs]; x = np.stack([B.norm(X, i) for i in j]); out[a:a + len(j)] = m(torch.from_numpy(x)).float().numpy().reshape(-1, 128, 128)
    return out


def main(a):
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2))); build = net_builder(); O = dict(code=md5f(__file__), px=PX_MD5, a2=A2_MD5, readers={}, cells={}); t0 = time.time()
    for c in SCROLL:
        B = Bank(c); idx = np.arange(B.n if a.limit is None else min(a.limit, B.n)); Y = np.asarray(B.Y[idx]); pl = B.place[idx]; per = {}
        for arm in ('H', 'L'):
            M0, MP = [], []
            for s in SEEDS[c]:
                nm = f'G4__{arm}__{c}__s{s}'; J = json.load(open(f'{RUNS}/{nm}.json')); w = f'{RUNS}/{nm}.pt'; h = md5f(w); assert h == J['weights'] and J['steps'] == 19200 and not J['dry'], f'{nm}: weights or run differ'
                m = build(); m.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)); m.eval(); O['readers'][nm] = h
                z0 = run(m, B, B.X0, idx); zp = run(m, B, B.XH if arm == 'H' else B.XL, idx)
                M0.append([auc(z0[k], Y[k]) for k in range(len(idx))]); MP.append([auc(zp[k], Y[k]) for k in range(len(idx))])
                print(f'{time.time() - t0:6.0f}s {nm}: memory {np.nanmean(M0[-1]) - .5:+.3f}, own-spot gain {np.nanmean(np.array(MP[-1]) - np.array(M0[-1])):+.3f}', flush=True)
            mem = np.nanmean(M0, 0) - .5; gain = np.nanmean(np.array(MP) - np.array(M0), 0); per[arm] = dict(mem=mem, gain=gain)
            bm, k = boot(mem, pl); bg, _ = boot(gain, pl); from scipy.stats import spearmanr; rho = spearmanr(mem, gain, nan_policy='omit')[0]
            O['cells'][f'{arm}-{c}'] = dict(memory=bm, gain=bg, places=k, crops=int(len(idx)), seeds=list(SEEDS[c]), spearman_mem_gain=float(rho), seed_memory=[float(np.nanmean(x) - .5) for x in M0], seed_gain=[float(np.nanmean(np.array(p) - np.array(q))) for p, q in zip(MP, M0)])
            print(f'  {arm}-{c} ({SCROLL[c]} at {"0.170" if arm == "H" else "0.068"}): memory of unpainted own spots {fmt(bm)} | own-spot gain {fmt(bg)} | {k} places, {len(idx)} crops | Spearman(memory, gain) per crop {rho:+.2f}', flush=True)
        O.setdefault('_per', {})[c] = per; O.setdefault('_pl', {})[c] = pl
    P, L = O.pop('_per'), O.pop('_pl'); d = boot_diff(P['1B']['H']['mem'], L['1B'], P['0B']['H']['mem'], L['0B']); O['memory_H_1B_minus_0B'] = d
    san = O['cells']['H-0B']['gain'][0] >= .08 and O['cells']['H-0B']['gain'][0] > O['cells']['H-1B']['gain'][0]; O['sanity'] = bool(san)
    rule = 'UNINFORMATIVE (sanity failed)' if not san else 'CONFIRMED' if d[0] >= .10 and d[1] > 0 else 'REFUTED' if d[0] < .05 or d[1] <= 0 else 'OPEN'; O['rule_M'] = rule
    print(f'memory H-1B minus H-0B: {fmt(d)} | sanity (H-0B own gain >= .08 and above H-1B): {san} | RULE M: {rule}')
    json.dump(O, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--limit', type=int); main(p.parse_args())
