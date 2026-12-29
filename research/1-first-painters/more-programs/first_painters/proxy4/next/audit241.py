"""
 Host-derived settings: pod3d_rq 0bcea4ee and train3arms14 ad45f354 take NONE from the host. Their settings are code constants: helpers 6 (pod3d_rq L87), OMP_NUM_THREADS 1 (L82),
 torch.set_num_threads(2) and cv2.setNumThreads(1) (train3arms14 L320), px's cv2.setNumThreads(4) at import, overridden by L320. The cores() value only gates (< 8 -> SLOW_HOST, L42).
 So the 13.6-core and 10.2-core hosts derive the SAME tuple. Each control is run once per host label with that tuple (as filed), plus BESIDE runs that vary the knobs to show what they would do.
 C2: hashes of batches 0..199 through Ahead(pool, helpers, 200).batch() exactly as a2.train calls it, and pool.at(k) direct.
 C3: a2.train(pool via Ahead, 'HS', ts(0A, 501), 200 steps, 'cpu'), twice per host label; md5 of the state_dict bytes in key order and the loss. BESIDE: torch threads 4, once.
"""
import sys, os, json, hashlib, argparse, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms14 as Q
mode, pack, split, inkroot, out = sys.argv[1:6]; assert mode in ('c2', 'c3') and not os.path.exists(out), 'REFUSED: mode, or output exists'
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); import torch, cv2; Q.stem3.full_precision(); cv2.setNumThreads(1); torch.set_num_threads(2)
assert Q.A.md5f(split) == '9a50c243ad3e181ed336c78768dbcb63', 'REFUSED: not SPLIT3 9a50c243'
C, S_ = '0A', 501; SP = json.load(open(split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=pack, split=split, ink=inkroot), px, a2, C, S_, SP, True); TS = Q.M.ts(C, S_)
mk = lambda: Q.pool('RQ', a2, px, D, TU, W, C, S_, src, ink); h = lambda b: hashlib.md5(np.ascontiguousarray(b[0]).tobytes() + np.ascontiguousarray(b[1]).tobytes()).hexdigest()
DERIVED = {'host 13.6 cores': dict(helpers=6, torch=2, cv2=1), 'host 10.2 cores': dict(helpers=6, torch=2, cv2=1)}
R = dict(audit='(241) ' + mode, code=dict(audit241=Q.A.md5f(__file__), train3arms14=Q.A.md5f(Q.__file__)), cell=C, seed=S_, ts=int(TS), derived=DERIVED, runs=[]); t0 = time.time()
def stream(helpers, cvt, n=200):
    cv2.setNumThreads(cvt); p = mk(); z = Q.C.Ahead(p, helpers, n) if helpers else p; return [h(z.batch(None)) for _ in range(n)]
if mode == 'c2':
    for lab, st in DERIVED.items(): R['runs'].append(dict(label=lab, settings=st, hashes=stream(st['helpers'], st['cv2']))); print(lab, 'done', round(time.time() - t0), flush=True)
    for lab, hp, cvt in (('BESIDE direct pool.at(k), no helpers', 0, 1), ('BESIDE helpers 1', 1, 1), ('BESIDE helpers 3, cv2 threads 4', 3, 4)): R['runs'].append(dict(label=lab, settings=dict(helpers=hp, cv2=cvt), hashes=stream(hp, cvt))); print(lab, 'done', round(time.time() - t0), flush=True)
    H0 = R['runs'][0]['hashes']; R['same_as_first'] = {r['label']: r['hashes'] == H0 for r in R['runs']}; R['first_batch_hash'] = H0[0]; R['all_200_md5'] = hashlib.md5(''.join(H0).encode()).hexdigest()
else:
    for lab, st, rep in [(l, s, k) for l, s in DERIVED.items() for k in (1, 2)] + [('BESIDE torch threads 4', dict(helpers=6, torch=4, cv2=1), 1)]:
        cv2.setNumThreads(st['cv2']); torch.set_num_threads(st['torch']); t = time.time(); m, loss = a2.train(Q.C.Ahead(mk(), st['helpers'], 200), Q.X.NET, TS, 200, 'cpu')
        sd = m.state_dict(); wh = hashlib.md5(b''.join(sd[k].detach().cpu().contiguous().numpy().tobytes() for k in sorted(sd))).hexdigest()
        R['runs'].append(dict(label=lab, rep=rep, settings=st, weights_md5=wh, loss=float(loss), sec=round(time.time() - t))); print(lab, rep, wh, repr(float(loss)), round(time.time() - t), 's', flush=True)
    by = {}; [by.setdefault(r['label'], []).append(r['weights_md5']) for r in R['runs']]
    R['same_setting_repeats_bitwise'] = {l: len(set(v)) == 1 for l, v in by.items() if len(v) > 1}; R['two_host_settings_equal'] = by['host 13.6 cores'][0] == by['host 10.2 cores'][0]
R['sec'] = round(time.time() - t0); json.dump(R, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out); print(json.dumps({k: v for k, v in R.items() if k != 'runs'}), flush=True)
