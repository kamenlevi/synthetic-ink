"""SCORE_SPLIT (the painter lab; the test rules (a)): a BYTE-IDENTICAL faster way to make one Paris4 score part. Nothing of the filed scorers is copied or edited: the read wrapper (read_p4r2 / read_p4sc / read_p4fu / read_p4fu5,
md5-pinned below) is IMPORTED and its own functions are called: P.common, weight, its letters function (read_p4m.letters_p4m for P4A, read_p4.letters_p4 for P4B) and read_mix.score (cd485b4b, torch threads 3, cv2 1 thread).
  prep   WRAPPER CACHE                 once per letter cell: runs the wrapper's letters function (which builds cg5.Pack in memory, unchanged), then saves Pack.t / Pack.pap as .npy (memory-mapped later; re-read and
                                        checked BIT-EQUAL, dtype and shape, against the in-memory arrays), the Pack's small fields, the letter list L (pickle; re-loaded and checked deep-equal) and json.dumps(C).
  worker WRAPPER CACHE ROOTS OUTDIR --name N --sel A:B   + the wrapper's freeze / test rules args: re-pins the weight with the wrapper's weight(), rebuilds the Pack through cg5.Pack.__setstate__ (cg5's own path:
                                        it reopens sv_0.npy as a memory map) with t / pap memory-mapped from CACHE, takes the windows ws[A:B] (ws = sorted windows of L, exactly as read_mix.score orders them) and calls
                                        read_mix.score UNCHANGED on the letters of those windows only. read_mix.score computes each window alone (norm_stats / infer / smooth / allow_of / rank_in on that window's arrays),
                                        so a letter's row does not depend on which other windows are in the same call. Rows + their indices in L go to OUTDIR/w_<A>_<B>.json.
  merge  WRAPPER CACHE ROOTS OUTDIR PARTDIR --name N     + args: re-pins the weight, checks that the worker files cover ws exactly once (same cache, same code, threads 3 each), puts the rows back in L's order
                                        and writes PARTDIR/part_N.npz with the wrapper's keys in the wrapper's order (S, names, weight, T, C, code = the WRAPPER's md5, device 'cpu', threads 3, letters, when)
                                        plus NEW keys only: split_code (this file's md5), split_workers, split_sel, split_cache (cache MANIFEST md5), split_rows (md5 of each worker file).
  check  NEW.npz FILED.npz             every key of FILED except 'when' equal under np.load (value, dtype, shape) + S compared row by row (exact float equality); extra keys of NEW listed.
  rows   FILED.npz W.json [W.json ..]  the subset test: the worker rows against the filed part's rows at the same indices (exact).
"""
import argparse, hashlib, json, os, pickle, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
WR = {'read_p4r2': ('4d262088c11df7123dcd6796a9e78ba2', 'P4A'), 'read_p4sc': ('e2da25602b22a9b3ceea410ed4d6b888', 'P4A'), 'read_p4fu': ('5911906f3afa925d575b9ee554dcab38', 'P4A'),
      'read_p4fu5': ('5564eb45ad1334b8bf7ee2306ed5f999', 'P4B')}
KEEP = ('d', 'fold', 'part', 'w', 'names', 'segs', 'unit', 'src', 'N', 'H')      # the Pack fields read_mix.score can reach besides t / pap / sv; lab / hal / bad / strip / comps are left out on purpose (score never reads them: an access would raise)
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); ME = lambda: md5(os.path.abspath(__file__))
def stop(m): print('STOP:', m, flush=True); sys.exit(1)
def wrapper(name):
    name in WR or stop(f'{name}: not a supported wrapper'); f = f'{H}/{name}.py'; md5(f) == WR[name][0] or stop(f'{name}.py is not {WR[name][0][:8]}')
    av = sys.argv; sys.argv = [sys.argv[0]]; W = __import__(name); sys.argv = av; md5(W.__file__) == WR[name][0] or stop('imported wrapper differs'); return W, WR[name][1]
def letters_fn(W, cell): return W.PM.letters_p4m if cell == 'P4A' else W.P.letters_p4      # exactly what each wrapper's score() calls
def precheck(wn, n):      # the wrappers' own inline name checks in score(), before weight()
    if wn == 'read_p4fu5': n.split('__')[1] == 'FU5' or stop('score only FU5 here')
def footprint():
    import ctypes; b = ctypes.create_string_buffer(512); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 4, b)
    return int.from_bytes(b.raw[72:80], 'little') / 1e9, int.from_bytes(b.raw[240:248], 'little') / 1e9      # current / lifetime max physical footprint (rusage_info_v4)
def amd5(X):
    h = hashlib.md5()
    for i in range(len(X)): h.update(np.ascontiguousarray(X[i]).tobytes())
    return h.hexdigest()
def same(x, y):      # deep equality with types (numpy arrays: dtype, shape, bytes)
    if type(x) is not type(y): return False
    if isinstance(x, np.ndarray): return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if isinstance(x, dict): return list(x) == list(y) and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
    if isinstance(x, float) and x != x: return y != y
    return x == y
def prep(a):
    W, cell = wrapper(a.wrapper); c = a.cache; os.path.exists(f'{c}/MANIFEST.json') and stop('cache exists'); os.makedirs(c, exist_ok=True); R = W.R; t0 = time.time()
    Pk, L, C = letters_fn(W, cell)(); print('letters:', C, f'{time.time() - t0:.0f} s', flush=True)
    out = {}
    for k in ('t', 'pap'):
        X = getattr(Pk, k); type(X) is np.ndarray and X.flags.c_contiguous or stop(f'Pack.{k} is not one C array'); np.save(f'{c}/{k}.npy', X); Y = np.load(f'{c}/{k}.npy', mmap_mode='r')
        h = amd5(X); (Y.dtype, Y.shape) == (X.dtype, X.shape) and amd5(Y) == h or stop(f'{k}.npy is not bit-equal to Pack.{k}'); out[k] = dict(dtype=str(X.dtype), shape=list(X.shape), md5_bytes=h)
    st = {k: Pk.__dict__[k] for k in KEEP}; pickle.dump(st, open(f'{c}/pack_state.pkl', 'wb'), protocol=4); same(pickle.load(open(f'{c}/pack_state.pkl', 'rb')), st) or stop('pack_state round trip')
    pickle.dump(L, open(f'{c}/letters.pkl', 'wb'), protocol=4); same(pickle.load(open(f'{c}/letters.pkl', 'rb')), L) or stop('letters round trip'); open(f'{c}/letters_C.json', 'w').write(json.dumps(C))
    ws = sorted({e['w'] for e in L}); fm = {f: md5(f'{c}/{f}') for f in ('t.npy', 'pap.npy', 'pack_state.pkl', 'letters.pkl', 'letters_C.json')}
    code = {os.path.basename(m.__file__): md5(m.__file__) for m in (W, R, W.P, R.cg5) + ((W.PM,) if hasattr(W, 'PM') else ())}
    J = dict(cell=cell, made_by=a.wrapper, files=fm, arrays=out, letters=len(L), ws=ws, pins={os.path.basename(f): h for f, h in W.P.PINS.items()}, code=code, split_code=ME(), when=time.strftime('%F %T'), secs=round(time.time() - t0))
    json.dump(J, open(f'{c}/MANIFEST.json', 'w'), indent=1); print('PREP DONE', c, md5(f'{c}/MANIFEST.json'), 'footprint now / max GB %.2f / %.2f' % footprint(), flush=True)
def load_cache(c, cell, R):
    J = json.load(open(f'{c}/MANIFEST.json')); J['cell'] == cell or stop('cache is for another letter cell'); J['split_code'] == ME() or stop('cache made by another score_split')
    [md5(f'{c}/{f}') == h or stop(f'cache {f} changed') for f, h in J['files'].items()]
    st = pickle.load(open(f'{c}/pack_state.pkl', 'rb')); st['t'] = np.load(f'{c}/t.npy', mmap_mode='r'); st['pap'] = np.load(f'{c}/pap.npy', mmap_mode='r')
    Pk = R.cg5.Pack.__new__(R.cg5.Pack); Pk.__setstate__(st); L = pickle.load(open(f'{c}/letters.pkl', 'rb')); sorted({e['w'] for e in L}) == J['ws'] and len(L) == J['letters'] or stop('cache letters differ')
    return J, Pk, L, open(f'{c}/letters_C.json').read()
def common(a):
    W, cell = wrapper(a.wrapper); W.P.common(a); precheck(a.wrapper, a.name); h = W.weight(a, a.name); return W, cell, h
def worker(a):
    W, cell, h = common(a); R = W.R; J, Pk, L, Cs = load_cache(a.cache, cell, R); i0, i1 = (int(v) for v in a.sel.split(':')); sel = J['ws'][i0:i1]; sel or stop('empty selection')
    f = f'{a.outdir}/w_{i0}_{i1}.json'; os.path.exists(f) and stop('worker file exists'); os.makedirs(a.outdir, exist_ok=True); S_ = set(sel)
    idx = [i for i, e in enumerate(L) if e['w'] in S_]; Lk = [L[i] for i in idx]; print(f'{a.name} {a.wrapper} windows ws[{i0}:{i1}] = {len(sel)}, letters {len(idx)}', flush=True)
    a.device = 'cpu'; t0 = time.time(); S = R.score(a, Pk, Lk, dict(weights={a.name: h})); import torch; th = torch.get_num_threads(); fp = footprint()
    rows = S[a.name]; len(rows) == len(idx) and all(r is not None for r in rows) or stop('a letter of the slice was not scored')
    json.dump(dict(name=a.name, weight=h, wrapper=a.wrapper, wrapper_md5=W.ME(), split_code=ME(), cache=md5(f'{a.cache}/MANIFEST.json'), sel=[i0, i1], ws=sel, idx=idx, rows=rows, threads=th,
                   secs=round(time.time() - t0, 1), footprint_gb=fp[0], max_footprint_gb=fp[1], when=time.strftime('%F %T')), open(f + '.tmp', 'w'))
    os.rename(f + '.tmp', f); print('WORKER DONE', f, md5(f), f'{time.time() - t0:.0f} s, threads {th}, footprint now / max GB %.2f / %.2f' % fp, flush=True)
def merge(a):
    W, cell, h = common(a); R = W.R; J = json.load(open(f'{a.cache}/MANIFEST.json')); J['cell'] == cell and J['split_code'] == ME() or stop('cache cell / code'); [md5(f'{a.cache}/{f}') == x or stop(f'cache {f} changed') for f, x in J['files'].items()]
    Cs = open(f'{a.cache}/letters_C.json').read(); n = a.name; f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and stop('scored once already')
    fs = sorted((x for x in os.listdir(a.outdir) if x.startswith('w_') and x.endswith('.json')), key=lambda x: int(x.split('_')[1])); fs or stop('no worker files')
    Q = [json.load(open(f'{a.outdir}/{x}')) for x in fs]; cm = md5(f'{a.cache}/MANIFEST.json'); ws = J['ws']
    sl = [q['sel'] for q in Q]; sl[0][0] == 0 and sl[-1][1] == len(ws) and all(sl[i][1] == sl[i + 1][0] for i in range(len(sl) - 1)) or stop(f'worker slices do not cover ws exactly once: {sl}')
    for q in Q:
        (q['name'], q['weight'], q['wrapper'], q['wrapper_md5'], q['split_code'], q['cache'], q['threads'], q['ws']) == (n, h, a.wrapper, W.ME(), ME(), cm, 3, ws[q['sel'][0]:q['sel'][1]]) or stop(f'worker {q["sel"]}: name, weight, code, cache, threads or windows differ')
    S = [None] * J['letters']
    for q in Q:
        for i, r in zip(q['idx'], q['rows']): S[i] is None or stop(f'letter {i} twice'); S[i] = r
    all(r is not None for r in S) or stop('a letter has no row')
    np.savez(f, S=json.dumps({n: S}), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=W.ME(), device='cpu', threads=3, letters=Cs, when=time.strftime('%F %T'),
             split_code=ME(), split_workers=len(Q), split_sel=json.dumps(sl), split_cache=cm, split_rows=json.dumps({x: md5(f'{a.outdir}/{x}') for x in fs}))
    print('PART WRITTEN', f, md5(f), f'workers {len(Q)}, worker secs {[q["secs"] for q in Q]}, max footprint GB {[round(q["max_footprint_gb"], 2) for q in Q]}', flush=True)
def check(a):
    N, F = np.load(a.new), np.load(a.filed); bad = []
    for k in F.files:
        if k == 'when': continue
        if k not in N.files: bad.append(f'{k} missing'); continue
        x, y = N[k], F[k]; x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y) or bad.append(f'{k} differs ({x.dtype} {x.shape} vs {y.dtype} {y.shape})')
    SN, SF = json.loads(str(N['S'])), json.loads(str(F['S'])); list(SN) == list(SF) or bad.append('S names differ'); eq = tot = 0
    for n in SF:
        for u, v in zip(SN.get(n, []), SF[n]): tot += 1; eq += same(u, v)
        len(SN.get(n, [])) == len(SF[n]) or bad.append(f'S {n} lengths differ')
    print(f'CHECK {a.new} vs {a.filed}: keys compared {[k for k in F.files if k != "when"]}; S rows equal {eq} / {tot}; extra keys in new {[k for k in N.files if k not in F.files]}; when new {N["when"]} filed {F["when"]}')
    print('BYTE-EQUAL (every key but when, every S row)' if not bad and eq == tot else 'DIFFERS: ' + '; '.join(bad + ([f'{tot - eq} S rows'] if eq != tot else [])), flush=True); return 0 if not bad and eq == tot else 1
def rows(a):
    F = np.load(a.filed); SF = json.loads(str(F['S'])); n = list(SF)[0]; eq = tot = 0; mx = 0.0
    for w in a.workers:
        q = json.load(open(w)); q['name'] == n or stop(f'{w}: other weight')
        for i, r in zip(q['idx'], q['rows']):
            tot += 1; eq += same(r, SF[n][i]); mx = max([mx, abs(r[0] - SF[n][i][0]), abs(r[1] - SF[n][i][1])] + [abs(u - v) for u, v in zip(r[2], SF[n][i][2])])
        print(f'{os.path.basename(w)}: windows {q["ws"]}, letters {len(q["idx"])}, {q["secs"]} s, threads {q["threads"]}, max footprint {q["max_footprint_gb"]:.2f} GB')
    print(f'ROWS {n}: {eq} / {tot} rows exactly equal to {a.filed} (max |diff| {mx:.3g})', flush=True); return 0 if eq == tot else 1
if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''; p = argparse.ArgumentParser(); p.add_argument('cmd')
    if c == 'prep': [p.add_argument(x) for x in ('wrapper', 'cache')]; prep(p.parse_args()); sys.exit(0)
    if c == 'check': [p.add_argument(x) for x in ('new', 'filed')]; sys.exit(check(p.parse_args()))
    if c == 'rows': p.add_argument('filed'); p.add_argument('workers', nargs='+'); sys.exit(rows(p.parse_args()))
    c in ('worker', 'merge') or stop('prep | worker | merge | check | rows')
    [p.add_argument(x) for x in ('wrapper', 'cache', 'roots', 'outdir') + (('partdir',) if c == 'merge' else ())]; p.add_argument('--name', required=True); p.add_argument('--sel', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args(); worker(a) if c == 'worker' else merge(a)
