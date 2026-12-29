"""

Item = (letter crop, blank base spot, noise seed), columns as in ITEMS3: bin rank comp win y0 x0 host hy0 hx0 npx_ink npx_halo. The letter's teacher field is painted on the base spot and the same spot is painted without ink, same noise; delta = difference inside the halo M. Strength and depth are NOT applied.
Output: D_<TAG>_<first item>.npz per 128 items: d = int16 (17, sum of halo pixels) = round(delta x 128), off = offsets. Nothing else is computed: no mean, no picture, no detector. Only pass / fail asserts, names, times and md5s are printed.
Refuses: a venue that has not PASSED for this model on this device, a checkpoint of the wrong fold, an A3 letter or base spot outside the cell's training half, a window the painter was trained on."""
import os, sys, json, time, argparse, hashlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, a3data as A, items3; cg5 = items3.cg5; import torch, paintlib as PL
p = argparse.ArgumentParser(); [p.add_argument(q) for q in ('data', 'fold', 'items', 'model', 'ckpt', 'out', 'tag')]; p.add_argument('--device', default='cpu'); p.add_argument('--venue'); p.add_argument('--split'); p.add_argument('--cell'); p.add_argument('--max_min', type=float, default=1e9); p.add_argument('--bs', type=int, default=8); p.add_argument('--steps', type=int, default=PL.STEPS); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); a = p.parse_args(); f, mo = int(a.fold), int(a.model); torch.set_num_threads(4); os.makedirs(a.out, exist_ok=True); T0 = time.time()
assert a.dry or (a.steps == PL.STEPS and not a.limit and a.device == 'cuda'); dev = torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device
if not a.dry: V = json.load(open(a.venue)); assert V['verdict'] == 'PASS' and V['model'] == mo and V['device'] == dev and V['ckpt'] == A.md5f(a.ckpt) and V['code']['paintlib.py'] == A.md5f(PL.__file__) and V['code'] == {q: A.md5f(os.path.join(os.path.dirname(os.path.abspath(PL.__file__)), q)) for q in V['code']} and 'venue.py' in V['code'] and V['windows_md5'] == ('27ba144229ff671999347106839ce24f', '1da64486066caea1f9cdfe7f396ea416')[mo] and V['steps'] == PL.STEPS, 'REFUSED: this device has not passed the venue check for this painter'
net, ck = PL.load(a.ckpt, mo, a.device); z = np.load(a.items); I, seeds = z['items'], z['seeds']; P = cg5.Pack(a.data, f, 'train'); assert not set(ck['cfg']['wins']) & set(P.names), 'REFUSED: the painter was trained on one of these windows'
if a.cell: q = json.load(open(a.split))['cells'][a.cell]; assert q['fold'] == f == 1 - mo; ok = {i for i, n in enumerate(P.names) if n in set(q['train'])}; assert set(I[:, 3]) | set(I[:, 6]) <= ok and not set(q['train']) & set(q['test']), 'REFUSED: an item outside the training half'
if a.limit: I, seeds = I[:a.limit], seeds[:a.limit]
def job(r, s):
    K, M, src = items3.outline(P, r); assert K.sum() == r[9] and M.sum() == r[10], 'letter or halo differs from the item list'; b = (slice(r[7], r[7] + 160), slice(r[8], r[8] + 160)); T = cg5.clean_t(P.t[r[6]][b]); assert not T[M].any(), 'the spot is not blank'
    return np.asarray(P.sv[r[6]][(slice(None),) + b]), M, T, np.maximum(T, src), P.pap[r[6]][b], int(s)
SH = 8 if a.dry else 128; n = len(I); done = 0; t1 = time.time(); R = {}
for s in range(0, n, SH):
    fp = f'{a.out}/D_{a.tag}_{s:05d}.npz'
    if os.path.exists(fp): done += 1; R[os.path.basename(fp)] = A.md5f(fp); continue
    if (time.time() - T0) / 60 + (time.time() - t1) / 60 / max(1, s // SH - done) * 1.2 > a.max_min: print(f'STOP at item {s} of {n}: time'); break
    d = []
    for i in range(s, min(s + SH, n), a.bs): d += [PL.pack16(k.astype(np.float64) - o) for k, o in PL.delta(net, [job(r, q) for r, q in zip(I[i:min(i + a.bs, s + SH)], seeds[i:min(i + a.bs, s + SH)])], a.device, a.steps)]
    assert [x.shape for x in d] == [(17, int(r[10])) for r in I[s:s + SH]]; np.savez(fp[:-4] + '.tmp.npz', d=np.concatenate(d, 1), off=np.cumsum([0] + [x.shape[1] for x in d]), first=s, tag=a.tag); os.replace(fp[:-4] + '.tmp.npz', fp); R[os.path.basename(fp)] = A.md5f(fp)
    if s == 0: print(f'{a.tag}: {(time.time() - t1) / min(SH, n):.2f} s per delta', flush=True)
full = len(R) == -(-n // SH); json.dump(dict(tag=a.tag, model=mo, fold=f, w=net.w, items=n, complete=full, dry=a.dry, steps=a.steps, device=dev, torch=torch.__version__, precision=PL.full_precision(net), scale=PL.SCALE, items_md5=A.md5f(a.items), ckpt_md5=A.md5f(a.ckpt), code={q: A.md5f(os.path.join(os.path.dirname(os.path.abspath(__file__)), q)) for q in ('paint4.py', 'paintlib.py', 'items3.py', 'a3data.py')} | {'cg5.py': A.PIN['cgen4/cg5.py']}, sec=time.time() - T0, files=R), open(f'{a.out}/PAINT_{a.tag}.json', 'w'), indent=1); print(f"{a.tag}: {'COMPLETE' if full else 'INCOMPLETE'}, {len(R)} files, {(time.time() - T0) / 60:.1f} min", flush=True); sys.exit(0 if full else 4)
