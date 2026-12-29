"""lab sim C1 (PASS_RULE.md 53f1211b): short runs of the painter lab's 2D gate reader (net S of a2.py), validated BY PLACE inside the training half. Report-only.
the painter lab's code (copied md5-identical to fcode/) supplies world(), pool(), the paint and the reader; this file adds only: the 2-fold place split, a copy of a2.train's
loop with steps = N (loss, AdamW, warm-up, cosine: unchanged) that keeps the weights at report-only checkpoints, and gate4.read's gain on new validation crops.

  
  FAMILY gate4 (arms W,S,B: gate4.py's world, the cell's whole training half) | dose (arms L,H,PL,PH,M: mix4.py on pair4 / dose4, one scroll a cell, 0B = PHerc0139, 1B = PHerc0814)
  | swap (arms XL,XH: swap4.py on the same dose world; XL read on L's crops, XH on H's, as read_swap4.py)
  one --seeds entry per fold; ARMS comma-separated; every arm of one call uses the same folds, seeds and crop draws (paired)."""
import os, sys, json, time, math, argparse, copy, hashlib, resource
LAB = 'LABS/LAB_SIM_0211'; NEXT = f'{LAB}/fcode/code/proxy4/next'; sys.path.insert(0, NEXT)
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
PACK = 'LABS/first_painters/data/cgen5/pack'; SPLIT = 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'; INKR = 'DISK/prizes_renders/the painter lab/a3main'
CIDX = {'0B': 1, '1B': 2}; VAL_ARM = {'M': 'L', 'PL': 'L', 'PH': 'H', 'XL': 'L', 'XH': 'H'}          # what each arm is read on (MIX_READ: M on .068 paint; PAIR_READ: PL on L's, PH on H's)
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def refuse(*a, **k): raise AssertionError('REFUSED: lab sim never reads LIST_ea1')
def load(family):
    if family == 'gate4': import gate4 as G
    elif family == 'swap': import swap4; G = swap4.G                              # read_swap4.py's own import: swap4 on pair4 / dose4 / gate4
    else: import mix4; G = mix4.G
    import screen2d as S; S.real3.sel = refuse; S.Sel = refuse                    # the LIST_ea1 readers can't be called from here
    return G
def foot():
    try: import subprocess; o = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=20).stdout; return [l for l in o.splitlines() if 'Footprint' in l][0].split('Footprint:')[1].strip()
    except Exception: return f'maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'
def split_places(D, W, ink, c):
    """2 folds by place (D.seg = surface component), seeded, redrawn until both sides hold letters of every class and >= 3 places with letters"""
    import numpy as np
    pl = sorted({D.seg[w] for w in W}); lp = [{D.seg[ink.w[i]] for i in b} for b in ink.plain_by]
    for t in range(1000):
        s = 8080 + CIDX[c] + t; o = np.random.default_rng(s).permutation(len(pl)); f = {pl[i]: int(j >= len(pl) // 2) for j, i in enumerate(o)}
        ok = all(any(f[p] == k for p in L) for L in lp for k in (0, 1)) and all(len({p for L in lp for p in L if f[p] == k}) >= 3 for k in (0, 1))
        if ok: return f, s
    raise AssertionError('no place split found')
def restrict(D, W, ink, keep):
    import numpy as np
    Wk = [w for w in W if D.seg[w] in keep]; ik = copy.copy(ink); ik.plain_by = [b[np.array([D.seg[ink.w[i]] in keep for i in b], bool)] for b in ink.plain_by]; ik.by = ik.plain_by
    assert Wk and all(len(b) for b in ik.plain_by), 'REFUSED: a class is empty on one side'; return Wk, ik
def slim(ink, keep_items):
    """frees the paint of letters no pool here can draw (other scroll in the dose family); used letters are untouched"""
    n = 0
    for i in range(len(ink.D)):
        if i not in keep_items and ink.D[i] is not None: ink.D[i] = None; n += 1
    return n
def over_budget(elapsed, minutes, took, est=150.0):
    """"""
    return bool(minutes) and elapsed + max([est] + list(took)) > minutes * 60
def train(px, a2, pool, seed, steps, device, ck):
    """a2.train's loop (same loss, optimiser, schedule, batch order, finite-loss and footprint guards), plus copies of the weights at the report-only checkpoints"""
    import torch, torch.nn.functional as F, numpy as np, queue, threading
    torch.manual_seed(seed); rng = np.random.default_rng([seed, 4242]); m = px.build_net(a2.NETS['S']).to(device).train(); opt = torch.optim.AdamW(m.parameters(), lr=px.LR, weight_decay=px.WD); Q = queue.Queue(4); stop = threading.Event(); snaps = {}
    def feed():
        try:
            for _ in range(steps):
                b = pool.batch(rng)
                while not stop.is_set():
                    try: Q.put(b, timeout=1); break
                    except queue.Full: pass
                if stop.is_set(): return
        except BaseException as e: Q.put(e)
    threading.Thread(target=feed, daemon=True).start(); tail = []
    try:
        for k in range(steps):
            for g in opt.param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / steps)) + .01)
            b = Q.get()
            if isinstance(b, BaseException): raise b
            x, y = torch.from_numpy(b[0]).to(device), torch.from_numpy(b[1]).to(device); z = m(x); ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(z, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if k >= int(.9 * steps): tail.append(loss.detach())
            if k % 100 == 0 or k == steps - 1: assert math.isfinite(float(loss.detach())), 'loss not finite'; px.guard()   # as a2.train: footprint under PROXY_GB (10 GB)
            if k + 1 in ck: snaps[k + 1] = {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}
    finally: stop.set()
    snaps[steps] = {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}; return snaps, float(torch.stack(tail).mean())
def gains(G, px, a2, sd, crops, device):
    import torch, numpy as np
    m = px.build_net(a2.NETS['S']); m.load_state_dict(sd); m = m.to(device).eval()
    def go(k): return np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in crops[b:b + 16]]).astype(np.float32)).to(device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(crops), 16)])
    with torch.no_grad(): P, U = go(0), go(2)
    return np.array([G.auc(x, q[1]) - G.auc(y, q[1]) for x, y, q in zip(P, U, crops)])
def main():
    p = argparse.ArgumentParser(); p.add_argument('family', choices=['gate4', 'dose', 'swap']); p.add_argument('cell', choices=['0B', '1B']); p.add_argument('arms'); p.add_argument('--steps', type=int, required=True); p.add_argument('--folds', default='0,1'); p.add_argument('--seeds', required=True); p.add_argument('--nval', type=int, default=160); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--threads', type=int, default=2); p.add_argument('--helpers', type=int, default=0); p.add_argument('--ck', default='300,600'); p.add_argument('--minutes', type=float, default=0); p.add_argument('--out', required=True); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; assert a.dry or (a.steps == 1200 and a.nval == 160), 'REFUSED: not the pre-registered length / crop count (PASS_RULE.md); use --dry'
    folds = [int(x) for x in a.folds.split(',')]; seeds = [int(x) for x in a.seeds.split(',')]; assert len(seeds) == len(folds) and all(5000 <= s < 6000 for s in seeds), 'REFUSED: seeds must be new (5000-5999), one a fold'
    arms = a.arms.split(','); ck = tuple(int(x) for x in a.ck.split(',') if x and int(x) < a.steps); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    G = load(a.family); A, M = G.A, G.M; import torch, cv2, numpy as np; torch.set_num_threads(a.threads); cv2.setNumThreads(1); import stem3; stem3.full_precision()
    assert all(x in G.ARMS for x in arms), f'REFUSED: arms {arms} not in {sorted(G.ARMS)}'
    cg5, px, a2, run = A.frozen(); sp = json.load(open(SPLIT)); c = a.cell
    D, TU, W, src, ink = G.world(PACK, px, a2, c, SPLIT, INKR, sp, seeds[0]); assert not any(str(g).startswith('i') for g in D.t), 'REFUSED: an inner store is open'; t1 = time.time()
    f, fseed = split_places(D, W, ink, c); used = {int(i) for b in ink.plain_by for i in b}; freed = slim(ink, used)
    S = dict(cell=c, family=a.family, seed=fseed, folds={k: sorted(p for p in f if f[p] == k) for k in (0, 1)}, windows={k: [w for w in W if f[D.seg[w]] == k] for k in (0, 1)}, letters={k: int(sum(np.sum([f[D.seg[ink.w[i]]] == k for i in b]) for b in ink.plain_by)) for k in (0, 1)}); sj = f'{a.out}/SPLIT_{a.family}_{c}.json'
    if not os.path.exists(sj): json.dump(S, open(sj, 'w'), indent=1)
    assert json.load(open(sj))['folds'] == {str(k): v for k, v in S['folds'].items()} or json.load(open(sj))['folds'] == S['folds'], 'REFUSED: the place split differs from the one on file'
    print(f'{a.family} {c}: world {t1 - t0:.0f} s, windows {len(W)}, places {len(f)} (fold sizes {len(S["folds"][0])}/{len(S["folds"][1])}), letters by fold {S["letters"]}, split seed {fseed}, freed {freed} unused letters, {foot()}', flush=True)
    code = dict(sim2d=md5f(os.path.abspath(__file__)), **{k: v for k, v in G.code().items()}, split_file=md5f(sj)); took = []
    for fold, seed in zip(folds, seeds):
        tr = {p for p in f if f[p] != fold}; va = {p for p in f if f[p] == fold}; Wt, it = restrict(D, W, ink, tr); Wv, iv = restrict(D, W, ink, va)
        V = {}
        for arm in arms:
            va_arm = VAL_ARM.get(arm, arm)
            if va_arm not in V: tv = time.time(); pv = G.pool(va_arm, a2, px, D, TU, Wv, 1, copy.copy(iv), src); V[va_arm] = [pv.one(np.random.default_rng([8181, CIDX[c], fold, j])) for j in range(a.nval)]; print(f'  fold {fold}: {a.nval} validation crops of {va_arm} in {time.time() - tv:.0f} s', flush=True)
        for arm in arms:
            nm = f'SIM__{a.family}__{arm}__{c}__f{fold}__s{seed}__n{a.steps}{"__DRY" if a.dry else ""}'; out = f'{a.out}/{nm}.json'
            if os.path.exists(out): print('done already', nm); continue
            if over_budget(time.time() - t0, a.minutes, took): print(f'BUDGET: {a.minutes:g} min would be passed; {nm} and the runs after it not started', flush=True); return
            if a.device == 'mps': torch.mps.synchronize()
            ts = time.time(); pt = G.pool(arm, a2, px, D, TU, Wt, M.ts(c, seed), copy.copy(it), src); pt = G.C.Ahead(pt, a.helpers, a.steps) if a.helpers else pt   # helpers = numpy-only forks, as gate4.train
            snaps, loss = train(px, a2, pt, M.ts(c, seed), a.steps, a.device, ck); tt = time.time() - ts; va_arm = VAL_ARM.get(arm, arm); crops = V[va_arm]; R = {}
            for k, sd in sorted(snaps.items()): g = gains(G, px, a2, sd, crops, a.device); R[str(k)] = g.round(5).tolist()
            pl = [D.seg[q[3][0]] for q in crops]; sc = [q[3][2] for q in crops]; te = time.time() - ts - tt
            rec = dict(name=nm, family=a.family, arm=arm, read_on=va_arm, cell=c, fold=fold, seed=seed, steps=a.steps, ck=list(ck), dry=a.dry, train_loss_tail=loss, gains=R, place=pl, scroll=sc, crop=[[str(q[3][0]), int(q[3][1])] for q in crops], n_val=len(crops), train_windows=len(Wt), train_letters=int(sum(len(b) for b in it.plain_by)), val_windows=len(Wv), sec_train=tt, sec_eval=te, sec_world=t1 - t0, device=a.device, threads=a.threads, helpers=a.helpers, torch=torch.__version__, code=code, inputs=dict(split3=md5f(SPLIT)), footprint=foot(), time=time.strftime('%Y-%m-%d %H:%M:%S'))
            json.dump(rec, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out); print(f'  {nm}: train {tt:.0f} s, eval {te:.0f} s, mean gain at {a.steps}: {np.mean(R[str(a.steps)]):+.4f}' if a.dry else f'  {nm}: train {tt:.0f} s, eval {te:.0f} s (scores in the file; read by analyze only)', flush=True)
            took.append(time.time() - ts); del pt, snaps; import gc; gc.collect()
            if a.device == 'mps': torch.mps.empty_cache()
if __name__ == '__main__': main()
