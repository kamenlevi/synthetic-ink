"""PLAN_RESOLUTION.md step 1: does the 2D reader read better at 2x input? Trained on real ink only, scored on the 33 selection windows ONLY. Everything is screen2d.py's RP arm (windows, batches, noise, turns, loss, schedule, seeds, scorer, tests for overlap), imported unchanged; ONLY the network differs.
N = tonight's T2D__RP runs (not made here) | U = the same network S behind a 2x front: the finished crop is upsampled in-plane (bilinear, layer by layer), the logits are averaged back to native px; same parameters and the same first weights as N of that cell and seed | W = native, body widened until a step costs about as much as U's (WIDE: 172 / 181 ms a step against U's 177 / 181 and N's 43, this Mac, 16 crops, made-up numbers, 16 Dec 14:54, before any run; the test rules (b): within 10 %).

"""
import argparse, io, json, os, sys, time, types, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S, torch, torch.nn as nn, torch.nn.functional as F; A, M, stem3, real3 = S.A, S.M, S.stem3, S.real3
WIDE = (64, 128, 256, 384); ARMS = dict(U='S2x', W='WIDE')
class Front2x(nn.Module):
    """(B,17,h,w) -> in-plane 2x -> body -> logits averaged over 2 x 2 -> (B,h,w)"""
    def __init__(s, body): super().__init__(); s.body = body
    def forward(s, x): return F.avg_pool2d(s.body(F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False))[:, None], 2)[:, 0]
def add(px, a2):
    if 'S2x' in a2.NETS: return
    plain = px.build_net; px.build_net = lambda ch=(24, 48, 72, 96): Front2x(plain(tuple(ch[1:]))) if ch[0] == '2x' else plain(ch); a2.NETS.update(S2x=('2x',) + a2.NETS['S'], WIDE=WIDE)
def code(): return {'screen_res.py': A.md5f(os.path.abspath(__file__))} | S.code()
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run']); [p.add_argument(q) for q in ('pack', 'split', 'sel', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); a = p.parse_args(); cg5, px, a2, run = A.frozen(); add(px, a2)
    assert a.dry or a.steps == S.STEPS and a.limit is None, 'REFUSED: not the filed length'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; J = json.load(open(a.sel)) if a.dry else real3.sel(a.sel); SP = json.load(open(a.split)); assert a.dry or A.md5f(a.split) == J['split_md5'], 'REFUSED: another split'
    torch.set_num_threads(2); stem3.full_precision(); os.makedirs(a.out, exist_ok=True); E = S.Sel(a.pack, J); assert a.dry or all(E.seg[w] == q['comp'] for w, q in J['windows'].items()); cm = sorted(set(E.seg.values())); TE = A.units(px, E, E.names, f'{a.out}/units_sel.pkl'); last = None
    for q in a.todo.split(','):
        arm, c, s = q.split(':'); s = int(s); assert arm in ARMS and c in A.CELLS and (a.dry or c in S.CELLS and s in S.SEEDS[c]), f'REFUSED: {q}'; nm = f'TRES__{arm}__{c}__s{s}'; fp = f'{a.out}/{nm}.zip'
        if os.path.exists(fp): print('done already', nm); continue
        w, inkd = SP['cells'][c], f'{a.ink}/ink_{c}'
        if last != c: D = A.Data(a.pack, int(c[0])); TU = A.units(px, D, D.names, f'{a.out}/units_{c[0]}.pkl'); last = c; assert not set(w['train']) & (set(w['test']) | set(E.names)), 'REFUSED: a scored or test window in training'
        src = S.sources(D, inkd, c, w['train']); W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s); assert set(W) == set(w['train']); used = S.real_part(a2, D, TU, src, s, 100); pool = S.restrict(a2.Pool(D, TU, W), W, used)
        t = time.time(); m, loss = a2.train(pool, ARMS[arm], M.ts(c, s), a.steps, a.device); dt = stem3.dtypes(m); t1 = time.time(); px.GROUP.clear(); px.GROUP.update({g: g for g in cm}); R = run.evaluate(a2.Reader(E, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=cm)})), E, TE, {}, a.limit)[0]; assert set(map(str, R['wins'])) <= set(J['windows'])
        meta = dict(reader='TRES', net=ARMS[arm], wide=WIDE, precision=stem3.precision() | dict(params=dt), arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, split=A.md5f(a.split), sel=A.md5f(a.sel), code=code(), ink=A.md5f(f'{inkd}/INK.json'), real_windows=len(used), real_letters=int(sum(TU[n]['n'] for n in used if TU[n])), train_loss=loss, device=a.device, torch=torch.__version__, sec=[t1 - t, time.time() - t1]); b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(meta), **R); torch.save(m.state_dict(), f'{a.out}/{nm}.pt')
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{nm}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'RUN {nm}: train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
if __name__ == '__main__': main()
