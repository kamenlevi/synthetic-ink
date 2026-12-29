"""
S = the family's outline (v5-plain: the letter's teacher field; otherwise the family's outline bank) added on the blank spot (cg5 job 'tp'); N = the same spot, halo and noise seed with no ink (job 'blank0', strength 0). Guidance = the value frozen in the checkpoint by check5.py pickw; a checkpoint without it, a dry one, an unfinished one, one of the wrong fold or of another v5 setup is refused.
Labels, the same for S and N: ink = painted teacher field >= 128; blank = blank papyrus of the window >= 8 px from the painted field >= 64 (the frozen recipe's rule); everything else, also the window's own ink, is ignored.
Writes S_<cell>.npy, N_<cell>.npy (n,17,160,160) uint8, LAB_<cell>.npy, PAINT_<cell>.json; resumable (progress file). After the first 1,000 paintings it prints the measured speed and the projected time; exit 4 = would not fit into --max_min. Runs only behind the gates of gate3.py (START_DIR = the kit: go file, verdict, family) and only with a model named in the verdict file; --dry takes made-up windows only (fake3.py); on the Mac, painted crops go to T9 only."""
import sys, os, json, time, argparse, hashlib
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate3 as G, a3data as A, items3; cg5, px = items3.cg5, items3.px
def painter(path, fold, device, q, dry=False):
    """the checkpoint of the OTHER fold's model; refuses anything but a finished, w-frozen model of this painter version"""
    net, ck = cg5.load(path, device); c, r = ck['cfg'], ck.get('w_record'); assert 'w' in ck and r, 'REFUSED: w is not frozen in this checkpoint (run check5.py pickw)'
    assert float(r['w']) == float(ck['w']) == net.w, 'REFUSED: w and its record differ'; assert c['fold'] == 1 - fold, f"REFUSED: painter of fold {c['fold']} on windows of fold {fold}"; assert c['cfg5_md5'] == q['cfg_md5'], 'REFUSED: another configuration than the painter in the family file'
    assert dry or (not r['dry'] and ck['step'] == c['steps'] == q['steps']), f"REFUSED: smoke or unfinished checkpoint (step {ck['step']} of {c['steps']}, dry {r['dry']})"
    assert not ck.get('slim_of') or device == 'cuda', 'REFUSED: the half-precision copy is exact only under CUDA autocast'; return net, ck
class Spots:
    """builds cg5 jobs and labels for items from the pack; nothing is searched or drawn here"""
    def __init__(s, d, fold, names, bank=None): s.bank = bank; s.P = cg5.Pack(d, fold, 'train'); s.D = A.Data(d, fold); s.al = {}; s.names = set(names)
    def job(s, r, seed):
        P = s.P; assert P.names[r[3]] in s.names and P.names[r[6]] in s.names and r[3] != r[6], 'item outside the training half'; K, M, src = items3.outline(P, r, s.bank); assert K.sum() == r[9] and M.sum() == r[10], 'letter or halo differs from the Mac'
        b = (slice(r[7], r[7] + 160), slice(r[8], r[8] + 160)); T = cg5.clean_t(P.t[r[6]][b]); assert not T[M].any(), 'the spot is not blank'; x = P.sv[r[6]][(slice(None),) + b]; pp = P.pap[r[6]][b]; h = r[6]
        if h not in s.al: s.al[h] = px.allow_of(P.t[h], P.pap[h])
        lab = np.full((160, 160), 255, np.uint8); lab[s.al[h][b] & (ndi.distance_transform_edt(src < 64) >= 8)] = 0; lab[src >= 128] = 1; return (x, M, np.maximum(T, src), pp, int(seed)), (x, M, T, pp, int(seed)), lab, K
def main():
    p = argparse.ArgumentParser(); [p.add_argument(q) for q in ('data', 'items', 'split', 'cell', 'ckpt', 'out')]; p.add_argument('--dose', type=int, default=A.DOSES[-1], choices=A.DOSES); p.add_argument('--device', default='cuda', choices=['cuda', 'cpu', 'mps']); p.add_argument('--bs', type=int, default=16); p.add_argument('--max_min', type=float, default=1e9); p.add_argument('--start', required=True); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); p.add_argument('--steps', type=int, default=cg5.CFG['sampler_steps']); a = p.parse_args(); assert a.dry or (a.limit is None and a.steps == cg5.CFG['sampler_steps'])
    V = G.start(a.start, a.dry)
    if a.dry: G.only_fake(a.data)
    else: G.only_real(a.data, a.split, V); G.crop_place(a.out); assert A.md5f(f'{a.items}/ITEMS3_{a.cell}.npz') == V['items'][a.cell], 'REFUSED: not the item list named in A3_START.json'
    F = G.family(f'{a.start}/FAMILY3.json'); assert str(np.load(f'{a.items}/ITEMS3_{a.cell}.npz')['family']) == F['name'], 'REFUSED: items of another family'; bank = items3.Bank(f'{a.items}/OUTLINES_{a.cell}.npz', F['outlines'][a.cell]['md5']) if F['outlines'] else None
    import torch
    torch.set_num_threads(4); SP = json.load(open(a.split)); c = a.cell; q = SP['cells'][c]; f = q['fold']; net, ck = painter(a.ckpt, f, a.device, V['painter'], a.dry); assert (ck.get('slim_of') or A.md5f(a.ckpt)) == V['ckpt'][1 - f], 'REFUSED: not the model named in the verdict file'; assert not set(ck['cfg']['wins']) & set(q['train'] + q['test']), 'LEAK: the painter was trained on a window of this fold'
    I, seeds = items3.load(a.items, c); k = items3.prefix(I, a.dose); I, seeds = I[k], seeds[k]
    if a.limit: I, seeds = I[:a.limit], seeds[:a.limit]
    n = len(I); Z = Spots(a.data, f, q['train'], bank); os.makedirs(a.out, exist_ok=True); fn = lambda t: f'{a.out}/{t}_{c}.npy'; pf = f'{a.out}/PROGRESS_{c}.json'; key = dict(n=n, items_md5=A.md5f(f'{a.items}/ITEMS3_{c}.npz'), ckpt_md5=A.md5f(a.ckpt), slim_of=ck.get('slim_of'), w=net.w, family=F['name'], start=V['md5'], steps=a.steps, bs=a.bs, code_md5=A.md5f(os.path.abspath(__file__))); done = 0
    if os.path.exists(pf): J = json.load(open(pf)); assert J['key'] == key, 'progress file of another setup'; done = J['done']
    mk = lambda t, sh: np.lib.format.open_memmap(fn(t), 'r+' if done else 'w+', np.uint8, None if done else sh); S_, N_, LB = mk('S', (n, 17, 160, 160)), mk('N', (n, 17, 160, 160)), mk('LAB', (n, 160, 160)); t0 = time.time(); d0 = done; told = False; dk = []
    while done < n:
        e = min(done + a.bs, n); R = [Z.job(r, s) for r, s in zip(I[done:e], seeds[done:e])]; gs = cg5.paint(net, [r[0] for r in R], a.device, a.bs, steps=a.steps); gn = cg5.paint(net, [r[1] for r in R], a.device, a.bs, steps=a.steps)
        for j, (r, x, y) in enumerate(zip(R, gs, gn)):
            M = r[0][1]; assert (x[:, ~M] == r[0][0][:, ~M]).all() and (y[:, ~M] == r[0][0][:, ~M]).all(), 'a voxel outside the halo changed'; S_[done + j], N_[done + j], LB[done + j] = x, y, r[2]; dk.append(float(x[:, r[3]].mean()) - float(y[:, r[3]].mean()))
        done = e; m = 2 * (done - d0)
        if done == n or (done - d0) % (a.bs * 20) == 0: [z.flush() for z in (S_, N_, LB)]; json.dump(dict(key=key, done=done), open(pf + '.tmp', 'w')); os.replace(pf + '.tmp', pf)
        if not told and (m >= 1000 or done == n):
            told = True; v = m / (time.time() - t0); need = 2 * (n - done) / v / 60; print(f'PAINT SPEED {v:.2f} crops per second (first {m} paintings, batch {a.bs}, w {net.w}) | {2 * (n - done)} left, projected {need:.0f} min more', flush=True)
            if (time.time() - t0) / 60 + need > a.max_min: print(f'STOP: painting would not fit into {a.max_min:.0f} min'); return 4
    assert (LB[:] == 1).any((1, 2)).all(); sec = time.time() - t0; J = dict(cell=c, n=n, dose=a.dose, dry=a.dry, **{k: v for k, v in key.items() if k != 'n'}, split_md5=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, crops_per_s=round(2 * (n - d0) / max(sec, 1e-9), 3), sec=round(sec), mean_grey_ink_minus_null=round(float(np.mean(dk)), 2) if dk else None, files={t: A.md5f(fn(t)) for t in ('S', 'N', 'LAB')})
    json.dump(J, open(f'{a.out}/PAINT_{c}.json', 'w'), indent=1); print('PAINTED', json.dumps({k: J[k] for k in ('cell', 'n', 'crops_per_s', 'sec', 'w', 'mean_grey_ink_minus_null')})); return 0
if __name__ == '__main__': sys.exit(main())
