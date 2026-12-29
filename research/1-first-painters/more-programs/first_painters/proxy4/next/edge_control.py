"""EDGE CONTROL for the 0211 pilot (PF0_EDGE_CONTROL.md 511bf8c2 as changed by the test rules: the test rules). LABEL-FREE: no letter, label or ink score is read or printed; no map is saved.

C0 FULL (bridge): centred3's 'A STEPS 8 px | far' line on the 576 px windows, the same code path; it must equal CENTRED.json b0c1183a's rms .0171 to 4 decimals, else CONTROL BROKEN and nothing more runs.
C0' FRAME: each window's central 448 px square [288, 736) of the full 1024 px window, mapped as pilot0211.py 5200bd6e maps (map [64, 384), its per-frame scale stats(), centred map at 64 and at 72).
C1 HOLED: the same frame with 0211 pilot window (j mod 3)'s unrendered px (all 17 layers 0 there, as A1 found them) set to 0 in all 17 layers; papyrus loses the holes; scale recomputed on the remaining papyrus.
DISKS: drawn ONCE per frame on C1's papyrus inside [80, 368) (seed [9302, j], edges3d.disks), measured on both C0' and C1 (paired). Each arm ranks its maps on its own papyrus in [80, 368), as the pilot does.
WORDS on C1 vs C0': FRAME (C0' NOT FINE) | EDGE CAUSES IT (C0' FINE, C1 NOT FINE, paired rms(C1) - rms(C0') 95 % interval above 0) | EDGE NOT ENOUGH (both FINE) | OPEN. FINE = rms <= .02 and |mean| <= .005; windows resampled (seed 9303, 400 draws), as centred3.
PRINTED BESIDE: C1 against the pilot's .0437; hole fraction per frame; hole-free disks (no hole within 88 px max-norm) and C1's rms on them.
"""
import argparse, hashlib, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, edges3d as E, label3b as LB, centred_ink as CI, pilot0211 as PI
A, cg5, stop, T, O0 = E.A, E.cg5, E.stop, E.T, E.O0; C, K16, S = 128, 16, 448; F0 = 288
FILED = 'LABS/checks/work/deliver_v8/preregs/the test rules'; FILED_MD5 = 'a0565386a8a15c07afdf0dd0897bffd0'; CENTRED_MD5 = 'b0c1183a'; PILOT_STEPS = .0437
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def line(q):
    """centred3's statistic on a list of (window, value)"""
    x = np.array([z[1] for z in q]); g = np.array([z[0] for z in q]); u = np.unique(g); rms = float(np.sqrt((x ** 2).mean()))
    bs = [np.sqrt((np.concatenate([x[g == y] for y in np.random.default_rng([9303, b]).choice(u, len(u))]) ** 2).mean()) for b in range(400)]
    return dict(disks=len(x), windows=len(u), rms=rms, rms95=np.percentile(bs, [2.5, 97.5]).tolist(), mean=float(x.mean()), q95=float(np.quantile(abs(x), .95)), fine=bool(rms <= .02 and abs(x.mean()) <= .005))
def paired(a, b):
    """rms(b) - rms(a) on paired disks, windows resampled together"""
    g = np.array([z[0] for z in a]); xa = np.array([z[1] for z in a]); xb = np.array([z[1] for z in b]); u = np.unique(g); r = lambda k: float(np.sqrt((xb[k] ** 2).mean()) - np.sqrt((xa[k] ** 2).mean()))
    bs = [r(np.concatenate([np.flatnonzero(g == y) for y in np.random.default_rng([9304, i]).choice(u, len(u))])) for i in range(400)]; return dict(diff=r(np.arange(len(g))), ci95=np.percentile(bs, [2.5, 97.5]).tolist())
def say(l, z): print(f"{l:34s} {z['disks']:5d} disks, {z['windows']:2d} windows: rms {z['rms']:.4f} [{z['rms95'][0]:.4f}, {z['rms95'][1]:.4f}], mean {z['mean']:+.4f}, 95 % under {z['q95']:.3f}  {'FINE' if z['fine'] else 'NOT FINE'}", flush=True)
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'list', 'passf', 'centred', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    md5(FILED) == FILED_MD5 or stop('not the test rules'); md5(a.centred).startswith(CENTRED_MD5) or stop('not CENTRED.json b0c1183a'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists')
    Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] and Z['arms'] == ['RP'] and not Z['dry'] or stop('other split, arm or a dry seal'); NW = list(Z['weights'])[:1] if a.dry else list(Z['weights'])
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); E.T3.stem3.add(px, a2); E.T3.stem3.full_precision()
    # centred3's window choice, line for line
    PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training")
    rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[O0:O0 + T, O0:O0 + T].mean() > .6][:2 if a.dry else 12]; disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool)
    # the pilot's three windows' unrendered px (geometry only, as A1)
    PW = PI.windows(a.list, set(), a.passf); HO = []
    for r in PW: v, _ = PI.load(r); HO.append(np.abs(v).sum(0) == 0)
    print(len(W), 'windows,', len(NW), "of today's sealed readers; holes from", [r['id'] for r in PW], flush=True)
    box = np.zeros((S, S), bool); box[80:S - 80, 80:S - 80] = 1; FR, R = [], {}
    for j, (f, w) in enumerate(W):
        V = np.asarray(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); V.shape[1] == V.shape[2] == 2 * O0 + T and F0 + S <= V.shape[1] or stop('window size')
        fv, fp = np.array(V[:, F0:F0 + S, F0:F0 + S]), P[F0:F0 + S, F0:F0 + S]; h = HO[j % 3]; hv = fv.copy(); hv[:, h] = 0; hp = fp & ~h
        Dk = E.disks(hp & box, np.random.default_rng([9302, j])); free = [not h[max(0, y - 88):y + 89, max(0, x - 88):x + 89].any() for y, x in Dk]
        FR.append(dict(V=V, P=P, fv=fv, fp=fp, hv=hv, hp=hp, D=Dk, free=free)); print(f'frame {j}: holes of {PW[j % 3]["id"]}: {h.mean():.1%} of the frame, {(fp & h).sum() / max(fp.sum(), 1):.1%} of its papyrus; disks {len(Dk)}, hole-free {sum(free)}', flush=True)
    for n in NW:
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval()
        rk = lambda q, ok: (lambda s: np.searchsorted(np.sort(s[ok]), s) / ok.sum())(px.smooth(np.nan_to_num(q)))
        for j, F in enumerate(FR):
            # C0: centred3's steps line, its own scale (LB.scale), disks and order
            s = (slice(O0, O0 + T),) * 2; v, P0 = F['V'][(slice(None),) + s], F['P'][s]; st = LB.scale(F['V'], F['P']); e = np.zeros((T, T), bool); e[80:-80, 80:-80] = 1
            c0 = CI.centred_map(m, v, st, 64, T, a.device); c8 = CI.centred_map(m, v, st, 72, T, a.device); ok = P0 & e & ~np.isnan(c0) & ~np.isnan(c8)
            if ok.sum() >= 4000:
                x, y = rk(c0, ok), rk(c8, ok)
                for cy, cx in E.disks(ok, np.random.default_rng([9302, j])): q = (slice(cy - 16, cy + 17), slice(cx - 16, cx + 17)); R.setdefault('C0', []).append((j, float((y[q] - x[q])[disc].mean())))
            # C0' and C1 on the pilot's frame, the same disks
            for k, vv, pp in (("C0'", F['fv'], F['fp']), ('C1', F['hv'], F['hp'])):
                sc = PI.stats([vv], [pp]); b0 = PI.cmap(m, vv, sc, a.device); b8 = CI.centred_map(m, vv, sc, 72, S, a.device); ok = pp & box
                (np.isnan(b0[ok]).any() or np.isnan(b8[ok]).any()) and stop('a NaN inside [80, 368)'); x, y = rk(b0, ok), rk(b8, ok)
                for (cy, cx), fr in zip(F['D'], F['free']): q = (slice(cy - 16, cy + 17), slice(cx - 16, cx + 17)); R.setdefault(k, []).append((j, float((y[q] - x[q])[disc].mean()))); fr and k == 'C1' and R.setdefault('C1 hole-free', []).append(R[k][-1])
        print('read', n, flush=True)
    J = {}; J['C0'] = z = line(R['C0']); say('C0 FULL (bridge)', z); ref = json.load(open(a.centred))['lines']['A STEPS 8 px | far']['rms']; ok0 = round(z['rms'], 4) == round(ref, 4); print(f'BRIDGE: C0 rms {z["rms"]:.6f} vs CENTRED {ref:.6f}: {"EQUAL to 4 decimals" if ok0 else "DIFFERS"}', flush=True)
    if not ok0 or a.dry:
        w = 'CONTROL BROKEN' if not ok0 else 'DRY'; print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}WORD: {w}")
        if not a.dry: json.dump(dict(lines=J, word=w, dry=a.dry, code=md5(os.path.abspath(__file__)), filed=FILED_MD5), open(a.out, 'w'), indent=1); return
    for k, l in (("C0'", "C0' FRAME, no holes"), ('C1', 'C1 FRAME + 0211 holes')): J[k] = line(R[k]); say(l, J[k])
    J['paired'] = pd = paired(R["C0'"], R['C1']); print(f"PAIRED rms(C1) - rms(C0'): {pd['diff']:+.4f} [{pd['ci95'][0]:+.4f}, {pd['ci95'][1]:+.4f}]")
    print(f"BESIDE: C1 {J['C1']['rms']:.4f} against the 0211 pilot's STEPS .0437"); hf = R.get('C1 hole-free', [])
    print(f'BESIDE: hole-free disks {len(hf)}' + (f", C1 rms on them {float(np.sqrt(np.mean([z[1] ** 2 for z in hf]))):.4f}" if hf else ''))
    c, h_ = J["C0'"]['fine'], J['C1']['fine']; w = 'FRAME' if not c else 'EDGE CAUSES IT' if not h_ and pd['ci95'][0] > 0 else 'EDGE NOT ENOUGH' if h_ else 'OPEN'
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}WORD (C1 vs C0'): {w}"); json.dump(dict(lines=J, word=w, dry=a.dry, code=md5(os.path.abspath(__file__)), filed=FILED_MD5, windows=[PK[f].names[w_] for f, w_ in W], holes=[r['id'] for r in PW]), open(a.out, 'w'), indent=1)
if __name__ == '__main__': main()
