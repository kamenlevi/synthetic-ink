"""the test rulesd5ff188 STEP 1 AS AMENDED BY (141) d1e9266c (+ STEP 0 folded in): SCALE OWN / FIXED x GRID SINGLE / AVERAGED, on the 3 0211 pilot windows and, as control, the 12 C0' frames of edge_control.py 7ce610f0. LABEL-FREE; no map saved; no image.
STEP 0 cannot come from the saved maps alone (the pilot saved grid 64 only), so arm A's 8 px bridge here re-makes grid 72 and prints the pilot's STEPS by window and by reader with each window's papyrus IQR (Step 0's breakdown).
MAPS: centred maps (centred_ink.centred_map's construction, here with separate row / column offsets: cmap2, byte-equal to centred_map when they are equal, asserted on the first map). Offsets are relative to the pilot's grid at 64.
  SINGLE: the map on grid (0, 0). AVERAGED ((141)): the mean of the maps on grids (0, 0), (0, 4), (4, 0), (4, 4) (x4 compute), so an 8 px shift shares no crop.
  SCALE OWN: the pilot's per-window stats() (frames: per frame, as C0'). FIXED: the same rule over the papyrus of the 12 CENTRED 576 px windows pooled, printed before any map.
ARMS: A own / single, B fixed / single, C own / averaged, D fixed / averaged. DECIDING SHIFT 8 px in every arm ((141)): each map against the same construction on grids moved by (8, 8). The 4 px line is printed for every arm, NO WORD, tagged '4 px FAILS ON 0814 TOO' if the control's A fails at 4 px.
BESIDE every arm: the cross-scroll excess rms(0211) - rms(control), 95 % (windows resampled within each scroll, seed 9305), no word.
BRIDGE: A's 8 px line (grid (0, 0) against (8, 8)) must reproduce the pilot's STEPS rms (PILOT.json ee5c26a3) and C0''s (EDGE_CONTROL.json 6d1267b3) EXACTLY, else STOP before any 4 px line is printed.
DISKS: the pilot's (E.disks on papyrus in [80, 368), rng [9302, i], fresh per reader); frames: edge_control's (drawn on C1's papyrus, rng [9302, j]). Each arm ranks its maps on the window's papyrus in [80, 368). Statistics: centred3's line (windows resampled, seed 9303); paired vs A on the same disks (seed 9304), 95 %.
WORDS at 8 px (on 0211's 3 windows; (139) 2), gated CONTROL FAILS if the control's A fails at 8 px: SCALE HELPS (B FINE, paired B - A upper end below 0) | AVERAGING RESCUES (C FINE, C - A upper end below 0, and the control's C FINE) | BOTH NEEDED (D FINE, B and C not FINE) | NEITHER (none of B, C, D FINE) | OPEN. Checked in that order.
"""
import argparse, hashlib, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, edges3d as E, centred_ink as CI, pilot0211 as PI, edge_control as EC
A, cg5, stop, T, O0 = E.A, E.cg5, E.stop, E.T, E.O0; C, K16, S, F0 = 128, 16, 448, 288
FILED = 'LABS/checks/work/deliver_v8/preregs/the test rules'; FILED_MD5 = '9d5ff188d4be23ba1f7430fa5644fa6c'; AMEND = FILED.replace('the test rules', 'the test rules'); AMEND_MD5 = 'd1e9266c759514f1c05d0e35545ef9c2'
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def cmap2(net, v, st, oy, ox, dev):
    """centred_map with row offset 64 + oy and column offset 64 + ox; blocks end by S - 64"""
    import torch; o = np.full(v.shape[1:], np.nan, np.float32); B = [(y, x) for y in range(64 + oy, S - 64 - K16 + 1, K16) for x in range(64 + ox, S - 64 - K16 + 1, K16)]
    all(y + 8 - 64 >= 0 and y + 8 + 64 <= S and x + 8 - 64 >= 0 and x + 8 + 64 <= S for y, x in B) or stop('a crop leaves the window')
    X = [v[:, y + 8 - 64:y + 8 + 64, x + 8 - 64:x + 8 + 64] for y, x in B]; out = []
    with torch.no_grad():
        for b in range(0, len(X), 32): out.append(torch.sigmoid(net(torch.from_numpy(((np.stack(X[b:b + 32]).astype(np.float32) - st[0]) / st[1])).to(dev))).float().cpu().numpy().reshape(-1, C, C))
    for (y, x), q in zip(B, np.concatenate(out)): o[y:y + K16, x:x + K16] = q[56:72, 56:72]
    return o
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'list', 'passf', 'pilot', 'edge', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    md5(FILED) == FILED_MD5 or stop('not the test rules'); md5(AMEND) == AMEND_MD5 or stop('not the test rules'); md5(a.pilot) == 'ee5c26a32114a5e63a983931c87a9725' or stop('not PILOT.json ee5c26a3'); md5(a.edge) == '6d1267b3911a448f4270b2d9d92f1d60' or stop('not EDGE_CONTROL.json 6d1267b3')
    a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists'); Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] and Z['arms'] == ['RP'] and not Z['dry'] or stop('other split, arm or a dry seal'); NW = list(Z['weights'])[:1] if a.dry else list(Z['weights'])
    import torch; torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); E.T3.stem3.add(px, a2); E.T3.stem3.full_precision()
    # windows: the pilot's three (0211) and edge_control's twelve frames (0814), with their disks
    PW = PI.windows(a.list, set(), a.passf); WIN = []; HO = []
    for i, r in enumerate(PW):
        v, pp = PI.load(r); HO.append(np.abs(v).sum(0) == 0); box = np.zeros((S, S), bool); box[80:S - 80, 80:S - 80] = 1; P0 = pp & box
        WIN.append(dict(name=r['id'], kind='0211', v=v, P0=P0, own=PI.stats([v], [pp]), iqr=None, D=E.disks(P0, np.random.default_rng([9302, i])), i=i))
    PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training")
    rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[O0:O0 + T, O0:O0 + T].mean() > .6][:12]; Vs, Ps = [], []
    for j, (f, w) in enumerate(W):
        V = np.asarray(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); Vs.append(np.array(V[:, O0:O0 + T, O0:O0 + T])); Ps.append(P[O0:O0 + T, O0:O0 + T]); fv, fp = np.array(V[:, F0:F0 + S, F0:F0 + S]), P[F0:F0 + S, F0:F0 + S]; h = HO[j % 3]; box = np.zeros((S, S), bool); box[80:S - 80, 80:S - 80] = 1
        WIN.append(dict(name=PK[f].names[w], kind='C0\'', v=fv, P0=fp & box, own=PI.stats([fv], [fp]), D=E.disks(fp & ~h & box, np.random.default_rng([9302, j])), i=j))
    FIX = PI.stats(Vs, Ps); print(f'FIXED scale (median, IQR of papyrus over the 12 CENTRED 576 px windows, every 8th px, 17 layers): {FIX[0]:.2f}, {FIX[1]:.2f}', flush=True)
    for z in WIN: print(f"{z['kind']} {z['name']}: own scale {z['own'][0]:.2f}, IQR {z['own'][1]:.2f}; disks {len(z['D'])}", flush=True)
    if a.dry: WIN = [WIN[0], WIN[3]]
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool); R = {}; first = [True]
    for n in NW:
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval()
        for z in WIN:
            mp = {}
            def M(sc, oy, ox):
                k = (sc, oy, ox)
                if k not in mp:
                    mp[k] = cmap2(m, z['v'], z['own'] if sc == 'own' else FIX, oy, ox, a.device)
                    if first[0] and oy == ox == 0: first[0] = False; (mp[k].tobytes() == CI.centred_map(m, z['v'], z['own'], 64, S, a.device).tobytes()) or stop('cmap2 differs from centred_map')
                return mp[k]
            avg = lambda sc, d: np.mean([M(sc, d + oy, d + ox) for oy in (0, 4) for ox in (0, 4)], 0)
            pairs = {'A8': (M('own', 0, 0), M('own', 8, 8)), 'A': (M('own', 0, 0), M('own', 8, 8)), 'B': (M('fix', 0, 0), M('fix', 8, 8)), 'C': (avg('own', 0), avg('own', 8)), 'D': (avg('fix', 0), avg('fix', 8)),
                     'A4': (M('own', 0, 0), M('own', 4, 4)), 'B4': (M('fix', 0, 0), M('fix', 4, 4)), 'C4': (avg('own', 0), avg('own', 4)), 'D4': (avg('fix', 0), avg('fix', 4))}
            for arm, (b0, b1) in pairs.items():
                ok = z['P0'] & ~np.isnan(b0) & ~np.isnan(b1); ok.sum() == z['P0'].sum() or stop('a NaN inside [80, 368)'); rk = lambda q: (lambda s: np.searchsorted(np.sort(s[ok]), s) / ok.sum())(px.smooth(np.nan_to_num(q))); x, y = rk(b0), rk(b1)
                for cy, cx in z['D']: R.setdefault((z['kind'], arm), []).append((z['i'], float((y[cy - 16:cy + 17, cx - 16:cx + 17] - x[cy - 16:cy + 17, cx - 16:cx + 17])[disc].mean()), n))
        print('read', n, flush=True)
    J = {}; line = lambda q: EC.line([(g, v) for g, v, _ in q])
    def br(kind, ref):
        z = J[f'{kind} A8'] = line(R[(kind, 'A8')]); EC.say(f'{kind} A 8 px (bridge)', z); eq = z['rms'] == ref; print(f"BRIDGE {kind}: {z['rms']!r} vs {ref!r}: {'EXACT' if eq else 'DIFFERS'}", flush=True); return eq
    pil = json.load(open(a.pilot))['lines']['A STEPS 8 px | far']['rms']; edg = json.load(open(a.edge))['lines']["C0'"]['rms']; ok0 = br('0211', pil) & br("C0'", edg)
    names = {z['i']: z['name'] for z in WIN if z['kind'] == '0211'}; iqr = {z['i']: float(z['own'][1]) for z in WIN if z['kind'] == '0211'}
    print('STEP 0, the pilot\'s STEPS 8 px by window (papyrus IQR beside):', {names[g]: (round(float(np.sqrt(np.mean([v ** 2 for g_, v, _ in R[('0211', 'A8')] if g_ == g]))), 4), iqr[g]) for g in names}, flush=True)
    print('STEP 0, by reader:', {n: round(float(np.sqrt(np.mean([v ** 2 for _, v, n_ in R[('0211', 'A8')] if n_ == n]))), 4) for n in NW}, flush=True)
    if not ok0 and not a.dry: print('STOP: the bridge is not exact'); json.dump(dict(lines=J, word='STOPPED, BRIDGE', code=md5(os.path.abspath(__file__)), filed=FILED_MD5), open(a.out, 'w'), indent=1); return
    def excess(a_, b_):
        ga, xa = np.array([g for g, _, _ in a_]), np.array([v for _, v, _ in a_]); gb, xb = np.array([g for g, _, _ in b_]), np.array([v for _, v, _ in b_]); r = lambda x: float(np.sqrt((x ** 2).mean())); bs = []
        for i_ in range(400):
            g_ = np.random.default_rng([9305, i_]); ua, ub = g_.choice(np.unique(ga), len(np.unique(ga))), g_.choice(np.unique(gb), len(np.unique(gb))); bs.append(r(np.concatenate([xa[ga == y] for y in ua])) - r(np.concatenate([xb[gb == y] for y in ub])))
        return dict(diff=r(xa) - r(xb), ci95=np.percentile(bs, [2.5, 97.5]).tolist())
    for sh, arms in (('8 px, DECIDES', 'ABCD'), ('4 px, NO WORD', ['A4', 'B4', 'C4', 'D4'])):
      for arm in arms:
        for kind in ('0211', "C0'"):
            q = R[(kind, arm)]; J[f'{kind} {arm}'] = z = line(q); EC.say(f"{kind} {arm[0]} {sh}{' (x4 compute)' if arm[0] in 'CD' else ''}", z)
            print(f'    by window: {[round(float(np.sqrt(np.mean([v ** 2 for g_, v, _ in q if g_ == g]))), 4) for g in sorted({g for g, _, _ in q})]} | by reader: {[round(float(np.sqrt(np.mean([v ** 2 for _, v, n_ in q if n_ == n]))), 4) for n in NW]}')
            base = 'A' if len(arm) == 1 else 'A4'
            if arm != base: J[f'{kind} {arm}-A'] = pd = EC.paired([(g, v) for g, v, _ in R[(kind, base)]], [(g, v) for g, v, _ in q]); print(f"    paired {arm[0]} - A: {pd['diff']:+.4f} [{pd['ci95'][0]:+.4f}, {pd['ci95'][1]:+.4f}]")
        J[f'excess {arm}'] = ex = excess(R[('0211', arm)], R[("C0'", arm)]); print(f"    BESIDE, cross-scroll excess rms(0211) - rms(control), {arm[0]} {sh.split(',')[0]}: {ex['diff']:+.4f} [{ex['ci95'][0]:+.4f}, {ex['ci95'][1]:+.4f}] (no word)")
      if arms[0] == 'A4': c4 = J["C0' A4"]['fine']; print('4 px lines:', 'the control A passes at 4 px' if c4 else '4 px FAILS ON 0814 TOO (the control A fails at 4 px)', '; no word at 4 px')
    f = lambda k: J[f'0211 {k}']['fine']; up = lambda k: J[f'0211 {k}-A']['ci95'][1] < 0
    gate = J["C0' A"]['fine']; w = 'SCALE HELPS' if f('B') and up('B') else 'AVERAGING RESCUES' if f('C') and up('C') and J["C0' C"]['fine'] else 'BOTH NEEDED' if f('D') and not f('B') and not f('C') else 'NEITHER' if not (f('B') or f('C') or f('D')) else 'OPEN'
    w = w if gate else f'CONTROL FAILS (the control A fails at 8 px; the 0211 word would be {w})'
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}released, not blind | WORD (139) / (141), 8 px: {w}"); json.dump(dict(lines=J, word=w, dry=a.dry, fixed=[float(x) for x in FIX], code=md5(os.path.abspath(__file__)), filed=FILED_MD5, amend=AMEND_MD5), open(a.out, 'w'), indent=1)
if __name__ == '__main__': main()
