"""lab p4tune: C6S ROUND 3 FILTERED ITEM TABLE (the test rules 5: keep a P4B outline only if its halo stays uncut in at least half of FE3's allowed placements; set before any k). A copy of items_c6s.py f0c22267 with ONE added eligibility line (FILTER below); everything else unchanged.
FILTER: puncut(K, M) = product over the two axes of the share of FE3 partner placements (train3arms15 duo_fe2: K's bbox top / left o uniform in range(REACH_FE2, 160 - REACH_FE2 - h), h = bbox extent - 1, REACH_FE2 = 11) for which the halo M's bbox stays inside the 160 px tile; K = T >= 128 (the partner's ink.lab == 1), M = the stored halo; keep if puncut >= 0.5.

OUTLINES: ITEMS3_P4A.npz dPLACE_G8dc3 (= the P4B-side kit's teacher letters, family v5-plain; items3p4 66dd82b3 on kit_P4A 122a3561). ELIGIBLE ((268) 3): bin 0 (faint), npx_ink >= 100, and off the 8 px guard band
  (methodB bcf84ffc L77's SPLIT_RULE 6 rule: no K px in the source window's outer 8 rows / cols); the source window must be a P4B window of P4_INDEX_v2 fd7f84ec and of kit_P4A.
MAPPING pi: route B's FAINT items (ITEMS3_0B 20ef670e bin 0, the only bin FE3's draw uses: CM_FE2 = (1, 1)) in index order t = 0, 1, ...: pi(t) = E[perm[t mod |E|]], perm = default_rng(int(md5('C6S|pi'), 16)).permutation(|E|).
HOSTS: hosts_p4m.py 3a76f6e4's loop lines (= the painter lab hosts_p4.py 91cdb49b's), unchanged except the outline source: per item, cg5.Pack.blank_for on the Paris4 pack, windows = kit_P4A's 178 (P4B), weight (1 - bad)^2,
  with the outline's OWN source window weighted 0 (items3.py's spot() line); rng([4949, route B index]); redrawn (up to 50) until no ink label (T >= 128) lies on BD_w = dil((T >= 64) | ~P, 8); labels = main4so.Ink's
  lines (255; 0 where allow_of & edt(T < 64) >= 8 & ~BD; 1 where T >= 128); the hosts_p4m asserts (ink label exists, halo off bad px, no label on BD).
Writes OUT.npz: rb (route B item indices), src (ITEMS3_P4A rows), host, ty, tx, lab, Mp (packed halo), npx, redraws, eligible (all eligible rows), iqr (json, gate4.Ink line on kit_P4A), rec (json). Refuses to overwrite.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, hashlib; H = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, H)
import numpy as np
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
P4 = 'DISK/paris4_places/build/pack'; LB = 'LABS/'
PINS = {f'{H}/train3p4.py': 'f77560fdd905f404080d240f1d96c3fa', f'{LB}/p4build/P4_INDEX_v2.json': 'fd7f84ecaa9ac93ce8a3ded547a7fb09', f'{P4}/MANIFEST_V5.json': '97c52ad476c7b1f4915ec60a7f83a9b4', f'{LB}/p4mirror/code/hosts_p4m.py': '3a76f6e44c0fe15bd6c356074bf2e410'}
ITEMS0B, ITEMSP4, KITP4A = '20ef670e92f6610e1d28415e17d125c2', 'dPLACE_G8dc34d92a42c978951ea58aaff93', '122a3561171468dec1fb0619f2159a2b'; SEED, TRIES, GUARD, NW = 4949, 4000, 8, 178
def puncut(K, M, reach=11):
    """(272) 5: share of FE3's allowed partner placements (uniform bbox top / left in range(reach, 160 - reach - h)) that keep the halo M's bbox inside the 160 px tile"""
    p = 1.0
    for ax in (0, 1):
        k = np.flatnonzero(np.asarray(K).any(1 - ax)); m = np.flatnonzero(np.asarray(M).any(1 - ax)); h = int(k.max() - k.min()); o = np.arange(reach, 160 - reach - h)
        p *= float(((o - (k.min() - m.min()) >= 0) & (o + (m.max() - k.min()) <= 159)).mean()) if len(o) else 0.0
    return p
def main(ink0, kit, itp4, out, test=None):
    os.path.exists(out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); [md5f(f) == h or sys.exit(f'REFUSED: {f} is not {h[:8]}') for f, h in PINS.items()]
    md5f(f'{kit}/KIT_P4.json') == KITP4A or sys.exit('REFUSED: not kit_P4A 122a3561'); md5f(f'{ink0}/ITEMS3_0B.npz') == ITEMS0B or sys.exit('REFUSED: not ITEMS3_0B'); md5f(itp4) == ITEMSP4 or sys.exit('REFUSED: not ITEMS3_P4A dPLACE_G8dc3')
    import train3p4 as P; A = P.A; import items3; from scipy import ndimage as ndi; cg5 = items3.cg5; cgx, px, a2, run = A.frozen()
    half = {w['win']: w['half'] for w in json.load(open(f'{LB}/p4build/P4_INDEX_v2.json'))['windows']}
    I0 = np.load(f'{ink0}/ITEMS3_0B.npz', allow_pickle=False)['items']; IP = np.load(itp4, allow_pickle=False)['items']; P0 = cg5.Pack(kit, 0, 'train')
    DP = A.Data(kit, 0); KW = set(DP.names); all(half[w] == 'P4B' for w in KW) and len(KW) == NW or sys.exit('REFUSED: kit windows are not 178 P4B windows'); set(P0.names) == KW or sys.exit('REFUSED: kit pack != kit windows')
    E = []; drop = dict(bin=0, small=0, guard=0, halo_cut=0)
    for q, r in enumerate(IP):
        if r[0] != 0: drop['bin'] += 1; continue
        if r[9] < 100: drop['small'] += 1; continue
        w = P0.names[int(r[3])]; half[w] == 'P4B' or sys.exit(f'REFUSED: item {q} source {w} is not P4B'); K, M, T = items3.outline(P0, r); Hh, Ww = P0.t[int(r[3])].shape[:2]
        ys, xs = np.nonzero(K); ys, xs = ys + int(r[4]), xs + int(r[5])
        if ys.min() < GUARD or ys.max() >= Hh - GUARD or xs.min() < GUARD or xs.max() >= Ww - GUARD: drop['guard'] += 1; continue
        if puncut(T >= 128, M) < 0.5: drop['halo_cut'] += 1; continue      # (272) 5's filter
        E.append(q)
    E = np.array(E); len(E) or sys.exit('REFUSED: no eligible P4B letter'); rb = np.flatnonzero(I0[:, 0] == 0); n = len(rb) if test is None else int(test)
    perm = np.random.default_rng(int(hashlib.md5(b'C6S|pi').hexdigest(), 16)).permutation(len(E)); src = np.array([E[perm[t % len(E)]] for t in range(len(rb))])
    print('eligible', len(E), 'of', len(IP), drop, 'route B faint items', len(rb), flush=True)
    Q = cg5.Pack(P4, 0, 'train'); set(KW) <= set(Q.names) or sys.exit('REFUSED: kit window missing from the Paris4 pack'); qi = {nm: j for j, nm in enumerate(Q.names)}
    fr = np.array([(1 - b[::4, ::4].mean()) ** 2 if nm in KW else 0. for nm, b in zip(Q.names, Q.bad)])
    host, ty, tx = [], np.zeros(n, np.int32), np.zeros(n, np.int32); lab = np.full((n, 160, 160), 255, np.uint8); Mp = np.zeros((n, 3200), np.uint8); npx = np.zeros(n, np.int32); redraws = np.zeros(n, np.int32); al, BD = {}, {}; t0 = time.time()
    def bd(w):
        if w not in BD: BD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8)
        return BD[w]
    for t in range(n):
        i = int(rb[t]); r = IP[src[t]]; K, M, T = items3.outline(P0, r); own = P0.names[int(r[3])]; p = fr.copy(); p[qi[own]] = 0; Q.pw = p / p.sum()          # items3.spot()'s own-window line
        g = np.random.default_rng([SEED, i]); b = Q.blank_for(M, g, TRIES); redraw = 0
        while b is not None and (bd(Q.names[b[0]])[b[1]:b[1] + 160, b[2]:b[2] + 160] & (T >= 128)).any() and redraw < 50: b = Q.blank_for(M, g, TRIES); redraw += 1
        redraws[t] = redraw
        (b is None or redraw >= 50) and sys.exit(f'REFUSED: item {i} found no P4B host in {TRIES} tries'); w = Q.names[b[0]]; half[w] == 'P4B' and w in KW and w != own or sys.exit(f'REFUSED: item {i} host {w} is not an allowed P4B kit window')
        host.append(w); ty[t], tx[t] = b[1], b[2]
        if w not in al: al[w] = px.allow_of(DP.T(w), DP.P(w))
        h = (slice(b[1], b[1] + 160), slice(b[2], b[2] + 160)); l = lab[t]; l[al[w][h] & (ndi.distance_transform_edt(T < 64) >= 8) & ~bd(w)[h]] = 0; l[T >= 128] = 1
        (l == 1).any() or sys.exit(f'REFUSED: item {i} has no ink label'); bad_ = Q.bad[b[0]][h]; (bad_ & cg5.dil(M, 8)).any() and sys.exit(f'REFUSED: item {i} halo touches bad px'); (bd(w)[h] & (l != 255)).any() and sys.exit(f'REFUSED: item {i} label on BD')
        Mp[t] = np.packbits(M); npx[t] = int(K.sum())
        if t % 256 == 0: print(f'item {t} (route B {i}, P4B row {src[t]}): host {w} ({b[1]}, {b[2]}) {time.time() - t0:.0f} s', flush=True)
    iqr = {w: float(px.norm_stats(DP, [w])[0][1]) for w in sorted(set(host))}
    rec = dict(code=md5f(os.path.abspath(__file__)), pins=PINS, kit=KITP4A, items0B=ITEMS0B, itemsP4=ITEMSP4, seed=SEED, tries=TRIES, guard=GUARD, n=n, test=test is not None, eligible=len(E), dropped=drop, faint_route_B=len(rb),
               host_windows=len(set(host)), items_redrawn=int((redraws > 0).sum()), filed='(268) 5dcPLACE_A94 / (255f) 91c74aa2 / (272) 18025674 5 filter puncut >= 0.5', copy_of='items_c6s.py f0c22267', perm_seed='C6S|pi', when=time.strftime('%F %T'))
    np.savez(out + '.tmp.npz', rb=rb[:n], src=src[:n], host=np.array(host), ty=ty, tx=tx, lab=lab, Mp=Mp, npx=npx, redraws=redraws, eligible=E, iqr=json.dumps(iqr), rec=json.dumps(rec)); os.replace(out + '.tmp.npz', out)
    print('C6S FILTERED ITEMS', n, 'faint route B items ->', len(set(src[:n].tolist())), 'P4B outlines on', len(set(host)), 'P4B windows;', f'{time.time() - t0:.0f} s;', out, md5f(out), flush=True)
if __name__ == '__main__': len(sys.argv) in (5, 6) or sys.exit(__doc__); main(*sys.argv[1:])
