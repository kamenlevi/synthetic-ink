"""
train3p4.py f77560fd imported UNCHANGED (md5 asserted); its world_p4, crop_b, Union lines are used as they are. What differs from PUBR (train3p4 arm PUBR) is ONE restriction of the P4A side:
  THE 40 LETTERS = C_PUBF.json 1461f236 sample.letters (window, area). Each letter's K is re-made from the kit exactly as LAB's methodB 'letters' did on the Paris4 pack:
    K = (lab == c) & pap, lab = ndi.label(binary_closing(T >= 128, 3) & (T >= 128)) (cg5 a749a0a0 L75), pap = the kit's raw papyrus bits; c = THE ONE component whose K area equals the letter's area
    (refuses unless exactly one; Mac check: 40 / 40 unique, kit pap == pack pap and kit T == pack t on all 5 windows).
  P4A POOL = PUBR's pool object (C.make on all 180 kit_P4B source windows: windows, volumes, labels, stats unchanged), but its unit lists are REPLACED by the 40 letters, ONE UNIT EACH:
    (window index, flat px of K), class b = digitize(median T over the component, px.CUTS) (LAB methodB's own class line; all 40 are faint, so class 0); cum by the cutter's own line (power 0).
    (A first version kept PUBR's units that touch a K: only 1 of 1427 did, as the pool's units are not these faint letters; Mac dry, superseded/train3p40_0946cbfe.py.)
    LABELS (a): on the 5 letter windows, window label 1 OUTSIDE the union of the 40 Ks is set to 255 (ignored) in this pool, so P4A crops teach ink only on the 40 letters (other teacher letters
    near them are neither ink nor blank). (255g) 1 / (255f): label 0 also -> 255 within BD = dil((T >= 64) | ~P, 8) (17 px ellipse) on these windows. Crop placement (the cutter's spot) then follows these labels. (25062acf, superseded: 32.8 % of P4A ink labels lay outside the 40 Ks.)
    Classes left with no letter: Union40 = train3p4.Union with share 0 there (its only change; no P4A draw can happen in that class). Crop labels = the window's labels as masked above. Blank slots and 0B side = PUB's, unchanged.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
P4_MD5, C_MD5 = 'f77560fdd905f404080d240f1d96c3fa', '1461f2367f955a92e44586c5cebb0869'
hashlib.md5(open(f'{H}/train3p4.py', 'rb').read()).hexdigest() == P4_MD5 or sys.exit('REFUSED: train3p4.py is not f77560fd')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4 as P4; sys.argv = _argv
X, L, T3, G, A, C, M, stem3, S = P4.X, P4.L, P4.T3, P4.G, P4.A, P4.C, P4.M, P4.stem3, P4.S
def k40(DP, cfile, px):
    """[(window, K (bool HW), class b)] one per letter; refuses unless every letter matches exactly one component by area"""
    from scipy import ndimage as ndi
    A.md5f(cfile) == C_MD5 or sys.exit('REFUSED: not C_PUBF 1461f236'); Ls = json.load(open(cfile))['sample']['letters']; len(Ls) == 40 or sys.exit('REFUSED: not 40 letters'); K, cache = [], {}
    for l in Ls:
        w = l['window']; w in DP.names or sys.exit(f'REFUSED: {w} not in kit')
        if w not in cache:
            t = np.asarray(DP.T(w)); g, i = DP.at[w]; pap = np.unpackbits(DP.pb[g][i], axis=-1).astype(bool); ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); cache[w] = (lab, pap, np.bincount(lab[pap].ravel(), minlength=n + 1), t)
        lab, pap, a, t = cache[w]; c = np.flatnonzero(a == int(l['area'])); c = c[c > 0]; len(c) == 1 or sys.exit(f'REFUSED: letter {l["row"]} matches {len(c)} components')
        K.append((w, (lab == int(c[0])) & pap, int(np.digitize(np.median(t[lab == int(c[0])]), px.CUTS))))
    return K, len(Ls)
def restrict40(pP, K, px, DP_):
    """the P4A unit lists := the 40 letters, one unit each, by class; cum by the cutter's own line (power 0)"""
    pP.ink = [[(pP.ix[w], np.flatnonzero(k.ravel())) for w, k, b in K if b == c] for c in range(len(pP.ink))]
    pP.cum = [np.cumsum([len(q[1]) ** float(0) for q in L_]) for L_ in pP.ink]
    KU = {}
    for w, k, b in K: KU[w] = KU.get(w, np.zeros(k.shape, bool)) | k
    n = nb = 0
    for w, ku in KU.items():      # (a), the checker 18:51 / the painter lab 18:5x: on the 5 letter windows, window label 1 outside the union of the 40 Ks -> 255 (ignored), before the Union is built; crop placement then follows these labels
        i = pP.ix[w]; m = (pP.lab[i] == 1) & ~ku; n += int(m.sum()); pP.lab[i] = np.where(m, np.uint8(255), pP.lab[i]).astype(np.uint8)
        bd = cv2.dilate(np.ascontiguousarray((np.asarray(DP_.T(w)) >= 64) | ~np.asarray(DP_.P(w)).astype(bool)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)      # (255g) 1 = (255f)'s standard: no label 0 within the 8 px ellipse of T >= 64 or off P
        z = (pP.lab[i] == 0) & bd; nb += int(z.sum()); pP.lab[i][z] = 255
    pP.masked_ink_px, pP.strict_blank_removed = n, nb; return pP
class Union40(P4.Union):
    def __init__(s, p0, pP, seed, px, a2):
        s.p0, s.pP, s.seed, s.px, s.a2, s.k = p0, pP, seed, px, a2, 0
        s.n0 = [len(q) for q in p0.ink]; s.nP = [len(q) for q in pP.ink]; s.share = [nP / (n0 + nP) for n0, nP in zip(s.n0, s.nP)]; assert all(s.n0) and sum(s.nP) > 0, 'REFUSED: empty 0B class or no P4A unit'
def code(): return {'train3p40.py': A.md5f(os.path.abspath(__file__))} | P4.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items')]; p.add_argument('--cfile', required=True); p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm == 'PUB40' and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, _ = T3.world(a, px, a2, c, s, sp, False); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); pP = C.make(a2, px, DP, TUP, WP, M.ts(c, s), src=S.real_part(a2, DP, TUP, srcP, s, 100))      # = PUBR's P4A pool
    K, nl = k40(DP, a.cfile, px); nP_all = [len(q) for q in pP.ink]; pP = restrict40(pP, K, px, DP)
    u = Union40(p0, pP, M.ts(c, s), px, a2); e4 = float(np.dot(np.diff(np.r_[0, px.CMIX, 1])[:3], u.share)); print('UNION', arm, 's', s, 'n0', u.n0, 'nP4 (40 letters)', u.nP, 'of PUBR', nP_all, 'share by class', [round(x, 4) for x in u.share], 'expected P4A share of real slots', round(e4, 4), 'letter windows', len({w for w, _, _ in K}), 'K px', int(sum(k.sum() for _, k, _ in K)), 'ink px masked outside the 40', pP.masked_ink_px, 'blank px removed by the 8 px rule', pP.strict_blank_removed, flush=True)
    z = C.Ahead(u, a.helpers, a.steps) if a.helpers else u; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, letters=nl, letter_windows=sorted({w for w, _, _ in K}), k_px=int(sum(k.sum() for _, k, _ in K)), letter_class=[b for _, _, b in K], masked_ink_px=pP.masked_ink_px, strict_blank_removed=pP.strict_blank_removed, filed_255g='7303d1f9', n0=u.n0, nP4=u.nP, nP4_pubr=nP_all, share=u.share, expected_p4_share=e4, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'),
                   split=A.md5f(a.split), kit=P4.KIT_MD5, items=P4.ITEMS_MD5, c_file=C_MD5, threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
