"""P2's cue-only line (b), the test rulesa3e3411 s.1: 'the same transplant with grain from bare papyrus at other places', with today's stroke paint left out
and nothing taken from real letters; read by P2's own readers on the same held-out crops, with the same labels (the stroke). lab p2, 17 Dec 2026.
An add-on: p2grain.py is unchanged and only imported.
    apply('P2C', L, B, K, M, e, iqr, w, r, scroll=...) -> the cue alone (17, px of M)          L = law(cell, side); scroll as for P2 (same donors; below P2's bar: no cue)
Same laying as P2: the cue bank P2CUE_<cell>.npz (build_p2cue.py) holds P2's donors in the same order, sides and places with the SAME stroke masks; only the
grain is cut from each letter's bare twin (the same shape on bare papyrus nearby). With the same random stream (dress(): [2719, i, r's state], as P2's dress),
a crop's cue has exactly P2's donors, shifts, seams, rim and level matching; only the grain's source differs. Today's paint e is left out (only its size is
used): the change's mean over the stroke is 0 per layer (gate4 Ink.level 0), and no voxel is pushed past 0 / 255. mix 0 -> no change."""
import os, json, numpy as np, cv2, p2grain as P2
H = P2.H; KINDS = ('P2C',); _LAW = {}
def law(cell, side, root=H, split='SPLIT_P2CUE.json', p2split='SPLIT_P2.json'):
    """-> L for apply('P2C', ...): <cell>'s cue bank, side 'train' or 'read' (the same side P2 uses for that crop; read side for the held-out crops)"""
    assert side in P2.SIDES, 'REFUSED: side is train or read'; key = (os.path.abspath(root), cell, side, split, p2split)
    if key not in _LAW:
        S = json.load(open(f'{root}/{split}')); c = S['cells'][cell]; b = f"{root}/{c['bank']}"; assert P2.md5f(b) == c['bank_md5'], 'REFUSED: cue bank differs from its split file'
        S2 = json.load(open(f'{root}/{p2split}'))['cells'][cell]; assert c['p2_bank_md5'] == S2['bank_md5'] and P2.md5f(f"{root}/{S2['bank']}") == S2['bank_md5'], "REFUSED: not the twin of the filed P2 bank"
        bk = P2.Bank(b, side); assert sorted(set(bk.place.tolist())) == sorted(S2['places'][side]) and sorted(bk.letter.tolist()) == sorted(S2['letters'][side]), "REFUSED: cue side differs from P2's"
        sc = {q: dict(donors=len(bk.sub[q]), places=bk.nplaces[q], ok=len(bk.sub[q]) >= P2.MINDON and bk.nplaces[q] >= P2.MINPL) for q in P2.SCROLLS}   # = P2's (same donors, their own windows)
        _LAW[key] = dict(kind='P2C', cell=cell, side=side, bank=bk, mix=1.0, split_md5=P2.md5f(f'{root}/{split}'), bank_md5=c['bank_md5'], p2_bank_md5=c['p2_bank_md5'], scrolls=sc)
    return _LAW[key]
def apply(kind, L, B, K, M, e, iqr, w, r, *, scroll):
    """B (17,160,160) the papyrus the crop is cut from, grey; K stroke (the label), M painted area, bool; e today's paint (17, px of M): LEFT OUT, only its size
    is used; iqr kept for the interface; w ink's depth weights; r random stream (P2's own for the same crop -> P2's laying); scroll as for P2 (keyword only)
    -> the cue (17, px of M). Where P2 gives today's paint (too few donors of the scroll on this side) the cue line makes no change: zeros"""
    if kind not in KINDS: raise SystemExit('REFUSED: no such version')
    assert L.get('kind') == 'P2C' and L['side'] in P2.SIDES, 'REFUSED: not a P2 cue law'; K, M = np.asarray(K, bool), np.asarray(M, bool); e = np.asarray(e, np.float32); B = np.asarray(B)
    assert B.shape == (len(w),) + K.shape and e.shape == (len(w), int(M.sum())) and not (K & ~M).any(), 'REFUSED: shapes, or stroke outside the painted area'
    sc = P2.scroll_of(scroll)
    if L.get('mix', 1.0) == 0 or not K.any() or not L['scrolls'][sc]['ok']: return np.zeros_like(e)   # knob at 0, or P2 gives today's paint for this scroll: no change at all
    assert B.max() > B.min(), 'REFUSED: the cue needs the papyrus it is laid on (B), not a constant array'
    G, cov, _, _ = P2.lay(L['bank'], K, M, r, len(w), L['bank'].sub[sc]); hh, ww = K.shape              # P2's laying (same scroll's donors), bare grain
    ys, xs = np.nonzero(K); c = (slice(max(ys.min() - P2.RING[1] - P2.PAD, 0), min(ys.max() + 1 + P2.RING[1] + P2.PAD, hh)), slice(max(xs.min() - P2.RING[1] - P2.PAD, 0), min(xs.max() + 1 + P2.RING[1] + P2.PAD, ww)))
    Bc = B[:, c[0], c[1]].astype(np.float32); Kc = K[c]; s_t = P2.level(P2.band(Bc, 'put', 8), P2.ring(Kc))          # as P2.apply, with today's paint E = 0
    soft = (cv2.GaussianBlur(K.astype(np.float32), (0, 0), P2.SOFT) * M * cov)[c]; a = np.clip(float(L.get('mix', 1.0)) * P2.depth(w)[:, None, None] * soft[None], 0, 1)
    Dc = a * (G[:, c[0], c[1]] * s_t[:, None, None]) - (1 - np.sqrt(1 - a * a)) * P2.band(Bc, 'own', 8)
    sk = soft[Kc].mean(); on = (soft > 0)[None]
    for _ in range(4):                                                                                     # no voxel past 0 / 255; mean over the stroke 0 per layer (no ink)
        Dc = np.where(on, np.clip(Bc + Dc, 0, 255) - Bc, Dc)
        if sk > 0: Dc -= (Dc[:, Kc].mean(1) / sk)[:, None, None] * soft[None]
    D = np.zeros(B.shape, np.float32); D[:, c[0], c[1]] = Dc; return D[:, M]
def dress(ink, D, cell, side, root=H, split='SPLIT_P2CUE.json'):
    """fam3d-style hook for the cue line, usual recipe (S): the item's paint -> its cue on its own host crop. Same stream as p2grain.dress ([2719, i, r's
    state]), so the cue of a draw has the same donors and shifts as P2's paint of that draw. cell = the reader's TRAINING cell; side 'read' for held-out crops"""
    L = law(cell, side, root, split); use0 = type(ink).use; un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool)
    def use(r, mix, cm):
        i, e, k, f = use0(ink, r, mix, cm); g = np.random.default_rng([2719, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)])
        return i, apply('P2C', L, P2.host(D, ink, i), un(ink.K, i), un(ink.M, i), np.asarray(e, np.float32), ink.iqr[ink.w[i]], ink.q0, g, scroll=ink.w[i]), k, f
    ink.use = use; return ink
