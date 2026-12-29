"""lab p4mirror mbuild.py: the mirror's plain BUILD FUNCTIONS (the painter lab's Round 2 trainer imports them; train3p4m / train3p40m / train3p4fm's mains call exactly these, so their identity controls exercise them).
Every body is the frozen the painter lab lines, moved into functions with the cell-dependent pins taken from mcell: train3p4 f77560fd (world_p4, the C.make + Union lines), train3p40 0d0a9957 (k40's per-letter lines, restrict40, Union40),
train3p4f dc2cce03 (remap, f_fe3's expression, strict, pool0 + swapped). The frozen modules are imported UNCHANGED (md5 asserted by the trainers that import them; train3p40 / train3p4f are imported lazily so a PUBR run never imports the paint code).
  world(A, a2, S, kit, items, px, s, cell)                      -> DP, TUP, WP, srcP          (a) the cell's P4 world (kit + ITEMS3), = mcell.world_p4m
  union_full(a2, px, p0, DP, TUP, WP, keep, s, seed)            -> Union, pP                  (b) the full Union pool on the source windows `keep` (PUBR: all; PUBQ: sorted(src)[::4])
  letters_k(DP, letters, px)                                    -> K                          k40's lines on a letter list (window, area) passed in; refuses unless each letter matches exactly one component
  load_c(cfile, cell)                                           -> letters                    the cell's pinned C file's 40 letters (mcell c_file)
  union_letters(a2, px, p0, DP, TUP, WP, srcP, s, seed, K)      -> Union40, pP, nP_all        (c) PUBR's pool restricted to the letters K (restrict40), Union40
  remap_m(ink, hosts, cell) / f_fe3_m(arm, cell, cfile, afile, X15, M0)                       train3p4f's remap / f_fe3 lines with the cell's host-table / C pins
  paint_source(a2, px, DP, TUP, WP, srcP, ink, hosts, cell, c, s, F, sm) -> swapped, hr, nbd, pp   (d) the cell's paint source: remap_m, X15 FE3 at F, pool0 + strict, X15.swapped(pp, ink, px, sm)"""
import os, sys, json, hashlib
import numpy as np
import mcell
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
def world(A, a2, S, kit, items, px, s, cell): return mcell.world_p4m(A, a2, S, kit, items, px, s, cell)
def union_full(a2, px, p0, DP, TUP, WP, keep, s, seed):
    import train3p4 as P4; C, S = P4.C, P4.S
    pP = C.make(a2, px, DP, TUP, WP, seed, src=S.real_part(a2, DP, TUP, keep, s, 100)); return P4.Union(p0, pP, seed, px, a2), pP
def letters_k(DP, Ls, px):
    from scipy import ndimage as ndi
    K, cache = [], {}
    for l in Ls:
        w = l['window']; w in DP.names or sys.exit(f'REFUSED: {w} not in kit')
        if w not in cache:
            t = np.asarray(DP.T(w)); g, i = DP.at[w]; pap = np.unpackbits(DP.pb[g][i], axis=-1).astype(bool); ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); cache[w] = (lab, pap, np.bincount(lab[pap].ravel(), minlength=n + 1), t)
        lab, pap, a, t = cache[w]; c = np.flatnonzero(a == int(l['area'])); c = c[c > 0]; len(c) == 1 or sys.exit(f'REFUSED: letter {l["row"]} matches {len(c)} components')
        K.append((w, (lab == int(c[0])) & pap, int(np.digitize(np.median(t[lab == int(c[0])]), px.CUTS))))
    return K
def load_c(cfile, cell):
    cm = mcell.CELLS[cell]['c_file']; cm is not None and md5f(cfile) == cm or sys.exit(f'REFUSED: not the {cell} C file'); Ls = json.load(open(cfile))['sample']['letters']; len(Ls) == 40 or sys.exit('REFUSED: not 40 letters'); return Ls
def union_letters(a2, px, p0, DP, TUP, WP, srcP, s, seed, K):
    import train3p40 as P40; C, S = P40.C, P40.S
    pP = C.make(a2, px, DP, TUP, WP, seed, src=S.real_part(a2, DP, TUP, srcP, s, 100)); nP_all = [len(q) for q in pP.ink]; pP = P40.restrict40(pP, K, px, DP)
    return P40.Union40(p0, pP, seed, px, a2), pP, nP_all
def f_fe3_m(arm, cell, cfile, afile, X15, M0):
    if arm == 'PUBFM0': return X15.F_FE3
    fl, pin = (cfile, mcell.CELLS[cell]['c_file']) if arm == 'PUBFC' else (afile, mcell.CELLS[cell]['a_file'])
    pin is not None and fl is not None and md5f(fl) == pin or sys.exit(f'REFUSED: {arm} file is not the {cell} pin'); g8 = json.load(open(fl))['C']['G8']; return X15.F_FE3 * g8 / M0['G8']
def remap_m(ink, hosts, cell):
    """train3p4f.remap's lines; only the host-table pin is the cell's"""
    md5f(hosts) == mcell.CELLS[cell]['hosts'] or sys.exit('REFUSED: not the pinned host table'); Z = np.load(hosts, allow_pickle=False); n = len(ink.w); len(Z['host']) == n and Z['lab'].shape == (n, 160, 160) or sys.exit('REFUSED: host table size')
    ink.w = [str(w) for w in Z['host']]; I = np.array(ink.I); I[:, 7], I[:, 8] = Z['ty'], Z['tx']; ink.I = I; ink.lab = np.array(Z['lab']); ink.iqr = json.loads(str(Z['iqr'])); ink.al = None
    set(ink.w) <= set(ink.iqr) or sys.exit('REFUSED: a host without iqr'); return json.loads(str(Z['rec']))
def paint_source(a2, px, DP, TUP, WP, srcP, ink, hosts, cell, c, s, F, sm):
    import train3p4f as F0; X15, L = F0.X15, F0.L
    hr = remap_m(ink, hosts, cell); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit window')
    X15.MODE = 'FE3'; X15.F_FE3 = F
    pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = F0.strict(pp, DP)      # (255f) 91c74aa2: no label-0 px of the PAINT pool's windows within the audit's BD
    return X15.swapped(pp, ink, px, sm), hr, nbd, pp
