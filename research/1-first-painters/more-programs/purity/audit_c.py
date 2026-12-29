"""lab purity audit_c.py (POST HOC, report-only, unproven; written 2026-12-17 ~12:35 after the faint numbers were read). Mixture reading of the same-line band:
if faint labels = (1 - pi) ink + pi papyrus placed like their own loose placements (A_L), and faint INK sits in an empty band (H < 1) at the same rate ratio r_ref
as the reference bin's letters (assumption B_band, untestable), then r_faint = (1 - pi) r_ref + pi -> pi = (r_faint - r_ref) / (1 - r_ref).
r = share of letters with H < 1 / mean share of their own placements with H < 1. Two letter sets: all letters (the pre-registered h = 1 statistic) and letters not touching
mid/strong ink (L >= 10, placements with L >= 10). Joint cluster bootstrap (surface components shared by the bins), 4000 draws, 90 % percentile interval.
"""
import sys, json, zlib
import numpy as np
F, OUT = sys.argv[1], sys.argv[2]; BINS = ('faint', 'mid', 'strong'); res = {}
def parts(cell_list, scroll):
    rows = []
    for cell in cell_list:
        Z = np.load(f'{F}/feat_{cell}.npz'); meta = json.loads(str(Z['meta'])); s = meta['scrolls'].index(scroll); ok = (Z['nl'] >= 10) & np.isfinite(Z['L']) & (Z['scroll'] == s)
        for i in np.flatnonzero(ok): rows.append((f'{cell}:{meta["comps"][Z["comp"][i]]}', int(Z['bin'][i]), Z['L'][i], Z['Ll'][i], Z['H'][i], Z['Hl'][i]))
    return rows
def stats(rows, nonadj):
    out = {}
    for b in range(3):
        num, den, cl = [], [], []
        for c, bb, L, Ll, H, Hl in rows:
            if bb != b: continue
            v = np.isfinite(Ll) & np.isfinite(Hl)
            if nonadj: v &= Ll >= 10
            if nonadj and L < 10: continue
            if v.sum() < 5: continue
            num.append(float(H < 1)); den.append(float(np.mean(Hl[v] < 1))); cl.append(c)
        out[BINS[b]] = (np.array(num), np.array(den), np.array(cl))
    return out
def joint(S, name, B=4000):
    allc = np.unique(np.concatenate([S[b][2] for b in BINS])); C = len(allc); idx = {c: i for i, c in enumerate(allc)}
    sums = {b: (np.bincount([idx[c] for c in S[b][2]], S[b][0], C), np.bincount([idx[c] for c in S[b][2]], S[b][1], C)) for b in BINS}
    rng = np.random.default_rng([zlib.crc32(name.encode())]); W = np.stack([np.bincount(rng.integers(C, size=C), minlength=C) for _ in range(B)]).astype(float)
    with np.errstate(all='ignore'):
        r = {b: (sums[b][0].sum() / sums[b][1].sum(), (W @ sums[b][0]) / (W @ sums[b][1])) for b in BINS}
        o = dict(n={b: int(len(S[b][0])) for b in BINS}, clusters=C, r={b: float(r[b][0]) for b in BINS})
        for ref in ('mid', 'strong'):
            pt = (r['faint'][0] - r[ref][0]) / (1 - r[ref][0]); bt = (r['faint'][1] - r[ref][1]) / (1 - r[ref][1]); bt = bt[np.isfinite(bt)]
            o[f'pi_if_faint_ink_like_{ref}'] = dict(point=float(pt), lo90=float(np.quantile(bt, .05)), hi90=float(np.quantile(bt, .95)))
    return o
for scroll, groups in (('PHerc0139', (('0B', ('0B',)), ('pooled 0B+1A+1B', ('0B', '1A', '1B')))), ('PHerc0814', (('1A', ('1A',)), ('1B', ('1B',)), ('pooled 1A+1B', ('1A', '1B'))))):
    for gname, cells in groups:
        rows = parts(cells, scroll)
        for nonadj in (False, True):
            k = f'{scroll} {gname} {"non-adjacent" if nonadj else "all letters"}'; o = joint(stats(rows, nonadj), k); res[k] = o
            print(f"{k:42s} n {o['n']} C {o['clusters']} | r faint {o['r']['faint']:.2f} mid {o['r']['mid']:.2f} strong {o['r']['strong']:.2f} | pi (faint ink like mid) {o['pi_if_faint_ink_like_mid']['point']:+.2f} [{o['pi_if_faint_ink_like_mid']['lo90']:+.2f}, {o['pi_if_faint_ink_like_mid']['hi90']:+.2f}] | like strong {o['pi_if_faint_ink_like_strong']['point']:+.2f} [{o['pi_if_faint_ink_like_strong']['lo90']:+.2f}, {o['pi_if_faint_ink_like_strong']['hi90']:+.2f}]")
json.dump(res, open(OUT, 'w'), indent=1)
