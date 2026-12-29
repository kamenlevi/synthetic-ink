"""lab ingredient reader (PF0_INGREDIENT.md s.7-s.9, amendments 1-4, the test rulescdc3424 and (102) b37b9dc6). Look 1 (this file's main) decides at 99.58 %. Reads a pass's four per-reader score files
ONCE, when all four are complete, in this order:
  1. what decides the instrument (the test rules: C5 (toy_test v3 as filed), C0 (replay), C2 (each operation's bare twin, in full:
     takes in 0 AND half-width <= BASE's point, OR wholly within +-.01), C4 if the plant is seen; C1 (base first) before any share word;
  2. findings that decide nothing: 0139 (base first; brightness and D1-D3 shares), PLANT NOT SEEN if so;
  3. the measured widths: the smallest share seen half / 80 % of the time;
  4. the words for D1-D3, named by wavelength (the test rulesa);
  5. everything report-only, ranked, with a painter line per property (the painter lab decides).
Words: 'What frozen real-ink readers rely on in faint 0814 letters'. Every number carries the tag. 'Not shown' is never 'not needed'.
"""
import json, os, sys, glob, hashlib
from statistics import NormalDist
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ingstats as ST
TAG = "A's test letters (A scored them; A's faint hint came from them)"
LV = 1 - .025 / 6; ZL = NormalDist().inv_cdf(LV); Z80 = NormalDist().inv_cdf(.8)   # the test rules: one-sided .025 / 6 (three properties x two looks), z 2.638
LOOK1 = "look 1: 1B's readers on 1A's half"; BANDS = ('fine', 'mid', 'coarse'); RS = ('bright', 'contrast', 'core', 'edge', 'halo', 'top7', 'fibre', 'shuffle')
BN = dict(fine='FINE (wavelengths under 6.3 px)', mid='MIDDLE (wavelengths 6.3-25 px)', coarse='COARSE (wavelengths over 25 px, with the mean)', bright='BRIGHTNESS',
          contrast='CONTRAST', core='CORE', edge='EDGE', halo='HALO', top7='TOP LAYERS', fibre='FIBRE LINK', shuffle='ARRANGEMENT')
PAINT = dict(fine='grain at wavelengths under 6.3 px inside Km, at the letter-minus-donor FINE-band energy (e.g. a FINE-band library taken from real letters)',
             mid='texture at wavelengths 6.3-25 px (fibre scale) inside Km: the letter-minus-donor MIDDLE band (e.g. a MIDDLE-band library taken from real letters)',
             coarse="stroke-scale shading at wavelengths over 25 px, with the mean: the painter's present brightness lever, shaped to the stroke",
             bright='a mean shift per layer and zone (core / edge / halo)', contrast='per layer and zone, scale the spread of the texture (x minus its sigma = 4 px Gaussian blur)',
             core='put the change in the stroke core (sd < -3)', edge='put the change on the outline (|sd| <= 3)', halo='put the change around the stroke (sd > 3)',
             top7='the depth profile: which 7 layers carry the change', fibre='keep the texture (x minus its sigma = 4 px Gaussian blur) aligned with the papyrus fibres under the stroke',
             shuffle='the layout inside the stroke (columns in place), not only its value distribution')
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def c2p(bt, base):
    """C2 in full (the test rules: the bare twin's 97.5 % range takes in 0 AND its half-width <= BASE's point, OR it lies wholly within +-.01"""
    return bool(ST.neg_pass(bt, base) or (bt[1] >= -.01 and bt[2] <= .01))
def s_vis(base, kill):
    """smallest share seen half the time = half-width of NEC - BT at the deciding level (99.58 %) over BASE's point (the word needs
    NEC - BT's lower end > 0); 80 % of the time: x (ZL + Z80) / ZL. (ingstats.smallest_visible is NOT used: its z's are off.)"""
    s = (kill[2] - kill[1]) / 2 / base[0] if base[0] > 0 else float('inf'); return s, s * (ZL + Z80) / ZL
def load(out, ps):
    F = sorted(glob.glob(f'{out}/P{ps}__T3__RP__1B__s13*.npz')); len(F) == 4 or sys.exit(f'pass {ps}: {len(F)} of 4 reader files: not complete, not read')
    Z = [np.load(f) for f in F]; M = [json.loads(str(z['meta'])) for z in Z]
    len({json.dumps(m['code'], sort_keys=True) for m in M}) == 1 or sys.exit('readers ran different code')
    for k in ('h1a', 'c139', 'plant'):
        all(np.array_equal(z[f'row_{k}'], Z[0][f'row_{k}']) and np.array_equal(z[f'comp_{k}'], Z[0][f'comp_{k}']) for z in Z) or sys.exit(f'readers scored different {k} items')
    return F, Z, M
def group(Z, k, mask=None):
    """S[reader][version] = scores over the group's items (nan where not scored); mask -> others set to nan"""
    S = {}
    for r, z in enumerate(Z):
        X = z[f'X_{k}'].copy()
        if mask is not None: X[:, ~mask] = np.nan
        S[r] = {str(v): X[q] for q, v in enumerate(z[f'ver_{k}'])}
    return S, Z[0][f'comp_{k}'].astype(str), Z[0][f'bin_{k}'], Z[0][f'row_{k}']
def dump(R, f):
    json.dump(R, open(f, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); return md5(f)
def main(out, ps):
    ps = int(ps); F, Z, M = load(out, ps); R = {'tag': TAG, 'files': {os.path.basename(f): md5(f) for f in F}, 'code': M[0]['code'], 'pass': ps, 'test rules': 'the test rulescdc3424'}; pr = lambda *a: print(*a, flush=True)
    pr(f'lab ingredient pass {ps}: what frozen real-ink readers (1B RP s131-s134) rely on in faint 0814 letters | {TAG}')
    for f, m in zip(F, M): pr(f'  {os.path.basename(f)} md5 {md5(f)} | weights {m["weights"][:8]} | {m["seconds"]} s')
    if ps == 2: return read2(out, Z, M, R, pr)
    S, comp, bins, rows = group(Z, 'h1a'); B = ST.Boot(comp, 4); n = len(comp)
    pr(f'  H1A letters {n} (read by the 1B readers only; all of half 1A, none of 1B training) | places {len(set(comp))} | target lines on {int(np.isfinite(S[0]["target"]).sum())} | near {int(np.isfinite(S[0]["ownnear"]).sum())} | per reader the same items')
    pr('1. WHAT DECIDES THE INSTRUMENT (the test rules')
    toy = json.load(open(f'{HERE}/logs/toy_test_v3.json')); c5 = bool(toy['all_pass'] and toy['code']['toy_test.py'] == '4a622b9c0e0b942adaa4d2c88d44d877'); c0 = json.load(open(f'{out}/C0.json')); R['C5'], R['C0'] = c5, c0
    pr(f'  C5 toy test v3 as filed (4a622b9c): {"PASS" if c5 else "FAIL"} | C0 replay (s131, mode C vs step2r MPS, {c0["letters"]} letters of {c0["window"]}): {"PASS" if c0["pass"] else "FAIL"} ' + str({v: (round(x["median"], 5), round(x["max"], 5)) for v, x in c0['per_version'].items()}))
    base_l = ST.line(S, 'own', 'ownfill'); base = ST.rng_(B.level(base_l), .975); c1 = base[1] > 0; R['C1_base'] = base
    pr(f'  C1 BASE own - ownfill (mode W, 97.5 %): {ST.fmt(base)} -> {"PASS" if c1 else "FAIL: differences only, no share word"}')
    L = {p: ST.lines_for(S, p, B, base_l, LV) for p in BANDS}; c2 = {p: c2p(L[p]['bare_twin'], base) for p in BANDS}; R['C2'] = {p: dict(bare_twin=L[p]['bare_twin'], pass_=c2[p]) for p in BANDS}
    for p in BANDS: pr(f'  C2 bare twin, {BN[p]}: target - target^-P (97.5 %) {ST.fmt(L[p]["bare_twin"])} -> {"PASS" if c2[p] else "OPERATION ARTEFACT: no word until audited"}')
    Sp, compp, _, _ = group(Z, 'plant'); Bp = ST.Boot(compp, 4)
    Spp = {r: dict(own=Sp[r]['plant'], ownfill=Sp[r]['plantfill'], target=Sp[r]['pspot'], **{f'rm_{q}': Sp[r][f'prm_{q}'] for q in BANDS + ('bright',)}, **{f'bt_{q}': Sp[r][f'pbt_{q}'] for q in BANDS + ('bright',)}) for r in Sp}
    pbl = ST.line(Spp, 'own', 'ownfill'); pb = ST.rng_(Bp.level(pbl), .975); seen = bool(pb[1] > 0)
    psh = {q: ST.lines_for(Spp, q, Bp, pbl, .975)['share_975'] for q in BANDS + ('bright',)} if seen else {}
    c4 = bool(psh['coarse'][0] >= .75 and psh['coarse'][1] > 0 and psh['fine'][0] <= .25 and psh['mid'][0] <= .25) if seen else None; R['C4'] = dict(base=pb, seen=seen, shares=psh, pass_=c4)
    pr(f'  C4 plants ({len(compp)}, the COARSE band of 0139 letters on bare H1A spots): base {ST.fmt(pb)} -> ' + (('seen; recovery ' + ', '.join(f'{BN[q]} {ST.fmt(v)}' for q, v in psh.items()) + f' -> {"PASS" if c4 else "FAIL: no 0814 word until audited, both ways"}') if seen else 'PLANT NOT SEEN: a finding (these readers do not follow brightness on 0814); it stops nothing'))
    ctl = bool(c5 and c0['pass'] and (c4 if seen else True)); R['instrument_ok'] = ctl; note = '' if seen else " | no real-reader plant check was possible"
    pr(f'  -> instrument {"OK" if ctl else "NOT OK: no 0814 word until audited"} (C5, C0, C4 if seen; C1 and C2 per word below)')
    pr(f'2. FINDINGS, deciding nothing | {TAG}')
    S3, comp3, _, _ = group(Z, 'c139'); B3 = ST.Boot(comp3, 4); b3l = ST.line(S3, 'own', 'ownfill'); b3 = ST.rng_(B3.level(b3l), .975); few = len(set(comp3)) < 6
    R['F0139'] = dict(base=b3, letters=len(comp3), places=len(set(comp3)), too_few=few); pr(f'  0139 ({len(comp3)} letters, {len(set(comp3))} places{"; TOO FEW: thin" if few else ""}): base own - ownfill {ST.fmt(b3)}')
    for q in ('bright',) + BANDS:
        o3 = ST.lines_for(S3, q, B3, b3l, .975); R['F0139'][q] = o3
        pr(f'    {BN[q]}: ' + (f'share {ST.fmt(o3["share_975"])} | ' if b3[1] > 0 else '(base not above 0: no share) ') + f'NEC - BT {ST.fmt(o3["nec_minus_bt"])} | bare twin {ST.fmt(o3["bare_twin"])}')
    pr("    beside: the lab's PF0 s.10 gave the filed C3 bar (BRIGHTNESS share > .5) a 60 % chance")
    pr(f'3. WIDTHS (measured) | {TAG}')
    R['smallest_visible'] = {p: s_vis(base, L[p]['nec_minus_bt']) for p in BANDS}
    pr(f'  BASE half-width {(base[2] - base[1]) / 2:.4f} | smallest share seen half the time / 80 % of the time ({LV * 100:.2f} %): ' + ', '.join(f'{BN[p]} {v[0]:.2f} / {v[1]:.2f}' for p, v in R['smallest_visible'].items()))
    pr(f'4. WORDS, {LOOK1} ({LV * 100:.2f} %: one-sided .025 / 6, three properties x two looks, filed 102; NECESSARY = replacing the band with bare papyrus\'s lowers the response more than the same replacement on bare papyrus: NEC - BT lower end > 0) | {TAG}')
    R['words'] = {}
    for p in BANDS:
        w = ST.words(L[p], c1, ctl, c2[p]) + f' ({LOOK1})'; R['words'][p] = dict(word=w, note=note, **L[p])
        pr(f'  {BN[p]}: {w}{note} | NEC - BT {ST.fmt(L[p]["nec_minus_bt"])} | share {ST.fmt(L[p]["share"])} (97.5 %: {ST.fmt(L[p]["share_975"])}) | NEC {ST.fmt(L[p]["nec"])}' + ('' if w.startswith('NECESSARY') else f' | share upper end {L[p]["share"][2]:+.3f}'))
    pr(f'5. REPORT-ONLY (97.5 %) | {TAG}')
    for p in BANDS: pr(f'  graft twin {BN[p]} (ownfill with the bare target\'s band - ownfill): {ST.fmt(L[p]["graft_twin_same_place"])}')
    kb = [ST.line(S, 'own', f'rm_{p}') - ST.line(S, 'target', f'bt_{p}') for p in BANDS]; ps_ = ST.rng_(ST.share(B, sum(ST.common(*kb)), base_l), .975); R['band_sum'] = ps_
    pr(f'  partition: the three band shares summed {ST.fmt(ps_)} (1 = additive)')
    for nm_, a, b in (('other form own - tgtfill', 'own', 'tgtfill'), ('place part ownfill - tgtfill', 'ownfill', 'tgtfill'), ('own - ownnear (near bare papyrus)', 'own', 'ownnear')):
        v = ST.rng_(B.level(ST.line(S, a, b)), .975); R[nm_] = v; pr(f'  {nm_}: {ST.fmt(v)}')
    fm = bins == 0
    if fm.sum() < len(fm):
        Sf, _, _, _ = group(Z, 'h1a', fm); bf = ST.line(Sf, 'own', 'ownfill'); R['faint_only'] = {'base': ST.rng_(B.level(bf), .975)}
        pr(f'  faint letters alone ({int(fm.sum())}): base {ST.fmt(R["faint_only"]["base"])} | ' + ', '.join(f'{BN[p]} share {ST.fmt(ST.lines_for(Sf, p, B, bf, .975)["share_975"])}' for p in BANDS))
    XC = np.stack([z['XC'] for z in Z]); vc = [str(v) for v in Z[0]['ver_C']]; k = np.isfinite(XC[:, 0]).all(0)
    if k.any():
        mc = lambda a, b: float(np.mean(XC[:, vc.index(a)][:, k] - XC[:, vc.index(b)][:, k])); mw = lambda a, b: float(np.nanmean(ST.line(S, a, b)[:, k]))
        R['mode_C_beside'] = {f'own-{v}': dict(C=mc('own', v), W=mw('own', v)) for v in ['ownfill'] + [f'rm_{p}' for p in BANDS]}
        pr(f'  mode C (each crop self-normalized) beside mode W, replay window ({int(k.sum())} letters, mean over readers): ' + ', '.join(f'{q} C {x["C"]:+.3f} / W {x["W"]:+.3f}' for q, x in R['mode_C_beside'].items()))
    lk = f'{out}/LEAK.json'; R['leak'] = json.load(open(lk)) if os.path.exists(lk) else 'pending: leak.py (the test rulesc, label-free, may follow pass 1)'
    pr(f'  band leak after the cut at Km (FILED (101) 1c): {R["leak"] if isinstance(R["leak"], str) else json.dumps(R["leak"].get("summary", R["leak"]))[:600]}')
    rk = sorted(BANDS, key=lambda p: -L[p]['share_975'][0])
    pr("  RANKED (pass 1, the three bands; share of BASE, point and 97.5 % range) with the painter's line (the painter lab decides):")
    for p in rk: pr(f'    {BN[p]} {ST.fmt(L[p]["share_975"])} | {R["words"][p]["word"]} | paint: {PAINT[p]}')
    pr(f'saved {out}/READ_P1.json md5 {dump(R, f"{out}/READ_P1.json")}')
def read2(out, Z, M, R, pr):
    F1 = sorted(glob.glob(f'{out}/P1__T3__RP__1B__s13*.npz')); len(F1) == 4 or sys.exit('pass 1 files missing'); Z1 = [np.load(f) for f in F1]
    all(np.array_equal(z['row_h1a'], Z1[0]['row_h1a']) for z in Z1) or sys.exit('pass 1 readers scored different letters')
    rows2 = Z[0]['row_h1a']; rows1 = list(Z1[0]['row_h1a']); ix = np.array([rows1.index(r) for r in rows2]); S = {}
    for r, (z, z1) in enumerate(zip(Z, Z1)):
        S[r] = {str(v): z['X_h1a'][q] for q, v in enumerate(z['ver_h1a'])}; d = np.nanmax(np.abs(S[r]['own'] - z1['X_h1a'][list(z1['ver_h1a']).index('own')][ix])); R.setdefault('determinism_own_max_d', []).append(float(d))
        for v in ('ownfill', 'target', 'tgtfill') + tuple(f'bt_{p}' for p in BANDS) + tuple(f'rm_{p}' for p in BANDS) + tuple(f'gt_{p}' for p in BANDS): S[r][v] = z1['X_h1a'][list(z1['ver_h1a']).index(v)][ix]
    comp = Z[0]['comp_h1a'].astype(str); B = ST.Boot(comp, 4); bl = ST.line(S, 'own', 'ownfill'); base = ST.rng_(B.level(bl), .975)
    pr(f'pass 2: {len(comp)} letters ({len(set(comp))} places) | determinism: own (pass 2) - own (pass 1) max |d| per reader {R["determinism_own_max_d"]} | base {ST.fmt(base)} | {TAG}')
    out_ = {}
    for p in BANDS + RS:
        o = ST.lines_for(S, p, B, bl, .975); o['neg_pass'] = c2p(o['bare_twin'], base); out_[p] = o
    rk = sorted(out_, key=lambda p: -out_[p]['share_975'][0])
    pr('RANKED (report-only, 97.5 %): share of BASE = (NEC - BT) / BASE | bare twin (C2 rule) | EQ twin | sufficient share (gr - gt) / BASE | painter line')
    for p in rk:
        o = out_[p]; pr(f'  {BN[p]} {ST.fmt(o["share_975"])} | BT {ST.fmt(o["bare_twin"])} {"ok" if o["neg_pass"] else "OPERATION ARTEFACT?"} | EQ {ST.fmt(o["eq_twin"]) if "eq_twin" in o else "-"} | SUF {ST.fmt(o["sufficient_share"]) if "sufficient_share" in o else "-"} | paint: {PAINT[p]}')
    kz = [ST.line(S, 'own', f'rm_{q}') - ST.line(S, 'target', f'bt_{q}') for q in ('core', 'edge', 'halo')]; R['zones_sum'] = ST.rng_(ST.share(B, sum(ST.common(*kz)), bl), .975); pr(f'  partition core + edge + halo: {ST.fmt(R["zones_sum"])} (1 = additive)')
    R['pass2'] = out_; R['ranked'] = rk; pr(f'saved {out}/READ_P2.json md5 {dump(R, f"{out}/READ_P2.json")}')
if __name__ == '__main__': main(*sys.argv[1:3])
