"""
Real: DEPTH.json 9d1731fe (lab depth), per letter d = rint(E4) - rint(E3). Host: DEPTH2.json, per paint site d = rint(E4) - rint(E3_host).
DECIDER: Delta = Dh - Dr, D = place-weighted mean (lab depth's Pool: place means, weights sqrt(n_place) x draw count); one joint bootstrap over the UNION of places (4000 draws, seed 59), 99 % (0.5 / 99.5)."""
import os, sys, json, hashlib
import numpy as np
HERE = 'LABS/depth2'; RJ = 'LABS/depth/out/DEPTH.json'; RJ_MD5 = '9d1731fe98777b3928249e9ae90ab115'
NB, SEED, SHIFT = 4000, 59, 2
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
md5f(RJ) == RJ_MD5 or sys.exit('DEPTH.json is not 9d1731fe')
args = [a for a in sys.argv[1:] if not a.startswith('--')]; DRY = '--dry' in sys.argv
OUT = []
def pr(*a): s = ' '.join(str(x) for x in a); print(s); OUT.append(s)
R = json.load(open(RJ))['real']
if DRY:          # made-up host input only: real places reused, fake E4 / E3h with a +1.3 frame offset; tests the plumbing and the plants
    g = np.random.default_rng(1); H = []
    for i in range(600):
        e3 = 5 + g.normal(0, 1.5); e4 = e3 + 1.3 + g.normal(0, 2); H.append(dict(place=f'fake{i % 45}', view='ab'[i % 2], E4=e4, E3h=e3, E4_sh=e4 + 2, E3h_sh=e3 + 2, small=False, empty=False, packlab_ink_share=0., n_near=3, s4=int(np.rint(e4))))
    J = dict(code='DRY', hosts=H, c1=[0, 0, 0], c2=600, chk={})
else:
    F = args[0] if args else f'{HERE}/out/DEPTH2.json'; J = json.load(open(F)); H = J['hosts']; pr(f'lab depth2 analyze2: {F} {md5f(F)}; depth2.py {J["code"]}; train3arms15 {J["module"]}; ts {J["ts"]}; {J["n"]} pairs; C1 {J["c1"]}; C2 {J["c2"]}/{len(H)}; pool-vs-pack {J["chk"]}')
pr(f'real: DEPTH.json {RJ_MD5}')
q = lambda x, lo, hi: (float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi)))
# ---- per-site values
rp = np.array([o['place'] for o in R]); rd = np.array([np.rint(o['E4']) - np.rint(o['E3']) if o.get('E4') is not None and o.get('E3') is not None else np.nan for o in R], float)
rc = np.array([o['E4'] - o['E3'] if o.get('E4') is not None and o.get('E3') is not None else np.nan for o in R], float)
use = [h for h in H if not h['small'] and not h['empty'] and h.get('E4') is not None and h.get('E3h') is not None]
drops = dict(small=sum(h['small'] for h in H), empty=sum(h['empty'] and not h['small'] for h in H), no_E4=sum(h.get('E4') is None for h in H), no_near=sum(h.get('E3h') is None for h in H))
hp = np.array(['H:' + str(h['place']) for h in use]); hv = np.array([h['view'] for h in use])
hd = np.array([np.rint(h['E4']) - np.rint(h['E3h']) for h in use], float); hc = np.array([h['E4'] - h['E3h'] for h in use], float)
hP1 = np.array([np.rint(h['E4_sh']) - np.rint(h['E3h']) if h.get('E4_sh') is not None else np.nan for h in use], float)
hP2 = np.array([np.rint(h['E4_sh']) - np.rint(h['E3h_sh']) if h.get('E4_sh') is not None else np.nan for h in use], float)
# real places and host places share an id space only if the comp ids coincide: host ids carry 'H:' for the weights, the union bootstrap maps both back to the bare comp id
pr(f'real: {len(R)} letters, {np.isfinite(rd).sum()} with E4 and E3, {len(set(rp))} places | host: {len(H)} sites, used {len(use)} on {len(set(hp))} places; drops {drops}')
base = lambda p: p[2:] if p.startswith('H:') else p
U = sorted(set(rp.tolist()) | {base(p) for p in hp.tolist()}); ui = {p: i for i, p in enumerate(U)}; ov = len(set(rp.tolist()) & {base(p) for p in hp.tolist()})
pr(f'places: union {len(U)}, real {len(set(rp))}, host {len(set(hp))}, shared by both sides {ov} (one joint draw over the union keeps any shared place paired)')
rng = np.random.default_rng(SEED); CU = np.stack([np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)).astype(float) for _ in range(NB)])
def side(v, places):
    """-> (point, draws): lab depth Pool's weighted place mean, weights sqrt(n_p) x the union draw's count of that place"""
    v = np.asarray(v, float); ok = np.isfinite(v); pl = sorted(set(np.asarray(places)[ok].tolist())); idx = np.array([ui[base(p)] for p in pl])
    m = np.array([v[ok & (places == p)].mean() for p in pl]); n = np.array([(ok & (places == p)).sum() for p in pl], float); w = np.sqrt(n)
    pt = float((w * m).sum() / w.sum()); W = CU[:, idx] * w; s = W.sum(1); B = np.where(s > 0, (W * m).sum(1) / np.where(s > 0, s, 1), np.nan); return pt, B
def fmt(pt, B, lo=.5, hi=99.5): a = q(B, lo, hi); return f'{pt:+.3f} [{a[0]:+.3f}, {a[1]:+.3f}]'
Dr, BR = side(rd, rp); Dh, BH = side(hd, hp); DL = Dh - Dr; BD = BH - BR; ci = q(BD, .5, 99.5); ci95 = q(BD, 2.5, 97.5)
pr('\n== DECIDER (210) D2: frame offset rint(E4) - rint(E3), host minus real; places resampled (joint, union), 4000 draws, seed 59')
pr(f'real   Dr = {fmt(Dr, BR)}   (99 %)'); pr(f'host   Dh = {fmt(Dh, BH)}   (99 %)')
pr(f'Delta = Dh - Dr = {DL:+.3f}  99 % [{ci[0]:+.3f}, {ci[1]:+.3f}]  (95 % [{ci95[0]:+.3f}, {ci95[1]:+.3f}]); draws with a side empty: {int(np.isnan(BD).sum())}')
# ---- controls
pr('\n== CONTROLS (filed)')
P1, BP1 = side(hP1, hp); P2, BP2 = side(hP2, hp); m1 = P1 - Dh; m2 = P2 - Dh
c_pl1 = 1.5 <= m1 <= 2.5; c_pl2 = -.5 <= m2 <= .5
pr(f'PLANT P1: host volume moved +{SHIFT} layers for E4 only (E3_host on the unmoved volume): Dh moves {m1:+.3f} (must lie in [+1.5, +2.5]): {"PASS" if c_pl1 else "FAIL"}')
pr(f'PLANT P2: host volume moved +{SHIFT} layers for both E4 and E3_host: Dh moves {m2:+.3f} (must lie in [-.5, +.5]): {"PASS" if c_pl2 else "FAIL"}')
sdr, sdh = float(np.nanstd(rd)), float(np.nanstd(hd)); c_sp = sdr > 0 and sdh > 0
pr(f'SPREAD: per-site sd real {sdr:.3f}, host {sdh:.3f} layers (both must be > 0): {"PASS" if c_sp else "FAIL"}')
lab_on = np.mean([h['packlab_ink_share'] > 0 for h in use]) if use else np.nan
pr(f'SITES: host paint sites are not real-letter sites: share of used host outlines touching pack-labelled ink {lab_on:.3f} (mean K share {np.mean([h["packlab_ink_share"] for h in use]):.3f}); C1 (NEAR rule re-typed = TR2 stored, real letters) {J["c1"]}; C2 (E4 = FE3\'s logged s4) {J["c2"]}/{len(H)}')
ctrl = c_pl1 and c_pl2 and c_sp
# ---- the word
pr('\n== WORD ((210): "if the two frame offsets differ by more than 1 layer (the difference interval excludes +-1) ... FE4 = FE3 with that measured offset added to its anchor; otherwise E4 stands")')
if not ctrl: word = 'NOT SHOWN, UNPROVEN (control failed)'
elif ci[0] > 1 or ci[1] < -1: word = f'FRAME OFFSET SHOWN: {DL:+.2f} layers (99 % [{ci[0]:+.2f}, {ci[1]:+.2f}] beyond {"+1" if ci[0] > 1 else "-1"}); measured offset for the judge to pin = {DL:+.2f} (nearest layer {int(np.rint(DL)):+d})'
else: word = 'NO FRAME OFFSET OVER 1 LAYER SHOWN: E4 stands' + (' (and the 99 % interval lies inside [-1, +1]: a difference over 1 layer is excluded)' if -1 <= ci[0] and ci[1] <= 1 else ' (the 99 % interval reaches past +-1 on one side: a difference over 1 layer is not excluded either)')
pr('WORD: ' + word)
# ---- beside (decides nothing)
pr('\n== BESIDE (decides nothing)')
Cr, BCr = side(rc, rp); Ch, BCh = side(hc, hp); pr(f'continuous E4 - E3 (no rounding): real {fmt(Cr, BCr)}, host {fmt(Ch, BCh)}, host - real {Ch - Cr:+.3f} 99 % [{q(BCh - BCr, .5, 99.5)[0]:+.3f}, {q(BCh - BCr, .5, 99.5)[1]:+.3f}]')
for v in ('a', 'b'):
    s_ = hv == v; pv, Bv = side(np.where(s_, hd, np.nan), hp); pr(f'host view {v} only ({s_.sum()} sites): Dh {fmt(pv, Bv)}; minus real {pv - Dr:+.3f} 99 % [{q(Bv - BR, .5, 99.5)[0]:+.3f}, {q(Bv - BR, .5, 99.5)[1]:+.3f}]')
for nm, d in (('real', rd), ('host', hd)):
    d = d[np.isfinite(d)]; pr(f'{nm} per-site rint(E4) - rint(E3): median {np.median(d):+.0f}, 10-90 % {np.percentile(d, 10):+.0f} / {np.percentile(d, 90):+.0f}, |.| >= 3 share {np.mean(np.abs(d) >= 3):.3f}, mean {d.mean():+.3f} (unweighted), n {len(d)}')
os.makedirs(f'{HERE}/out', exist_ok=True); tf = f'{HERE}/out/TABLES2{"_DRY" if DRY else ""}.txt'; open(tf, 'w').write('\n'.join(OUT) + '\n')
json.dump(dict(Dr=Dr, Dh=Dh, Delta=DL, ci99=ci, ci95=ci95, P1=m1, P2=m2, sd=[sdr, sdh], word=word, n_real=int(np.isfinite(rd).sum()), n_host=len(use), drops=drops), open(tf.replace('.txt', '.json'), 'w'), indent=1)
print(f'{tf} {md5f(tf)}')
