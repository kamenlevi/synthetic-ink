"""lab scale report: strength on the painter lab's scale for 0139 / 0814 (control = V2.json reproduced) and 0211; papyrus statistics. Report-only.
"""
import hashlib, json, sys, time
import numpy as np

V2F = 'LABS/first_painters/data/teach/dials/V2.json'
SC = ('PHerc0139', 'PHerc0814')
NB = 2000


def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()


def redraw(pl, ix, f, rr, n):
    """fit_dials2.redraw(): places redrawn with replacement, 2.5 / 97.5 percentiles"""
    u = np.unique(pl[ix]); g = [ix[pl[ix] == p] for p in u]
    return np.percentile([f(np.concatenate([g[j] for j in rr.integers(len(g), size=len(g))])) for _ in range(n)], [2.5, 97.5], axis=0)


def boot(vals, places, n=NB, seed=0, stat=np.mean):
    """mean (or stat) of per-item values with places redrawn; vals (n,) or (n,k)"""
    vals = np.asarray(vals, float); places = np.asarray(places); u, inv = np.unique(places, return_inverse=True); rr = np.random.default_rng(seed); G = [np.flatnonzero(inv == i) for i in range(len(u))]
    est = stat(vals, axis=0); bs = []
    for _ in range(n): idx = np.concatenate([G[j] for j in rr.integers(len(G), size=len(G))]); bs.append(stat(vals[idx], axis=0))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); return est, lo, hi, np.array(bs)


def f3(e, lo, hi): return f'{e:+.4f} [{lo:+.4f}, {hi:+.4f}]'


def main(pubf, o211f, outp):
    L = []; J = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), report_md5=md5f(__file__), inputs={'PUB': (pubf, md5f(pubf)), 'O211': (o211f, md5f(o211f)), 'V2.json': (V2F, md5f(V2F))})
    say = lambda *a: L.append(' '.join(str(x) for x in a))
    A = dict(np.load(pubf)); V2 = json.load(open(V2F)); sc, pl, half = A['sc'], A['place'], A['half']; d = A['real_s'] - A['bare_s']
    # ---------------- 1. control: V2.json reproduced (same rng, same order)
    say('== 1. CONTROL: the painter lab strength (V2.json 389b632c) reproduced on the same FIT-half letters ==')
    rr = np.random.default_rng(1621); J['control'] = {}; ok = True
    for s in SC:
        ix = np.flatnonzero(sc == s); m = lambda i: float(d[i].mean()); t = m(ix); lo, hi = redraw(pl, ix, m, rr, 400); want = V2['S'][s]['measured']
        same = np.allclose([t, lo, hi], want, atol=5e-4); ok &= same
        J['control'][s] = dict(mine=[t, float(lo), float(hi)], v2=want, letters=int(len(ix)), places=int(len(np.unique(pl[ix]))), same=bool(same), by_class=[float(d[ix][A['cls'][ix] == c].mean()) for c in range(3)], v2_by_class=V2['S'][s]['by_class'])
        say(f'  {s}: mine {f3(t, lo, hi)} | V2.json {f3(*want)} | letters {len(ix)} places {len(np.unique(pl[ix]))} -> {"SAME" if same else "DIFFERENT"}')
    J['control_ok'] = bool(ok); say('  CONTROL', 'PASSES: my code computes the painter lab\'s measure' if ok else 'FAILS: nothing below counts')
    # per half, report-only (own seeds)
    say('  per half (pack 0 = cells 0A/0B, pack 1 = 1A/1B), places redrawn, 2,000 draws, report-only:'); J['per_half'] = {}
    for s in SC:
        for hv in (0, 1):
            ix = np.flatnonzero((sc == s) & (half == hv)); e, lo, hi, _ = boot(d[ix], pl[ix], seed=100 + hv); J['per_half'][f'{s} half{hv}'] = [float(e), float(lo), float(hi), int(len(ix))]; say(f'    {s} half {hv}: {f3(e, lo, hi)} ({len(ix)} letters)')
    # ---------------- 2. 0211
    R = np.load(o211f, allow_pickle=True).item(); J["o211"] = {}   # pickle: our own scale.py output in this folder (trusted), md5 recorded in the JSON
    say('\n== 2. 0211: the same measure on the released known-text pieces (LABELS_B POS >= 4 of 6 readers; report-only, unproven) ==')
    J['renders'] = {}
    for nm, r in R.items():
        stg = np.bincount([h['stage'] for p in r['pieces'] for h in p['hosts']], minlength=4)[1:].tolist(); th = float(np.median([p['thick'] for p in r['pieces']])) if r['pieces'] else np.nan
        J['renders'][nm] = dict(pieces_all=r['pieces_all'], pieces_kept=r['pieces_kept'], excluded_share_of_papyrus=r['excl_share_of_papyrus'], pitch=r['pitch'], host_stages=stg, thick_median=th, hosts_per_piece=float(np.mean([len(p['hosts']) for p in r['pieces']])) if r['pieces'] else 0)
        say(f'  {nm}: pieces {r["pieces_kept"]} of {r["pieces_all"]} (the checker B: flagged + pixel-excluded dropped; {100 * r["excl_share_of_papyrus"]:.1f} % of papyrus excluded), pitch rows / cols {r["pitch"][0]:.3f} / {r["pitch"][1]:.3f} vox per px, hosts per piece {J["renders"][nm]["hosts_per_piece"]:.2f} (stages 1/2/3: {stg}), outline thickness median {th:.1f} px')
    allp = [p for r in R.values() for p in r['pieces']]
    keep = {v: np.mean([p[f'Npx_{v}'] >= 200 for p in allp]) for v in 'SML'}; prim = 'S' if keep['S'] >= .7 else ('M' if keep['M'] >= .7 else 'L')
    say('  share of pieces with N >= 200 px:', {k: round(float(v), 3) for k, v in keep.items()}, '-> primary N variant (rule fixed in PREDICTIONS.md):', prim); J['primary_variant'] = prim; J['N_keep'] = keep
    def rows(names, v, sfx=''):
        out = []
        for nm in names:
            for p in (R[nm]['pieces'] if nm in R else []):
                if f'real_s_{v}' not in p: continue
                b = [h[f'bare_s_{v}{sfx}'] for h in p['hosts'] if f'bare_s_{v}{sfx}' in h and np.isfinite(h[f'bare_s_{v}{sfx}'])]
                rv = p.get(f'real_s_{v}{sfx}', np.nan)
                if not b or not np.isfinite(rv): continue
                out.append((nm, f'{nm}|{int(p["cy"]) // 512}|{int(p["cx"]) // 512}', rv, float(np.mean(b)), p))
        return out
    sets = {'PLACE_E': ['PLACE_E'], 'PLACE_F': ['PLACE_F'], 'PLACE_D': ['PLACE_D'], 'PLACE_Dm': ['PLACE_Dm'], 'papyrus 1 (PLACE_E)': ['PLACE_E'], 'papyrus 2 (PLACE_Dm)': ['PLACE_Dm'], 'POOLED (PLACE_E + PLACE_Dm)': ['PLACE_E', 'PLACE_Dm']}
    for v in (prim,) + tuple(x for x in 'SML' if x != prim):
        say(f'  -- N variant {v}{" (PRIMARY)" if v == prim else " (report-only)"}: strength = real - bare, places = 512-px blocks, 2,000 redraws')
        for lab, names in sets.items():
            if lab.startswith('papyrus'): continue
            T = rows(names, v)
            if len(T) < 3: say(f'    {lab}: too few pieces ({len(T)})'); continue
            dd = np.array([t[2] - t[3] for t in T]); pp = [t[1] for t in T]; e, lo, hi, _ = boot(dd, pp, seed=7); eb, lob, hib, _ = boot([t[3] for t in T], pp, seed=8); er, lor, hir, _ = boot([t[2] for t in T], pp, seed=9)
            J['o211'][f'{v} {lab}'] = dict(strength=[float(e), float(lo), float(hi)], real=[float(er), float(lor), float(hir)], bare=[float(eb), float(lob), float(hib)], pieces=len(T), places=len(set(pp)))
            say(f'    {lab:28s} strength {f3(e, lo, hi)} | real {f3(er, lor, hir)} | bare {f3(eb, lob, hib)} | {len(T)} pieces, {len(set(pp))} places')
        # outline sensitivity
        for sfx, wd in (('_er2', 'eroded 2 px'), ('_er4', 'eroded 4 px'), ('_er8', 'eroded 8 px'), ('_di2', 'dilated 2 px')):
            T = rows(['PLACE_E', 'PLACE_Dm'], v, sfx)
            if len(T) >= 3: dd = np.array([t[2] - t[3] for t in T]); e, lo, hi, _ = boot(dd, [t[1] for t in T], seed=11); J['o211'][f'{v} POOLED{sfx}'] = [float(e), float(lo), float(hi), len(T)]; say(f'    POOLED, outline {wd}: {f3(e, lo, hi)} ({len(T)} pieces)')
        # report-only: all four renders (papyrus partly counted twice: PLACE_E / PLACE_F share ~40 %, PLACE_D / PLACE_Dm ~88 %), so this range is too narrow
        T = rows(['PLACE_E', 'PLACE_F', 'PLACE_D', 'PLACE_Dm'], v)
        if len(T) >= 3: dd = np.array([t[2] - t[3] for t in T]); e, lo, hi, _ = boot(dd, [t[1] for t in T], seed=13); J['o211'][f'{v} ALL FOUR (double counts)'] = [float(e), float(lo), float(hi), len(T)]; say(f'    ALL FOUR renders (letters partly counted twice; range too narrow): {f3(e, lo, hi)} ({len(T)} pieces)')
        # bare by host stage (stage 3 may hold faint ink under K)
        T = rows(['PLACE_E', 'PLACE_Dm'], v)
        for sg in (1, 2, 3):
            b = [h[f'bare_s_{v}'] for t in T for h in t[4]['hosts'] if h.get('stage') == sg and f'bare_s_{v}' in h]
            if b: J['o211'][f'{v} bare stage{sg}'] = [float(np.mean(b)), float(np.std(b)), len(b)]; say(f'    bare hosts, stage {sg}: mean {np.mean(b):+.4f}, sd {np.std(b):.3f}, n {len(b)}')
        if v != prim: continue
        # ---- added after the skeptic review (report-only): every one-mesh-per-papyrus pairing, render heterogeneity, ring and host checks
        PAIRS4 = (('PLACE_E + PLACE_Dm (pre-registered)', ['PLACE_E', 'PLACE_Dm']), ('PLACE_F + PLACE_D', ['PLACE_F', 'PLACE_D']), ('PLACE_E + PLACE_D', ['PLACE_E', 'PLACE_D']), ('PLACE_F + PLACE_Dm', ['PLACE_F', 'PLACE_Dm']))
        for lab, names in PAIRS4:
            T = rows(names, v); dd = np.array([t[2] - t[3] for t in T]); e, lo, hi, _ = boot(dd, [t[1] for t in T], seed=14); J['o211'][f'{v} pairing {lab}'] = [float(e), float(lo), float(hi), len(T)]
            say(f'    one mesh per papyrus, {lab:34s}: {f3(e, lo, hi)} ({len(T)} pieces)')
        es, ses = [], []
        for nm in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D'):
            T = rows([nm], v); dd = np.array([t[2] - t[3] for t in T]); e, lo, hi, bs = boot(dd, [t[1] for t in T], seed=15); es.append(e); ses.append(float(np.std(bs)))
        w = 1 / np.square(ses); ew = float((w * np.array(es)).sum() / w.sum()); Q = float((w * (np.array(es) - ew) ** 2).sum())
        try:
            from scipy.stats import chi2; pQ = float(chi2.sf(Q, len(es) - 1))
        except Exception: pQ = float('nan')
        J['o211'][f'{v} render heterogeneity'] = dict(Q=Q, df=len(es) - 1, p=pQ, weighted_mean=ew); say(f'    do the four renders differ beyond noise? Cochran Q {Q:.2f}, df {len(es) - 1}, p {pQ:.2f} (bootstrap SEs); inverse-variance mean {ew:+.3f}')
        key = lambda t: (t[0], int(t[4]['cy']), int(t[4]['cx']))
        TM = {key(t) for t in rows(['PLACE_E', 'PLACE_Dm'], 'M')}; TL = rows(['PLACE_E', 'PLACE_Dm'], 'L'); extra = [t for t in TL if key(t) not in TM]
        if extra: J['o211']['L-only pieces (ring M drops them)'] = [float(np.mean([t[2] - t[3] for t in extra])), len(extra)]; say(f'    pieces kept by ring L but dropped by ring M (busy reader surroundings): {len(extra)}, mean strength (ring L) {np.mean([t[2] - t[3] for t in extra]):+.3f}')
        T12 = []
        for t in rows(['PLACE_E', 'PLACE_Dm'], v):
            b12 = [h[f'bare_s_{v}'] for h in t[4]['hosts'] if h.get('stage') in (1, 2) and f'bare_s_{v}' in h and np.isfinite(h[f'bare_s_{v}'])]
            if b12: T12.append((t[1], t[2] - np.mean(b12)))
        if len(T12) >= 3: e, lo, hi, _ = boot([x[1] for x in T12], [x[0] for x in T12], seed=16); J['o211'][f'{v} POOLED, stage 1-2 hosts only'] = [float(e), float(lo), float(hi), len(T12)]; say(f'    POOLED with stage 1-2 bare hosts only: {f3(e, lo, hi)} ({len(T12)} pieces)')
    # public outline sensitivity for comparison
    say('  public, same outline sensitivity (FIT half, places redrawn):')
    for s in SC:
        ix = np.flatnonzero(sc == s)
        if 'thick' in A: say(f'    {s}: outline thickness median {np.median(A["thick"][ix]):.1f} px (2 x area / perimeter)')
        for sfx, wd, tk in (('_er2', 'eroded 2 px', None), ('_di2', 'dilated 2 px', None), ('_di4', 'dilated 4 px', 'thick_di4'), ('_di6', 'dilated 6 px', None), ('_w8', 'widened 8 px, new ring', 'thick_w8'), ('_w16', 'widened 16 px, new ring', 'thick_w16'), ('_w24', 'widened 24 px, new ring', 'thick_w24')):
            if f'real_s{sfx}' not in A: continue
            dd = A[f'real_s{sfx}'][ix] - A[f'bare_s{sfx}'][ix]; ok_ = np.isfinite(dd); e, lo, hi, _ = boot(dd[ok_], pl[ix][ok_], seed=12); th = float(np.nanmedian(A[tk][ix])) if tk else None
            J.setdefault('pub_outline', {})[f'{s}{sfx}'] = [float(e), float(lo), float(hi), int(ok_.sum()), th]; say(f'    {s} outline {wd}: {f3(e, lo, hi)} ({int(ok_.sum())} letters)' + (f', thickness median {th:.1f} px' if th else ''))
    # thickness-matched comparison: the public widening whose median thickness is nearest 0211's
    t211 = float(np.median([p['thick'] for nm in ('PLACE_E', 'PLACE_Dm') if nm in R for p in R[nm]['pieces']] or [np.nan])); J['thick_0211'] = t211; say(f'  0211 pooled outline thickness median {t211:.1f} px')
    for s in (SC if 'thick' in A else ()):
        ix = np.flatnonzero(sc == s); cands = [(abs(np.nanmedian(A[tk][ix]) - t211), sfx, tk) for sfx, tk in (('', 'thick'), ('_di4', 'thick_di4'), ('_w8', 'thick_w8'), ('_w16', 'thick_w16'), ('_w24', 'thick_w24')) if tk in A]
        _, sfx, tk = min(cands); J.setdefault('thick_matched', {})[s] = dict(variant=sfx or 'as is', thick=float(np.nanmedian(A[tk][ix])), strength=J['pub_outline'].get(f'{s}{sfx}', J['control'][s]['mine'])[:3]); say(f'  thickness-matched public line for {s}: {sfx or "as is"} (median {np.nanmedian(A[tk][ix]):.1f} px): {f3(*J["thick_matched"][s]["strength"])}')
    # per-letter spread (0211: first host only, so each piece's bare is one spot as in the public letters)
    say('  per-letter (real - bare) quantiles 10 / 25 / 50 / 75 / 90 % (0211: one host per piece, as public):'); J['quantiles'] = {}
    for s in SC: ix = np.flatnonzero(sc == s); qv = np.percentile(d[ix], [10, 25, 50, 75, 90]); J['quantiles'][s] = qv.tolist(); say(f'    {s:10s}', ' '.join(f'{x:+.3f}' for x in qv))
    T = rows(['PLACE_E', 'PLACE_Dm'], prim)
    if T:
        d1 = np.array([t[2] - next(h[f'bare_s_{prim}'] for h in t[4]['hosts'] if f'bare_s_{prim}' in h) for t in T]); qv = np.percentile(d1, [10, 25, 50, 75, 90]); J['quantiles']['PHerc0211 pooled'] = qv.tolist(); say(f'    {"PHerc0211":10s}', ' '.join(f'{x:+.3f}' for x in qv), f'({len(d1)} pieces)')
        for s in SC: ix = np.flatnonzero(sc == s); pr_ = float((d[ix] < np.median(d1)).mean()); J['quantiles'][f'0211 median is percentile of {s}'] = pr_; say(f'    0211\'s median piece sits at the {100 * pr_:.0f}th percentile of {s}\'s letters')
    # ---------------- 3. detectability: strength over the bare spread (per letter)
    say('\n== 3. Per-letter detectability: strength / spread of s on bare papyrus (same K, same rule) ==')
    J['detect'] = {}
    for s in SC:
        ix = np.flatnonzero(sc == s); sdb = float(A['bare_s'][ix].std()); sdr = float(A['real_s'][ix].std()); J['detect'][s] = dict(sd_bare=sdb, sd_real=sdr, ratio=float(d[ix].mean() / sdb)); say(f'  {s}: sd(bare s) {sdb:.4f}, sd(real s) {sdr:.4f}, strength / sd(bare) {d[ix].mean() / sdb:+.3f}')
    T = rows(['PLACE_E', 'PLACE_Dm'], prim)
    if T:
        bb = np.array([np.mean([h[f'bare_s_{prim}'] for h in t[4]['hosts'] if f'bare_s_{prim}' in h]) for t in T]); b1 = np.array([h[f'bare_s_{prim}'] for t in T for h in t[4]['hosts'] if f'bare_s_{prim}' in h])
        rr_ = np.array([t[2] for t in T]); sdb = float(b1.std()); J['detect']['PHerc0211 pooled'] = dict(sd_bare_single_host=sdb, sd_real=float(rr_.std()), ratio=float((rr_ - bb).mean() / sdb)); say(f'  PHerc0211 pooled ({prim}): sd(bare s, one host) {sdb:.4f}, sd(real s) {rr_.std():.4f}, strength / sd(bare) {(rr_ - bb).mean() / sdb:+.3f}')
    # raw grey levels: s x window IQR (scale depends on each scan's 8-bit mapping; the painter lab paints in IQR units, so IQR units stay the scale)
    say('\n== 3b. Strength in RAW grey levels (s x the window IQR; report-only: the 8-bit mapping differs between scans) ==')
    for s_ in SC:
        ix = np.flatnonzero(sc == s_); dr = A['real_s'][ix] * A['st'][ix, 0, 1] - A['bare_s'][ix] * A['st'][ix, 1, 1]; e, lo, hi, _ = boot(dr, pl[ix], seed=41); J.setdefault('raw_grey', {})[s_] = [float(e), float(lo), float(hi), float(np.median(A['st'][ix, 0, 1]))]; say(f'  {s_}: {f3(e, lo, hi)} grey levels (window IQR median {np.median(A["st"][ix, 0, 1]):.0f})')
    T = rows(['PLACE_E', 'PLACE_Dm'], prim)
    if T:
        dr = [t[2] * t[4]['st'][1] - np.mean([h[f'bare_s_{prim}'] * h['st'][1] for h in t[4]['hosts'] if f'bare_s_{prim}' in h]) for t in T]; e, lo, hi, _ = boot(dr, [t[1] for t in T], seed=42)
        J['raw_grey']['PHerc0211 pooled'] = [float(e), float(lo), float(hi), float(np.median([t[4]['st'][1] for t in T]))]; say(f'  PHerc0211 pooled: {f3(e, lo, hi)} grey levels (window IQR median {np.median([t[4]["st"][1] for t in T]):.0f})')
    # detectability with big outlines on public too (noise falls with outline size, so compare like with like)
    for s_ in SC:
        if 'real_s_w24' not in A: break
        ix = np.flatnonzero(sc == s_); dd = A['real_s_w24'][ix] - A['bare_s_w24'][ix]; ok_ = np.isfinite(dd); sdb = float(np.nanstd(A['bare_s_w24'][ix][ok_])); J['detect'][f'{s_} widened 24 px'] = dict(sd_bare=sdb, ratio=float(np.nanmean(dd[ok_]) / sdb), Kpx_median=None); say(f'  {s_} widened 24 px: sd(bare s) {sdb:.4f}, strength / sd(bare) {np.nanmean(dd[ok_]) / sdb:+.3f}')
    # ---------------- 4. depth profile at ink
    say('\n== 4. Depth profile at ink (real - bare, mean over letters; 17 layers = public 6..22 / 0211 3..19), raw X units (|p| = its length); and its match with q ==')
    q = A['q']; prof = {}
    for s in SC: ix = np.flatnonzero(sc == s); prof[s] = (A['real'][ix] - A['bare'][ix]).mean(0)
    T = rows(['PLACE_E', 'PLACE_Dm'], prim)
    if T: prof['PHerc0211'] = np.mean([t[4][f'real_{prim}'] - np.mean([h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h], 0) for t in T], 0)
    qu = q / np.linalg.norm(q); J['q_unit'] = qu.round(4).tolist()
    say('  q (the painter lab unit.npy) as applied, unit-normalised (strength = q_unit . p):', ' '.join(f'{x:+.3f}' for x in qu), '-> all weights >= 0 on layers 0..12: the scale asks "is the outline brighter than its ring, mostly over layers 1..11"')
    for s, p in prof.items():
        parts = [float(qu[a:b] @ p[a:b]) for a, b in ((0, 9), (9, 14), (14, 17))]; J.setdefault('q_split', {})[s] = parts
        say(f'  {s:10s} q_unit . p = {float(qu @ p):+.4f} = layers 0..8 {parts[0]:+.4f} + layers 9..13 {parts[1]:+.4f} + layers 14..16 {parts[2]:+.4f}')
    # same split per item, places redrawn (report-only, descriptive; not pre-registered)
    items = {s: ((A['real'][np.flatnonzero(sc == s)] - A['bare'][np.flatnonzero(sc == s)]), pl[np.flatnonzero(sc == s)]) for s in SC}
    if T: items['PHerc0211'] = (np.array([t[4][f'real_{prim}'] - np.mean([h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h], 0) for t in T]), np.array([t[1] for t in T]))
    for nm in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D'):   # per render: is the split a property of the papyrus or of the render?
        Tn = rows([nm], prim)
        if len(Tn) >= 5: items[f'0211 {nm}'] = (np.array([t[4][f'real_{prim}'] - np.mean([h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h], 0) for t in Tn]), np.array([t[1] for t in Tn]))
    J['q_split_ranges'] = {}
    say('  band shares below: the band edges (0..8 / 9..13) were set AFTER seeing 0211\'s profile (where it changes sign): post hoc, report-only')
    for s, (Dm, P_) in items.items():
        out = []
        for k, (a, b) in enumerate(((0, 9), (9, 14))):
            e, lo, hi, _ = boot(Dm[:, a:b] @ qu[a:b], P_, seed=60 + k); out.append(f'layers {a}..{b - 1} {f3(e, lo, hi)}'); J['q_split_ranges'][f'{s} layers {a}..{b - 1}'] = [float(e), float(lo), float(hi)]
        say(f'  {s:10s} band shares of the strength, places redrawn: ' + ' | '.join(out))
    # render check as a number: re-render minus primary render of the same papyrus (places redrawn in each render on its own).
    # The skeptic review found the two piece sets are mostly DIFFERENT letters (about 10 of 32 primary pieces have a re-render piece
    # within 60 vox), so this compares piece sets as much as renders; the independent redraw is the right range, not a conservative one.
    def per_item(nm, band=None):
        Tn = rows([nm], prim)
        if band is None: return np.array([t[2] - t[3] for t in Tn]), np.array([t[1] for t in Tn])
        a, b = band; D_ = np.array([t[4][f'real_{prim}'] - np.mean([h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h], 0) for t in Tn]); return D_[:, a:b] @ qu[a:b], np.array([t[1] for t in Tn])
    def boot_diff(pairs, seed):
        rr = np.random.default_rng(seed); G = []
        for (va, pa), (vb, pb) in pairs:
            ga = [np.flatnonzero(pa == u) for u in np.unique(pa)]; gb = [np.flatnonzero(pb == u) for u in np.unique(pb)]; G.append((va, ga, vb, gb))
        est = np.mean([vb.mean() - va.mean() for va, _, vb, _ in G]); bs = []
        for _ in range(NB):
            dd = []
            for va, ga, vb, gb in G:
                ia = np.concatenate([ga[j] for j in rr.integers(len(ga), size=len(ga))]); ib = np.concatenate([gb[j] for j in rr.integers(len(gb), size=len(gb))]); dd.append(vb[ib].mean() - va[ia].mean())
            bs.append(np.mean(dd))
        lo, hi = np.percentile(bs, [2.5, 97.5]); return float(est), float(lo), float(hi)
    if all(len(rows([nm], prim)) >= 5 for nm in ('PLACE_E', 'PLACE_F', 'PLACE_Dm', 'PLACE_D')):
        J['render_check'] = {}
        for lab, band in (('strength', None), ('layers 0..8 share', (0, 9)), ('layers 9..13 share', (9, 14))):
            res = {}
            for k, pairs in (('papyrus 1: PLACE_F - PLACE_E', [(per_item('PLACE_E', band), per_item('PLACE_F', band))]), ('papyrus 2: PLACE_D - PLACE_Dm', [(per_item('PLACE_Dm', band), per_item('PLACE_D', band))]), ('both papyri, mean of the two differences', [(per_item('PLACE_E', band), per_item('PLACE_F', band)), (per_item('PLACE_Dm', band), per_item('PLACE_D', band))])):
                res[k] = boot_diff(pairs, seed=70 + len(res)); J['render_check'][f'{lab} | {k}'] = res[k]
            say(f'  render check, re-render minus primary ({lab}): ' + ' | '.join(f'{k} {f3(*v)}' for k, v in res.items()))
    J['depth'] = {}
    for s, p in prof.items():
        u = p / np.linalg.norm(p); J['depth'][s] = dict(profile=p.round(4).tolist(), corr_with_q=float(np.corrcoef(p, q)[0, 1]), peak_layer=int(np.argmax(p)), norm=float(np.linalg.norm(p)))
        say(f'  {s:10s} peak layer {int(np.argmax(p)):2d}, |p| {np.linalg.norm(p):.3f}, corr with q {np.corrcoef(p, q)[0, 1]:+.3f}:', ' '.join(f'{x:+.3f}' for x in p))
    if 'PHerc0211' in prof:
        for s in SC: c = float(np.corrcoef(prof['PHerc0211'], prof[s])[0, 1]); J['depth'][f'corr 0211 vs {s}'] = c; say(f'  shape correlation 0211 vs {s}: {c:+.3f}')
        c = float(np.corrcoef(prof[SC[0]], prof[SC[1]])[0, 1]); J['depth']['corr 0139 vs 0814'] = c; say(f'  shape correlation 0139 vs 0814: {c:+.3f}')
    # ---------------- 4c. robustness of the depth-profile SHAPE (report-only)
    say('\n== 4c. Depth-profile shape, robustness: per render / per half, place-bootstrap 95 % range of the shape correlation, and by bare-host stage ==')
    def prof211(names, stages=(1, 2, 3)):
        out, pls = [], []
        for t in rows(names, prim):
            b = [h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h and h.get('stage') in stages]
            if b: out.append(t[4][f'real_{prim}'] - np.mean(b, 0)); pls.append(t[1])
        return np.array(out), np.array(pls)
    pubP = {s_: (A['real'][sc == s_] - A['bare'][sc == s_], pl[sc == s_]) for s_ in SC}; J['depth_robust'] = {}
    def bcorr(Xa, pa, Xb, pb, n=1000, seed=51):
        r = np.random.default_rng(seed); ua, ia = np.unique(pa, return_inverse=True); ub, ib = np.unique(pb, return_inverse=True); Ga = [np.flatnonzero(ia == i) for i in range(len(ua))]; Gb = [np.flatnonzero(ib == i) for i in range(len(ub))]; v = []
        for _ in range(n):
            a_ = np.concatenate([Ga[j] for j in r.integers(len(Ga), size=len(Ga))]); b_ = np.concatenate([Gb[j] for j in r.integers(len(Gb), size=len(Gb))]); v.append(np.corrcoef(Xa[a_].mean(0), Xb[b_].mean(0))[0, 1])
        return float(np.corrcoef(Xa.mean(0), Xb.mean(0))[0, 1]), *np.percentile(v, [2.5, 97.5])
    X0, P0 = prof211(['PLACE_E', 'PLACE_Dm'])
    if len(X0) >= 3:
        for s_ in SC: c = bcorr(X0, P0, *pubP[s_]); J['depth_robust'][f'pooled 0211 vs {s_}'] = list(map(float, c)); say(f'  pooled 0211 vs {s_}: r {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]')
        c = bcorr(*pubP[SC[0]], *pubP[SC[1]]); J['depth_robust']['0139 vs 0814'] = list(map(float, c)); say(f'  0139 vs 0814: r {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]')
        cq = [float(np.corrcoef(X0.mean(0), q)[0, 1])] + [float(np.corrcoef(pubP[s_][0].mean(0), q)[0, 1]) for s_ in SC]; J['depth_robust']['corr with q (0211, 0139, 0814)'] = cq
    for nm in R:
        Xr, Pr = prof211([nm])
        if len(Xr) >= 3: cc = [float(np.corrcoef(Xr.mean(0), pubP[s_][0].mean(0))[0, 1]) for s_ in SC]; pk = int(np.argmax(Xr.mean(0))); J['depth_robust'][f'render {nm}'] = dict(r0139=cc[0], r0814=cc[1], peak=pk, n=len(Xr)); say(f'  render {nm:8s} ({len(Xr)} pieces): r with 0139 {cc[0]:+.3f}, with 0814 {cc[1]:+.3f}, peak layer {pk}')
    for sg in ((1, 2), (3,)):
        Xr, Pr = prof211(['PLACE_E', 'PLACE_Dm'], sg)
        if len(Xr) >= 3: cc = [float(np.corrcoef(Xr.mean(0), pubP[s_][0].mean(0))[0, 1]) for s_ in SC]; J['depth_robust'][f'hosts stage {sg}'] = dict(r0139=cc[0], r0814=cc[1], n=len(Xr)); say(f'  bare hosts of stage {sg} only ({len(Xr)} pieces): r with 0139 {cc[0]:+.3f}, with 0814 {cc[1]:+.3f}')
    for s_ in SC:
        for hv in (0, 1):
            ix = np.flatnonzero((sc == s_) & (half == hv)); pr_ = (A['real'][ix] - A['bare'][ix]).mean(0); cc = [float(np.corrcoef(pr_, pubP[t_][0].mean(0))[0, 1]) for t_ in SC]; J['depth_robust'][f'{s_} half{hv}'] = dict(r0139=cc[0], r0814=cc[1], peak=int(np.argmax(pr_)), n=len(ix)); say(f'  {s_} half {hv} ({len(ix)} letters): r with 0139 (pooled) {cc[0]:+.3f}, with 0814 (pooled) {cc[1]:+.3f}, peak layer {int(np.argmax(pr_))}')
    # real and bare profiles separately (each against its own ring), pooled 0211 and public
    rp = np.mean([t[4][f'real_{prim}'] for t in rows(['PLACE_E', 'PLACE_Dm'], prim)], 0) if len(X0) else None
    if rp is not None: say('  0211 real only (K - ring):', ' '.join(f'{x:+.3f}' for x in rp)); say('  0211 bare only (K - ring):', ' '.join(f'{x:+.3f}' for x in (rp - X0.mean(0))))
    for s_ in SC: say(f'  {s_} real only:', ' '.join(f'{x:+.3f}' for x in A['real'][sc == s_].mean(0))); say(f'  {s_} bare only:', ' '.join(f'{x:+.3f}' for x in A['bare'][sc == s_].mean(0)))
    # ---------------- 4b. own depth weights, cross-fit (report-only): each part is scored with the unit profile of the OTHER part of the same scroll
    say('\n== 4b. Report-only: strength with each scroll\'s OWN depth weights, cross-fit (public: half 0 <-> half 1; 0211: papyrus 1 <-> papyrus 2). Not the painter lab\'s scale; same idea, ink-adapted weights ==')
    J['own_depth'] = {}
    for s in SC:
        vals, pls = [], []
        for hv in (0, 1):
            a_ = np.flatnonzero((sc == s) & (half == 1 - hv)); b_ = np.flatnonzero((sc == s) & (half == hv)); w = (A['real'][a_] - A['bare'][a_]).mean(0); w = w / np.linalg.norm(w)
            vh = (A['real'][b_] - A['bare'][b_]) @ w; vals += list(vh); pls += list(pl[b_]); eh, loh, hih, _ = boot(vh, pl[b_], seed=33 + hv)
            J['own_depth'][f'{s} half{hv} (weights from half {1 - hv})'] = [float(eh), float(loh), float(hih), len(b_), len(np.unique(pl[b_]))]; say(f'    {s} half {hv}, weights from half {1 - hv} ({len(np.unique(pl[a_]))} places): {f3(eh, loh, hih)} ({len(b_)} letters, {len(np.unique(pl[b_]))} places)')
        e, lo, hi, _ = boot(vals, pls, seed=31); J['own_depth'][s] = [float(e), float(lo), float(hi)]; say(f'  {s} both halves: {f3(e, lo, hi)} (halves share no place)')
    P1 = rows(['PLACE_E'], prim); P2 = rows(['PLACE_Dm'], prim)
    if len(P1) >= 3 and len(P2) >= 3:
        dif = lambda t: t[4][f'real_{prim}'] - np.mean([h[f'bare_{prim}'] for h in t[4]['hosts'] if f'bare_{prim}' in h], 0)
        w1 = np.mean([dif(t) for t in P1], 0); w2 = np.mean([dif(t) for t in P2], 0); w1, w2 = w1 / np.linalg.norm(w1), w2 / np.linalg.norm(w2)
        vals = [dif(t) @ w2 for t in P1] + [dif(t) @ w1 for t in P2]; pls = [t[1] for t in P1] + [t[1] for t in P2]; e, lo, hi, _ = boot(vals, pls, seed=32)
        J['own_depth']['PHerc0211'] = [float(e), float(lo), float(hi)]; J['own_depth']['0211 w1 vs w2 corr'] = float(w1 @ w2); say(f'  PHerc0211 (PLACE_E <-> PLACE_Dm): {f3(e, lo, hi)}; the two papyri\'s own profiles correlate {w1 @ w2:+.3f}')
    # ---------------- 5. papyrus statistics
    say('\n== 5. Papyrus statistics on bare 160-px crops (public: the painter lab\'s bare hosts B, free px; 0211: bare hosts, NEG >= 8 px from any reader px, >= 20 px from POS) ==')
    say('   t = (0211 - 0814) / (0139 - 0814): 0 = like 0814, 1 = like 0139; only where 0139 and 0814 differ (their ranges apart)')
    def pubvals(key, ix): return A['pap_' + key][ix]
    H = [(t[1], h) for t in rows(['PLACE_E', 'PLACE_Dm'], prim) for h in t[4]['hosts'] if 'pap' in h]
    # pitch correction only where the render's pitch is off 1 by > 3 %: resampling by ~1.00 only blurs (linear interpolation), it corrects nothing
    PCOK = {nm: max(abs(R[nm]['pitch'][0] - 1), abs(R[nm]['pitch'][1] - 1)) > .03 for nm in R}; J['pitch_correction_used'] = PCOK
    H = [(pl_, dict(h, pap_pc=h['pap_pc'] if PCOK[pl_.split('|')[0]] else h['pap'])) for pl_, h in H]
    stats = [('raw window median (uint8)', lambda X, ix=None: None), ]
    S = {}
    def add(name, pubf_, h211):
        S[name] = dict(pub={s: pubf_(np.flatnonzero(sc == s)) for s in SC}, o211=h211)
    # window grey (raw uint8): public = host window st[1]; 0211 = host window st
    add('window median, raw grey', lambda ix: A['st'][ix, 1, 0], np.array([h['st'][0] for _, h in H]))
    add('window IQR, raw grey', lambda ix: A['st'][ix, 1, 1], np.array([h['st'][1] for _, h in H]))
    for key, nm in (('m_sd', 'sd of ink-depth projection (IQR units)'), ('m_skew', 'skew of ink-depth projection'), ('aniso', 'log(Ex/Ey) of 1-px gradients')):
        add(nm, lambda ix, k=key: pubvals(k, ix), np.array([h['pap'][key] for _, h in H]))
    bv = lambda ix: np.log(pubvals('band_var', ix)); add_b = [f'log band var {a}-{b} px' for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16))]
    for i, nm in enumerate(add_b): add(nm, lambda ix, i=i: np.log(pubvals('band_var', ix)[:, i]), np.array([np.log(h['pap']['band_var'][i]) for _, h in H]))
    PCANY = any(PCOK.values())   # skeptic review: when no render needs the pitch correction, the 'pitch-corrected' lines only repeat the raw ones; leave them out
    if PCANY:
        for i, nm in enumerate(add_b): add(nm + ' (0211 pitch-corrected)', lambda ix, i=i: np.log(pubvals('band_var', ix)[:, i]), np.array([np.log(h['pap_pc']['band_var'][i]) for _, h in H]))
    # the same texture in RAW grey (IQR units x the window IQR): the direction of 'closer to' can depend on the unit
    iqr_pub = lambda ix: A['st'][ix, 1, 1]; iqr211 = np.array([h['st'][1] for _, h in H])
    add('sd of ink-depth projection (raw grey)', lambda ix: pubvals('m_sd', ix) * iqr_pub(ix), np.array([h['pap']['m_sd'] for _, h in H]) * iqr211)
    for i, nm in enumerate(add_b): add(nm + ' (raw grey)', lambda ix, i=i: np.log(pubvals('band_var', ix)[:, i]) + 2 * np.log(iqr_pub(ix)), np.array([np.log(h['pap']['band_var'][i]) for _, h in H]) + 2 * np.log(iqr211))
    # spectrum SHAPE: fine / coarse energy ratio (scale-free)
    add('log(var 0-1 px / var 4-8 px)', lambda ix: np.log(pubvals('band_var', ix)[:, 0] / pubvals('band_var', ix)[:, 3]), np.array([np.log(h['pap']['band_var'][0] / h['pap']['band_var'][3]) for _, h in H]))
    if PCANY: add('log(var 0-1 px / var 4-8 px) (0211 pitch-corrected)', lambda ix: np.log(pubvals('band_var', ix)[:, 0] / pubvals('band_var', ix)[:, 3]), np.array([np.log(h['pap_pc']['band_var'][0] / h['pap_pc']['band_var'][3]) for _, h in H]))
    add('neighbouring layers move together (mean adj. corr)', lambda ix: pubvals('adj_corr', ix).mean(1), np.array([h['pap']['adj_corr'].mean() for _, h in H]))
    lm = lambda a: np.argmax(a, axis=-1)
    add('brightest papyrus layer (0..16)', lambda ix: lm(pubvals('layer_mean', ix)).astype(float), np.array([float(np.argmax(h['pap']['layer_mean'])) for _, h in H]))
    add('papyrus layer-mean range (max - min, IQR units)', lambda ix: np.ptp(pubvals('layer_mean', ix), axis=1), np.array([np.ptp(h['pap']['layer_mean']) for _, h in H]))
    pl211 = np.array([p for p, _ in H]); J['papyrus'] = {}; votes = []
    for nm, v in S.items():
        o = {}
        for s in SC: ix = np.flatnonzero(sc == s); e, lo, hi, bs = boot(v['pub'][s], pl[ix], n=1000, seed=21); o[s] = (float(e), float(lo), float(hi), bs)
        e, lo, hi, bs = boot(v['o211'], pl211, n=1000, seed=22); o['PHerc0211'] = (float(e), float(lo), float(hi), bs)
        a, b, c = o['PHerc0139'], o['PHerc0814'], o['PHerc0211']; apart = a[1] > b[2] or b[1] > a[2]
        tt = (c[0] - b[0]) / (a[0] - b[0]) if apart else np.nan; tb = (c[3] - b[3]) / (a[3] - b[3]) if apart else None; tci = np.percentile(tb, [2.5, 97.5]) if apart else (np.nan, np.nan)
        J['papyrus'][nm] = {k: list(x[:3]) for k, x in o.items()} | dict(t=None if not apart else [float(tt), float(tci[0]), float(tci[1])])
        if apart: votes.append((nm, tt))
        say(f'  {nm:52s} 0139 {f3(*a[:3])} | 0814 {f3(*b[:3])} | 0211 {f3(*c[:3])} | t ' + (f'{tt:+.2f} [{tci[0]:+.2f}, {tci[1]:+.2f}]' if apart else 'n/a (0139 and 0814 not apart)'))
    if votes:
        tv = np.array([t for _, t in votes]); J['papyrus_summary'] = dict(n=len(tv), median_t=float(np.median(tv)), closer_to_0814=int((np.abs(tv) < np.abs(tv - 1)).sum()), closer_to_0139=int((np.abs(tv) > np.abs(tv - 1)).sum()))
        say(f'  SUMMARY over {len(tv)} discriminating statistics: median t {np.median(tv):+.2f}; closer to 0814 in {J["papyrus_summary"]["closer_to_0814"]}, closer to 0139 in {J["papyrus_summary"]["closer_to_0139"]} (statistics are correlated, so this is not a count of independent votes)')
        unit = lambda nm: 'raw grey' if ('raw grey' in nm) else ('IQR units' if ('IQR units' in nm or nm.startswith('log band var')) else 'unit-free')
        J['papyrus_by_unit'] = {}
        for u in ('IQR units', 'raw grey', 'unit-free'):
            tu = np.array([t for nm, t in votes if unit(nm) == u])
            if len(tu): J['papyrus_by_unit'][u] = dict(n=len(tu), median_t=float(np.median(tu)), closer_to_0814=int((np.abs(tu) < np.abs(tu - 1)).sum()), closer_to_0139=int((np.abs(tu) > np.abs(tu - 1)).sum())); say(f'    {u:10s}: {len(tu)} statistics, median t {np.median(tu):+.2f}, closer to 0814 in {J["papyrus_by_unit"][u]["closer_to_0814"]}, to 0139 in {J["papyrus_by_unit"][u]["closer_to_0139"]}')
        say('    -> the direction of "closer to" depends on the unit: in IQR units (the painter lab\'s normalisation) 0211\'s texture lies beyond 0814; in raw grey it moves toward 0139')
    # depth axis: does 0211's bare papyrus layer profile run the same way as the public one? (as is vs mirrored; per render)
    say('  depth axis check: bare-papyrus layer profile (IQR units, mean over bare crops), correlation with the public profiles, as is | mirrored:')
    pubp = {s: np.nanmean(A['pap_layer_mean'][np.flatnonzero(sc == s)], 0) for s in SC}; pubp['public mean'] = (pubp[SC[0]] + pubp[SC[1]]) / 2; J['depth_axis'] = {}
    say(f'    {SC[0]} vs {SC[1]}: as is {np.corrcoef(pubp[SC[0]], pubp[SC[1]])[0, 1]:+.2f} | mirrored {np.corrcoef(pubp[SC[0]][::-1], pubp[SC[1]])[0, 1]:+.2f}')
    for nm in ('PLACE_E', 'PLACE_Dm', 'PLACE_F', 'PLACE_D'):
        Lm = [h['pap']['layer_mean'] for p in R[nm]['pieces'] for h in p['hosts'] if h.get('pap') is not None and np.all(np.isfinite(h['pap']['layer_mean']))]
        if not Lm: continue
        f_ = np.mean(Lm, 0); o_ = {k: [float(np.corrcoef(f_, v_)[0, 1]), float(np.corrcoef(f_[::-1], v_)[0, 1])] for k, v_ in pubp.items()}; J['depth_axis'][nm] = dict(corr=o_, peak=int(np.argmax(f_)), n=len(Lm))
        say(f'    {nm:9s} (peak layer {int(np.argmax(f_))}, {len(Lm)} crops): ' + ' | '.join(f'vs {k} {v_[0]:+.2f} / {v_[1]:+.2f}' for k, v_ in o_.items()))
    open(outp + '.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(outp + '.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)); print('\n'.join(L))


if __name__ == '__main__': main(*sys.argv[1:4])
