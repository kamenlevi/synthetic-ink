"""lab readereye5 rebuilt-reference reading 'RF' (the judge (225) 426e3b39; ADDENDUM_REF_READEREYE4 0af1ca41 as amended by (225)'s four binding changes; ADDENDUM_RF_READEREYE5). One reading: refuses if logs/ref_lines.txt exists.
Inputs: out/RF (BARE, N2, MOVED_f, PLACM_f, OWN, OWNQ; readereye2.py RF arm), out/RE (BARE, OWN, MOVED, PLACM; bridges and the old reference beside), paints FE3 (R3), V3 (D1), V5 (D5), V7 (D7), V9 (D9), V11 (D11),
each with its own pass's BARE; same 8 readers and hosts (asserted); logs/PF0_RF.json (same code md5 as the RF pass; asserted) for the IS context covariate.
Bridges / plumbing (STOP > 1e-3 or any finite-pattern mismatch, before any word): BARE(RF) vs BARE(RE); OWN(RF) vs OWN(RE); OWNQ(RF) (OWN's site through the AtSite hook N2 uses) vs OWN(RF); every paint pass's BARE vs BARE(RE).
SCORE, the 8 readers averaged per host; joint place bootstrap with d1_lines' weights (4000, seed 196, 95 %); a mean = d1_lines.draws with denominator 1 per host.
For each candidate c (IS: ref = OWN - BARE [pre-seen], placebo = N2 - BARE; FP: ref = MOVED_f - PLACM_f, placebo = PLACM_f - BARE), on the hosts where ref and placebo are finite (joint draws):
  bar_c = .25 x |ref_c point|; PLACEBO-c INVISIBLE iff its 95 % interval lies within +-bar_c; VISIBLE iff it excludes 0 with |point| >= bar_c; else UNRESOLVED ((225) 1).
  ADMISSIBLE-c iff INVISIBLE and ref_c's 95 % lower end > 0.
IS context ((225) 2 as redefined by (226) 4bf19d67): IS hosts split by tertile of CTX (PF0_RF.json), edges = the 1/3 and 2/3 quantiles on the IS hosts, bottom = CTX < e1, top = CTX >= e2; top - bottom of the IS reference (host means,
  the same draws); CONTEXT iff its lower end > 0, and then IS cannot be adopted. CTX = 'ctxc' (the RING 8-20 px label-ink share with the letter's own label components excluded) unless degenerate on the IS hosts
  (fewer than 3 groups of >= 60 hosts, or e1 == e2), then the (226) fallback 'ctxb' (the same share without the exclusion), printed as such. Beside, no word: the literal outline count (nonzero vs zero), the share
  without the exclusion, and the covariate's Spearman correlation with the letter's own mean label inside K ('labk').
Choice ((225) 3): IS if ADMISSIBLE-IS and no CONTEXT; else FP if ADMISSIBLE-FP; else NONE (R' stays suspended). Both usable: IS primary, FP beside (no words).
Adopted c: R'_c(X) = sum(X - BARE) / sum(ref_c), joint draws, on hosts finite for X and ref_c (and its placebo). FE3's word is (203)'s (r_lines.word), unchanged: the stop rule's condition (B) restored ((225) 4).
  Beside, no word ((225) 5): FE3, V3, V5, V7, V9, V11 paired on the hosts common to all, and the old (suspended) R' = sum(X - BARE) / sum(MOVED - PLACM) on the same hosts.
A candidate with an UNRESOLVED placebo: R'_c(X) printed beside with the placebo's interval as a bias band (placebo / ref_c point), no words ((225) 3). A VISIBLE placebo: no R'_c values.
Beside, no word: per reader, ref_c and placebo-c points."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, r_lines as RL, d1_lines as D1
np = L.np; HERE = os.path.dirname(os.path.abspath(__file__)); OUTF = os.path.join(HERE, 'logs', 'ref_lines.txt'); PF0F = os.path.join(HERE, 'logs', 'PF0_RF.json')
DRY = os.environ.get('REF_DRY')          # dry test only: a scratch dir holding made-up out/RF files (other tags linked); the reading then goes to <DRY>/ref_lines.txt
if DRY: L.OUT = os.path.join(DRY, 'out'); OUTF = os.path.join(DRY, 'ref_lines.txt')
CTX_PRIM, CTX_FALL, CTX_BESIDE, CTX_MIN = 'ctxc', 'ctxb', 'ctx', 60          # (226): primary = own-label-excluded RING share (PF0_RF (5)(C)); fallback = unexcluded share ((5)(B)); beside: literal outline px ((5)(A)); groups >= 60 hosts
PAINTS = [('R3', 'FE3'), ('D1', 'V3'), ('D5', 'V5'), ('D7', 'V7'), ('D9', 'V9'), ('D11', 'V11')]
q = D1.q
def pword(lo, hi, pt, bar): return 'INVISIBLE' if -bar <= lo and hi <= bar else 'VISIBLE' if (lo > 0 or hi < 0) and abs(pt) >= bar else 'UNRESOLVED'
def means(xs, place):
    """joint host-mean draws (d1_lines.draws, denominator 1 per host) -> [(point, draws)]"""
    return D1.draws(xs, np.ones(len(place)), place)[0]
def gdiff(x, top, bot, place, nb=4000, seed=196):
    """top - bottom host-mean difference with d1_lines' place weights (same W as means on these hosts) -> (point, draws, share of draws with an empty group)"""
    P_ = sorted(set(place)); g = np.searchsorted(P_, place); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float)
    f = lambda s: (W @ np.bincount(g, weights=x * s, minlength=len(P_)), W @ np.bincount(g, weights=s.astype(float), minlength=len(P_)))
    (st, ct), (sb, cb) = f(top), f(bot); ok = (ct > 0) & (cb > 0); B = np.where(ok, st / np.where(ok, ct, 1) - sb / np.where(ok, cb, 1), np.nan)
    return float(x[top].mean() - x[bot].mean()), B[ok], float(1 - ok.mean())
def main():
    os.path.exists(OUTF) and L.stop('RF has already been read: no second reading')
    Z, mz = L.load('RF'); ZR, _ = L.load('RE'); ZP = {t: L.load(t)[0] for t, _ in PAINTS}; rd = sorted(ZR)
    all(sorted(Y) == rd for Y in [Z] + list(ZP.values())) or L.stop('readers differ')
    all(np.array_equal(Y[r]['todo'], ZR[r]['todo']) for Y in [Z] + list(ZP.values()) for r in rd) or L.stop('hosts differ')
    PF = json.load(open(PF0F)); PF['code'] == mz[rd[0]]['code'] or L.stop('PF0_RF.json is not from the code that scored RF')
    VV, VR = list(Z[rd[0]]['vers']), list(ZR[rd[0]]['vers']); _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZR[rd[0]]['todo']] = True
    ctx = {k_: np.full(len(place), np.nan) for k_ in (CTX_PRIM, CTX_FALL, CTX_BESIDE, 'labk')}
    for r_ in PF['rows']:
        for k_ in ctx: ctx[k_][r_['i']] = r_[k_] if r_.get(k_) is not None else np.nan
    gs = lambda Y, r, v: Y[r]['SC'][list(Y[r]['vers']).index(v)]
    def bridge(Y1, v1, Y2, v2):
        mx = max(float(np.nanmax(np.abs(gs(Y1, r, v1) - gs(Y2, r, v2)))) for r in rd); nm = sum(int((np.isfinite(gs(Y1, r, v1)) != np.isfinite(gs(Y2, r, v2))).sum()) for r in rd); return mx, nm
    br = {'BARE(RF) vs BARE(RE)': bridge(Z, 'BARE', ZR, 'BARE'), 'OWN(RF) vs OWN(RE)': bridge(Z, 'OWN', ZR, 'OWN'), 'PLUMBING OWNQ(RF, AtSite hook) vs OWN(RF)': bridge(Z, 'OWNQ', Z, 'OWN')}
    for t, _ in PAINTS: br[f'BARE({t}) vs BARE(RE)'] = bridge(ZP[t], 'BARE', ZR, 'BARE')
    sc = lambda Y, v: np.stack([gs(Y, r, v) for r in rd]).mean(0)
    b = sc(Z, 'BARE'); C = {'IS': (sc(Z, 'OWN') - b, sc(Z, 'N2') - b, 'OWN - BARE [pre-seen]', 'N2 - BARE'), 'FP': (sc(Z, 'MOVED_f') - sc(Z, 'PLACM_f'), sc(Z, 'PLACM_f') - b, 'MOVED_f - PLACM_f', 'PLACM_f - BARE')}
    X = {v: sc(ZP[t], v) - sc(ZP[t], 'BARE') for t, v in PAINTS}; old = sc(ZR, 'MOVED') - sc(ZR, 'PLACM')
    out = []; P = lambda x: (out.append(x), print(x, flush=True))
    P(f"RF ((225) 426e3b39; ADDENDUM_REF 0af1ca41 as amended), SCORE, {len(rd)} readers averaged; joint place bootstrap 4000, seed 196, 95 %; RF code {mz[rd[0]]['code']}" + (' [DRY TEST, made-up input]' if DRY else ''))
    P('  bridges / plumbing: ' + '; '.join(f'{k_} largest |d| {v[0]:.3g}, finite-pattern mismatches {v[1]}' for k_, v in br.items()))
    any(v[0] > 1e-3 or v[1] for v in br.values()) and L.stop('bridge / plumbing > 1e-3 or finite pattern differs: no word')
    res = {}
    for c, (ref, pl, rn, pn) in C.items():
        m = kp & np.isfinite(ref) & np.isfinite(pl); ((rp, RB), (pp, PB)) = means([ref[m], pl[m]], place[m]); rlo, rhi = q(RB); plo, phi = q(PB); bar = .25 * abs(rp); w = pword(plo, phi, pp, bar); adm = w == 'INVISIBLE' and rlo > 0
        res[c] = dict(m=m, ref=ref, pl=pl, rp=rp, plo=plo, phi=phi, pp=pp, w=w, adm=adm)
        P(f'  {c}: {int(m.sum())} hosts, {len(set(place[m]))} places; REF {rn} {rp:+.4f} [{rlo:+.4f}, {rhi:+.4f}] ({"lower end > 0" if rlo > 0 else "lower end <= 0"}); bar = .25 x |ref| = {bar:.4f}')
        P(f'      PLACEBO-{c} {pn} {pp:+.4f} [{plo:+.4f}, {phi:+.4f}] -> SWAP {w}; ADMISSIBLE-{c}: {"YES" if adm else "NO"}')
    m = res['IS']['m']; ref_m = res['IS']['ref'][m]; all(np.isfinite(ctx[k_][m]).all() for k_ in ctx) or L.stop('IS host without a context value')
    def tert(cv): e1_, e2_ = np.quantile(cv, [1 / 3, 2 / 3]); gc = [int((cv < e1_).sum()), int(((cv >= e1_) & (cv < e2_)).sum()), int((cv >= e2_).sum())]; return e1_, e2_, gc, e2_ > e1_ and min(gc) >= CTX_MIN
    tp = tert(ctx[CTX_PRIM][m]); CTX_KEY = CTX_PRIM if tp[3] else CTX_FALL; cb = ctx[CTX_KEY][m]; e1, e2, _, okk = tert(cb); okk or L.stop('context covariate degenerate even on the (226) fallback'); top, bot = cb >= e2, cb < e1
    P(f"  IS CONTEXT covariate ((226) 4bf19d67): own-label-excluded share edges {tp[0]:.3f} / {tp[1]:.3f}, groups {tp[2][0]} / {tp[2][1]} / {tp[2][2]} -> " + ('USED (primary)' if tp[3] else f'DEGENERATE (needs 3 groups >= {CTX_MIN}, distinct edges): (226) FALLBACK, the share WITHOUT the own-label exclusion, is used'))
    dp, DB, de = gdiff(ref_m, top, bot, place[m]); dlo, dhi = q(DB); cx = dlo > 0; res['IS']['ctx'] = cx
    P(f'  IS CONTEXT ((225) 2 / (226)), {CTX_KEY} = label-ink share of the RING band 8-20 px around K at own{" (own label excluded)" if CTX_KEY == CTX_PRIM else " (WITHOUT the own-label exclusion: (226) fallback)"}: tertile edges {e1:.3f} / {e2:.3f}; bottom {int(bot.sum())} hosts mean ref {ref_m[bot].mean():+.4f}, middle {int((~top & ~bot).sum())} {ref_m[~top & ~bot].mean():+.4f}, top {int(top.sum())} {ref_m[top].mean():+.4f}')
    P(f'      top - bottom {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] (draws with an empty group {de:.1%}) -> {"CONTEXT: IS cannot be adopted" if cx else "no context shown (lower end <= 0)"}')
    sp = lambda a, b_: float(__import__('scipy.stats').stats.spearmanr(a, b_)[0]); oth = CTX_FALL if CTX_KEY == CTX_PRIM else CTX_PRIM
    P(f"      beside, no word: Spearman of the covariate used with the letter's own mean label inside K {sp(cb, ctx['labk'][m]):+.2f}; the other share ({oth}) {sp(ctx[oth][m], ctx['labk'][m]):+.2f} with it; used vs other {sp(cb, ctx[oth][m]):+.2f}")
    if CTX_KEY == CTX_PRIM:
        cw = ctx[CTX_FALL][m]; f1, f2 = np.quantile(cw, [1 / 3, 2 / 3]); wp, WB, we = gdiff(ref_m, cw >= f2, cw < f1, place[m]); P(f"      beside, no word: the share WITHOUT the exclusion, top - bottom tertile {wp:+.4f} [{q(WB)[0]:+.4f}, {q(WB)[1]:+.4f}]")
    ca = ctx[CTX_BESIDE][m]; nz = ca > 0; ap, AB, ae = gdiff(ref_m, nz, ~nz, place[m]); alo, ahi = q(AB)
    P(f'      beside, no word: literal other-letter outline within 20 px: nonzero {int(nz.sum())} hosts mean ref {ref_m[nz].mean():+.4f} vs zero {int((~nz).sum())} {ref_m[~nz].mean():+.4f}; nonzero - zero {ap:+.4f} [{alo:+.4f}, {ahi:+.4f}] (empty-group draws {ae:.1%})')
    use = {c: res[c]['adm'] and (c != 'IS' or not res['IS']['ctx']) for c in res}; ad = 'IS' if use['IS'] else 'FP' if use['FP'] else None
    P(f'  CHOICE ((225) 3): IS usable {"YES" if use["IS"] else "NO"}, FP usable {"YES" if use["FP"] else "NO"} -> ' + (f'ADOPTED REFERENCE: {ad}' + (' (FP usable too: beside, no words)' if ad == 'IS' and use['FP'] else '') if ad else "NO REBUILT REFERENCE: R' STAYS SUSPENDED (not shown unbiased)"))
    def rtab(c, words):
        r_ = res[c]; ref = r_['ref']; mc = r_['m']
        if words:
            mf = mc & np.isfinite(X['FE3']); ((a, A),), dsh = D1.draws([X['FE3'][mf]], ref[mf], place[mf]); lo, hi = q(A)
            P(f"  LINE (B) R'_{c}(FE3) = sum(FE3 - BARE) / sum({C[c][2]}) = {a:.3f} [{lo:.3f}, {hi:.3f}] on {int(mf.sum())} hosts (draws den <= 0 {dsh:.1%}) -> {RL.word(lo, hi)} ((203)'s words; stop rule (B) restored on it)")
        mm = mc & np.isfinite(old) & np.all([np.isfinite(X[v]) for _, v in PAINTS], 0); rs, ds = D1.draws([X[v][mm] for _, v in PAINTS], ref[mm], place[mm]); os_, _ = D1.draws([X[v][mm] for _, v in PAINTS], old[mm], place[mm])
        band = f"; bias band: placebo / ref_{c} = [{r_['plo'] / r_['rp']:+.3f}, {r_['phi'] / r_['rp']:+.3f}] (point {r_['pp'] / r_['rp']:+.3f})" if r_['w'] == 'UNRESOLVED' else ''
        P(f"  beside, no word ((225) 5): R'_{c}(X) paired on {int(mm.sum())} common hosts (draws den <= 0 {ds:.1%}){band}: " + '; '.join(f'{v} {a:.3f} [{q(A)[0]:.3f}, {q(A)[1]:.3f}]' for (_, v), (a, A) in zip(PAINTS, rs)))
        P("      old R' (SUSPENDED, MOVED - PLACM) on the same hosts: " + '; '.join(f'{v} {a:.3f}' for (_, v), (a, _) in zip(PAINTS, os_)))
    for c in ('IS', 'FP'):
        if c == ad: rtab(c, True)
        elif use[c]: rtab(c, False)
        elif res[c]['w'] == 'UNRESOLVED': rtab(c, False)
        else: P(f"  {c}: no R'_{c} values (placebo {res[c]['w']}" + (', CONTEXT' if c == 'IS' and res['IS']['ctx'] else '') + (', ref lower end <= 0' if res[c]['w'] == 'INVISIBLE' and not res[c]['adm'] else '') + ')')
    for c, (_, _, rn, pn) in C.items():
        pr = []
        for r_ in rd:
            rr, pp_ = (lambda d: (d['OWN'] - d['BARE'], d['N2'] - d['BARE']) if c == 'IS' else (d['MOVED_f'] - d['PLACM_f'], d['PLACM_f'] - d['BARE']))({v: gs(Z, r_, v) for v in ('BARE', 'OWN', 'N2', 'MOVED_f', 'PLACM_f')}); mm = res[c]['m']
            pr.append(f'{r_.split("__")[-1]} {np.nanmean(rr[mm]):+.3f}/{np.nanmean(pp_[mm]):+.3f}')
        P(f'  beside, per reader {c} ref/placebo (points, no word): ' + '; '.join(pr))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF)
if __name__ == '__main__': main()
