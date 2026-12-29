"""lab readereye6 IS0A reading (the judge (231)(4) ee4a0399, as amended by the judge's test rules on is0a_QUESTION_EXT 7a71f879). One reading: refuses if logs/is0a_lines.txt exists.
Inputs: out/RF__T3__RP__* (8 T3 RP readers, READEREYE5's pass, readereye2.py b8ea91a5: pre-seen) and out/IS0A__A3__R__0A__s1..3 (is0a_readereye2.py, same 280 hosts, same RF versions: fresh);
logs/PF0_RF.json (code b8ea91a5) for the context covariate ((231)(4)(2): (226)'s fallback 'ctxb', the RING 8-20 px label-ink share WITHOUT the own-label exclusion).
The 0A host set under the same host rule IS the RF host set (is0a_overlap.py: all 533 TR2 (i) letters are route B 0A letters, same sites), so the two reader sets read the SAME hosts.
MODE 'a' (pooled, one host set): host value = mean of the two per-set reader means (T3 RP 8, A3 R-0A 3), on the IS hosts finite in both sets (rok & NEAR 2); unstratified place bootstrap
  (d1_lines.draws: 4000, seed 196, 95 %); bar = .25 x |pooled OWN - BARE point|; (225)'s words: INVISIBLE iff the placebo N2 - BARE 95 % interval lies within +-bar, VISIBLE iff it excludes 0
  with |point| >= bar, else UNRESOLVED; ADMISSIBLE iff INVISIBLE and the reference's lower end > 0 and no CONTEXT (top - bottom tertile of ctxb, lower end > 0, blocks).
MODE 'b' (A3 alone): the same on the A3 set alone, its own bar. Beside in either mode, no word: the other mode's line, T3 alone (pre-seen; must reproduce RESULT_READEREYE5_REF), A3 - T3 (paired, the same draws),
  per-reader points. Bridges / plumbing (STOP > 1e-3 or any finite-pattern mismatch): OWNQ vs OWN in both sets; BARE / OWN / N2 finite patterns identical across the A3 readers.
No R' values: the paints were never scored on the A3 readers; R'_IS on T3 stands as printed in RESULT_READEREYE5_REF, beside only.
--pf0: T3 alone from the saved RF scores only (no IS0A file opened); asserts its IS / context lines equal logs/ref_lines.txt's, character for character. Writes logs/is0a_pf0_lines.txt.
IS0A_DRY=<dir>: made-up IS0A files in <dir>/out (RF linked); the reading goes to <dir>/is0a_lines.txt."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L, d1_lines as D1
np = L.np; HERE = os.path.dirname(os.path.abspath(__file__)); OUTF = os.path.join(HERE, 'logs', 'is0a_lines.txt'); PF0F = os.path.join(HERE, 'logs', 'PF0_RF.json'); PF0F_MD5 = '2cfd7611c957db313f804e5df160209e'
MODE = 'a'          # set from the judge's test rules before the reading (a = pooled one host set; b = A3 alone)
RF_CODE, IS0A_CODE = 'b8ea91a59db1901b8dfce5506cf6e408', None          # IS0A_CODE: the CHECKED is0a_readereye2.py md5, filled at filing
DRY = os.environ.get('IS0A_DRY')
if DRY: L.OUT = os.path.join(DRY, 'out'); OUTF = os.path.join(DRY, 'is0a_lines.txt')
PFL = '--pf0' in sys.argv
if PFL: OUTF = os.path.join(HERE, 'logs', 'is0a_pf0_lines.txt')
q = D1.q
def pword(lo, hi, pt, bar): return 'INVISIBLE' if -bar <= lo and hi <= bar else 'VISIBLE' if (lo > 0 or hi < 0) and abs(pt) >= bar else 'UNRESOLVED'
def means(xs, place): return D1.draws(xs, np.ones(len(place)), place)[0]
def gdiff(x, top, bot, place, nb=4000, seed=196):
    """ref_lines.gdiff, copied unchanged"""
    P_ = sorted(set(place)); g = np.searchsorted(P_, place); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float)
    f = lambda s: (W @ np.bincount(g, weights=x * s, minlength=len(P_)), W @ np.bincount(g, weights=s.astype(float), minlength=len(P_)))
    (st, ct), (sb, cb) = f(top), f(bot); ok = (ct > 0) & (cb > 0); B = np.where(ok, st / np.where(ok, ct, 1) - sb / np.where(ok, cb, 1), np.nan)
    return float(x[top].mean() - x[bot].mean()), B[ok], float(1 - ok.mean())
def main():
    os.path.exists(OUTF) and L.stop(f'{os.path.basename(OUTF)} exists: no second reading')
    L.R.md5(PF0F) == PF0F_MD5 or L.stop('PF0_RF.json is not 2cfd7611')
    ZT, mT = L.load('RF'); rT = sorted(ZT); len(rT) == 8 or L.stop('not 8 T3 readers'); mT[rT[0]]['code'] == RF_CODE or L.stop('RF of other code')
    if not PFL:
        ZA, mA = L.load('IS0A'); rA = sorted(ZA); rA == ['A3__R__0A__s1', 'A3__R__0A__s2', 'A3__R__0A__s3'] or L.stop(f'A3 readers {rA}')
        DRY or IS0A_CODE and mA[rA[0]]['code'] == IS0A_CODE or L.stop('IS0A of other code / code not filled')
        np.array_equal(ZA[rA[0]]['todo'], ZT[rT[0]]['todo']) or L.stop('hosts differ'); list(ZA[rA[0]]['vers']) == list(ZT[rT[0]]['vers']) or L.stop('versions differ')
    PF = json.load(open(PF0F)); PF['code'] == RF_CODE or L.stop('PF0_RF.json not from RF code')
    _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[ZT[rT[0]]['todo']] = True
    ctx = {k_: np.full(len(place), np.nan) for k_ in ('ctxb', 'ctxc', 'ctx', 'labk')}
    for r_ in PF['rows']:
        for k_ in ctx: ctx[k_][r_['i']] = r_[k_] if r_.get(k_) is not None else np.nan
    gs = lambda Y, r, v: Y[r]['SC'][list(Y[r]['vers']).index(v)]
    def bridge(Y, rd, v1, v2):
        return max(float(np.nanmax(np.abs(gs(Y, r, v1) - gs(Y, r, v2)))) for r in rd), sum(int((np.isfinite(gs(Y, r, v1)) != np.isfinite(gs(Y, r, v2))).sum()) for r in rd)
    sc = lambda Y, rd, v: np.stack([gs(Y, r, v) for r in rd]).mean(0)
    out = []; P = lambda x: (out.append(x), print(x, flush=True))
    sets = {'T3': (ZT, rT)} if PFL else {'T3': (ZT, rT), 'A3': (ZA, rA)}
    br = {f'PLUMBING OWNQ vs OWN ({s})': bridge(Y, rd, 'OWNQ', 'OWN') for s, (Y, rd) in sets.items()}
    if not PFL:
        for v in ('BARE', 'OWN', 'N2'): br[f'{v} finite pattern across A3 readers'] = (0., sum(int((np.isfinite(gs(ZA, r, v)) != np.isfinite(gs(ZA, rA[0], v))).sum()) for r in rA))
    hdr = f"IS0A ((231)(4) ee4a0399; MODE {MODE}{' (pooled, one host set)' if MODE == 'a' else ' (A3 R-0A alone)'}), SCORE; joint place bootstrap 4000, seed 196, 95 %; RF code {RF_CODE}" + ('' if PFL else f"; IS0A code {mA[rA[0]]['code']}") + (' [DRY TEST, made-up A3 input]' if DRY else '') + (' [PF0: T3 alone from saved RF]' if PFL else '')
    P(hdr); P('  bridges / plumbing: ' + '; '.join(f'{k_} largest |d| {v[0]:.3g}, mismatches {v[1]}' for k_, v in br.items()))
    any(v[0] > 1e-3 or v[1] for v in br.values()) and L.stop('bridge / plumbing > 1e-3 or finite pattern differs: no word')
    S = {s: (sc(Y, rd, 'OWN') - sc(Y, rd, 'BARE'), sc(Y, rd, 'N2') - sc(Y, rd, 'BARE')) for s, (Y, rd) in sets.items()}
    if not PFL: S['POOLED'] = ((S['T3'][0] + S['A3'][0]) / 2, (S['T3'][1] + S['A3'][1]) / 2)
    m = kp & np.all([np.isfinite(S[s][j]) for s in S for j in (0, 1)], 0)
    def line(nm, tag):
        ref, pl = S[nm][0][m], S[nm][1][m]; ((rp, RB), (pp, PB)) = means([ref, pl], place[m]); rlo, rhi = q(RB); plo, phi = q(PB); bar = .25 * abs(rp); w = pword(plo, phi, pp, bar)
        P(f'  {tag}: {int(m.sum())} hosts, {len(set(place[m]))} places; REF OWN - BARE {rp:+.4f} [{rlo:+.4f}, {rhi:+.4f}] ({"lower end > 0" if rlo > 0 else "lower end <= 0"}); bar = .25 x |ref| = {bar:.4f}')
        P(f'      PLACEBO N2 - BARE {pp:+.4f} [{plo:+.4f}, {phi:+.4f}] -> {w}' + (f' (placebo interval {max(-plo, phi) / bar:.2f} x the bar at its widest side)' if bar > 0 else '')); return dict(rp=rp, rlo=rlo, w=w, ref=ref)
    prim = None if PFL else 'POOLED' if MODE == 'a' else 'A3'
    if prim:
        r0 = line(prim, f'PRIMARY {prim}' + (' (mean of the T3 RP 8-reader and A3 R-0A 3-reader means per host)' if prim == 'POOLED' else ' (A3 R-0A s1-s3, fresh)'))
        cb = ctx['ctxb'][m]; np.isfinite(cb).all() or L.stop('IS host without ctxb'); e1, e2 = np.quantile(cb, [1 / 3, 2 / 3]); top, bot = cb >= e2, cb < e1; min(top.sum(), bot.sum()) >= 60 and e2 > e1 or L.stop('ctxb degenerate')
        dp, DB, de = gdiff(r0['ref'], top, bot, place[m]); dlo, dhi = q(DB); cx = dlo > 0
        P(f"  CONTEXT ((231)(4)(2): (226)'s fallback ctxb, RING 8-20 px label-ink share, no own-label exclusion) on the {prim} reference: tertile edges {e1:.3f} / {e2:.3f} ({int(bot.sum())} / {int((~top & ~bot).sum())} / {int(top.sum())}); top - bottom {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] -> {'CONTEXT: IS cannot be adopted' if cx else 'no context shown (lower end <= 0)'}")
        adm = r0['w'] == 'INVISIBLE' and r0['rlo'] > 0 and not cx
        P(f"  ADMISSIBLE ((225) 1 / 3): {'YES' if adm else 'NO'} -> " + ("an admissible in-situ reference exists on these hosts; R' re-read needs the paints on the A3 readers (not in this pass): the judge to rule" if adm else "NO ADMISSIBLE REFERENCE: R' STAYS SUSPENDED (not shown unbiased)"))
        P('  beside, no word:')
        line('A3' if MODE == 'a' else 'POOLED', f'  {"A3 R-0A alone (FRESH)" if MODE == "a" else "POOLED (mode a)"}')
    line('T3', ('  ' if prim else '') + 'T3 RP alone [pre-seen, = RESULT_READEREYE5_REF IS]')
    if PFL:
        cb = ctx['ctxb'][m]; e1, e2 = np.quantile(cb, [1 / 3, 2 / 3]); top, bot = cb >= e2, cb < e1; dp, DB, de = gdiff(S['T3'][0][m], top, bot, place[m]); dlo, dhi = q(DB)
        P(f'  T3 context ctxb: tertile edges {e1:.3f} / {e2:.3f}; top - bottom {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}]')
        ref_txt = open(os.path.join(HERE, 'logs', 'ref_lines.txt')).read(); want = [x for x in ref_txt.splitlines() if x.startswith('  IS: ') or x.startswith('      PLACEBO-IS') or 'top - bottom +' in x]
        t3 = S['T3']; ((rp, RB), (pp, PB)) = means([t3[0][m], t3[1][m]], place[m]); rlo, rhi = q(RB); plo, phi = q(PB); bar = .25 * abs(rp); w = pword(plo, phi, pp, bar)
        got = [f'  IS: {int(m.sum())} hosts, {len(set(place[m]))} places; REF OWN - BARE [pre-seen] {rp:+.4f} [{rlo:+.4f}, {rhi:+.4f}] ({"lower end > 0" if rlo > 0 else "lower end <= 0"}); bar = .25 x |ref| = {bar:.4f}',
               f'      PLACEBO-IS N2 - BARE {pp:+.4f} [{plo:+.4f}, {phi:+.4f}] -> SWAP {w}; ADMISSIBLE-IS: NO', f'      top - bottom {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] (draws with an empty group {de:.1%}) -> no context shown (lower end <= 0)']
        eq = got == want; P(f'  PF0 REPRODUCTION of ref_lines.txt (42a4c993) IS + context lines, character for character: {"EXACT" if eq else "DIFFERS"}')
        for a_, b_ in zip(got, want): a_ == b_ or P(f'    got  {a_}\n    want {b_}')
        P(f'  raw (float64): ref {rp!r} [{rlo!r}, {rhi!r}], placebo {pp!r} [{plo!r}, {phi!r}]')
    else:
        dA = (S['A3'][0] - S['T3'][0])[m], (S['A3'][1] - S['T3'][1])[m]; ((ap, AB), (bp, BB)) = means(list(dA), place[m])
        P(f'    A3 - T3 (paired, same draws): reference {ap:+.4f} [{q(AB)[0]:+.4f}, {q(AB)[1]:+.4f}], placebo {bp:+.4f} [{q(BB)[0]:+.4f}, {q(BB)[1]:+.4f}] (a disagreement between the reader sets is reported, not resolved)')
        P('    per reader (mean over the IS hosts): ' + '; '.join(f'{r.split("__")[-1] if s == "T3" else r.split("__", 1)[1]} ref {np.mean((gs(Y, r, "OWN") - gs(Y, r, "BARE"))[m]):+.4f} / placebo {np.mean((gs(Y, r, "N2") - gs(Y, r, "BARE"))[m]):+.4f}' for s, (Y, rd) in sets.items() for r in rd))
    open(OUTF + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(OUTF + '.tmp', OUTF); print('WROTE', OUTF, L.R.md5(OUTF))
if __name__ == '__main__': main()
