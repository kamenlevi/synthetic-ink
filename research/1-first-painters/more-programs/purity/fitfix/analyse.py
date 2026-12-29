"""lab fitfix analysis (PREREG.md ef2c21ff + PREREG_AMENDMENT_1.md): self-checks R1-R4, L1 every feature (old vs same vs same3/own), L2 the re-fitted halo
law + (84)'s gate + positive control, L3 halo-mean rings, the filed versions read through the same masks. Report-only.
Places = the 'place' column (source window's surface component), 2000 redraws (seed 7840), 95 % percentile intervals; letters with NaN on any side
of a line leave that line (their weight is set to 0, as lab halo's wstats).
"""
import hashlib, json, os, sys
import numpy as np
NB, SEED, ZFW = 2000, 7840, 3.6300                          # ZFW: two-sided normal quantile at 1 - .05/144 (amendment 1 (a))
HALO = 'LABS/LAB_HALO_0211/runs'; GROUPS = ('all', 'PHerc0814', 'PHerc0139'); SH = {'all': 'all', 'PHerc0814': '0814', 'PHerc0139': '0139'}
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def draws(keys, nb, seed):
    u, g = np.unique(keys, return_inverse=True); k = len(u); W = np.ones((nb + 1, len(keys))); rng = np.random.default_rng(seed)
    for j in range(nb): W[j + 1] = np.bincount(rng.integers(0, k, k), minlength=k)[g]
    return W
def mv(W, x):
    x0 = np.where(np.isnan(x), 0., x); s = W.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'): m = W @ x0 / s; return m, W @ (x0 * x0) / s - m * m
def ci(v):
    b = v[1:][~np.isnan(v[1:])]
    if len(b) < 100 or np.isnan(v[0]): return dict(pt=float(v[0]), lo=np.nan, hi=np.nan, lo125=np.nan, sd=np.nan, fw_lo=np.nan, fw_hi=np.nan)
    sd = float(b.std()); return dict(pt=float(v[0]), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), lo125=float(np.percentile(b, 1.25)), sd=sd, fw_lo=float(v[0] - ZFW * sd), fw_hi=float(v[0] + ZFW * sd))
def excl0(c): return bool(c['lo'] > 0 or c['hi'] < 0) if not np.isnan(c['lo']) else False
def robust_keep(cols):
    keep = np.ones(len(cols[0]), bool)
    for x in cols:
        med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
        if mad > 0: keep &= np.abs(x - med) <= 6 * mad
    return keep
fmt = lambda c: f'{c["pt"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}]'
SCROLLS4 = ('PHerc0814', 'PHerc0139')
def margin(PR, PO, pl, P, tag):
    """amendment 2 / the test rules: D(band) = REAL - OWN band mean; m = smallest even d with BOTH bands (d, d+2] and (d+2, d+4] containing 0; crossing per redraw"""
    W0 = draws(pl, NB, SEED); Dd = []
    for b in range(7):
        val = ~np.isnan(PR[:, b]) & ~np.isnan(PO[:, b]); W = W0 * val; Dd.append(mv(W, PR[:, b])[0] - mv(W, PO[:, b])[0])
    Dd = np.array(Dd); cs = [ci(Dd[b]) for b in range(7)]; has0 = lambda k: cs[k]['lo'] <= 0 <= cs[k]['hi']
    m85 = next((2 * k for k in range(6) if has0(k) and has0(k + 1)), None); stops = next((2 * k for k in range(6) if cs[k]['lo'] <= 0 and cs[k + 1]['lo'] <= 0), None)
    cross = lambda col: next((2 * k for k in range(6) if col[k] <= 0 and col[k + 1] <= 0), 12)
    mb = np.array([cross(Dd[:, j]) for j in range(Dd.shape[1])]); b = mb[1:]; cens = float(np.mean(b == 12)); lo, hi = np.percentile(b, [2.5, 97.5]); hi_s = '>= 12' if cens > .025 else f'{hi:.0f}'
    o = dict(n=int(len(PR)), bands=cs, m85=m85 if m85 is not None else '>= 12', stops_exceeding=stops if stops is not None else '>= 12', crossing=int(mb[0]), crossing_lo=float(lo), crossing_hi=hi_s, censored_share=cens)
    P(f'    {tag}: n {len(PR)}  D by 2-px band (0-2 ... 12-14): ' + ' '.join(f'{x["pt"]:+.3f}[{x["lo"]:+.2f},{x["hi"]:+.2f}]' for x in cs))
    P(f'      m ((85) rule) = {o["m85"]} px | stops exceeding (both lower ends <= 0) at {o["stops_exceeding"]} px | crossing {o["crossing"]} px [{lo:.0f}, {hi_s}] (censored {cens:.1%})')
    return o
def line(T, B, ok): d = np.nanmean(T[ok], 0) - np.nanmean(B[ok], 0); s = np.nanvar(T[ok], 0) - np.nanvar(B[ok], 0); return d, np.sign(s) * np.sqrt(np.abs(s))   # fit_paintv's line()
def main():
    pre = sys.argv[1]; files = sys.argv[2:]; out = []; P = lambda *x: (print(*x, flush=True), out.append(' '.join(map(str, x))))
    J = dict(code=md5f(os.path.abspath(__file__)), dumps={f: md5f(f) for f in files}, boot=NB, seed=SEED, checks={}, L1={}, L2={}, L3={}, L4={}, laws={}, filed_read={}, S1={})
    words = []; POOL = {}
    for f in files:
        Z = dict(np.load(f, allow_pickle=False)); c = str(Z['cell']); names = [str(x) for x in Z['names']]; sc = Z['scroll'].astype(str); place = Z['place'].astype(str); fit = Z['fit']; n = len(Z['item'])
        P(f'\n######## cell {c}: {n} letters (fit_paintv\'s), {len(np.unique(place))} places, scrolls {dict(zip(*np.unique(sc, return_counts=True)))}; dump {md5f(f)}')
        # ---------------- self-checks R1-R4 ----------------
        ck = J['checks'][c] = {}; ix = {m: Z[f'{m}|ix'] for m in ('old', 'same', 'same3')}
        r1 = all(np.array_equal(Z[f'old|{s}'][:, 6], Z[f'same|{s}'][:, 6]) and np.array_equal(Z[f'old|{s}'][ix['same3'], 6], Z[f'same3|{s}'][:, 6]) for s in ('REAL', 'BLANK', 'TODAY'))
        ck['R1 layers identical under every mask'] = r1
        H = np.load(f'{HALO}/halo_{c}.npz', allow_pickle=False); ck['R2 letters = lab halo halo npz items (same order)'] = bool(np.array_equal(H['item'], Z['item']))
        po = H['pos_moved'][:, 0]; ck['R3 own-window spots = lab halo pos_moved[:, 0]'] = bool(np.array_equal(po, Z['oyx']))
        tl = f'{HALO}/todayL_{c}.npz'
        if os.path.exists(tl):
            T_ = np.load(tl, allow_pickle=False); same_order = np.array_equal(T_['item'], Z['item'])
            ck['R4 same-mask REAL/BLANK/TODAY = lab halo TODAY-MM (al & bl)'] = bool(same_order and all(np.allclose(Z[f'same|{s}'], T_[k], atol=1e-9, equal_nan=True) for s, k in (('REAL', 'REAL_m'), ('BLANK', 'BLANK_m'), ('TODAY', 'TODAY_m'))))
            ck['R4b old-mask TODAY = lab halo TODAY_bl'] = bool(same_order and np.allclose(Z['old|TODAY'], T_['TODAY_bl'], atol=1e-9, equal_nan=True)); ck['R4 file'] = f'{tl} {md5f(tl)}'
            if same_order and not ck['R4 same-mask REAL/BLANK/TODAY = lab halo TODAY-MM (al & bl)']:          # amendment 2A: TODAY-MM's numbers are used for the halo features, the difference printed
                for s_, k_ in (('REAL', 'REAL_m'), ('BLANK', 'BLANK_m'), ('TODAY', 'TODAY_m')): P(f'  R4 DIFFERENCE {s_}: max |mine - TODAY-MM| over halo 2-8 / 8-14 = {np.nanmax(np.abs(Z[f"same|{s_}"][:, 4:6] - T_[k_][:, 4:6])):.3g}; TODAY-MM used'); Z[f'same|{s_}'] = Z[f'same|{s_}'].copy(); Z[f'same|{s_}'][:, 4:6] = T_[k_][:, 4:6]
            ck['halo 2-8 / 8-14 under al & bl'] = 'cited from lab halo TODAY-MM ' + os.path.basename(tl) + ' ' + md5f(tl) + (' (equal to mine, R4)' if ck['R4 same-mask REAL/BLANK/TODAY = lab halo TODAY-MM (al & bl)'] else ' (NOT equal to mine: TODAY-MM used, difference printed)')
        ck['own-window spot'] = f'{len(ix["same3"])} of {n} letters (none: {n - len(ix["same3"])})'
        for k, v in ck.items(): P(f'  CHECK {k}: {v if isinstance(v, str) else ("PASS" if v else "FAIL")}')
        nr = {m: np.median(Z[f'{m}|n_ring'], 0).astype(int).tolist() for m in ('old', 'same', 'same3')}
        P(f'  REAL ring pixels, median (2-4, 4-8, 8-14, 16-34 px): old/al {nr["old"]}, same/al&bl {nr["same"]}, same3/al&bl&om {nr["same3"]}')
        # ---------------- laws ----------------
        laws = json.loads(str(Z['laws'])); filed = json.loads(str(Z['filed'])); J['laws'][c] = dict(filed=filed, fitted=laws)
        P('  LAWS (halo_s, halo_far, layers_a | grain_m | grain_s); FILED = LAW_c.json; the re-fits are candidates, unnumbered')
        sh = lambda L: f'halo_s {L["halo_s"]:.3f} halo_far {L["halo_far"]:.3f} layers_a {L["layers_a"]:.3f} | grain_m {np.round(L["grain_m"], 3).tolist()} | grain_s {np.round(L["grain_s"], 3).tolist()}'
        P(f'    FILED                 {sh(filed)}')
        for k, v in laws.items(): P(f'    {k:22s}{"too few letters (" + str(v["letters"]) + ")" if v["law"] is None else sh(v["law"]) + " (" + str(v["letters"]) + " letters)"}')
        # ---------------- L1 every feature ----------------
        J['L1'][c] = {}; J['S1'][c] = {}
        for gr in GROUPS:
            Wc = {}; Sd = {}
            for m in ('old', 'same', 'same3'):
                sel = np.ones(len(ix[m]), bool) if gr == 'all' else sc[ix[m]] == gr
                Sd[m] = {s: Z[f'{m}|{s}'][sel] for s in (('REAL', 'BLANK', 'TODAY', 'OWN') if m == 'same3' else ('REAL', 'BLANK', 'TODAY'))}; Wc[m] = draws(place[ix[m]][sel], NB, SEED) if sel.sum() >= 10 else None
            P(f'  --- L1 {c} {SH[gr]}: gap REAL - TODAY (mean | var between letters), 95 % [places redrawn]; same3 = own-window form (R-OWN)-(T-HOST); word old -> same')
            for fi, nm in enumerate(names):
                rowo = {}
                for m in ('old', 'same', 'same3'):
                    if Wc[m] is None: rowo[m] = None; continue
                    S = Sd[m]; cols = [S['REAL'][:, fi], S['TODAY'][:, fi]] + ([S['OWN'][:, fi], S['BLANK'][:, fi]] if m == 'same3' else [])
                    val = np.all([~np.isnan(x) for x in cols], 0); W = Wc[m] * val; st = [mv(W, x) for x in cols]
                    if m == 'same3': mg, vg = st[0][0] - st[2][0] - st[1][0] + st[3][0], (st[0][1] - st[2][1]) - (st[1][1] - st[3][1])
                    else: mg, vg = st[0][0] - st[1][0], st[0][1] - st[1][1]
                    rowo[m] = dict(n=int(val.sum()), mean=ci(mg), var=ci(vg))
                    if val.sum() >= 10:                                                                   # S1 (amendment 1): without letters extreme on any side
                        kp = robust_keep([x[val] for x in cols]); vv = val.copy(); vv[np.flatnonzero(val)[~kp]] = False; st2 = [mv(Wc[m] * vv, x) for x in cols]
                        vg2 = (st2[0][1] - st2[2][1]) - (st2[1][1] - st2[3][1]) if m == 'same3' else st2[0][1] - st2[1][1]; J['S1'][c][f'{SH[gr]}|{m}|{nm}|var'] = dict(removed=int((~kp).sum()), var=ci(vg2))
                for st_ in ('mean', 'var'):
                    o, s_, s3 = (rowo[m][st_] if rowo[m] else None for m in ('old', 'same', 'same3'))
                    if o is None or s_ is None: continue
                    wd = ('SURVIVES' + ('' if np.sign(o['pt']) == np.sign(s_['pt']) else ' (sign flips)')) if excl0(s_) and excl0(o) else 'MASK ARTEFACT' if excl0(o) and not excl0(s_) else 'NOT THERE' if not excl0(s_) else 'ONLY UNDER SAME MASK'
                    fw = '(family-wise too)' if (s_['fw_lo'] > 0 or s_['fw_hi'] < 0) else ''; w3 = (('SHOWN AGAINST OWN WINDOW' + ('' if np.sign(s3['pt']) == np.sign(s_['pt']) else ' (opposite sign to same)')) if excl0(s3) else 'NOT SHOWN AGAINST OWN WINDOW') if s3 else 'n/a'   # post-run label (17 Dec 13:5x): direction shown, no bar changed
                    J['L1'][c][f'{SH[gr]}|{nm}|{st_}'] = dict(old=o, same=s_, same3=s3, n=dict(old=rowo['old']['n'], same=rowo['same']['n'], same3=rowo['same3']['n'] if rowo['same3'] else 0), word=wd, family_wise=bool(fw), word_own=w3)
                    words.append((c, SH[gr], nm, st_, wd, bool(fw), w3))
                    P(f'    {nm:16s} {st_:4s} old {fmt(o)}  same {fmt(s_)}  same3 {fmt(s3) if s3 else "n/a":26s}  -> {wd} {fw} | {w3}')
            # filed versions read through each mask (report-only): fit_paintv's table form on all letters of the group
            J['filed_read'].setdefault(c, {})[SH[gr]] = {}
            for m in ('old', 'same', 'same3'):
                sel = np.ones(len(ix[m]), bool) if gr == 'all' else sc[ix[m]] == gr
                if sel.sum() < 10: continue
                B = Z[f'{m}|BLANK'][sel]; rows = {k: Z[f'{m}|{k}'][sel] for k in ('REAL', 'TODAY', 'P1f', 'P3f', 'P4f', 'PC')}; ok = np.ones(sel.sum(), bool); J['filed_read'][c][SH[gr]][m] = {}
                if m == 'same3': rows['OWN'] = Z[f'{m}|OWN'][sel]
                P(f'    filed versions through mask {m} ({sel.sum()} letters), effect against bare host, mean (spread):  ' + ' | '.join(f'{nm_[:9]}' for nm_ in names))
                for k, t in rows.items():
                    d, s = line(t, B, ok); J['filed_read'][c][SH[gr]][m][k] = dict(mean=d.tolist(), spread=s.tolist()); P(f'      {k:6s}' + ''.join(f'{x:+8.3f}({y:+.2f})' for x, y in zip(d, s)))
        # ---------------- L2 gate (84) + positive control ----------------
        J['L2'][c] = {}
        for gr in GROUPS:
            for m, ref in (('same', 'BLANK'), ('same3', 'OWN')):
                for part in ('all', 'FIT'):
                    sel = (np.ones(len(ix[m]), bool) if gr == 'all' else sc[ix[m]] == gr) & (fit[ix[m]] if part == 'FIT' else True)
                    if sel.sum() < 10: continue
                    W0 = draws(place[ix[m]][sel], NB, SEED); R, T, Hh, Rf, PC = (Z[f'{m}|{s}'][sel, 4] for s in ('REAL', 'TODAY', 'BLANK', ref, 'PC')); res = {}
                    for nm_, X in (('real', R), ('pc', PC)):
                        val = ~np.isnan(X) & ~np.isnan(T) & ~np.isnan(Hh) & ~np.isnan(Rf); W = W0 * val; vx, vt, vh, vr = (mv(W, x)[1] for x in (X, T, Hh, Rf))
                        G = np.maximum(vx - vr, 0) - np.maximum(vt - vh, 0); cg = ci(G); gb = G[1:][~np.isnan(G[1:])]; res[nm_] = dict(n=int(val.sum()), G=cg, le0=float((gb <= 0).mean()), eq0=float((gb == 0).mean()), h=dict(pt=float(np.sqrt(max(cg['pt'], 0))), lo=float(np.sqrt(max(cg['lo'], 0))) if not np.isnan(cg['lo']) else np.nan, hi=float(np.sqrt(max(cg['hi'], 0))) if not np.isnan(cg['hi']) else np.nan))
                        if nm_ == 'real' and val.sum() >= 10:                                        # S1
                            kp = robust_keep([x[val] for x in (X, T, Hh, Rf)]); vv = val.copy(); vv[np.flatnonzero(val)[~kp]] = False; W2 = W0 * vv; vx2, vt2, vh2, vr2 = (mv(W2, x)[1] for x in (X, T, Hh, Rf))
                            res['real_S1'] = dict(removed=int((~kp).sum()), G=ci(np.maximum(vx2 - vr2, 0) - np.maximum(vt2 - vh2, 0)))
                    J['L2'][c][f'{SH[gr]}|{m}|{part}'] = res
        P(f'  --- L2 {c}: gate quantity G = max(var REAL - var REF, 0) - max(var TODAY - var HOST, 0), halo 2-8; h = sqrt(max(G, 0)); PC = REAL + known halo (.31)')
        for k, v in J['L2'][c].items():
            r, p = v['real'], v['pc']; s1 = v.get('real_S1')
            P(f'    {k:18s} n {r["n"]:3d}  G {fmt(r["G"])} (97.5 % lower {r["G"]["lo125"]:+.3f})  h {r["h"]["pt"]:.3f} [{r["h"]["lo"]:.3f}, {r["h"]["hi"]:.3f}] | draws G<=0 {r["le0"]:.1%} (=0 {r["eq0"]:.1%}) | PC G {fmt(p["G"])}' + (f' | S1 (-{s1["removed"]}) G {fmt(s1["G"])}' if s1 else ''))
        # ---------------- L3 halo-mean rings ----------------
        J['L3'][c] = {}; P(f'  --- L3 {c}: ring means (ring mean - 16-34 px ring mean) at 2-4 / 4-8 / 8-14 px; lines REAL - TODAY and (REAL - OWN) - (TODAY - HOST)')
        for gr in GROUPS:
            for m in ('same', 'same3', 'old'):
                sel = np.ones(len(ix[m]), bool) if gr == 'all' else sc[ix[m]] == gr
                if sel.sum() < 10: continue
                W0 = draws(place[ix[m]][sel], NB, SEED); sides = ('REAL', 'TODAY', 'BLANK') + (('OWN',) if m == 'same3' else ()); Pr = {s: Z[f'{m}|prof_{s}'][sel] for s in sides}; o = {}
                for ri, rn in enumerate(('2-4', '4-8', '8-14')):
                    cols = [Pr[s][:, ri] for s in sides]; val = np.all([~np.isnan(x) for x in cols], 0); W = W0 * val; mm = {s: mv(W, Pr[s][:, ri])[0] for s in sides}
                    o[rn] = dict(n=int(val.sum()), **{f'mean_{s}': ci(mm[s]) for s in sides}, R_minus_T=ci(mm['REAL'] - mm['TODAY']), R_minus_H=ci(mm['REAL'] - mm['BLANK']))
                    if m == 'same3': o[rn]['own_form'] = ci((mm['REAL'] - mm['OWN']) - (mm['TODAY'] - mm['BLANK'])); o[rn]['R_minus_OWN'] = ci(mm['REAL'] - mm['OWN'])   # R_minus_OWN: report-only lead (the lead item 4), added post-run
                J['L3'][c][f'{SH[gr]}|{m}'] = o
                for rn, v in o.items():
                    P(f'    {SH[gr]:4s} {m:5s} {rn:4s} n {v["n"]:3d}  REAL {v["mean_REAL"]["pt"]:+.3f} TODAY {v["mean_TODAY"]["pt"]:+.3f} HOST {v["mean_BLANK"]["pt"]:+.3f}' + (f' OWN {v["mean_OWN"]["pt"]:+.3f}' if 'mean_OWN' in v else '') + f' | R-T {fmt(v["R_minus_T"])}' + (f' | (R-OWN)-(T-HOST) {fmt(v["own_form"])}' if 'own_form' in v else '') + f' || lead (report-only) R-HOST {fmt(v["R_minus_H"])}' + (f' R-OWN {fmt(v["R_minus_OWN"])}' if 'R_minus_OWN' in v else ''))
        # ---------------- L4 ink margin m (amendment 2, the test rules) ----------------
        P(f'  --- L4 {c}: ink margin m: D = REAL - OWN (bare spot in the same window) 2-px band means, each minus its 16-34 px ring, through al & bl & om; 95 % places redrawn')
        for gr in SCROLLS4:
            sel = sc[ix['same3']] == gr
            if sel.sum() < 10: P(f'    {c} {SH[gr]}: {int(sel.sum())} letters, too few'); J['L4'][f'{c} {SH[gr]}'] = dict(n=int(sel.sum()), m85='too few'); continue
            PR, PO, pl = Z['same3|prof7_REAL'][sel], Z['same3|prof7_OWN'][sel], place[ix['same3']][sel]; POOL.setdefault(gr, []).append((PR, PO, np.char.add(f'{c}:', pl)))
            o = J['L4'][f'{c} {SH[gr]}'] = margin(PR, PO, pl, P, f'{c} {SH[gr]}'); sel2 = sc[ix['same']] == gr; W0 = draws(place[ix['same']][sel2], NB, SEED)
            for nm_, a_, b_ in (('REAL-HOST', 'REAL', 'BLANK'), ('TODAY-HOST', 'TODAY', 'BLANK')):
                A_, B_ = Z[f'same|prof7_{a_}'][sel2], Z[f'same|prof7_{b_}'][sel2]; cc = []
                for b in range(7): val = ~np.isnan(A_[:, b]) & ~np.isnan(B_[:, b]); W = W0 * val; cc.append(ci(mv(W, A_[:, b])[0] - mv(W, B_[:, b])[0]))
                o[nm_] = cc; P(f'      {nm_:10s} (al & bl, report-only): ' + ' '.join(f'{x["pt"]:+.3f}[{x["lo"]:+.2f},{x["hi"]:+.2f}]' for x in cc))
    P('\n######## L4 pooled over cells per scroll (REPORT-ONLY: mixes training halves; a painter of one half uses its own half\'s m)')
    for gr, lst in POOL.items():
        J['L4'][f'pooled {SH[gr]}'] = margin(np.concatenate([x[0] for x in lst]), np.concatenate([x[1] for x in lst]), np.concatenate([x[2] for x in lst]), P, f'pooled {SH[gr]}')
    # ---------------- words ----------------
    P('\n######## WORDS')
    gate = {}
    for c in ('1A', '1B'):
        if c not in J['L2']: continue
        s, s3 = J['L2'][c].get('0814|same|all'), J['L2'][c].get('0814|same3|all'); gate[c] = dict(same=s['real']['G']['lo'] > 0 if s else False, same3=s3['real']['G']['lo'] > 0 if s3 else False, pc_same=s['pc']['G']['lo'] > 0 if s else False, pc_same3=s3['pc']['G']['lo'] > 0 if s3 else False)
    ent = [c for c in gate if gate[c]['same']]; ent3 = [c for c in ent if gate[c]['same3']]
    gw = 'NOTHING TO PAINT' if not ent else 'ENTERS UNDER (84)' if ent3 else "ENTERS UNDER (84)'s LITERAL TEST, NOT SHOWN AGAINST ITS OWN WINDOW"
    unf = [f'{c}/{m}' for c in gate for m in ('same', 'same3') if not gate[c][f'pc_{m}']]
    J['gate'] = dict(per_cell=gate, word=gw, pc_failed=unf); P(f'  (84) GATE on 0814 (1A or 1B): {gw}; per cell {gate}; positive control failed in: {unf or "none"}' + (' -> a NOTHING TO PAINT there is UNINFORMATIVE AT THE FILED SIZE' if unf else ''))
    lead = {}
    for c in ('1A', '1B'):
        if c not in J['L3']: continue
        a_, b_ = J['L3'][c].get('0814|same', {}).get('2-4'), J['L3'][c].get('0814|same3', {}).get('2-4')
        lead[c] = bool(a_ and b_ and a_['R_minus_T']['lo'] > 0 and b_['own_form']['lo'] > 0)
    lw = 'SHOWN' if any(lead.values()) else 'NOT SHOWN'; J['lead'] = dict(per_cell=lead, word=lw); P(f'  INK BEYOND THE LABEL on 0814 (2-4 px, both lines): {lw} {lead}')
    P('  INK MARGIN m ((85) rule; crossing [95 %]): ' + '; '.join(f'{k} m={v["m85"]}' + (f' (crossing {v["crossing"]} [{v["crossing_lo"]:.0f}, {v["crossing_hi"]}], n {v["n"]})' if 'crossing' in v else '') for k, v in J['L4'].items()))
    from collections import Counter
    cnt = Counter((w[4]) for w in words); J['word_counts'] = dict(cnt); P(f'  L1 words ({len(words)}): {dict(cnt)}; family-wise SURVIVES: {sum(1 for w in words if w[4].startswith("SURVIVES") and w[5])}')
    for w in words:
        if w[4] != 'NOT THERE': P(f'    {w[0]} {w[1]:4s} {w[2]:16s} {w[3]:4s} {w[4]}{" (family-wise)" if w[5] else ""} | {w[6]}')
    json.dump(J, open(pre + '.json', 'w'), indent=1, default=float); open(pre + '.txt', 'w').write('\n'.join(out) + '\n'); print(f'wrote {pre}.json {md5f(pre + ".json")} and {pre}.txt {md5f(pre + ".txt")}')
if __name__ == '__main__': main()
