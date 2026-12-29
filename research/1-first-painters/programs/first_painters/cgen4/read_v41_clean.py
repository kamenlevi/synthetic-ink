"""Reads cgen v4.1's checks A-D on the surface-CLEAN items. Written and filed before v4.1's output is opened. The bars are those of read_bars.py (f211055f) = DESIGN.md e53e2e63; none is changed.
Three columns: CLEAN (decides) | FULL (tagged 'split may leak (0500P2)') | LOOK 1 (v4 euler 32, all items, segments as units, as published in read1/BARS.txt).
 - CLEAN: an item counts iff its letter window AND its spot window have < 1 % of their surface within 4 voxels of the training windows of the model that painted it (data/WINCLEAN_1215.json 92163d2e, cgen.model<f>_win),
   and no such training window has >= 1 % of ITS surface on it (reverse direction, data/WINCLEAN_REV_1215.json 9d02ad38; the checker 13:43). The letter
   painted at the new spot is the item's own letter, so its source window is the letter window; one rule covers every column. Every statistic is check.py's own pool() run on the kept rows.
 - Bootstrap units (CLEAN, FULL) = surface components (data/SURFCOMP_240.json f2f2a8d2): of the spot's window for A, of the letter's window for B, C, D, as check.py does with segments. LOOK 1 keeps segments.
 - G = number of units. '*' marks a value that misses its bar. 'n/a': fewer than 2 items, or one unit only (no CI); n/a never meets a bar.
 - Added to read_bars.py's rows, from the filed text: C's band / ring ratios (painted vs real) and C's strength-0 null (tp - blank0); check.py does not pool them. 'Better than the null' is shown met when the CI lies above 0.
 - Report-only: painted minus no-ink at the same spot as a share of real ink's effect (ink_effect.py), in place and at a new spot.
 Limit: the small CNN was trained inside the kernel on halves split by SEGMENT, so its two halves can share papyrus; dropping unclean items here does not undo that.

       read_v41_clean.py --test SCRATCH                  look-1 files only: must reproduce BARS.txt and ink_effect.py; then the filter on made-up columns"""
import sys, os, json, glob, io, contextlib, types, subprocess; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, check, cg4
S = os.path.dirname(os.path.dirname(H)); m5 = cg4.md5f; L1 = f'{S}/data/cgen4/cloud_out_v1/cgen4/check'; assert m5(check.__file__) == '6d46c10a9e9a66f0cc3e6dc8ca1adf4d'
for p, m in (('data/WINCLEAN_1215.json', '92163d2e81c3f9f9e3df39e431e66d5a'), ('data/WINCLEAN_REV_1215.json', '9d02ad388df10291497c501701b3621c'), ('data/SURFCOMP_240.json', 'f2f2a8d2cbccda49b9c718f1946a3a88'), ('code/cgen4/read_bars.py', 'f211055fb140a8cfda907c4f5fde1b62'), ('code/cgen4/DESIGN.md', 'e53e2e6354c647866ecb6f4f84e6f276')): assert m5(f'{S}/{p}') == m, p
for f, m in ((0, '6aa28e358af82af332ab7293f2012da1'), (1, 'c219a0f1c2196b7aa1f3d47b4a342686')): assert m5(f'{L1}/ROWS_{f}.npz') == m
SH = json.load(open(f'{S}/data/WINCLEAN_1215.json'))['cgen']; RV = json.load(open(f'{S}/data/WINCLEAN_REV_1215.json'))['cgen']; COMP = json.load(open(f'{S}/data/SURFCOMP_240.json')); BINS = check.BINS + ('all',); V = {v: i for i, v in enumerate(check.VERS)}; I = {s: i for i, s in enumerate(check.SC)}; MODELS = {'model 0': [0], 'model 1': [1], 'pooled': [0, 1]}
def load(p): z = np.load(p); return {k: z[k] for k in z.files}
def cut(z, keep, unit):
    """rows of one model's file: keep = bool per item, unit = None (segments) or (letter unit, spot unit) arrays; the memorisation sample is re-indexed"""
    n = len(z['st']); o = {k: (v[keep] if k in ('prof', 'sc', 'st', 'seg', 'bseg', 'letter_win', 'spot_win') or k.startswith('cnn_') else v) for k, v in z.items()}
    if unit is not None: o['seg'], o['bseg'] = np.array([str(u) for u in unit[0]])[keep], np.array([str(u) for u in unit[1]])[keep]
    k = keep[z['mem_idx']]; o['mem_idx'] = (np.cumsum(keep) - 1)[z['mem_idx'][k]]; o['mem_gen'], o['mem_real'] = z['mem_gen'][k], z['mem_real'][k]; return o
def read(Z, tmp, nb=1000):
    """Z: {0: rows, 1: rows} -> per model the CHECK dict of check.py's pool() + C texture, C null and the ink effect"""
    R = {}
    for f in Z: np.savez(f'{tmp}_{f}.npz', **Z[f])
    for n, fs in MODELS.items():
        with contextlib.redirect_stdout(io.StringIO()): check.pool(types.SimpleNamespace(rows=[f'{tmp}_{f}.npz' for f in fs], out=f'{tmp}.json', nb=nb))
        C = R[n] = json.load(open(f'{tmp}.json')); cat = lambda k: np.concatenate([Z[f][k] for f in fs]); pr, sc, st, sg, bs = map(cat, ('prof', 'sc', 'st', 'seg', 'bseg'))
        for b in BINS:
            j = np.arange(len(st)) if b == 'all' else np.nonzero(st == b)[0]; B = C['bins'][b]; B['G'] = [len(set(sg[j])), len(set(bs[j]))]
            if len(j) < 2: continue
            p, q, g = pr[j], sc[j], sg[j]; T = B['C_planted_vs_real'] = {}
            for s in check.SC:
                if 'band' in s or s == 'ring_grad': T[s + '_ratio'] = check.boot(g, lambda i: float(np.exp(np.mean(np.log(q[i, V['tp'], I[s]] + 1e-6) - np.log(q[i, V['real'], I[s]] + 1e-6)))), nb)
            T['corr_tp_minus_blank0'] = check.boot(g, lambda i: check.corr(p[i, V['tp']].mean(0), p[i, V['real']].mean(0)) - check.corr(p[i, V['blank0']].mean(0), p[i, V['real']].mean(0)), nb)
            us = np.unique(g); by = [np.flatnonzero(g == u) for u in us]; rng = np.random.default_rng(3)                      # ink_effect.py's own draws
            def e(i): m = lambda a, c: (p[i, V[a]] - p[i, V[c]]).mean(0); r = m('real', 'gen0'); x, y = m('gen', 'gen0') @ r / (r @ r), m('tp', 'blank0') @ r / (r @ r); return x, y, x - y
            bt = np.array([e(np.concatenate([by[k] for k in rng.integers(0, len(us), len(us))])) for _ in range(2 * nb)]); qq = np.percentile(bt, [2.5, 97.5], 0); v = e(np.arange(len(j)))
            B['ink_effect'] = {k: [float(v[i])] + ([float(qq[0, i]), float(qq[1, i])] if len(us) > 1 else [None, None]) for i, k in enumerate(('in place', 'new spot', 'difference'))}
    for f in list(Z): os.remove(f'{tmp}_{f}.npz')
    os.remove(f'{tmp}.json'); return R
has = lambda v: v is not None and v[0] is not None and len(v) == 3 and v[1] is not None and np.isfinite(v).all(); ins = lambda lo, hi: lambda v: has(v) and v[1] >= lo and v[2] <= hi; low = lambda x: lambda v: has(v) and v[1] > x; pt = lambda m: lambda v: v is not None and v[0] is not None and abs(v[0]) <= m; fm = lambda v: f'{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]' if has(v) else 'n/a'
A, AT, AP, G_, PF, CT = 'A_strength0_on_blank_vs_untouched', 'A_alt_taper_vs_untouched', 'A_control_paste_vs_untouched', 'B_in_place_ink_vs_real', 'B_C_ink_profile', 'C_planted_vs_real'; BR = [f'band{a}-{b}_ratio' for a, b in check.BANDS] + ['ring_grad_ratio', 'ring_band.5-1_ratio', 'ring_band1-2_ratio', 'ring_in_band.5-1_ratio', 'ring_in_band1-2_ratio']
cn = lambda v: has(v) and v[1] <= .5 and v[0] <= .55
ROWS = [('A control', 'paste CNN AUC', AP, 'cnn_auc', low(.55), 'CI low > .55')] + [('A', 'CNN AUC', A, 'cnn_auc', cn, 'CI low <= .50, point <= .55')] + [('A', k[:-6], A, k, ins(.95, 1.05), 'CI in .95-1.05') for k in ['sd_ratio'] + BR] + [('A taper', 'CNN AUC', AT, 'cnn_auc', cn, 'CI low <= .50, point <= .55')] + [('A taper', k[:-6], AT, k, ins(.95, 1.05), 'CI in .95-1.05') for k in ['sd_ratio'] + BR] \
    + [(x, n, s, k, f, t) for x, v, nul in (('B ink', 'gen', (PF, 'corr_gen_minus_gen0')), ('C ink', 'tp', (CT, 'corr_tp_minus_blank0'))) for n, s, k, f, t in (('profile corr', PF, f'corr_{v}_real', low(0), 'CI low > 0'), ('amplitude', PF, f'amp_{v}', ins(.7, 1.3), 'CI in .7-1.3'), ('corr above null',) + nul + (low(0), 'CI low > 0'))] \
    + [(x, k[:-6], s, k, ins(.9, 1.1), 'CI in .9-1.1') for x, s in (('B texture', G_), ('C texture', CT)) for k in BR] + [('B tails', k, G_, k, pt(m), f'|point| <= {m}') for k, m in (('q1_diff', 3), ('q99_diff', 3), ('q999_diff', 5))] + [('B tails', k, G_, k, lambda v: has(v) and v[1] <= 0 <= v[2], 'CI holds 0') for k in ('empty_bins_diff', 'zero_diff')] + [('D', 'distance gen / real', 'D', 'ratio_gen_over_real', lambda v: has(v) and v[1] >= .95, 'CI low >= .95')]
def val(C, b, s, k): return (C.get('D_memorisation', {}).get(b, {}) if s == 'D' else C['bins'].get(b, {}).get(s) or {}).get(k)
def table(cols, P):
    """cols: name -> read; the first decides. Ink rows bind in mid and strong only (filed text); they are printed for every bin"""
    d = next(iter(cols)); SUM = {}
    for n in MODELS:
        P(f'\n######## {n}' + (' (trained on fold %d)' % MODELS[n][0] if len(MODELS[n]) == 1 else ''))
        for b in BINS:
            P(f'\n== {n} {b}: ' + ' | '.join(f"{c}: n {R[n]['bins'][b]['n']}, G letters {R[n]['bins'][b]['G'][0]}, G spots {R[n]['bins'][b]['G'][1]}" for c, R in cols.items())); P(f"{'':11s}{'':20s}{'bar':28s}" + ''.join(f'{c:27s}' for c in cols))
            for x, nm, s, k, f, t in ROWS:
                v = {c: val(R[n], b, s, k) for c, R in cols.items()}; P(f'{x:11s}{nm:20s}{t:28s}' + ''.join(f"{fm(q) + ('' if f(q) else ' *'):27s}" for q in v.values()))
                if x != 'A taper' and not (x in ('B ink', 'C ink') and b not in ('mid', 'strong')): SUM.setdefault((x, n), []).append((b, nm, f(v[d])))
            for k in ('in place', 'new spot', 'difference'): P(f"{'report-only':11s}{'ink effect ' + k:20s}{'share of real ink':28s}" + ''.join(f"{fm((R[n]['bins'][b].get('ink_effect') or {}).get(k)):27s}" for R in cols.values()))
    P(f'\n######## {d}: bars met, per check and model (a check needs model 0, model 1 AND pooled)')
    for x in dict.fromkeys(q[0] for q in SUM): P(f'{x:11s}' + ' | '.join(f"{n}: {sum(r[2] for r in SUM[x, n])} of {len(SUM[x, n])}" + (' MET' if all(r[2] for r in SUM[x, n]) else ' NOT MET') for n in MODELS))
    if not all(r[2] for n in MODELS for r in SUM['A control', n]): P("A's CNN control is not detected everywhere: by the filed text A is UNINFORMATIVE there, not a pass.")
    return SUM
def units(z, f): L, W = z['letter_win'], z['spot_win']; s = SH[f'model{f}_win']; s = {n: max(v, RV[f'model{f}'][n]) if v < .01 else v for n, v in s.items()}; return np.array([s[a] < .01 and s[b] < .01 for a, b in zip(L, W)]), ([COMP[a] for a in L], [COMP[b] for b in W])
every = lambda Z: {f: cut(z, np.ones(len(z['st']), bool), None) for f, z in Z.items()}
def main(d, out):
    h = glob.glob(f'{d}/**/RESULT_CGEN41.json', recursive=True); assert len(h) == 1, h; K = os.path.dirname(h[0]); J = json.load(open(h[0])); assert J['status'] == 'OK' and not J['dry'] and J['solver'] == 'midpoint' and J['steps'] == 16, J['status']; assert J['new'] == {'cg4_v41.py': m5(f'{H}/cg4_v41.py'), 'check_v41.py': m5(f'{H}/check_v41.py')}; Z, O = {}, {f: load(f'{L1}/ROWS_{f}.npz') for f in (0, 1)}
    for f, ck in ((0, 'a6e81c07fc0c3569e2361422b8d5f938'), (1, 'dd0b32536d4bae4bd519c0a360cf9e0e')):
        p = f'{K}/check/ROWS_{f}.npz'; assert m5(p) == J['out_md5'][f'check/ROWS_{f}.npz'], p; z = Z[f] = load(p); assert str(z['ckpt_md5']) == ck and int(z['fold']) == f and not z['dry'] and str(z['solver']) == 'midpoint' and int(z['gen_steps']) == 16 and str(z['meta']) == str(O[f]['meta']), 'not the filed run'
        assert [q[3] for q in json.loads(str(z['meta']))] == list(z['letter_win']) and all(a.split('_W')[0].endswith(b) for a, b in zip(z['spot_win'], z['bseg']))
    U = {f: units(Z[f], f) for f in Z}; L = []; P = lambda *a: L.append(' '.join(map(str, a))); P('cgen v4.1 (midpoint, 16 steps), same weights and items as look 1. This is look 2. Reader', m5(os.path.abspath(__file__)), '| kernel self test', J['selftest'], '| items', J['items'])
    P('FULL and LOOK 1 are tagged: split may leak (0500P2). CLEAN decides.'); table({'CLEAN': read({f: cut(Z[f], *U[f]) for f in Z}, out), 'FULL': read({f: cut(Z[f], np.ones(len(Z[f]['st']), bool), U[f][1]) for f in Z}, out), 'LOOK 1': read(every(O), out)}, P); t = '\n'.join(L) + '\n'; open(out, 'w').write(t); print(t, out, m5(out))
def test(d):
    os.makedirs(d, exist_ok=True); O = {f: load(f'{L1}/ROWS_{f}.npz') for f in (0, 1)}; R = read(every(O), f'{d}/t'); assert all(json.dumps(v) for v in R.values())
    for n, k in (('model 0', '0'), ('model 1', '1'), ('pooled', 'p')):
        C = json.loads(json.dumps(R[n]))
        for b in BINS: [C['bins'][b].pop(q) for q in ('G', 'C_planted_vs_real', 'ink_effect')]
        json.dump(C, open(f'{d}/CHECK_{k}.json', 'w'))
    s = open(f'{H}/read_bars.py').read(); a = "S='LABS/first_painters/data/cgen4/read1/'"; assert s.count(a) == 1; b = io.StringIO()
    with contextlib.redirect_stdout(b): exec(s.replace(a, f'S={d + "/"!r}'), {})
    r1 = b.getvalue() == open(f'{S}/data/cgen4/read1/BARS.txt').read(); print('1. every window allowed, segments as units: read_bars.py gives BARS.txt byte for byte:', r1)
    q = subprocess.run([sys.executable, '-I', f'{H}/ink_effect.py'], capture_output=True, text=True).stdout.split('\n'); w = [x for x in q if x.startswith('all ')]; r2 = len(w) == 3 and all(' | '.join(f'{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]' for k, v in R['pooled']['bins'][x.split()[1]]['ink_effect'].items()) in x for x in w); print("2. ink_effect.py's table reproduced:", r2)
    L = []; table({'CLEAN': R, 'FULL': R, 'LOOK 1': R}, lambda *a: L.append(' '.join(map(str, a)))); bt = open(f'{S}/data/cgen4/read1/BARS.txt').read().split('\n'); mine = {'A': [], 'A taper': [], 'B texture': []}; cur = {}
    for x in '\n'.join(L + ['== end']).split('\n'):                                                                    # every missed ratio, name and CI, in the order read_bars.py lists them
        if x.startswith('== '): [mine[k].append(sorted(cur.get(k, []))) for k in mine] if cur else None; cur = {}; continue
        k = x[:11].strip()
        if k in mine and ('.95-1.05' in x or '.9-1.1' in x): cur.setdefault(k, []); c = x[59:86]; assert x[59:86] == x[86:113]; cur[k] += [(x[11:31].strip(), c.replace('*', '').strip())] if '*' in c else []
    import ast; theirs = {k: [sorted(ast.literal_eval(q) if q != 'none' else []) for q in (x.split(s)[1].split(' | ')[0].strip() for x in bt if s in x)] for k, s in (('A', 'ratios outside [.95,1.05]: '), ('A taper', ' outside: '), ('B texture', 'B texture outside [.9,1.1]: '))}
    r3 = mine == theirs; print("3. the table's missed bars are exactly those BARS.txt lists (A, taper, B texture; 12 cells each):", r3, {k: (len(v), sum(map(len, v))) for k, v in mine.items()})
    rng = np.random.default_rng(0); Z = {}                                                    # 4. made-up spot windows (same segment as the real spot); made-up damage on every unclean item must vanish from CLEAN
    for f, z in O.items():
        z = dict(z, letter_win=np.array([q[3] for q in json.loads(str(z['meta']))])); ws = sorted(SH[f'model{f}_win']); z['spot_win'] = np.array([rng.choice([w for w in ws if w.split('_W')[0].endswith(s)]) for s in z['bseg']]); Z[f] = z
    U = {f: units(Z[f], f) for f in Z}; base = read({f: cut(Z[f], *U[f]) for f in Z}, f'{d}/t', 200); bad = {}
    for f, z in Z.items(): k = ~U[f][0]; y = dict(z, sc=z['sc'].copy(), prof=z['prof'].copy(), mem_gen=z['mem_gen'].copy()); y['sc'][k] *= 7; y['prof'][k] += 50; y['mem_gen'][k[z['mem_idx']]] = 99; bad[f] = y
    after = read({f: cut(bad[f], *U[f]) for f in Z}, f'{d}/t', 200); full = read({f: cut(bad[f], np.ones(len(bad[f]['st']), bool), U[f][1]) for f in Z}, f'{d}/t', 200); strip = lambda R: {n: {k: v for k, v in C.items() if k != 'rows_md5'} for n, C in R.items()}; r4 = json.dumps(strip(base)) == json.dumps(strip(after)) and json.dumps(strip(full)) != json.dumps(strip(after)); ni = {f: int(U[f][0].sum()) for f in Z}; r4 &= all(base[f'model {f}']['bins']['all']['n'] == ni[f] for f in ni); print('4. damage put on unclean items never reaches CLEAN, and does reach FULL:', r4, '| made-up spots, clean items', ni, 'of', {f: len(Z[f]['st']) for f in Z})
    one = {f: cut(Z[f], U[f][0] & (np.array(U[f][1][0]) == U[f][1][0][int(np.flatnonzero(U[f][0])[0])]), U[f][1]) for f in Z}; L2 = []; table({'CLEAN': read(one, f'{d}/t', 50)}, lambda *a: L2.append(' '.join(map(str, a)))); r5 = any('n/a *' in x for x in L2); print('5. one unit only or an empty bin: prints n/a, never meets a bar:', r5)
    print('\n'.join(L[:60])); print('TEST_READ_V41', 'PASS' if r1 and r2 and r3 and r4 and r5 else 'FAIL')
if __name__ == '__main__': test(sys.argv[2]) if sys.argv[1] == '--test' else main(sys.argv[1], sys.argv[2])
