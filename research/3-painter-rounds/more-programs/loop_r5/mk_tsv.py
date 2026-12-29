"""mk_tsv.py: CANDIDATES_R5.tsv with the driver's exact columns. Every file named must exist, the identity logs must be finished and clean, and every dv / dials / table md5 must fit. Only filed rows; r5ink139 only when its tables exist and the judge has ruled (argument '139')."""
import hashlib, os, sys, json
H = 'LABS/loop_r5'; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); C = 'name round parent change version version_md5 identity paint k0 k1'.split()
R = [('r5parent', 'DVA4, outlines and strengths from the 47 clear stock windows only (St)'), ('r5page', 'BOLD: strokes from a page of whole letters, drawn new for every pair, real letter size and wide pens (Pg)'), ('r5ink', 'BOLD: r5page with the look of real clear Paris 4 ink (Pg + Ci)'), ('r5blank', 'bare papyrus in a painted crop is labelled no ink (Bg)'), ('r5pagefew', 'QUESTION ARM, not ranked: r5page with 400 fixed pages a training')] + ([('r5ink139', 'QUESTION ARM, not ranked: r5page with the look of clear ink on 0139 (Pg + Ci)')] if '139' in sys.argv else [])
no = lambda q, why: q or sys.exit(f'REFUSED: {why}')          # exits, not asserts: python -O can't switch them off
LG = {(p, s): f'{H}/logs/identity_r5_{p}_{s}.log' for p in ('page', 'look') for s in 'AB'}; WANT = dict(page=27, look=39); TX = {}
for (p, s), f in LG.items():
    no(os.path.exists(f), f'no log {f}'); t = TX[p, s] = open(f).read(); no(f'{s} DONE {p}' in t and 'FAIL' not in t and 'Traceback' not in t, f'{f} is not finished and clean'); no(t.count('PASS') == WANT[p], f"{f}: {t.count('PASS')} checks passed, {WANT[p]} wanted"); no(t.count('PASS 30 of 30 pairs') == 2, f'{f}: identity before and after'); no(f"{s} TESTED dv.py {md(H + '/dv.py')}" in t, f'{f}: another dv.py')
L = list(LG.values()); o = ['\t'.join(C)]
for n, c in R:
    v = f'{H}/VERSION_{n}.json'; V = json.load(open(v)); no(V['name'] == n and V['dir'] == H and V['dv_md5'] == md(f'{H}/dv.py'), f'{n}: name, folder or dv.py')
    for s in 'AB':
        d = f'{H}/dials/DIALS_{s}_{n}.json'; J = json.load(open(d)); no(V['dials'][s] == d and V['dials_md5'][s] == md(d) and J.get('side') == s, f'{n} {s}: dials path, md5 or side'); q = 'look' if 'ink' in n or 'page' in n else 'page'; no(f'{n} {md(d)}' in TX[q, s], f'{n} {s}: these dials are not the ones tested')
        for k in ('Pg', 'Ci'):
            e = J['dials'].get(k) or {}
            for a, b in (('path', 'md5'), ('tab', 'tab_md5')): no(a not in e or md(e[a]) == e[b], f'{n} {s}: {k} {a} changed since the dials were written')
    o.append('\t'.join([n, 'r5', 'version 2 (DVA4)' if n == 'r5parent' else 'r5parent', c, v, md(v), ';'.join(L), '-', '900000', '901200']))
open(f'{H}/CANDIDATES_R5.tsv', 'w').write('\n'.join(o) + '\n'); print(md(f'{H}/CANDIDATES_R5.tsv'), len(R), 'rows')
