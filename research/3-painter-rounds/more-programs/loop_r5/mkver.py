"""mkver.py: round 5 dials and VERSION files. r5base = version 2 (DVA4 / DVB4) unchanged (identity test only). r5parent = version 2 with the stock limited to the checker's 47 clear windows (the judge 23:18:18); every candidate = r5parent + its own change."""
import json, hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); L = 'LABS/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); PAR = dict(A='53d66d08d4afa54d7f852647faff8f1f', B='b8341bef894715a33514eddfd60aa4cb')
S47 = f'{H}/STOCK47.json'; ST = dict(St=json.load(open(S47))); len(ST['St']) == 47 or exit('not 47')          # stock47.py, from the checker's list 4572a27d
G = f'{L}/script0211/code/gen.py'; md5f(G) == 'e78873d367c560df8383295dadbb5481' or exit('gen.py md5'); PG = dict(Pg=dict(path=G, md5=md5f(G), pitch=[400, 620], size=960, min_px=400))
tab = lambda n: {s: f'{H}/tables/{n}_{s}.json' for s in 'AB'}; mod_ = lambda n: f'{H}/ink_match.py' if n in ('INK', 'INK0', 'INK139') else f'{H}/clearink.py'          # INK = lab match's frozen module, copied here byte for byte          # the clear-ink look: ONE value table a side; a side's values come only from its own training half
HALF = dict(A='P4B', B='P4A')          # the half each side trains on
def tables_ok(n):
    t = {s: json.load(open(tab(n)[s])) for s in 'AB'}; all(t[s].get('side') == s and t[s].get('train_half') == HALF[s] for s in 'AB') or exit(f'{n}: a table names the wrong side or half'); n in ('INK_TEST', 'INK_REL', 'INK139') or {k: v for k, v in t['A'].items() if k not in ('side', 'train_half', 'note')} != {k: v for k, v in t['B'].items() if k not in ('side', 'train_half', 'note')} or exit(f'{n}: both sides hold the same values')
tables_ok('INK_TEST'); tables_ok('INK_REL')
ci = lambda n: (lambda s: dict(Ci=dict(path=mod_(n), md5=md5f(mod_(n)), tab=tab(n)[s], tab_md5=md5f(tab(n)[s]))))
PJ = json.load(open(f'{H}/PEN.json')); all(PJ[s]['side'] == s and PJ[s]['train_half'] == HALF[s] and 1 <= PJ[s]['pen'] <= 3.5 for s in 'AB') or exit('PEN.json')          # line pitch, letter height and pen width, per side, from its own training half (tests/fit_page.py)
pg = lambda **q: (lambda s: {**ST, 'Pg': dict(PG['Pg'], key=dict(A=1, B=2)[s], pen=PJ[s]['pen'], pitch=PJ[s]['pitch'], height=PJ[s]['height'], **q)})
C_ = dict(r5base={}, r5parent=ST, r5page=pg(), r5pieces=pg(pieces=1), r5pagefew=pg(reuse=400), r5blank={**ST, 'Bg': 1}, r5inktest=lambda s: {**ST, **ci('INK_TEST')(s)}, r5inkrel=lambda s: {**ST, **ci('INK_REL')(s)})
if all(os.path.exists(f) for f in tab('INK').values()): tables_ok('INK'); all(float(json.load(open(tab('INK')[s]))['edge_in']) == float(PJ[s]['shift_px']) for s in 'AB') or exit('the pen and the look use different edge corrections'); C_['r5ink'] = lambda s: {**pg()(s), **ci('INK')(s)}
if all(os.path.exists(f) for f in tab('INK0').values()): tables_ok('INK0'); all(float(json.load(open(tab('INK0')[s]))['edge_in']) == 0 for s in 'AB') or exit('INK0: the fallback paints on the teacher\'s own outlines, edge_in 0'); C_['r5inkthin'] = lambda s: {**ST, **ci('INK0')(s)}          # the same look, edge_in 0          # lab match's frozen values; absent until the checker has passed them. r5ink = page + pens + look; r5inkthin = the filed fallback, the look on today's outlines
if all(os.path.exists(f) for f in tab('INK139').values()): tables_ok('INK139'); C_['r5ink139'] = lambda s: {**pg()(s), **ci('INK139')(s)}          # the lead 00:36:07: the same pages with the look of clear ink on 0139 (scanned like 0211); its values come from outside Paris 4, so both sides may hold the same
for n, ch in C_.items():
    v = dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={})
    for s in 'AB':
        ch_ = ch(s) if callable(ch) else ch; p = f'{L}/loop_r2/dials/DIALS_{s}_r2parent.json'; md5f(p) == PAR[s] or exit('parent dials md5'); J = json.load(open(p)); f = f'{H}/dials/DIALS_{s}_{n}.json'
        json.dump(dict(J, dials={**J['dials'], **ch_}, note=f'{n}: version 2 dials {PAR[s][:8]} + {sorted(ch_)}'), open(f, 'w'), indent=1); v['dials'][s] = f; v['dials_md5'][s] = md5f(f)
    json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, md5f(f'{H}/VERSION_{n}.json'))
