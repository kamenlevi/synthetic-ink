"""

Code: gate_v2r.py f71e3fee's own rows() = crops() (integrity) + delta5.measure (ring, clipping), unchanged."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '2')
import sys, json, hashlib; HERE = os.path.dirname(os.path.abspath(__file__)); PD, c, LF, OUT = sys.argv[1:5]; SIZE = int(sys.argv[5]) if len(sys.argv) > 5 else 5120; D5 = os.path.dirname(OUT) or '.'; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); assert m5(f'{HERE}/gate_v2r.py') == 'f71e3fee21ab79f08a7553374e6677e1' and not os.path.exists(OUT)
sys.argv = ['gate_v2r.py', 'rows', f'{D5}/cc_{c}']; os.makedirs(f'{D5}/cc_{c}', exist_ok=True); sys.path.insert(0, HERE); import numpy as np; t = open(f'{HERE}/gate_v2r.py').read(); i = t.index("\nif __name__ == '__main__'"); g = type(sys)('gate'); g.__file__ = f'{HERE}/gate_v2r.py'; exec(compile(t[:i], g.__file__, 'exec'), g.__dict__); E = g.load(); import a3data as A, items3; cg5 = E.d.cg5
f = int(c[0]); m = 1 - f; GD = f'{A.GROUND}/full255'; J = json.load(open(f'{PD}/PAINT_A3_{c}.json')); V = json.load(open(f'{os.path.dirname(PD.rstrip("/"))}/VENUE_{m}.json')); it = f'{GD}/v2rule/ITEMS3_{c}.npz'; assert J['complete'] and not J['dry'] and (J['items'], J['fold'], J['model'], J['steps'], J['ckpt_md5']) == (5120, f, m, 16, g.CKPT[m]) and J['items_md5'] == m5(it) and V['verdict'] == 'PASS' and V['model'] == m and len(J['files']) == 40 and all(m5(f'{PD}/{n}') == h for n, h in J['files'].items()), 'incomplete, changed, or another painter'; assert not J['precision']['autocast'] and not J['precision']['cudnn_tf32'] and not J['precision']['matmul_tf32'] and J['precision']['painter_params'] == ['torch.float32'], 'not full precision'
L = json.load(open(LF)); g.lawcheck(L); I = np.load(it)['items']; P = cg5.Pack(f'{GD}/pack', f, 'train')
def get(a, b):
    z = np.load(f'{PD}/D_A3_{c}_{a:05d}.npz'); D, of = z['d'].astype(np.float64) / 128, z['off']; assert int(z['first']) == a and str(z['tag']) == f'A3_{c}'; o = []
    for i, r in enumerate(I[a:b]):
        K, M, T = items3.outline(P, r); assert K.sum() == r[9] and M.sum() == r[10]; x = {}
        for n, (w, y, xx) in (('d', r[3:6]), ('b', r[6:9])): sl = (slice(y, y + 160), slice(xx, xx + 160)); x[n] = dict(x=np.array(P.sv[w][(slice(None),) + sl]), T=cg5.clean_t(P.t[w][sl]), pap=P.pap[w][sl], win=P.names[w])
        o.append(dict(st=cg5.BINS[r[0]], g=P.unit[r[3]], scroll=P.w[r[3]]['sample'], K=K, M=M, T=T, D=D[:, of[i]:of[i + 1]], **x))
    return o
def light(I, want=None):
    """delta5.measure reduced to what crops() and ring() use: the same calls and formulas for st, g, sc (X and base), rg, clip, dp; no controls, no detector crops, no second ring. test: equal to delta5.measure"""
    d, c5 = E.d, E.d.check5; o = dict(st=np.array([q['st'] for q in I]), g=np.array([q['g'] for q in I]), sc=[], rg=[], clip=[], dp=[])
    for q in I:
        M, K, B = q['M'], q['K'], q['b']['x']; Fb = d.FF(q['b'], M); e = {v: c5.measure(x, M, K, Fb)[1] for v, x in (('X', q['X']), ('base', B))}; o['sc'].append([e.get(v, [np.nan] * 17) for v in d.VS]); Rg = M & ~cg5.dil(K, d.R_RING); o['rg'].append([c5.measure(x, Rg, K, Fb)[1][:9] for x in (q['X'], B)]); dl = q['ink_b'].astype(float) - q['zero_b']; y = B[:, M] + dl; o['clip'].append(float(((y < -.5) | (y > 255.5)).mean())); o['dp'].append(d.put(np.zeros((cg5.NL, *M.shape)), M, dl)[:, K].mean(1))
    return {k: np.array(v) for k, v in o.items()}, None
FULL = E.d.measure
if 'CROPCHECK_TEST' not in os.environ: E.d.measure = light
else:
    def both(I, want=None):
        a, _ = FULL(I); b, _ = light(I); vi = [E.d.vi[v] for v in ('X', 'base')]; assert all(np.array_equal(a[k], b[k]) for k in ('st', 'g', 'clip', 'dp')) and np.array_equal(a['rg'].astype(float), b['rg'].astype(float), equal_nan=True) and np.array_equal(a['sc'][:, vi].astype(float), b['sc'][:, vi].astype(float), equal_nan=True); print('light measure equals delta5.measure on', len(I), 'crops', flush=True); return b, None
    E.d.measure = both
u = g.quant(L, m, [P.w[i]['sample'] for i in I[:, 3]]); (Ma, Ra), X = g.rows(E, get, 0, SIZE, m, L, u); n = len(X['i']); o = dict(cell=c, painter=m, crops=n, code=dict(cropcheck=m5(os.path.abspath(__file__)), gate=m5(f'{HERE}/gate_v2r.py')), laws=m5(LF), items=m5(it), paint=m5(f'{PD}/PAINT_A3_{c}.json')); print(f'{c}, painter {m}: {n} crops, every integrity assert holds (outside the halo untouched, strength 0 = untouched, zero shift identical, vacated layers untouched)')
for sc in (g.SC39, g.SC14):
    j = X['scroll'] == sc; q = dict(crops=int(j.sum()), redrawn=float(X['redrawn'][j].mean()), not_painted=float(X['dropped'][j].mean()))
    for nm, R in (('matched', Ma), ('randomized', Ra)): k = R['scroll'] == sc; S = {a: v[k] for a, v in R.items()}; fl, va = g.ring(E, S); q[nm] = dict(ring=fl, newly_clipped=float(np.nanmean(S['clip'])))
    o[sc] = q; print(f"   {sc}: {q['crops']} crops, redrawn {q['redrawn']:.3f}, not painted {q['not_painted']:.3f} | ring matched {q['matched']['ring']}, randomized {q['randomized']['ring']} | newly clipped {100 * q['matched']['newly_clipped']:.4f} % / {100 * q['randomized']['newly_clipped']:.4f} %")
json.dump(o, open(OUT, 'x'), indent=1); print('wrote', OUT, m5(OUT))
