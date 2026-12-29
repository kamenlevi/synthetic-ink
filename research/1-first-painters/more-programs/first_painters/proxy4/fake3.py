"""The ONLY source of A3's smoke data. Everything is made up from fixed seeds: windows (smooth noise), labels (random short lines), split, item lists, an outline bank, a random-weight painter, a verdict file, a start folder with a go file, run records. No scroll voxel, no teacher label, no trained model is read.
"""
import os, sys, json, hashlib, shutil
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate3 as G, a3data as A
def pack(D, f=0, N=8):
    """windows and labels -> D/pack (sv, t, pap, manifest, stores), D/FETCH5_LIST.json"""
    PK = f'{D}/pack'; os.makedirs(PK); rg = np.random.default_rng(1); sv = np.empty((N, 17, 1024, 1024), np.uint8); t = np.zeros((N, 1024, 1024), np.uint8); W = []
    for i in range(N):
        g = cv2.GaussianBlur(rg.standard_normal((1024, 1024)).astype(np.float32), (0, 0), 2); g = g / g.std() * 12 + 110; ti = np.zeros((1024, 1024), np.float32)
        for j in range(20): v = (170, 217, 240)[j % 3]; y, x = 140 + 190 * (j // 5), 120 + 190 * (j % 5); cv2.line(ti, (x, y), (x + int(rg.integers(-40, 41)), y + 50), v, 13)
        ti = cv2.GaussianBlur(ti, (0, 0), 1.0); t[i] = np.clip(ti + (ti > 0) * rg.integers(0, 3, ti.shape), 0, 255)
        for z in range(17): sv[i, z] = np.clip(g + rg.standard_normal(g.shape) * 6 - 10 * (ti >= 128), 0, 255)
        W.append(dict(win=f'fake_W{i:02d}', seg=f'fakeseg{i}', sample='FAKE', y0=0, x0=0, src='fresh' if i == 0 else 'D1', fold=f, part='train', comp=f'f{f}c{i}', mask=['N'] if i == 0 else [], md5_sv17=hashlib.md5(sv[i].tobytes()).hexdigest()))
    np.save(f'{PK}/sv_{f}.npy', sv); np.save(f'{PK}/t_{f}.npy', t); np.save(f'{PK}/pap_{f}.npy', np.packbits(np.ones((N, 1024, 1024), bool), axis=-1)); json.dump(dict(windows=W, inner={}), open(f'{PK}/MANIFEST_V5.json', 'w')); json.dump(dict(stores={w['win']: [str(f), i] for i, w in enumerate(W)}, files={}), open(f'{PK}/STORES.json', 'w')); json.dump(dict(layers=[6, 23], windows=[dict(win=w['win'], md5=w['md5_sv17']) for w in W]), open(f'{D}/FETCH5_LIST.json', 'w')); return W
def bank(dst, W, n=3):
    """an outline bank in the format of items3.Bank: n random lines for each of 6 made-up letters per bin in every window of W"""
    rg = np.random.default_rng(3); T, win, let = [], [], []
    for w in W:
        for k in range(18):
            for _ in range(n): t = np.zeros((160, 160), np.float32); cv2.line(t, (70 + int(rg.integers(-9, 10)), 45), (80 + int(rg.integers(-25, 26)), 115), (170, 217, 240)[k % 3], 13); t = cv2.GaussianBlur(t, (0, 0), 1.); T.append(np.where(t >= 64, t, 0).astype(np.uint8)); win.append(w); let.append(k)
    np.savez_compressed(dst, T=np.stack(T), win=np.array(win), letter=np.array(let)); return A.md5f(dst)
def lists(D, W, f=0, fam='v5-plain'):
    """split and item lists with small quotas -> D/SPLIT3.json, D/ITEMS3*.{npz,json}, also next to the pack"""
    import items3; cg5, px = items3.cg5, items3.px; PK = f'{D}/pack'; d = A.Data(PK, f); TU = A.units(px, d, d.names, f'{PK}/units3_f{f}.pkl'); nl = {n: np.bincount((TU[n]['tmed'] >= px.CUTS[0]).astype(int) + (TU[n]['tmed'] >= px.CUTS[1]), minlength=3) for n in d.names}; h = [[w['win'] for w in W[:4]], [w['win'] for w in W[4:]]]; Sm = lambda L: dict(zip(A.BINS, map(int, sum(nl[n] for n in L))))
    SP = dict(excluded=[], exclude=None, comp={w['win']: w['comp'] for w in W}, cells={f'{f}{"AB"[x]}': dict(fold=f, painter_fold=1 - f, train=h[x], test=h[1 - x], letters_train=Sm(h[x]), letters_test=Sm(h[1 - x])) for x in (0, 1)}); json.dump(SP, open(f'{D}/SPLIT3.json', 'w')); P = cg5.Pack(PK, f, 'train'); keep = dict(items3.QUOTA); bk = {c: bank(f'{PK}/OUTLINES_{c}.npz', q['train']) for c, q in SP['cells'].items()} if fam != 'v5-plain' else None; [shutil.copyfile(f'{PK}/OUTLINES_{c}.npz', f'{D}/OUTLINES_{c}.npz') for c in bk or ()]; items3.QUOTA.update({320: [6, 5, 5], 1280: [12, 10, 10], 5120: [24, 20, 20]})
    for o in (D, PK): st = {c: items3.cell(c, P, SP, o, items3.Bank(f'{PK}/OUTLINES_{c}.npz', bk[c]) if bk else None, fam) for c in SP['cells']}
    items3.QUOTA.update(keep); json.dump(dict(family=fam, split_md5=A.md5f(f'{D}/SPLIT3.json'), files={c: A.md5f(f'{D}/ITEMS3_{c}.npz') for c in st}), open(f'{D}/ITEMS3.json', 'w')); return SP
def painter(dst, f=1, w=2.0, ch=(64, 64, 64, 64), **over):
    """random weights in the format of v5's final_w.pt (w = None: not frozen). Trained on nothing"""
    import items3, torch; cg5 = items3.cg5; torch.manual_seed(7); n = cg5.build(ch); k = dict(ema={a: b + .02 * torch.randn_like(b) if b.is_floating_point() else b for a, b in n.state_dict().items()}, step=15000, cfg=dict(ch=ch, fold=f, steps=15000, wins=['made_up'], cfg5_md5=A.CFG5_MD5), prior=dict(L=np.repeat(np.eye(17, dtype=np.float32)[None], 32, 0))); k |= {} if w is None else dict(w=w, w_record=dict(w=w, dry=False)); torch.save(k | over, dst); return A.md5f(dst)
PAINTER = dict(version='cgen fake', verdict_first_line='cgen fake, checks A-D on the held-out letters. Reader ' + 'e' * 32 + ', kit MANIFEST ' + 'd' * 8, cfg_md5=A.CFG5_MD5, steps=15000); B2 = "A3's ground includes B2 (split B) windows: fake ink painted and scored there"
def verdict(dst, ck0='0' * 32, ck1='1' * 32, mock=True, **v):
    """a made-up output of a checks reader; v: A='FAIL' ... """
    T = [PAINTER['verdict_first_line'] + '. Bars unchanged.'] + [f'{c} {n:27s}: {v.get(c, "PASS")} | 9 bars: {9 if v.get(c, "PASS") == "PASS" else 8} met, {0 if v.get(c, "PASS") == "PASS" else 1} missed, 0 with a CI too wide or no CI' for c, n in G.CHECKS.items()] + [f'model {f}: trained on fold {f}, 60 letters | ROWS {"2" * 32} | final_w.pt {k}' for f, k in ((0, ck0), (1, ck1))]
    open(dst, 'w').write('\n'.join((G.MOCK if mock else '') + x for x in T) + '\n'); return dst
def start(d, SPf, ck=None, mock=True, outlines=None, go={}, start={}, **v):
    """a start folder: verdict, family, start file and the go file that is otherwise made by hand. ck = {fold: md5 of the painter}"""
    os.makedirs(d, exist_ok=True); ck = {0: '0' * 32, 1: '1' * 32} | (ck or {}); vf = verdict(f'{d}/VERDICT.txt', ck[0], ck[1], mock, **v); F = dict(name='fake-warp' if outlines else 'v5-plain', outlines=outlines, outline_gate='made up', painter=PAINTER, tags=['family tag, made up', B2]); json.dump(F, open(f'{d}/FAMILY3.json', 'w')); I = os.path.dirname(SPf)
    open(f'{d}/RECIPE_A3.md', 'w').write('made-up recipe\n' + ''.join(f'| code/{f} | {A.md5f(f"{A.CODE}/{f}")} |\n' for f in [*A.PIN, *(f'proxy4/{c}' for c in G.CORE)]))
    s = dict(mock=mock, recipe_md5=A.md5f(f'{d}/RECIPE_A3.md'), final_w_md5={f'model_{f}': ck[f] for f in (0, 1)}, verdict_md5=A.md5f(vf), ext_filed='the judge-MADEUP', family=dict(name=F['name'], md5=A.md5f(f'{d}/FAMILY3.json')), ground=dict(name='fake', split_md5=A.md5f(SPf), items={c: A.md5f(f'{I}/ITEMS3_{c}.npz') if os.path.exists(f'{I}/ITEMS3_{c}.npz') else f'i{c}' for c in A.CELLS})) | start
    json.dump(s, open(f'{d}/A3_START.json', 'w')); json.dump(dict(go='A3', by='made up', at='made up', steps=[1, 2], start_md5=A.md5f(f'{d}/A3_START.json')) | go, open(f'{d}/GO_A3.json', 'w')); return d
def everything(D, f=0, banked=False, ck=None):
    """pack, split, items and start folder D/start of one fold"""
    W = pack(D, f); SP = lists(D, W, f, 'fake-warp' if banked else 'v5-plain'); start(f'{D}/start', f'{D}/SPLIT3.json', ck, outlines={c: dict(file=f'{D}/pack/OUTLINES_{c if c in SP["cells"] else f"{f}A"}.npz', md5=A.md5f(f'{D}/pack/OUTLINES_{c if c in SP["cells"] else f"{f}A"}.npz')) for c in A.CELLS} if banked else None); return SP
def records(d, SPf, gain, code, V, doses=A.DOSES, seed=0, seed_sd=.004, meta={}):
    """run records made of random numbers on the split's window names; gain(arm, dose) = true AUC over chance. seed_sd = spread between seeds, SHARED by all arms of a seed"""
    os.makedirs(d); SP = json.load(open(SPf)); g0 = np.random.default_rng(seed); ce = {c: g0.normal(0, .06) for c in sorted(set(SP['comp'].values()))}; se = {s: g0.normal(0, seed_sd) for s in (1, 2, 3)}
    for c, q in SP['cells'].items():
        wins = q['test']; x = A.CELLS.index(c); rg = np.random.default_rng([seed, x]); u_win = np.repeat(np.arange(len(wins)), 5); tm = rg.choice([150., 215., 240.], len(u_win)); le = rg.normal(0, .08, len(u_win)); ch = .5 + rg.normal(0, .03, len(u_win)); co = .2 * np.array([ce[SP['comp'][wins[j]]] for j in u_win])
        for a in ('R', 'R25', 'S', 'N'):
            for n in ((0,) if a[0] == 'R' else doses):
                for s in (1, 2, 3):
                    r = np.random.default_rng([seed, x, len(a), ord(a[0]), n, s]); sy = a in 'SN'; m = dict(arm=a, cell=c, amount=n, seed=s, code=code, start=V['md5'], recipe=V['recipe'], family=V['family'], tags=V['tags'], steps=9600, split=A.md5f(SPf), dry=False, items=f'i{c}' if sy else None, painter=('0' if c[0] == '1' else '1') * 32 if sy else None, w=2.0 if sy else None, paint=dict(files=dict(LAB=f'l{c}{n}') if sy else None), device='MOCK GPU') | meta
                    np.savez(f'{d}/{a}__{c}__n{n}__s{s}.npz', meta=json.dumps(m), wins=np.array(wins), u_win=u_win, u_tmed=tm, u_auc=.5 + gain(a, n) + co + le + se[s] + r.normal(0, .02, len(u_win)), u_auc0=ch)
    return d
if __name__ == '__main__': D, f, fam, pm = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; everything(D, f, fam == 'bank', {1 - f: pm}); print('made-up windows, fold', f, 'outlines', fam)
