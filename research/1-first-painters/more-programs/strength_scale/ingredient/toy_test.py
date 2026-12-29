"""lab ingredient C5 (PF0_INGREDIENT.md s.7 + amendments): the whole pipeline on a toy world, before any reader or letter.
Synthetic papyrus (17 layers, fine / middle / coarse texture, fibres along x, a depth profile) and synthetic letters that carry
ALL cues at once (v3: (A) specificity noise-free, (B) words at per-item signal-to-noise 1): extra fine texture, extra middle texture (each the Fourier band of ops.py, inside the stroke) and a coarse
brightness bump (the coarse band of the stroke). Four toy readers, each with ONE known cue, read over K:
  fine = energy of the fine band | mid = energy of the middle band | coarse = mean of the coarse band | bright = mean of the raw values
Each toy has 4 'seeds' (its weight times 1 + .05 e, plus score noise). Versions come from ops.py and lines, shares and words from
ingstats.py exactly as in the run (bare twin decides; C2 as amended). PASS = every toy's own band reads NECESSARY and no other
deciding band does (bright: COARSE, and its BRIGHTNESS removal share >= .75); C2 passes for the bands that must speak; the coarse
plant is recovered (C4 on the toy); and the exact operator checks hold.
"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cv2, ops as O, ingstats as ST
G33 = 'LABS/first_painters/code/proxy4/next'
def papyrus(rng, n=160):
    z = np.arange(17); prof = 100 + 40 * np.exp(-(z - 8) ** 2 / 18.)
    f = rng.standard_normal((n, n)).astype(np.float32); fib = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=.8) * 6
    co = O.blur(rng.standard_normal((1, n, n)).astype(np.float32), 8.)[0] * 60; lay = rng.standard_normal((17, n, n)).astype(np.float32) * 3
    return (prof[:, None, None] + (f * 4 + fib * 3 + co)[None] * (0.5 + 0.5 * np.exp(-(z - 8) ** 2 / 18.))[:, None, None] + lay).astype(np.float32)
def letter_mask(rng, n=160):
    yy, xx = np.mgrid[:n, :n]; K = np.zeros((n, n), bool)
    for _ in range(rng.integers(2, 4)):
        cy, cx, r, w = rng.uniform(55, 105), rng.uniform(55, 105), rng.uniform(15, 30), rng.uniform(4, 7); K |= np.abs(np.hypot(yy - cy, xx - cx) - r) < w
    return K
def ink(rng, base, K, s):
    """letter = bare + fine-band texture + middle-band texture (inside the stroke) + the coarse band of the stroke, strength s"""
    z = np.arange(17); g = np.exp(-(z - 8) ** 2 / 8.)[:, None, None]; Kf = O.blur(K.astype(np.float32)[None], 1.)
    fine = O.fband(rng.standard_normal((1,) + base.shape[1:]).astype(np.float32), 0) * 14; mid = O.fband(rng.standard_normal((1,) + base.shape[1:]).astype(np.float32), 1) * 40
    sh = O.fband(K.astype(np.float32)[None], 2) * 40
    return (base + s * g * (Kf * fine + Kf * mid + sh)).astype(np.float32)
def toys(tile, K):
    x = tile.astype(np.float32); return dict(fine=float((O.fband(x, 0)[:, K] ** 2).mean()), mid=float((O.fband(x, 1)[:, K] ** 2).mean()), coarse=float(O.fband(x, 2)[:, K].mean()), bright=float(x[:, K].mean()))
def main(out):
    t0 = time.time(); rng = np.random.default_rng(424242); chk = {}
    sys.path.insert(0, G33); import glass33 as G
    a, b = rng.normal(100, 20, (2, 17, 160, 160)).astype(np.float32); K = letter_mask(rng); c = O.Ctx(K, a, b)
    chk['zones_layers_equal_glass33'] = all(np.array_equal(O.swap(a, b, i, c.Km, c.sd, c.q), G.swap(a, b, G.PARTS[i], c.Km, c.sd, c.q)) for i in range(3, 8))
    x = rng.standard_normal((17, 160, 160)).astype(np.float32); bs = [O.fband(x, i) for i in range(3)]
    chk['bands_sum_to_field'] = float(np.abs(sum(bs) - x).max()) < 1e-4; chk['bands_idempotent'] = max(float(np.abs(O.fband(bs[i], i) - bs[i]).max()) for i in range(3)) < 1e-4
    of = np.where(c.Km, b, a); s3 = a.copy()
    for p in O.BANDS: s3 = s3 + (O.op(p, a, of, c, 'rm') - a)
    chk['three_bands_remove_to_ownfill'] = float(np.abs(s3 - of).max()) < 1e-3
    zs = a.copy()
    for p in O.ZONES: zs = np.where(O.op(p, a, of, c, 'rm') != a, of, zs)
    chk['three_zones_remove_to_ownfill'] = bool(np.array_equal(zs, of))
    v = O.op('mid', a, of, c, 'rm'); e = O.eq(v, a, c, 1); d0, d1 = (v - a)[:, c.Km], (e - a)[:, c.Km]
    chk['eq_twin_same_energy'] = float(np.abs(np.sqrt((d1 ** 2).sum(1)) / np.sqrt((d0 ** 2).sum(1)) - 1).max()) < 1e-4
    chk['eq_twin_zone_means_zero'] = max(float(np.abs((e - a)[:, z].mean(1)).max()) for z in c.zones if z.any()) < 1e-3
    chk['eq_twin_only_in_Km'] = bool(np.array_equal(e[:, ~c.Km], a[:, ~c.Km]))
    vb = O.op('bright', a, of, c, 'rm'); chk['bright_sets_zone_means'] = max(float(np.abs(vb[:, z].mean(1) - of[:, z].mean(1)).max()) for z in c.zones if z.any()) < 1e-3
    vs = O.op('shuffle', a, of, c, 'rm'); chk['shuffle_keeps_columns'] = bool(np.allclose(np.sort(vs[:, K], 1), np.sort(a[:, K], 1)))
    vf = O.op('fibre', a, of, c, 'rm'); chk['fibre_only_in_Km'] = bool(np.array_equal(vf[:, ~c.Km], a[:, ~c.Km]))
    TOY = ('fine', 'mid', 'coarse', 'bright'); R = 4; places = []
    w = {t: 1 + .05 * rng.standard_normal(R) for t in TOY}; noise = dict(fine=.05, mid=.05, coarse=.05, bright=.05)
    names = ['own', 'ownfill', 'target', 'tgtfill'] + [f'{k}_{p}' for p in O.BANDS for k in ('rm', 'bt', 'gt', 'gr', 'eq')] + ['rm_bright', 'bt_bright', 'plant', 'plantfill', 'pspot'] + [f'prm_{p}' for p in O.BANDS] + ['pbt_' + p for p in O.BANDS]
    sc = {t: {r: {n: [] for n in names} for r in range(R)} for t in TOY}
    for p in range(20):
        st = rng.uniform(.4, 1.2)
        for j in range(8):
            K = letter_mask(rng); bare_o, don, tgt, don2, spot = (papyrus(rng) for _ in range(5)); Ot = ink(rng, bare_o, K, st)
            c = O.Ctx(K, Ot, don, key=(p, j)); OF = np.where(c.Km, don, Ot); TF = np.where(c.Km, don, tgt)
            V = dict(own=Ot, ownfill=OF, target=tgt, tgtfill=TF); V.update(O.removal_set(Ot, OF, c, O.BANDS)); V.update(O.bare_set(tgt, TF, c, O.BANDS)); V.update(O.graft_set(OF, Ot, tgt, c, O.BANDS))
            V['rm_bright'] = O.op('bright', Ot, OF, c, 'rm'); V['bt_bright'] = O.op('bright', tgt, TF, c, 'rm')
            pl = O.plant(spot, Ot, don, c); PF = np.where(c.Km, don2, pl); V['plant'], V['plantfill'], V['pspot'] = pl, PF, spot
            for q in O.BANDS: V[f'prm_{q}'] = O.op(q, pl, PF, c, 'rm'); V[f'pbt_{q}'] = O.op(q, spot, np.where(c.Km, don2, spot), c, 'rm')
            V = {k: O.q8(x) for k, x in V.items()}; places.append(p)
            for n in names:
                tv = toys(V[n], K)
                for t in TOY:
                    for r in range(R): sc[t][r][n].append(tv[t] * w[t][r] + noise[t] * rng.standard_normal())
    res = {}; ok_all = True; nz = np.random.default_rng(777)
    for t in TOY:
        S0 = {r: {n: np.array(v) for n, v in sc[t][r].items()} for r in range(R)}; B = ST.Boot(places, R); o = {}
        # (A) SPECIFICITY, noise-free: on-target share >= .9, off-target |share| <= .05, bare artefact |BT| <= 5 % of BASE
        bl = ST.line(S0, 'own', 'ownfill'); bA = ST.rng_(B.level(bl), .975); want = {'fine': 'fine', 'mid': 'mid', 'coarse': 'coarse', 'bright': 'coarse'}[t]; spec = {}
        for p in O.BANDS:
            L = ST.lines_for(S0, p, B, bl); spec[p] = dict(share=L['share_975'][0], bare_twin_rel=L['bare_twin'][0] / bA[0])
        o['A_specificity'] = spec; okA = all((spec[p]['share'] >= .9) if p == want else (abs(spec[p]['share']) <= .05) for p in O.BANDS) and all(abs(spec[p]['bare_twin_rel']) <= .05 for p in O.BANDS)
        if t == 'bright': Lb = ST.lines_for(S0, 'bright', B, bl); o['bright_removal_share'] = Lb['share_975'][0]; okA &= Lb['share_975'][0] >= .75
        if t == 'coarse':
            Sp = {r: dict(own=S0[r]['plant'], ownfill=S0[r]['plantfill'], target=S0[r]['pspot'], **{f'rm_{q}': S0[r][f'prm_{q}'] for q in O.BANDS}, **{f'bt_{q}': S0[r][f'pbt_{q}'] for q in O.BANDS}) for r in range(R)}
            pb = ST.line(Sp, 'own', 'ownfill'); sh = {q: ST.lines_for(Sp, q, B, pb)['share_975'] for q in O.BANDS}
            o['plant'] = dict(base=ST.rng_(B.level(pb), .975), shares=sh); o['plant_pass'] = sh['coarse'][0] >= .75 and sh['coarse'][1] > 0 and sh['fine'][0] <= .25 and sh['mid'][0] <= .25; okA &= o['plant_pass']
        # (B) WORDS at a realistic noise: per score noise sd = the mean per-item BASE (per-item signal-to-noise 1), seed 777
        sd = float(np.nanmean(np.abs(bl))); S = {r: {n: v + sd * nz.standard_normal(v.shape) for n, v in S0[r].items()} for r in range(R)}
        base_l = ST.line(S, 'own', 'ownfill'); base = ST.rng_(B.level(base_l), .975); props = {}
        for p in O.BANDS:
            L = ST.lines_for(S, p, B, base_l); neg = ST.neg_pass(L['bare_twin'], base); L['word'] = ST.words(L, base[1] > 0, True, neg); L['neg_pass'] = neg; props[p] = L
        got = [p for p in O.BANDS if props[p]['word'] == 'NECESSARY']; okB = got == [want] and all(props[p]['neg_pass'] for p in O.BANDS)
        o.update(B_words=dict(base=base, necessary=got, props=props), want=want, pass_A=bool(okA), pass_B=bool(okB), pass_=bool(okA and okB)); ok_all &= o['pass_']; res[t] = o
    r = dict(checks=chk, toys=res, all_pass=bool(all(chk.values()) and ok_all), seconds=round(time.time() - t0, 1), code={f: hashlib.md5(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in ('ops.py', 'ingstats.py', 'toy_test.py')})
    json.dump(r, open(out, 'w'), indent=1, default=float)
    print('checks', chk)
    for t in TOY:
        o = res[t]; print(t, 'want', o['want'], '| A:', {p: (round(v['share'], 3), round(v['bare_twin_rel'], 3)) for p, v in o['A_specificity'].items()}, 'pass', o['pass_A'], '| B: base', ST.fmt(o['B_words']['base']), 'NECESSARY', o['B_words']['necessary'], {p: (ST.fmt(v['share']), v['neg_pass']) for p, v in o['B_words']['props'].items()}, 'pass', o['pass_B'], ('| plant ' + str({q: round(v[0], 3) for q, v in o['plant']['shares'].items()})) if 'plant' in o else '', ('| bright removal %.3f' % o['bright_removal_share']) if 'bright_removal_share' in o else '')
    print('ALL PASS' if r['all_pass'] else 'FAIL', r['seconds'], 's')
if __name__ == '__main__': main(sys.argv[1])
