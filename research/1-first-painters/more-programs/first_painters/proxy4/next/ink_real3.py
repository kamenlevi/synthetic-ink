"""THE LEARNED INK GENERATOR ON REAL LETTERS (PF0_LEARNED_INK; the test rules / (161) / (162)). Commands, each refusing to run twice:
  gather  -> data/teach/inkg/TR2I_CROPS.npz: TR2 (i)'s 402 letters exactly as lab realism's LETTERS_LOG 5b378a6e (set TR2i: index into TR2_LETTERS_i 0c3bb45b), read with a numpy-only
             unpickler; crops 80 x 80 centred on K's box at the letter's own site and at its NEAR sites not cut, layers round(s)-1 .. +8 (s = the letter's EDIT-FREE surface, the same at
             all its sites, as lab realism2); cz = log(1 + median papyrus) per window and layer; excl = other labels (t >= 64, not K) dilated 4 px at the own site, plus px outside the
             window at any site; ring_ok = px.allow_of at the own site and at NEAR 1. SETS asserted: no TR2 (i) window / place in B (MIXREAD_scores e90eefb4's places; SPLIT3 0B test
             windows), no H1A / H1B window (SPLIT3 1A / 1B train), 0139 / 0814 only; the halves P1 / P2 by place (greedy by letter count, ties by name); md5 of each set's list printed.
  build H SEED DEV  -> G for half H (1 or 2) trained on its T (inner validation = every 5th of its places by name), 6000 steps, critic re-init every 1500; weights + log.
  pilot   -> (162) 'RESULT INKG PILOT (seed 1, report-only)': the stop-rule lines with each half's seed-1 G, fresh critic per half, 5 folds x 1 critic seed; NO WORD.
  stop    -> the filed stop rule: per half the seed chosen on T's inner validation (never H), G1 / G2 pinned by md5 BEFORE any line, 5 folds x 5 seeds, words pooled, HALVES DISAGREE,
             LOCATION-SEEKING (R_W offsets -1, 0, +1), MODE COLLAPSE, what G learned; the pilot printed beside."""
import sys, os, io, json, zipfile, pickle, hashlib, time, argparse, numpy as np, cv2, torch; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_)
import ink_g3 as IG, ink_stop as IS, ink_critic as IC      # A3 build copy: ink_real f4d71b6f with ink_g3 / stage0_fit3 pinned
FA = 'LABS/first_painters/'; OUT = f'{FA}/data/teach/inkg'; PACK, SPLIT = f'{FA}/data/cgen5/pack', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json'
LOG, LOG_MD5 = 'LABS/LAB_REALISM_0211/out/LETTERS_LOG.txt', '5b378a6e1ec1c89c2921cf03797c0c90'
LET, LET_MD5 = 'LABS/tratio2/out/TR2_LETTERS_i.npz', '0c3bb45b9a317c8c8e0ad7e9ba2e49df'
BSC, BSC_MD5 = f'{FA}/data/teach/MIXREAD_scores.npz', 'e90eefb4a356db8899250d2e15207fe2'; RWF, RW_MD5 = 'LABS/mr/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'
SPLIT_MD5 = '9a50c243ad3e181ed336c78768dbcb63'; C = 80; STEPS, REINIT, GSEEDS = 6000, 1500, (1, 2, 3)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); md5s = lambda o: hashlib.md5(json.dumps(o, sort_keys=True).encode()).hexdigest()
def stop(m): print('STOP:', m, flush=True); sys.exit(1)
class NumpyOnly(pickle.Unpickler):
    OK = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}
    def find_class(self, mod, name):
        if (mod, name) in self.OK: return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'refused: {mod}.{name}')
def obj(f_, key):
    with zipfile.ZipFile(f_) as z, z.open(f'{key}.npy') as f:
        b = io.BytesIO(f.read()); v = np.lib.format.read_magic(b); hdr = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(b); hdr[2] == np.dtype(object) or stop(f'{key} is not an object array')
        return NumpyOnly(b).load()
def frozen():
    import importlib.util; sp = importlib.util.spec_from_file_location('cg5', f'{FA}/code/frozen/cgen5/cg5.py'); cg5 = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg5)
    sys.path.insert(0, f'{FA}/code/proxy'); import px; return cg5, px
def halves(place):
    u, c = np.unique(place, return_counts=True); order = sorted(range(len(u)), key=lambda i: (-c[i], u[i])); load = [0, 0]; h = {}
    for i in order: j = int(np.argmin(load)); h[u[i]] = j + 1; load[j] += c[i]
    return h
def crop(V, cy, cx, zs):
    """(len(zs), C, C) uint8, zero outside the window / volume; in-window mask"""
    H, W = V.shape[1:]; out = np.zeros((len(zs), C, C), np.uint8); ins = np.zeros((C, C), bool); y0, x0 = cy - C // 2, cx - C // 2; a0, b0, a1, b1 = max(y0, 0), max(x0, 0), min(y0 + C, H), min(x0 + C, W)
    if a1 <= a0 or b1 <= b0: return out, ins
    ins[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = True
    for i, z in enumerate(zs):
        if 0 <= z < V.shape[0]: out[i, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = np.asarray(V[z, a0:a1, b0:b1])
    return out, ins
def gather(a):
    f = f'{OUT}/TR2I_CROPS.npz'; os.path.exists(f) and stop('gathered already'); os.makedirs(OUT, exist_ok=True)
    (md5f(LOG), md5f(LET), md5f(BSC), md5f(SPLIT)) == (LOG_MD5, LET_MD5, BSC_MD5, SPLIT_MD5) or stop('a pinned input differs')
    rows = [l.rstrip('\n').split('\t') for l in open(LOG) if not l.startswith('#')]; rows = [r for r in rows if r[0] == 'TR2i']; len(rows) == 402 or stop(f'{len(rows)} TR2i rows, not 402')
    z = np.load(LET, allow_pickle=False); KB = obj(LET, 'K'); ks = z['kshape']; Kof = lambda q: np.unpackbits(np.asarray(KB[q], np.uint8))[:int(np.prod(ks[q]))].reshape(ks[q]).astype(bool)
    SP = json.load(open(SPLIT)); h1 = set(SP['cells']['1A']['train']) | set(SP['cells']['1B']['train']); btest = set(SP['cells']['0B']['test']); bplaces = set(np.load(BSC, allow_pickle=False)['place'].tolist())
    cg5, px = frozen(); P = cg5.Pack(PACK, 0, 'train'); L, drop, czw = [], dict(no_near=0), {}
    for r in rows:
        q = int(r[1]); w = int(z['w'][q]); nm = str(z['name'][q]); (nm == r[2] and P.names[w] == nm and str(z['place'][q]) == r[3] and str(z['scroll'][q]) == r[4]) or stop(f'letter {q}: window / place differ from LETTERS_LOG')
        nm in h1 and stop(f'{nm} is an H1A / H1B window'); nm in btest and stop(f'{nm} is a bench (0B test) window'); r[3] in bplaces and stop(f'place {r[3]} is a bench place'); r[4] in ('PHerc0139', 'PHerc0814') or stop('scroll')
        V = P.sv[w]; Hh, Ww = V.shape[1:]; k = Kof(q); s = int(round(float(z['surf'][q]))); zs = list(range(s - 1, s + 9)); lay = np.array([0 <= x < 17 for x in zs])
        if w not in czw: pap = np.asarray(P.pap[w]).astype(bool); czw[w] = np.array([np.log1p(np.median(np.asarray(V[x])[pap])) for x in range(17)], np.float32)
        cz = np.array([czw[w][x] if 0 <= x < 17 else 0. for x in zs], np.float32); own = tuple(int(v) for v in z['own'][q]); cy, cx = own[0] + k.shape[0] // 2, own[1] + k.shape[1] // 2
        cut = lambda p: p[0] < 0 or p[1] < 0 or p[0] + k.shape[0] > Hh or p[1] + k.shape[1] > Ww
        near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0 and not cut(tuple(int(v) for v in p))]
        if not near: drop['no_near'] += 1; continue
        Kc = np.zeros((C, C), bool); oy, ox = own[0] - (cy - C // 2), own[1] - (cx - C // 2); ya, xa = max(oy, 0), max(ox, 0); yb, xb = min(oy + k.shape[0], C), min(ox + k.shape[1], C); Kc[ya:yb, xa:xb] = k[ya - oy:yb - oy, xa - ox:xb - ox]; big = int(k.sum() - Kc.sum()); drop['k_px_outside_crop'] = drop.get('k_px_outside_crop', 0) + big; drop['letters_k_clipped'] = drop.get('letters_k_clipped', 0) + (big > 0)      # K larger than the 80 px crop is clipped to it, as lab realism2's crop_channels
        real, ins0 = crop(V, cy, cx, zs); t = np.asarray(P.t[w]); tc, _ = crop(t[None], cy, cx, [0]); other = (tc[0] >= 64) & ~cv2.dilate(Kc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        excl = cv2.dilate(other.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool) | ~ins0; hosts, cyx = [], []
        allow = px.allow_of(t, np.asarray(P.pap[w]).astype(bool)); ring_ok, _ = crop(allow[None].astype(np.uint8), cy, cx, [0]); ring_ok = ring_ok[0] > 0
        for j, p in enumerate(near):
            hy, hx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; hc, ins = crop(V, hy, hx, zs); hosts.append(hc); excl |= ~ins
            if j == 0: ao, _ = crop(allow[None].astype(np.uint8), hy, hx, [0]); ring_ok &= ao[0] > 0
        L.append(dict(real=real, hosts=hosts, cz=cz, lay=lay, K=Kc, excl=excl, ring_ok=ring_ok, place=r[3], window=nm, idx=q, scroll=r[4], s=s))
    place = np.array([e['place'] for e in L]); hv = halves(place); sets = {h: sorted((e['window'], e['place'], e['idx']) for e in L if hv[e['place']] == h) for h in (1, 2)}
    {x[1] for x in sets[1]} & {x[1] for x in sets[2]} and stop('halves share a place'); {x[0] for x in sets[1]} & {x[0] for x in sets[2]} and stop('halves share a window')
    nh = max(len(e['hosts']) for e in L); HO = np.zeros((len(L), nh, 10, C, C), np.uint8); NH = np.array([len(e['hosts']) for e in L])
    for i, e in enumerate(L):
        for j, hc in enumerate(e['hosts']): HO[i, j] = hc
    np.savez_compressed(f + '.tmp.npz', real=np.stack([e['real'] for e in L]), hosts=HO, nh=NH, cz=np.stack([e['cz'] for e in L]), lay=np.stack([e['lay'] for e in L]), K=np.stack([e['K'] for e in L]),
                        excl=np.stack([e['excl'] for e in L]), ring_ok=np.stack([e['ring_ok'] for e in L]), place=place, window=np.array([e['window'] for e in L]), idx=np.array([e['idx'] for e in L]),
                        scroll=np.array([e['scroll'] for e in L]), s=np.array([e['s'] for e in L]), half=np.array([hv[p] for p in place]), meta=json.dumps(dict(code=md5f(os.path.abspath(__file__)), drop=drop, sets={h: md5s(sets[h]) for h in sets})))
    os.replace(f + '.tmp.npz', f); print(f'GATHERED {len(L)} letters (dropped {drop}); half 1: {len(sets[1])} letters on {len({x[1] for x in sets[1]})} places, md5 {md5s(sets[1])}; half 2: {len(sets[2])} on {len({x[1] for x in sets[2]})}, md5 {md5s(sets[2])}')
    print(f'B: {len(bplaces)} places, 0B test windows {len(btest)}: none shared (asserted); H1A / H1B windows refused; saved {f} {md5f(f)}')
def letters_of(Z, sel):
    return [dict(real=Z['real'][i], hosts=[Z['hosts'][i, j] for j in range(Z['nh'][i])], cz_real=Z['cz'][i], cz_hosts=[Z['cz'][i]] * int(Z['nh'][i]), lay_real=Z['lay'][i], lay_hosts=[Z['lay'][i]] * int(Z['nh'][i]),
                 K=Z['K'][i], excl=Z['excl'][i], place=str(Z['place'][i]), window=str(Z['window'][i])) for i in np.flatnonzero(sel)]
def load_crops():
    Z = np.load(f'{OUT}/TR2I_CROPS.npz', allow_pickle=False); return {k: Z[k] for k in Z.files}
def tv(Z, h):
    sel = Z['half'] == h; up = sorted(set(Z['place'][sel].tolist())); vp = set(up[::5]); return sel & ~np.isin(Z['place'], list(vp)), sel & np.isin(Z['place'], list(vp))
def build(a):
    Z = load_crops(); h, sd = int(a.half), int(a.seed); f = f'{OUT}/G{h}_s{sd}.pt'; os.path.exists(f) and stop('built already'); tr, va = tv(Z, h)
    PIN = dict(ink_g='3159cc44a881198a5633ecc7b3d75534', ink_critic='1841605b42da57515ae86d40c05c5378', stage0_fit='dfe6c90d2dd106e2f39cc4759ae93e35'); import stage0_fit3 as S0_
    (md5f(IG.__file__), md5f(IC.__file__), md5f(S0_.__file__)) == (PIN['ink_g'], PIN['ink_critic'], PIN['stage0_fit']) or stop('a pinned code file differs (ink_g / ink_critic / stage0_fit)')      # the checker 14:29
    IG.STAGE0 = a.stage0; IG.CRITIC = a.critic; print('CRITIC', IG.CRITIC); Hp = set(Z['place'][Z['half'] == 3 - h].tolist()); (set(Z['place'][tr].tolist()) | set(Z['place'][va].tolist())).isdisjoint(Hp) or stop('T shares a place with H')      # (171)(d): stage 0 reads T only
    Dt, Dv = IG.Data(letters_of(Z, tr)), IG.Data(letters_of(Z, va)); print(f'STAGE0 {IG.STAGE0}; T and H share no place (asserted)'); print(f'G{h} seed {sd}: {Dt.n} training / {Dv.n} inner-val letters (half {h}); {STEPS} steps, critic re-init every {REINIT}; device {a.dev}', flush=True)
    s0 = None
    if IG.STAGE0 in ('full', 'tex'): import stage0_fit3 as S0; f0 = S0.fit0(Dt); s0 = dict(tau=f0['tau'], TABLE=np.round(f0['TABLE'], 5).tolist(), e=f0['e'].tolist(), p=f0['p'].tolist(), sigma_k=f0['sigma_k']); print('STAGE 0 (report-only, T only):', json.dumps(dict(e=np.round(f0['e'], 3).tolist(), p=np.round(f0['p'], 4).tolist(), sigma_k=round(f0['sigma_k'], 3))), flush=True)
    t0 = time.time(); st, rows, vacc, p0 = IG.train(Dt, Dv, sd, STEPS, REINIT, a.dev); torch.save(st, f); json.dump(dict(stage0_mode=IG.STAGE0, critic_mode=IG.CRITIC, stage0=s0, rows=rows, innerval_acc=vacc, p0=p0.tolist(), sec=time.time() - t0, crops=md5f(f'{OUT}/TR2I_CROPS.npz'), code=dict(ink_g=md5f(IG.__file__), ink_critic=md5f(IC.__file__), ink_real=md5f(os.path.abspath(__file__)))), open(f'{OUT}/G{h}_s{sd}.json', 'w'), indent=1)
    print(f'SAVED {f} {md5f(f)}; inner-val acc of the last critic {vacc:.3f}; {time.time() - t0:.0f} s', flush=True)
def rw_ref():
    md5f(RWF) == RW_MD5 or stop('RW.npz not at its md5'); z = np.load(RWF, allow_pickle=False); return [int(x) for x in z['offs']], [float(x) for x in z['rw']]
def read_lines(Z, Gs, seeds, tag):
    C_, P_, out = {}, [], {}
    for h in (1, 2):
        DH = IG.Data(letters_of(Z, Z['half'] == 3 - h)); ring = Z['ring_ok'][Z['half'] == 3 - h]; g = IG.load(torch.load(Gs[h], map_location='cpu')); print(f'{tag}: G{h} judged on half {3 - h} ({DH.n} letters, {len(set(DH.place))} places)', flush=True)
        o, fake, A, Rr = IS.half_lines(g, DH, ring, 'cpu', 99, IC.RECIPE, seeds); ck = IS.checks(DH, fake, A, Rr, rw_ref(), g); W = IS.words(o, DH.place)
        for k, v in o.items(): C_.setdefault(k, []).append(v)
        P_.append(DH.place); out[f'G{h}'] = dict(words=W, checks=ck)
    return {k: np.concatenate(v) for k, v in C_.items()}, np.concatenate(P_), out
def show(W, pre):
    print(pre + '; '.join(IS.fmt(k, v) for k, v in W['lines'].items())); print(pre + f'higher floor {W["floor"]}; ' + IS.fmt('NO PAINT - floor', W['nopaint_minus_floor']) + '; ' + IS.fmt('G - floor', W['g_minus_floor']) + '; ' + IS.fmt('gap share', W['gap_share']) + f'; IDENTITY at chance {W["identity_ok"]}')
def pilot(a):
    f = f'{OUT}/PILOT.json'; os.path.exists(f) and stop('pilot read already'); Z = load_crops(); Gs = {h: f'{OUT}/G{h}_s1.pt' for h in (1, 2)}; all(os.path.exists(x) for x in Gs.values()) or stop('seed 1 of G1 / G2 missing')
    pins = {h: md5f(Gs[h]) for h in Gs}; Cp, Pp, per = read_lines(Z, Gs, (0,), 'PILOT'); W = IS.words(Cp, Pp); print('RESULT INKG PILOT (seed 1, report-only): NO WORD. G seed-1 weights', pins)
    show(W, '  pooled: ')
    for h in (1, 2): show(per[f'G{h}']['words'], f'  G{h} on half {3 - h}: '); print(f'  G{h} checks: ' + json.dumps(per[f'G{h}']['checks']))
    W.pop('word', None); json.dump(dict(pins=pins, pooled=W, halves={k: dict(checks=v['checks'], lines=v['words']['lines']) for k, v in per.items()}, correct={k: v.tolist() for k, v in Cp.items()}, place=Pp.tolist(), code=md5f(os.path.abspath(__file__))), open(f, 'w'), indent=1, default=str); print('saved', f, md5f(f))
def final(a):
    f = f'{OUT}/STOP.json'; os.path.exists(f) and stop('stop rule read already'); Z = load_crops(); Gs, pick = {}, {}
    for h in (1, 2):
        acc = {s: json.load(open(f'{OUT}/G{h}_s{s}.json'))['innerval_acc'] for s in GSEEDS}; s = min(GSEEDS, key=lambda s: (abs(acc[s] - .5), s)); Gs[h] = f'{OUT}/G{h}_s{s}.pt'; pick[h] = dict(innerval_acc=acc, chosen=s, md5=md5f(Gs[h]))
    json.dump(pick, open(f'{OUT}/PINNED_G.json', 'w'), indent=1); print('PINNED BEFORE ANY LINE:', json.dumps(pick), 'PINNED_G.json', md5f(f'{OUT}/PINNED_G.json'), flush=True)
    Cs, Ps, per = read_lines(Z, Gs, IC.RECIPE['seeds'], 'STOP RULE'); W = IS.words(Cs, Ps); dis = [h for h in (1, 2) if per[f'G{h}']['words']['word'] == 'NOT YET' and per[f'G{h}']['words']['gap_share'][0] < .5]
    tags = (['HALVES DISAGREE'] if dis and W['word'].startswith('INDIST') else []) + [t for t in ('LOCATION_SEEKING', 'MODE_COLLAPSE') if any(per[f'G{h}']['checks'].get(t) for h in (1, 2))]
    print(f'RESULT INKG (the filed stop rule, pooled over both halves): {W["word"]}' + (f'  [{", ".join(tags)}]' if tags else '')); show(W, '  pooled: ')
    for h in (1, 2): show(per[f'G{h}']['words'], f'  G{h} on half {3 - h} ({per[f"G{h}"]["words"]["word"]}): '); print(f'  G{h} WHAT G LEARNED / checks: ' + json.dumps(per[f'G{h}']['checks']))
    if os.path.exists(f'{OUT}/PILOT.json'): pj = json.load(open(f'{OUT}/PILOT.json')); print('  BESIDE, the pilot (seed 1, report-only): ' + '; '.join(IS.fmt(k, v) for k, v in pj['pooled']['lines'].items()))
    json.dump(dict(word=W['word'], tags=tags, pick=pick, pooled=W, halves={k: dict(checks=v['checks'], words=v['words']) for k, v in per.items()}, correct={k: v.tolist() for k, v in Cs.items()}, place=Ps.tolist(), code=md5f(os.path.abspath(__file__))), open(f, 'w'), indent=1, default=str); print('saved', f, md5f(f))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['gather', 'build', 'pilot', 'stop']); ap.add_argument('--half'); ap.add_argument('--seed'); ap.add_argument('--dev', default='cpu'); ap.add_argument('--go'); ap.add_argument('--stage0', default='p', choices=['p', 'full', 'tex']); ap.add_argument('--critic', default='filed', choices=['filed', 'judge']); a = ap.parse_args()
    a.dev != 'mps' or (a.go and os.path.exists(a.go)) or stop('no gpuq grant')
    dict(gather=gather, build=build, pilot=pilot, stop=final)[a.cmd](a)
