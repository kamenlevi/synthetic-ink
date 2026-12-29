"""DRY RUN of the learned ink generator on MADE-UP data only (PF0_LEARNED_INK sec. 7). No CT, no label, no reader, no real letter is read.
Made-up places: per place a papyrus level and layer profile; per site a smooth texture field (sigma 2 px, 8 %) and fine noise (3 %), layers correlated. A letter: a thick polyline outline K
(2-3 strokes, 5-8 px) in an 80 x 80 crop; NEAR 1 / NEAR 2: bare crops of the same place. LOCATION effect: letter sites +2 % brighter at every layer (inside and outside K); every site has its own level (sd 4 %) and depth tilt (sd 1 %), as real papyrus.
Made-up "real ink": x (1 + k r[l] E P) at the letter site, r = rise per layer (peak s+2..s+3), k = exp(.4 N) strength, E = K blurred sigma 1.5 px (a GRADED edge reaching into the margin),
P = 1 + .5 field (sigma 3 px, PATCHINESS). Then clip / rint to uint8.
Checks: (1) the full G learns it -> the stop rule should read INDISTINGUISHABLE (or at least close the gap); (2) a CRIPPLED G (brightness only: step edge, no texture, no strength spread)
-> NOT YET; (3) IDENTITY at chance; (4) the set assertions (made-up names); (5) the speed per step (CPU here; the real build is on the Mac GPU).
"""
import sys, os, json, time, argparse, numpy as np, cv2, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_g3 as IG, ink_stop as IS, ink_critic as IC      # A3 draft: the ink_g3 copy
C, L = 80, IG.L
RISE = .45 * np.array([.004, .02, .06, .11, .12, .08, .04, .015, .0, -.01])      # faint: NO PAINT should be clearly but not trivially visible
def field(rng, sig, n=1):
    f = rng.standard_normal((n, C, C)).astype(np.float32); f = np.stack([cv2.GaussianBlur(x, (0, 0), sig) for x in f]); return f / np.maximum(f.std((1, 2), keepdims=True), 1e-6)
def site(rng, base, prof, loc=1.):
    t = field(rng, 2.)[0]; out = np.zeros((L, C, C), np.float64); loc = loc * (1 + .04 * rng.standard_normal()) * (1 + .01 * np.linspace(-1, 1, L) * rng.standard_normal())      # site-to-site level and tilt, as real papyrus
    for l in range(L): out[l] = base * prof[l] * loc[l] * (1 + .08 * (.7 * t + .3 * field(rng, 2.)[0]) + .03 * rng.standard_normal((C, C)))
    return out
def outline(rng):
    K = np.zeros((C, C), np.uint8); n = rng.integers(2, 4); p = rng.integers(22, 58, 2)
    for _ in range(n): q = np.clip(p + rng.integers(-18, 19, 2), 16, 64); cv2.line(K, (int(p[1]), int(p[0])), (int(q[1]), int(q[0])), 1, int(rng.integers(5, 9))); p = q
    return K.astype(bool)
def make(places, per, seed):
    rng = np.random.default_rng(seed); out = []
    for pi in range(places):
        base = rng.uniform(90, 140); prof = 1 + .1 * np.sin(np.linspace(0, 3, L) + rng.uniform(0, 3)); w = f'dry_w{pi:02d}'
        for li in range(per):
            K = outline(rng); x = site(rng, base, prof, 1.02); E = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.5); P = 1 + .5 * field(rng, 3.)[0]; k = np.exp(.4 * rng.standard_normal())
            real = np.clip(np.rint(x * (1 + k * RISE[:, None, None] * E[None] * P[None])), 0, 255).astype(np.uint8)
            hosts = [np.clip(np.rint(site(rng, base, prof)), 0, 255).astype(np.uint8) for _ in range(2)]; cz = np.log1p(base * prof).astype(np.float32)
            out.append(dict(real=real, hosts=hosts, cz_real=cz, cz_hosts=[cz, cz], lay_real=np.ones(L, bool), lay_hosts=[np.ones(L, bool)] * 2, K=K, place=f'dry_p{pi:02d}', window=w))
    return out
def halves(place):
    u, c = np.unique(place, return_counts=True); order = sorted(range(len(u)), key=lambda i: (-c[i], u[i])); load = [0, 0]; h = {}
    for i in order: j = int(np.argmin(load)); h[u[i]] = j; load[j] += c[i]
    return h
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--places', type=int, default=40); ap.add_argument('--per', type=int, default=12); ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--reinit', type=int, default=500); ap.add_argument('--gseeds', type=int, default=1); ap.add_argument('--cseeds', type=int, default=2); ap.add_argument('--dev', default='cpu'); ap.add_argument('--arms', default='FULL,CRIPPLED'); ap.add_argument('--lr_a', type=float, default=None); ap.add_argument('--stage0', default='p'); ap.add_argument('--critic', default='filed'); a = ap.parse_args()
    IG.STAGE0 = a.stage0; IG.CRITIC = a.critic
    if a.lr_a is not None: IG.LR_A = a.lr_a      # 2e-4 = as filed (2b64e57c's one Adam lr); 2e-3 = A1
    print('STAGE0', IG.STAGE0, 'CRITIC', IG.CRITIC, 'LR_A', IG.LR_A, 'steps', a.steps, 'reinit', a.reinit, flush=True)
    torch.set_num_threads(4); letters = make(a.places, a.per, 7); place = np.array([e['place'] for e in letters]); H = halves(place); R = dict(IC.RECIPE); seeds = tuple(range(a.cseeds)); res = dict(args=vars(a))
    sets = {h: [e for e in letters if H[e['place']] == h] for h in (0, 1)}
    assert not ({e['place'] for e in sets[0]} & {e['place'] for e in sets[1]}) and not ({e['window'] for e in sets[0]} & {e['window'] for e in sets[1]}), 'halves share a place / window'
    print(f'made-up: {len(letters)} letters on {a.places} places; halves {len(sets[0])} / {len(sets[1])} letters', flush=True)
    for arm in [x for x in ('FULL', 'CRIPPLED') if x in a.arms.split(',')]:
        Cs, P_, rows = {}, [], {}
        for h in (0, 1):
            tr = sets[h]; up = sorted({e['place'] for e in tr}); vp = set(up[::5]); Dt = IG.Data([e for e in tr if e['place'] not in vp]); Dv = IG.Data([e for e in tr if e['place'] in vp]); DH = IG.Data(sets[1 - h])
            best = None
            for gs in range(a.gseeds):
                t0 = time.time(); print(f'{arm} G{h + 1} seed {gs}: {Dt.n} training / {Dv.n} inner-val letters', flush=True)
                st, rw, va, p0 = IG.train(Dt, Dv, 1 + gs, a.steps, a.reinit, a.dev, crippled=(arm == 'CRIPPLED')); sec = time.time() - t0
                print(f'  {a.steps} steps in {sec:.0f} s ({sec / a.steps * 1000:.0f} ms / step); moment p0 {np.round(p0, 4).tolist()}', flush=True)
                if best is None or abs(va - .5) < abs(best[2] - .5): best = (st, rw, va, gs)
            g = IG.load(best[0]); print(f'  chosen seed {best[3]} (inner-val acc {best[2]:.3f}); stop-rule critics on H = half {2 - h} ({DH.n} letters)', flush=True)
            out, fake, A, Rr = IS.half_lines(g, DH, None, 'cpu', 99, R, seeds); ck = IS.checks(DH, fake, A, Rr, (list(range(-1, 9)), IG.moment_p(DH).tolist()), g)      # the reference = real over NEAR 1 measured on H, as R_W is measured on real letters
            assert np.array_equal(np.rint(fake[:, :, ~DH.M[0]][0]), DH.host[0, 0][:, ~DH.M[0]]), 'outside M not byte-equal'
            for k, v in out.items(): Cs.setdefault(k, []).append(v)
            P_.append(DH.place); rows[f'G{h + 1}'] = dict(rows=best[1], checks=ck, half=words(out, DH.place))
            print(f'  half word: {rows[f"G{h + 1}"]["half"]["word"]}; gap share {rows[f"G{h + 1}"]["half"]["gap_share"]}; checks {json.dumps({k: ck[k] for k in ck if k in ("LOCATION_SEEKING", "MODE_COLLAPSE", "spread_ratio_s+1..s+4", "gate", "sigma_k")})}', flush=True)
        W = words({k: np.concatenate(v) for k, v in Cs.items()}, np.concatenate(P_)); res[arm] = dict(pooled=W, halves=rows)
        print(f'{arm} POOLED: ' + '; '.join(IS.fmt(k, v) for k, v in W['lines'].items()), flush=True)
        print(f'{arm} POOLED: floor {W["floor"]}; ' + IS.fmt('NO PAINT - floor', W['nopaint_minus_floor']) + '; ' + IS.fmt('G - floor', W['g_minus_floor']) + '; ' + IS.fmt('gap share', W['gap_share']) + f' -> {W["word"]}', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); print('DRY, MADE-UP DATA ONLY, MEANS NOTHING ABOUT REAL INK. saved', a.out)
words = IS.words
if __name__ == '__main__': main()
