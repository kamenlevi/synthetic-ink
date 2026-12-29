"""read3b.py ce4e2b34 with the word NOT SETTLED of the test rules, for the commands letters and ink. THE REPAIRED READERS, readings of PLAN_REPAIR.md. Each once.
  seal WEIGHTS SEAL.json ARM                       ARM = RB or XB, cell 1B, seeds 131-134
  paint PACK SPLIT3 INKROOT W_XB SEAL_XB W_XS L3_SEAL RESULT.json --device D [--go F] [--n 320] [--dry]
      is today's paint still LEARNED by the repaired reader? Painted crops of 1A's half (read_learn3d's own draw 7878), .068; XB against XS of the same seeds, the same crops. Never a result on real ink
  letters PACK PAIRS_P2 SPLIT3 W_RB SEAL_RB OUT --test rules FILE --test rules-md5 M --device D [--go F]
      proof3d.py's scorer byte for byte, net HB. REFUSES unless the test rules file has that md5 and names RB, 1B and PAIRS_P2 ((105): real 0814 letters only with a test rules that names them)
  ink OUT_RB SEAL_RB OUT_RP RP_SEAL_1B RESULT.json
      the test rules: YARD_LINES_S1's 392 letters of 1A's half (PAIRS_P2 set H1A, target in the own window) without FZ_SEEN16; no other letter is scored at all. INK = tgtink - tgtfill, YARD's INK_C; places as proof3d, 97.5 % ends; repaired against RP 1B's filed usual scores, paired by letter and seed
      WORDS: READS REAL INK | NO WORSE THAN TODAY (repaired - today's, lower end above -.02) | LOSES | MORE PLACE (PLACE WITHOUT INK's difference, lower end above 0). PASS = the first two and no MORE PLACE. Beside: AT ITS PLACE, FILL ALONE, OWN MINUS OWN FILL"""
import argparse, hashlib, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, train3b as B, read_learn3d as RL, proof3d as R3; T3, G, A = B.T3, B.G, B.A; stop = RL.stop; SC = 'PHerc0814'; SEEDS = B.SEEDS['1B'][:4]; SEEN = f'{os.path.dirname(os.path.dirname(os.path.dirname(H)))}/data/teach/FZ_SEEN16.json'
PAIRS = SEEN.replace('FZ_SEEN16.json', 'away/PAIRS_P2.npz'); md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); names = lambda arm: [f'T3__{arm}__1B__s{s}' for s in SEEDS]
def seal(w, out, arm):
    arm in ('RB', 'XB') or stop('arm'); os.path.exists(out) and stop('a seal exists'); R, one = {}, set()
    for n in names(arm):
        f = f'{w}/{n}'; os.path.exists(f + '.json') and os.path.exists(f + '.pt') or stop(f'{n} is missing'); J = json.load(open(f + '.json')); (f"T3__{J['arm']}__{J['cell']}__s{J['seed']}", J['net']) == (n, 'HB') and md5(f + '.pt') == J['weights'] and J['code'] == B.code() or stop(f'{n}: record, weights or code differ'); R[n] = J['weights']; one.add(json.dumps([J['split'], J['steps'], J['dry'], J['device'], J['gpu'], J['torch'], J['precision']], sort_keys=True))
    len(one) == 1 or stop('runs differ in split, length, card, torch or precision'); q = json.loads(one.pop()); json.dump(dict(arms=[arm], net='HB', weights=R, split=q[0], steps=q[1], dry=q[2], gpu=q[4]), open(out, 'w'), indent=1); print('LIST_ec5', len(R), md5(out), 'DRY' if q[2] else '')
def paint(a):
    os.path.exists(a.result) and stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); Z = {'XB': json.load(open(a.sealb)), 'XS': json.load(open(a.sealx))}; all(a.dry or z['steps'] == T3.STEPS and not z['dry'] for z in Z.values()) or stop('a dry or short set'); all(md5(a.split) == z['split'] for z in Z.values()) or stop('other split'); cg5, px, a2, run = A.frozen(); B.add(px, a2); B.stem3.full_precision(); import torch; torch.set_num_threads(4); cv2.setNumThreads(1); sp = json.load(open(a.split)); F, g = RL.crops(a, px, a2, '1A', SC, sp); V = {}
    for arm, w, net in (('XB', a.wb, 'HB'), ('XS', a.wx, 'HS')):
        V[arm] = []
        for n in names(arm):
            md5(f'{w}/{n}.pt') == Z[arm]['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[net]); m.load_state_dict(torch.load(f'{w}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); au = lambda k: np.array([G.auc(x, q[1]) for x, q in zip(np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in F[b:b + 8]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(F), 8)]), F)])
            with torch.no_grad(): V[arm].append(au(0) - au(2))
        V[arm] = np.stack(V[arm])
    ln = lambda v: f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'; w_ = lambda v: 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'; O = {k: G.add([V[k]], [g])[:2] for k in V}; d = G.add([V['XB'] - V['XS']], [g])[:2]; word = 'LOSES' if d[0] + d[1] < 0 else 'NO WORSE' if d[0] - d[1] > -.02 else 'OPEN'
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}PAINT, cell 1B on 1A's crops, {len(set(g))} places, 95 %: repaired {ln(O['XB'])} {w_(O['XB'])} | today's {ln(O['XS'])} {w_(O['XS'])} | repaired - today's {ln(d)} {word}"); json.dump(dict(XB=O['XB'], XS=O['XS'], diff=d, word=[w_(O['XB']), word], dry=a.dry, reader=md5(os.path.abspath(__file__))), open(a.result, 'w'), indent=1, default=float); np.savez(a.result[:-5] + '_crops.npz', g=g, **V)
def mine(Q):
    """the letters (109) names: H1A, fold 1, target in the own window, not among the 16 seen"""
    k = (Q['set'] == 'H1A') & (Q['rows'][:, 0] == 1) & (Q['rows'][:, 3] == Q['rows'][:, 9]); k.sum() == 392 or stop(f'{k.sum()} letters instead of 392'); s = json.load(open(SEEN))['letters']; return k & ~np.isin(np.arange(len(k)), s)
def named(pairs, out):
    """a copy of the list in which every letter that isn't named belongs to a set no reader reads here ('NO', or 'SEL' as before, which lies in another part of the pack)"""
    md5(pairs) == '430880904b5ddf7fbf5dec4229f95ae8' or stop('another letter list'); Q = dict(np.load(pairs)); k = mine(Q); Q['set'] = np.where(k | (Q['set'] == 'SEL'), Q['set'], 'NO'); f = f'{out}/PAIRS_NAMED.npz'; np.savez(f, **Q); print(int(k.sum()), 'letters are named and will be scored'); return f
def letters(a):
    os.path.exists(a.filed) and md5(a.filed) == a.filed_md5 or stop('no test rules with this md5'); t = open(a.filed).read(); all(x in t for x in ('repaired readers', 'cell 1B', 'PAIRS_P2', 'FZ_SEEN16', '392 letters')) or stop('the test rules does not name the repaired readers of cell 1B and these letters'); Z = json.load(open(a.seal)); Z['arms'] == ['RB'] and not Z['dry'] or stop('sealed RB readers only'); R3.READS = dict(SEL=(), H1A=('1B',), H1B=(), NO=()); T3.NET = 'HB'; old = T3.stem3.add; T3.stem3.add = lambda px, a2: (setattr(T3.stem3, 'add', old), B.add(px, a2))[1]; z = dict(Z, arms=['RP']); s = f'{a.out}/seal_as_RP.json'; os.makedirs(a.out, exist_ok=True); json.dump(z, open(s, 'w')); a.pairs = named(a.pairs, a.out); a.seal, a.dev, a.limit, a.dry = s, None, None, False; R3.score(a); json.dump(dict(reader=md5(os.path.abspath(__file__)), filed=a.filed_md5, seal=md5(s)), open(f'{a.out}/LETTERS.json', 'w'))
def ink(ob, sb, op, sp, res):
    os.path.exists(res) and stop('read once already'); J = json.load(open(f'{ob}/LETTERS.json')); J['reader'] == md5(os.path.abspath(__file__)) or stop('scores of another program'); z = json.load(open(f'{ob}/seal_as_RP.json')); z['weights'] == json.load(open(sb))['weights'] or stop('another seal'); Q = np.load(PAIRS); k = np.flatnonzero(mine(Q)); R3.LINES['OWN MINUS OWN FILL'] = ('own', 'ownfill', 1); X, U = R3.load(ob, f'{ob}/seal_as_RP.json'), R3.load(op, sp); sorted(X['1B']) == sorted(U['1B']) == list(SEEDS) or stop('other seeds'); D = {}
    def cut(z):
        q = {int(l): i for i, l in enumerate(z['letter'])}; i = np.array([q[int(l)] for l in k]); return dict(X=z['X'][:, i], letter=z['letter'][i], b=z['b'][i], comp=z['comp'][i], set=z['set'][i], same=z['same'][i])
    for s in SEEDS:
        x, u = cut(X['1B'][s]), cut(U['1B'][s]); all(np.array_equal(x[q], u[q]) for q in ('letter', 'b', 'comp', 'same')) or stop('letters differ'); X['1B'][s], U['1B'][s], D[s] = x, u, dict(u, X=x['X'] - u['X'])
    print(f"REPAIRED AGAINST TODAY'S READERS, trained on real letters, cell 1B, real 0814 letters of 1A's half moved away from their place; 97.5 % ends. {R3.TAG}"); O = {}; I = 'INK AWAY FROM PLACE'
    for l in (I, 'PLACE WITHOUT INK', 'AT ITS PLACE', 'FILL ALONE', 'OWN MINUS OWN FILL'):
        for t, q in (('repaired', X), ("today's", U), ("repaired - today's", {'1B': D})): p, n, d = R3.table(q, l); r = R3.est(n, d); O[f'{l} | {t}'] = r[:3]; print(f"  {l}, {t}: {int(n.sum())} letters, {len(p)} places: {R3.ln(r)}{'' if l in (I, 'PLACE WITHOUT INK') else '  (report-only)'}")
    f, d, p = O[f'{I} | repaired'], O[f"{I} | repaired - today's"], O["PLACE WITHOUT INK | repaired - today's"]; w = dict(reads=f[0] - f[1] > 0, no_worse=d[0] - d[1] > -.02, loses=d[0] + d[1] < 0, more_place=p[0] - p[1] > 0); O['words'] = w; O['pass'] = bool(w['reads'] and w['no_worse'] and not w['more_place']); O['not_settled'] = bool(w['reads'] and not w['no_worse'] and not w['loses'] and not w['more_place'])
    print("  beside, today's readers with the window's own fixed numbers (YARD INK_W, all 392 letters): +.0529 [+.0217, +.0841]\n  WORDS:", ' | '.join([('READS REAL INK' if w['reads'] else 'NOT SHOWN TO READ REAL INK'), ('NO WORSE THAN TODAY' if w['no_worse'] else 'NOT SHOWN TO BE NO WORSE')] + ['LOSES'] * w['loses'] + ['MORE PLACE: the route stops for an audit'] * w['more_place']), '| POD A', 'PASSES' if O['pass'] else 'NOT SETTLED: no pass, no stop, one follow-up ((110) 2)' if O['not_settled'] else 'DOES NOT PASS'); json.dump(O | dict(code=J), open(res, 'w'), indent=1, default=bool)
if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'seal': seal(*sys.argv[2:5])
    elif c == 'ink': ink(*sys.argv[2:7])
    elif c in ('paint', 'letters'):
        p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('pack', 'split', 'ink', 'wb', 'sealb', 'wx', 'sealx', 'result') if c == 'paint' else ('pack', 'pairs', 'split', 'weights', 'seal', 'out'))]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); p.add_argument('--test rules', default=''); p.add_argument('--test rules-md5', default=''); (paint if c == 'paint' else letters)(p.parse_args())
    else: stop('seal, paint, letters or ink')
