"""
  0B side = CASE 4 as filed (seal ec0807bf): RQ 511-514 from CASE3CPU_scores (906be021, seal 78f83e74), XQ3 511-514 from CASE4CPU_scores (5e8ac7c6, seal ec0807bf). Not re-scored.
  0A side = RQ-0A (pod3d_rq 0bcea4ee, train3arms14 ad45f354) + XQ3-0A (pod3d_xq3 88565b88, train3arms15 ebc6a6be) on the COMPLETE PAIRS of seeds 501-504 (a seed counts only if both arms finished),
            scored here on cell 0A's test letters, which must equal LETTERS_ROUTEB's 0A ids (796 letters on 50 places; 0139 612 / 41, 00P2 184 / 9, 0814 40 / 2), in (188)'s form:
            one detached process per weight, threads 3, CPU; the anchor MB s511 re-scored on 0B's letters must equal MR2CPU BITWISE. A weight never scores a letter whose window its cell trained on ((231) 2b (iv)).
  STATISTICS (as case 3's est, stratified by cell): letter value = mean over the cell's seeds of (XQ3 - RQ) of the same seed; place mean; place weight sqrt(letters); ONE weighted mean over the places of both cells
            (no place is in both); range = 2.5 / 97.5 % of 4000 draws (rng 59) that resample, cell by cell (0B, then 0A), the cell's seed pairs and then its places. With one cell it is read_mix.est bit for bit.
  PRIMARY ((231) 2b 2): XQ3 - RQ (ii) on the IN-DOMAIN 0139 letters of both cells (78 places, 1 251 letters). AHEAD (lower end > 0) = PAINT ADDS AT EQUAL REAL EXPOSURE, BEHIND (upper end < 0) =
            PAINT HURTS AT EQUAL REAL EXPOSURE, else NO DIFFERENCE SHOWN; (196)(C) TRAINABLE if the lower end > -.02. Words only if both cells' CONTROLS pass.
  TAGS (flag, never change the word): SPLIT (0139 alone vs 00P2 alone, pooled, as case 4); BARE-FIRING (pooled XQ3 - RQ on bare NEAR sites of the primary letters, AHEAD);
            SEED-SENSITIVE (any leave-one-seed-pair-out line, 4 per cell with the other cell whole, has another word).
  (231)(1) fallback on the 0A complete pairs: 3-4 full words, count disclosed; 2 words tagged '0A: 2 PAIRS'; 1 descriptive only; 0 nothing new.
  BESIDE WITH WORDS (none changes the primary): 0A alone 0139 = THE FRESH HALF; the primary WITHOUT V2-TEST-segment letters ((233) a1bf581b, 997 letters / 63 places); 0B alone 0139 and 0B alone all scrolls (seen at (215)); all scrolls pooled (90 places); 00P2 alone pooled (12 places, OUT-OF-DOMAIN).
  BESIDE, NO WORD: 0814 apart pooled; each seed alone per cell (0139); S_XQ3, MDS80, XQ3 - MB on 0B only, as filed in CASE4CPU (MB-0A not funded).
  CHECKS, any fail = STOP before a line: (i) 0B alone reproduces CASE4CPU bitwise (decider, SPLIT 0139 / 00P2, 4 seed lines, 4 leave-out lines, BARE-FIRING, XQ3 - MB, the TAGS line);
            ESTP on one cell == read_mix.est; (ii) both cells' letters == LETTERS_ROUTEB ids; the 0B scores' seals == ec0807bf / 78f83e74.

  read_cpu4 seal  ROOTS MIX_ROOT MR2_SEAL JOINT_SEAL OUT_SEAL --seeds 501,502,503,504
  read_cpu4 score PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu4 read  PACK SPLIT3 SHARES SEAL PARTDIR OUT --of N --test rules F --test rules-md5 M"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b')
import read_cpu2 as C2; R.md5(os.path.join(H, 'read_cpu2.py')) == 'f68e1e7c633fc3a24e16cba7a87b28f7' or R.stop('read_cpu2.py is not f68e1e7c')
T = 'LABS/first_painters/data/teach'
M2S, M2SEAL, JSEAL = '30f3bff40ca86d4fdcf75c5863535829', '0be634d1a1464431a29457dfbf6fe174', '8bbb08658d05f557a4ade696775b9b8c'
M2P0 = (f'{T}/cpuread_parts/part_0of4.npz', '67914a2c9ab4d5bb19404438694946e8'); SEAL4, SEAL3 = 'ec0807bfbeeb665fc618c80b59ff75bb', '78f83e745bcae725ecaf7f08c473f7b3'
RQS = (f'{T}/case3/CASE3CPU_scores.npz', '906be021c7c264b572b552a0dbcb41b4'); X4S = (f'{T}/case4/CASE4CPU_scores.npz', '5e8ac7c64b11a106d13f358b745540e9')
C4J, C4L = (f'{T}/case4/CASE4CPU.json', '0719000095741a65da2d129755fccbb7'), (f'{T}/case4/CASE4CPU.log', 'd870ab7a29c6efe4d0589586298c4877')
LIDS = (f'{T}/routeb/LETTERS_ROUTEB.json', '183764900bdd3ad99fd1fe058589bee0'); V2F = ('LABS/TUNERS/data/FRESH_SPLIT_14A.json', '04d3afa8790fbd696d191a317fb468b3'); MANF = ('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json', 'd5f670278f7ac87e060b37027d1c19a0')
TRAIN = {'RQ': 'ad45f354370af78dffeb6cef6012b374', 'XQ3': 'ebc6a6be7d5ffe8c0af8f39e4d5925c3'}; ARMS = ('RQ', 'XQ3'); S0B, S0A = (511, 512, 513, 514), (501, 502, 503, 504)
AN = 'T3__MB__0B__s511'; nm = lambda x, c, s: f'T3__{x}__{c}__s{s}'; ME = lambda: R.md5(os.path.abspath(__file__)); I39, I2 = 'PHerc0139', 'PHerc0500P2'
def chk(f): R.md5(f[0]) == f[1] or R.stop(f'{os.path.basename(f[0])} is not {f[1][:8]}'); return f[0]
def v2flags(L):
    """(233) a1bf581b: True where the letter's window lies on a FRESH_SPLIT_14A TEST segment (MANIFEST_V5 seg)"""
    v2 = {w['seg'] for w in json.load(open(chk(V2F)))['windows'] if w['part'] == 'TEST'}; M = {w['win']: w['seg'] for w in json.load(open(chk(MANF)))['windows']}; return np.array([M[str(e['n'])] in v2 for e in L])
def ids(P, L): return [[str(e['n']), [int(v) for v in e['own']], str(e['place']), str(e['scroll'])] for e in L]
def refuse(n, P, L, split):
    """(231) 2b (iv): a weight scores only letters whose windows its own cell never trained on, and only with letters() of its own cell"""
    cell = n.split('__')[2]; R.CELL == cell or R.stop(f'{n}: letters are cell {R.CELL}, the weight is cell {cell}'); tr = set(json.load(open(split))['cells'][cell]['train'])
    bad = sorted({P.names[e['w']] for e in L if P.names[e['w']] in tr}); bad and R.stop(f'{n}: {len(bad)} letter windows are in its cell\'s training ({bad[:3]}): refused')
def seal(a):
    os.path.exists(a.out_seal) and R.stop('a seal exists'); R.md5(a.m2seal) == M2SEAL or R.stop('not MR2_SEAL 0be634d1'); R.md5(a.jseal) == JSEAL or R.stop('not JOINT_SEAL 8bbb0865')
    Z2, ZJ = json.load(open(a.m2seal)), json.load(open(a.jseal)); JB, cb = C2.rec(a.mixroot, AN); JB['weights'] == Z2['weights'][AN] or R.stop('anchor record differs from MR2_SEAL'); W = {AN: Z2['weights'][AN]}
    SS = tuple(sorted(int(q) for q in a.seeds.split(','))); len(SS) >= 1 and len(set(SS)) == len(SS) and set(SS) <= set(S0A) or R.stop('--seeds: complete pairs, a subset of 501-504')
    for x in ARMS:
        for s in SS:
            n = nm(x, '0A', s); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing: a sealed seed must be a COMPLETE pair ((231)(1))'); J, c = C2.rec(r, n)
            (J['arm'], J['cell'], J['seed'], J['net']) == (x, '0A', s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == TRAIN[x] and (J['split'], J['steps'], J['dry']) == (ZJ['split'], ZJ['steps'], False) or R.stop(f'{n}: record, weights, trainer, split, length or dry differ')
            all(c.get(k) == v for k, v in cb.items()) or R.stop(f'{n}: a code / dial md5 differs from the anchor ((182) /255)'); W[n] = J['weights']
    json.dump(dict(routeb=True, filed='231 ee4a0399', seeds0A=list(SS), seeds0B=list(S0B), weights=W, split=ZJ['split'], steps=ZJ['steps'], dry=False, train=TRAIN, shared=cb, mr2_scores=M2S, rq0b=RQS[1], xq30b=X4S[1], case4_seal=SEAL4, letter_ids=LIDS[1], when=time.strftime('%F %T')), open(a.out_seal, 'w'), indent=1)
    print('LIST_ec5', len(W), 'weights (anchor + RQ / XQ3 on the complete 0A pairs', list(SS), ')', R.md5(a.out_seal))
def names(Z): return [AN] + sorted(n for n in Z['weights'] if n != AN)
def common(a):
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('routeb') and Z.get('mr2_scores') == M2S and Z.get('letter_ids') == LIDS[1] and not Z['dry'] and len(Z['weights']) == a.of == 1 + 2 * len(Z['seeds0A']) or R.stop("not route B's seal, or --of is not its weight count (one weight a part)")
    R.md5(a.split) == Z['split'] or R.stop('other split'); return Z
def score(a, n, f):
    os.path.exists(f) and R.stop('scored once already'); cell = n.split('__')[2]; R.CELL = cell; P, L, C = R.letters(a.pack, a.split, a.shares, False); print('cell', cell, 'letters:', C, '|', os.path.basename(f), ':', n, flush=True)
    ids(P, L) == json.load(open(chk(LIDS)))[cell]['ids'] or R.stop(f'cell {cell}: letters differ from LETTERS_ROUTEB by id'); refuse(n, P, L, a.split)
    a.device = 'cpu'; Z = json.load(open(a.seal)); S = RA.score3(a, P, L, dict(Z, weights={n: Z['weights'][n]})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), cell=cell, seal=R.md5(a.seal), code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, flush=True)
def estp(parts, nb=4000):
    """parts: [(val (seeds, letters), place)] in the order 0B, 0A. One cell = read_mix.est exactly. -> value, lo, hi, places"""
    Q = []
    for val, place in parts: pl, g = np.unique(place, return_inverse=True); nl = np.bincount(g, minlength=len(pl)); Q.append((val, g, len(pl), np.sqrt(nl), np.maximum(nl, 1)))
    f = lambda vs, wps: sum((q[3] * wp * (np.bincount(q[1], v, q[2]) / q[4])).sum() for q, v, wp in zip(Q, vs, wps)) / sum((q[3] * wp).sum() for q, wp in zip(Q, wps))
    v = f([np.nanmean(q[0], 0) for q in Q], [np.ones(q[2]) for q in Q]); rng = np.random.default_rng(59); B = []
    for _ in range(nb):
        vs, wps = [], []
        for q in Q: vs.append(np.nanmean(q[0][rng.integers(0, len(q[0]), len(q[0]))], 0)); wps.append(np.bincount(rng.integers(0, q[2], q[2]), minlength=q[2]))
        B.append(f(vs, wps))
    lo, hi = np.percentile(B, [2.5, 97.5]); return float(v), float(lo), float(hi), sum(q[2] for q in Q)
it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
def repro0B(L, S, C4, log):
    """(231) 2b (i): case 4's lines on 0B alone, read_cpu3x's line() form, from the saved scores; -> [(tag, mine, filed, equal)], tags line equal"""
    pl, sc = np.array([e['place'] for e in L]), np.array([str(e['scroll']) for e in L]); dec = np.isin(sc, R.DEC); G = lambda x, fn, ss=S0B: np.array([[fn(S[nm(x, '0B', s)][i], i) for i in range(len(L))] for s in ss])
    d = G('XQ3', it) - G('RQ', it); rows, W = [], {}
    def ln(tag, val, sel):
        k = sel & np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl[k]); fx = C4['x'][tag]; rows.append((tag, (v, lo, hi, n), (fx['value'], fx['lo'], fx['hi'], fx['places']), (v, lo, hi, n) == (fx['value'], fx['lo'], fx['hi'], fx['places']))); W[tag] = ah(lo, hi)
    ln('DECIDER: XQ3 - RQ (ii) all faint letters', d, dec)
    for s_ in R.DEC: ln(f'SPLIT: XQ3 - RQ (ii), {s_} alone', d, dec & (sc == s_))
    for j, s in enumerate(S0B): ln(f'SEED {s} alone: XQ3 - RQ (ii)', d[j:j + 1], dec)
    for j, s in enumerate(S0B): ln(f'LEAVE OUT seed {s}: XQ3 - RQ (ii)', np.delete(d, j, 0), dec)
    ln('BARE-FIRING: XQ3 - RQ mean score on bare NEAR sites, (ii) letters', G('XQ3', bare) - G('RQ', bare), dec); ln('BESIDE, no word: XQ3 - MB (ii) all faint letters', G('XQ3', it) - G('MB', it), dec)
    w0 = W['DECIDER: XQ3 - RQ (ii) all faint letters']; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}; ws = [W[f'SPLIT: XQ3 - RQ (ii), {s_} alone'] for s_ in R.DEC]
    split = any(w == opp.get(w0) for w in ws) or set(ws) >= {'AHEAD', 'BEHIND'}; ss = any(W[f'LEAVE OUT seed {s}: XQ3 - RQ (ii)'] != w0 for s in S0B); bf = W['BARE-FIRING: XQ3 - RQ mean score on bare NEAR sites, (ii) letters'] == 'AHEAD'
    tl = f'TAGS XQ3 - RQ: SPLIT {bool(split)}; SEED-SENSITIVE {bool(ss)}; BARE-FIRING {bf}'; return rows, (tl in log.splitlines()), tl
def lines_b(cells, NS, out, JX):
    """cells: {'0B'|'0A': dict(L=letters, S={name: [(own, mean NEAR, [NEAR])]}, seeds=(...))}; appends lines to out, values to JX"""
    D = {}
    for c, K in cells.items():
        L = K['L']; D[c] = dict(pl=np.array([f'{c}:{e["place"]}' for e in L]), sc=np.array([str(e['scroll']) for e in L]), seeds=tuple(K['seeds']), v2=np.asarray(K['v2']) if 'v2' in K else np.zeros(len(L), bool), coin=np.random.default_rng(6464).random(len(L)) < .5,
                                G=lambda x, fn, K=K, c=c, L=L: np.array([[fn(K['S'][nm(x, c, s)][i], i) for i in range(len(L))] for s in K['seeds']]))
    def put(tag, v, lo, hi, n, k, w=''): JX[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=k, word=w); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {k} letters on {n} places' + (f' -> {w}' if w else ''))
    def pooled(tag, vals, sels, word=False):
        ps = []
        for c in vals:
            k = sels[c] & np.isfinite(vals[c]).all(0)
            if k.sum() and len(set(D[c]['pl'][k])) >= 3: ps.append((vals[c][:, k], D[c]['pl'][k]))
            elif k.sum(): out.append(f'  ({tag}: cell {c} has under 3 places here and is left out)')
        if not ps: out.append(f'{tag}: too few'); JX[tag] = None; return None
        v, lo, hi, n = estp(ps); w = ah(lo, hi) if word else ''; put(tag, v, lo, hi, n, int(sum(p[0].shape[1] for p in ps)), w); return v, lo, hi, w
    S39 = {c: D[c]['sc'] == I39 for c in D}; DEC = {c: np.isin(D[c]['sc'], R.DEC) for c in D}; diff = {c: D[c]['G']('XQ3', it) - D[c]['G']('RQ', it) for c in D}
    shuf = lambda c: (lambda q, i: (q[1] - q[0]) if D[c]['coin'][i] else (q[0] - q[1])); ok = True
    for c in D:
        ca = pooled(f'CONTROL (a) {c}: RQ alone INTACT (ii)', {c: D[c]['G']('RQ', it)}, DEC); cb_ = pooled(f'CONTROL (b) {c}: XQ3 - RQ, letter and NEAR swapped by a coin', {c: D[c]['G']('XQ3', shuf(c)) - D[c]['G']('RQ', shuf(c))}, DEC)
        ok = ok and ca is not None and ca[1] > 0 and cb_ is not None and cb_[1] <= 0 <= cb_[2]
    out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); JX['controls_pass'] = ok; words = ok and NS >= 2
    W2 = {'AHEAD': 'PAINT ADDS AT EQUAL REAL EXPOSURE', 'BEHIND': 'PAINT HURTS AT EQUAL REAL EXPOSURE', 'NO DIFFERENCE SHOWN': 'NO DIFFERENCE SHOWN'}
    q = pooled('PRIMARY (231): XQ3 - RQ (ii), 0139 letters, POOLED 0B + 0A', diff, S39, words)
    if q and words: out.append(f'  WORD: {W2[q[3]]}; (196)(C): {"TRAINABLE" if q[1] > -.02 else "NOT SHOWN TRAINABLE"}{"; HELPS" if q[3] == "AHEAD" else ""}' + ('; 0A: 2 PAIRS' if NS == 2 else ''))
    if NS == 1: out.append('(231)(1): 1 complete 0A pair: the pooled lines are DESCRIPTIVE ONLY; no word, no (196)(C) grade, no tag check; (215) stands for 0B')
    w0 = q[3] if q else None; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}
    ws = {s_: pooled(f'SPLIT: XQ3 - RQ (ii), {s_} alone, pooled' + (' (OUT-OF-DOMAIN: no reader trained on a 00P2 window)' if s_ == I2 else ''), diff, {c: D[c]['sc'] == s_ for c in D}, words) for s_ in R.DEC}
    split = any(w and w[3] == opp.get(w0) for w in ws.values()) or {w[3] for w in ws.values() if w} >= {'AHEAD', 'BEHIND'}; loo = []
    for c in D:
        if len(D[c]['seeds']) < 2: continue
        for j, s in enumerate(D[c]['seeds']): loo.append(pooled(f'LEAVE OUT {c} pair {s} (other cell whole): XQ3 - RQ (ii), 0139, pooled', {d: (np.delete(diff[d], j, 0) if d == c else diff[d]) for d in D}, S39, words))
    ss = any(w and w[3] != w0 for w in loo)
    bw = pooled('BARE-FIRING: XQ3 - RQ mean score on bare NEAR sites, 0139 letters, pooled', {c: D[c]['G']('XQ3', bare) - D[c]['G']('RQ', bare) for c in D}, S39, words); bf = bool(bw and bw[3] == 'AHEAD')
    out.append(f'TAGS (primary): SPLIT {bool(split)}; SEED-SENSITIVE {bool(ss)} ({len(loo)} leave-one-pair-out lines); BARE-FIRING {bf}' + ('; 0A: 2 PAIRS' if NS == 2 else '') + ('; a TAGGED AHEAD goes to the judge' if w0 == 'AHEAD' and (split or ss or bf) else '')); JX['tags'] = dict(split=bool(split), seed_sensitive=bool(ss), bare_firing=bf, loo=len(loo))
    out.append('BESIDE, WITH WORDS (none changes the primary word):')
    if '0A' in D: pooled('BESIDE: 0A alone, 0139 = THE FRESH HALF: XQ3 - RQ (ii)', {'0A': diff['0A']}, S39, words)
    pooled('BESIDE: 0B alone, 0139 (seen at (215)): XQ3 - RQ (ii)', {'0B': diff['0B']}, S39, words); pooled('BESIDE: 0B alone, all scrolls (= (215)\'s decider): XQ3 - RQ (ii)', {'0B': diff['0B']}, DEC, words)
    pooled('BESIDE: primary WITHOUT V2-TEST-segment letters ((233)): XQ3 - RQ (ii), 0139, pooled', diff, {c: S39[c] & ~D[c]['v2'] for c in D}, words)
    pooled('BESIDE: all scrolls pooled (0139 + 00P2): XQ3 - RQ (ii)', diff, DEC, words); pooled('BESIDE: 00P2 alone, pooled, OUT-OF-DOMAIN: XQ3 - RQ (ii)', diff, {c: D[c]['sc'] == I2 for c in D}, words)
    out.append('BESIDE, NO WORD:'); pooled('BESIDE, no word: PHerc0814 apart, pooled: XQ3 - RQ (ii)', diff, {c: D[c]['sc'] == R.APART for c in D})
    for c in D:
        for j, s in enumerate(D[c]['seeds']): pooled(f'BESIDE, no word: {c} seed {s} alone: XQ3 - RQ (ii), 0139', {c: diff[c][j:j + 1]}, S39)
    return D, diff
def honesty(NS, SS): return f'HONESTY ((231) 2b 6): 37 of the 78 primary places (0B) were read at (215) for this same contrast; the pooled design and the per-scroll rule were filed before that read. The interval resamples places and seed pairs within each cell; SEED-SENSITIVE guards seed spread (0B seed 513 alone read -.0193). 0A: {NS} complete pairs {list(SS)}. CAVEATS BY HALF ((232) 3): the 0A half (FRESH HALF) is fresh for the READERS but NOT for the PAINT\'s design: FE3\'s design numbers (E4 frame and shares, G5 area, G6 .44, G8 / G9 dose and depth bands) were measured on TR2 (i) = letters of 0A\'s test windows; the 0B half is design-clean but was read at (215). V2 TEST letters stay ((233)); the V2-free line is beside.'
def read(a):
    Z = common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already')
    LET = str(np.load(chk(M2P0))['letters']); LI = json.load(open(chk(LIDS))); Sf, seen, parts = {k: {} for k in RA.OFFS}, [], []; NM = names(Z)
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f); n_ = json.loads(str(Q['names']))
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 or R.stop(f'part {i}: code, seal, device or threads differ')
        n_ == [NM[i]] or R.stop(f'part {i}: not its weight'); str(Q['cell']) == NM[i].split('__')[2] or R.stop(f'part {i}: wrong cell')
        str(Q['cell']) == '0A' or str(Q['letters']) == LET or R.stop('anchor part: letters stamp differs from MR2CPU')
        seen += n_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in Sf: Sf[k] |= {n: Sq[k][n] for n in n_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the weights exactly once')
    SJ = json.loads(str(np.load(chk((f'{T}/MR2CPU_scores.npz', M2S)))['S'])); ae = all(Sf[k][AN] == SJ[k][AN] for k in Sf)
    print(f'ANCHOR: {AN} scored now vs MR2CPU: ' + ('BITWISE EQUAL' if ae else 'DIFFERENT'), flush=True); ae or R.stop('the anchor differs from MR2CPU: no line')
    qz, xz = np.load(chk(RQS)), np.load(chk(X4S)); str(qz['seal']) == SEAL3 and str(xz['seal']) == SEAL4 or R.stop('0B scores do not come from seals 78f83e74 / ec0807bf')
    SQ, SX = json.loads(str(qz['S'])), json.loads(str(xz['S'])); C4 = json.load(open(chk(C4J))); log4 = open(chk(C4L)).read(); C4['x']['seeds']['n'] == 4 or R.stop('case 4 was not read on 4 seeds')
    R.CELL = '0B'; P, L0B, C0B = R.letters(a.pack, a.split, a.shares, False); json.dumps(C0B) == LET and ids(P, L0B) == LI['0B']['ids'] or R.stop('0B letters differ from MR2CPU / LETTERS_ROUTEB')
    R.CELL = '0A'; P, L0A, C0A = R.letters(a.pack, a.split, a.shares, False); ids(P, L0A) == LI['0A']['ids'] or R.stop('0A letters differ from LETTERS_ROUTEB by id')
    S0 = {n: v for n, v in SQ['SINGLE'].items() if '__RQ__0B__' in n} | {n: v for n, v in SX['SINGLE'].items() if '__XQ3__0B__' in n}
    rows, tq, tl = repro0B(L0B, S0 | {AN.replace('511', str(s)): SJ['SINGLE'][AN.replace('511', str(s))] for s in S0B}, C4, log4); rp = all(r[3] for r in rows) and tq
    out = [f'REPRO (231) 2b (i): 0B alone vs CASE4CPU, {sum(r[3] for r in rows)} / {len(rows)} lines bitwise equal; TAGS line "{tl}" ' + ('in CASE4CPU.log' if tq else 'NOT in CASE4CPU.log') + (': PASS' if rp else ': FAIL')]
    out += [f'  {"=" if r[3] else "DIFFERENT"} {r[0]}: {r[1][0]:+.6f} [{r[1][1]:+.6f}, {r[1][2]:+.6f}]' for r in rows]
    d0 = np.array([[it(S0[nm('XQ3', '0B', s)][i], i) - it(S0[nm('RQ', '0B', s)][i], i) for i in range(len(L0B))] for s in S0B]); k = np.isin(np.array([str(e['scroll']) for e in L0B]), R.DEC) & np.isfinite(d0).all(0)
    plb = np.array([e['place'] for e in L0B])[k]; e1 = estp([(d0[:, k], plb)]) == R.est(d0[:, k], plb); out.append(f'ESTP CHECK: the pooled estimator on 0B alone equals read_mix.est: {e1}')
    rp and e1 or (print('\n'.join(out)), R.stop('REPRO or ESTP check failed: no line'))
    SS = tuple(Z['seeds0A']); NS = len(SS); MISS = [q for q in S0A if q not in SS]
    out = [f'ROUTE B ((231) ee4a0399): 0B = case 4 as filed (seal ec0807bf, seeds {list(S0B)}); 0A = {NS} complete pairs {list(SS)}' + (f' (lost: {MISS})' if MISS else '') + {4: '', 3: ' (3 pairs: full words, count disclosed)', 2: "; 2 PAIRS: words tagged '0A: 2 PAIRS'", 1: '; 1 PAIR: DESCRIPTIVE ONLY'}[NS],
           'COVERAGE (training real pool by scroll): 0B 0139 51 + 0814 3; 0A 0139 50 + 0814 8; no 00P2 window in either', f'PARTS: {parts}'] + out
    cells = {'0B': dict(L=L0B, S=S0, seeds=S0B, v2=v2flags(L0B)), '0A': dict(L=L0A, S={n: Sf['SINGLE'][n] for n in Sf['SINGLE'] if '__0A__' in n}, seeds=SS, v2=v2flags(L0A))}; JX = {}; lines_b(cells, NS, out, JX)
    s4, xm = C4['x']['S_XQ3'], C4['x']['BESIDE, no word: XQ3 - MB (ii) all faint letters']
    out.append(f'BESIDE, no word, 0B only, as filed in CASE4CPU: S_XQ3 {s4["value"]:+.3f} [{s4["lo"]:+.3f}, {s4["hi"]:+.3f}], MDS80 {s4.get("mds80", float("nan")):.2f}; XQ3 - MB (ii) {xm["value"]:+.4f} [{xm["lo"]:+.4f}, {xm["hi"]:+.4f}]. Not computed on 0A (MB-0A not funded).')
    out.append(honesty(NS, SS)); out.append('diagnostic status: RQ / MIX arms are diagnostics, not (112) candidates, not in (176)(g)')
    np.savez(a.out + '_scores.npz', S=json.dumps({kk: {n: Sf[kk][n] for n in Sf[kk] if '__0A__' in n} for kk in Sf}), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts))
    print('\n'.join(out)); json.dump(dict(x=JX, seal=R.md5(a.seal), code=ME(), device='cpu', parts=parts, seeds0A=list(SS), repro=rp), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd')
    if c == 'seal': [p.add_argument(x) for x in ('roots', 'mixroot', 'm2seal', 'jseal', 'out_seal')]; p.add_argument('--seeds', default='501,502,503,504'); seal(p.parse_args()); sys.exit()
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c == 'score' else ('pack', 'split', 'shares', 'seal', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    if c == 'score': Z = common(a); 0 <= a.part < a.of or R.stop('part out of range'); score(a, names(Z)[a.part], f'{a.partdir}/part_{a.part}of{a.of}.npz')
    elif c == 'read': read(a)
    else: R.stop('seal | score | read')
