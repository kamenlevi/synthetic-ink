"""doses_real1.py (lab scale128): what REAL1's machines really trained on, printed BEFORE any score (the judge 03:55:48, the checker 03:49:57). It opens no judged window, no score and no reader's answer: only the machines' own records, the filed masks and the training packs on this Mac.
  run LIST MASKS OUT511 [OUT512 OUT513]   OUT = the folder with FETCHED.json and T3__*.json of one start (order free; a missing start is said)
     1  the windows every machine stored, compared by md5 of scan and label: one difference = stop, no score may follow
     2  letters by strength (faint, middle, strong), bare spots and windows with letters, for every reader; the same at every start or stop
     3  the blank share: how much of a training crop shows nothing (closed or no papyrus), in letter crops and in bare crops, for every arm. Exact for today's and Paris 4's windows (their scan is here). For the new windows from the filed masks alone (their scan isn't here): a guess, places of letters taken as any visible px
  test LIST MASKS OUT                     the same on one machine's records, then with one md5 changed (must stop) and one letter count changed (must stop)"""
import sys, os, json, glob, collections, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real1 as R1
stop, Q = R1.stop, R1.Q; NAMES = ('faint', 'middle', 'strong')
def records(dirs):
    o = {}
    for d in dirs:
        F = json.load(open(f'{d}/FETCHED.json')); T = [json.load(open(f)) for f in sorted(glob.glob(f'{d}/T3__*__0B__s*.json')) if 'steplog' not in f]; s = {t['seed'] for t in T}; len(s) == 1 or stop(f'{d}: starts {s}'); s = s.pop(); s not in o or stop(f'start {s} twice'); o[s] = (F, {t['arm']: t for t in T})
    return dict(sorted(o.items()))
def same(M, pin):
    """compares the machines; returns the kept windows"""
    key = lambda r: (r.get('why', ''), r.get('md5_sv17_stored'), r.get('md5_t'), r.get('papyrus_allowed_px'), r.get('ink_allowed_px')); W = {s: {r['win']: key(r) for r in F['windows']} for s, (F, _) in M.items()}; a = next(iter(W))
    for s, (F, _) in M.items(): F['list'] == pin or stop(f'start {s} read another list'); F['code'] == next(iter(M.values()))[0]['code'] or stop(f'start {s} ran other code')
    for s in W:
        d = [n for n in set(W[a]) | set(W[s]) if W[a].get(n) != W[s].get(n)]; not d or stop(f'NO SCORE MAY FOLLOW: starts {a} and {s} differ in {len(d)} windows, first {sorted(d)[:3]}')
    G = [r for r in next(iter(M.values()))[0]['windows'] if not r['why']]; print(f"1  {len(M)} machines ({', '.join(map(str, M))}): the same {len(G)} stored windows, scan and label byte for byte; dropped {dict(collections.Counter(r['why'] for r in M[a][0]['windows'] if r['why']))}; pieces lost {M[a][0]['pieces_lost'] or 'none'}"); return G
def doses(M):
    P = {}; print('2  what each reader learned from (letters faint / middle / strong; bare spots; windows that gave letters)')
    for s, (_, T) in M.items():
        for a, t in T.items():
            for k, p in t['pools'].items(): q = (tuple(p['letters']), p['bare_spots'], p['windows_with_letters']); P.setdefault(k, q) == q or stop(f'NO SCORE MAY FOLLOW: {a} {s}: pool {k} differs')
    for a in R1.ARMS:
        st = [s for s, (_, T) in M.items() if a in T]; k = R1.ARMS[a]
        if not st: print(f'   {a:6s} trained at no start'); continue
        L = np.array([P[q][0] for q in k]); b = [P[q][1] for q in k]; print(f"   {a:6s} starts {st}: letters {' / '.join(map(str, L.sum(0)))} = {L.sum()} ({L.sum() / L[0].sum():.2f} x today), bare spots {sum(b):,} ({sum(b) / b[0]:.2f} x), windows with letters {' + '.join(str(P[q][2]) for q in k)}; loss {[round(M[s][1][a]['train_loss'], 3) for s in st]}; steps {sorted({M[s][1][a]['steps'] for s in st})}")
    return P
def crops(blank, lab, seeds, r, px, C, n):
    """blank share of n letter crops around px of `seeds` (flat indices), placed by the trainer's own function; lab: 0 bare, 1 ink, 255 ignore"""
    o = []
    for _ in range(4 * n):
        if len(o) == n: break
        c = C.spot(r, np.array(divmod(int(seeds[r.integers(len(seeds))]), px.HW)), px.TR, px.HW, lab, C.REACH['real'])
        if c: o.append(blank[c[0]:c[0] + px.TR, c[1]:c[1] + px.TR].mean())
    return o
def bare_spots(blank, lab, px):
    C = lambda a: np.pad(a.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); g = np.arange(0, px.HW - px.TR + 1, 8); box = lambda c: c[np.ix_(g + px.TR, g + px.TR)] - c[np.ix_(g, g + px.TR)] - c[np.ix_(g + px.TR, g)] + c[np.ix_(g, g)]; k = (box(C(lab == 1)) == 0) & (box(C(lab == 0)) >= .5 * px.TR ** 2); return box(C(blank))[k] / px.TR ** 2
def blanks(G, masks, P, M, each=24):
    R2, px, a2, torch = Q.frozen(); C = R2.C; r = np.random.default_rng(893995); mk = np.load(masks); L, B = {}, {}
    def pack(D, names):
        l, b = [], []
        for n in names:
            t, pap = D.T(n), D.P(n); lab = np.full(t.shape, 255, np.uint8); lab[px.allow_of(t, pap)] = 0; lab[(t >= 128) & pap] = 1; z = np.asarray(D.V(n)[14 - R1.L0]) == 0; q = np.flatnonzero(lab == 1); b += [bare_spots(z, lab, px)]; l += crops(z, lab, q, r, px, C, max(1, round(each * len(q) / 60000))) if len(q) > 300 else []
        return np.array(l), np.concatenate(b)
    D, tr, src = R1.pack0(a2, px, R2); L['now'], _ = pack(D, src); _, B['now'] = pack(D, tr)
    if 'p4' in P: DP = R2.A.Data(f'{Q.P4D}/kits/kit_P4B', 0); L['p4'], B['p4'] = pack(DP, DP.names)
    l, b = [], []
    for w in G:
        k = f"{w['seg']}_{w['y0']}_{w['x0']}"; may = np.unpackbits(mk[k], axis=-1).astype(bool) if k in mk.files else np.ones((px.HW, px.HW), bool); lab = np.where(may, 0, 255).astype(np.uint8); b.append(bare_spots(~may, lab, px)); q = np.flatnonzero(may); half = lab.copy(); half.ravel()[q[::2]] = 1; l += crops(~may, half, q, r, px, C, max(1, round(each * w['ink_allowed_px'] / 60000)))          # every other visible px counts as ink, so that only the masks decide which crops are allowed
    L['new'], B['new'] = np.array(l), np.concatenate(b); B['bare'] = B['new']; mix = np.diff(np.r_[0, px.CMIX, 1]); f = lambda v: f'{np.mean(v):.1%} (more than a tenth blank: {np.mean(np.asarray(v) > .1):.0%})'
    print('3  blank share of a training crop'); [print(f'   windows {k}: letter crops {f(L[k]) if k in L else "none"}, bare crops {f(B[k])}{" (from the masks alone)" if k in ("new", "bare") else ""}') for k in ('now', 'new', 'p4') if k in B]
    for a, k in R1.ARMS.items():
        if not any(a in T for _, T in M.values()): continue
        n = np.array([P[q][0] for q in k], float); s = n / n.sum(0); sb = np.array([P[q][1] for q in k], float); sb /= sb.sum(); let = sum(float((mix * s[i]).sum()) * np.mean(L[q]) for i, q in enumerate(k) if n[i].any()); print(f"   {a:6s} letter crops {let:.1%}, bare crops {sum(x * np.mean(B[q]) for x, q in zip(sb, k)):.1%} blank; its letter crops come from {', '.join(f'{q} {float((mix * s[i]).sum()):.0%}' for i, q in enumerate(k))}")
def cmd_run(lst, masks, *dirs): M = records(dirs); G = same(M, R1.md5f(lst)); P = doses(M); [print(f'   start {s} is NOT HERE') for s in R1.STARTS if s not in M]; blanks(G, masks, P, M)
def cmd_test(lst, masks, d):
    import copy; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); M = records([d]); s = next(iter(M)); M[s + 1] = copy.deepcopy(M[s]); G = same(M, R1.md5f(lst)); P = doses(M); blanks(G, masks, P, M); say('one machine twice: everything printed', len(G) > 0)
    def stops(f):
        try: f()
        except SystemExit as x: return 'NO SCORE MAY FOLLOW' in str(x)
        return False
    N = copy.deepcopy(M); next(w for w in N[s + 1][0]['windows'] if not w['why'])['md5_sv17_stored'] = '0' * 32; say('one stored window differs -> stop', stops(lambda: same(N, R1.md5f(lst)))); N = copy.deepcopy(M); next(iter(N[s + 1][1].values()))['pools']['now']['letters'][0] += 1; say('one letter more at one start -> stop', stops(lambda: doses(N))); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(run=cmd_run, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
