"""score_real64.py (lab realp4): the test page version 2 with its amendments 1 and 2, from REAL64's six weights to the word R64 - P0 on the 57 open windows of 0814. Processor only. Labels, tables and the interval come unchanged from lab scale128's score_real1s.py (36fb25fc) and what it imports; the way of reading from its seen576.py (704dcf0b): the final judge's 576 px tiles, blanked px filled with the papyrus's grey, mean and spread from papyrus px only.
  map ARM START PART      one reader's label-free maps -> HOME/SEEN__.., HOME/BUILT__.. (the same tiles as built, a print) and a record. PART = 0814 (57 windows, the word) or P4 (95 windows, a print), so that the word need not wait for the print
  tables GO PART          opens the labels, once. GO = a file with one line of the judge's holding 'REAL64 MAY BE READ' and this file's md5 -> HOME/<SET>.npz
  read                    the word (P4's print is added once its table is there); the word and the prints beside it
  test                    self-checks on made-up tables and papyrus
In the files R64 is called P16. RALLP_S stands beside from seen576.py's own maps, made the same way; REAL1S's older rows are quoted from their finished table as 'read with holes in view, 128 px crops', without any difference to R64.
SETS as in score_real1s.py: SCROLL_MOVED carries the word (0814's labels moved 8 px up and left for every reader); FAINT, STRONG, SCROLL_LIE, PARIS4 and the as-built maps are prints."""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; SC = 'LABS/scale128/code'; sys.path.insert(0, SC)
import re, json, glob, numpy as np, score_real1s as Q, read_big1 as RB, seen576 as F
S, stop, md5 = Q.S, Q.stop, Q.md5; ME = 'LABS/realp4'; JOB = f'{ME}/pod_out/c1222-real64'; HOME = 'DISK/prizes_renders/REALP4/real64_home'; HOME1 = 'DISK/Prizes/scale128_maps/real1s_home'; SEEN = 'DISK/Prizes/scale128_maps/seen576'
STARTS = (511, 512, 513); ARMS = ('P0', 'P16'); OLD = ('RBARE', 'RALL', 'RALLP', 'RALLP_S'); LEAST = (30, 6)
PINS = {f'{SC}/score_real1s.py': '36fb25fca7649f462158b6e56cd5519e', f'{SC}/score_big1.py': 'd994c042e64d3d1a8274a5ac5625ff4a', f'{SC}/read_big1.py': '4dd51096c235dbc26441c7cdf081a337', f'{SC}/seen576.py': '704dcf0b2416009669212e0281e17093'}; TRAINER = 'd87c3a4130b5896ee949c25ae7843fc5'; LIST = '0ca606db4f86c603294ff7256dc9fb84'; MOVE = '9'
WAY = 'tiles of 576 px, blanked px filled with grey, seenorm 3925f44c'; PARTS = {'0814': ('SCROLL_MOVED', 'FAINT_MOVED', 'STRONG_MOVED', 'SCROLL_LIE', 'SCROLL_MOVED_BUILT'), 'P4': ('PARIS4',)}
HELPS, HURTS, CLOSED, OPEN = 'MORE REAL LETTERS HELP', 'MORE REAL LETTERS HURT', 'CLOSED: less than +.03 from more letters of Paris 4 for this small reader', 'NOT SETTLED'
FAST = 'LABS/speed/check1'; ENGINE = {'fastcpu.py': '6213c65aa7f6f2dc736f7f442eea0729', 'fastcpu.dylib': 'c2bfad1ff8731e192f163eb4265431d6'}          # lab speed's faster processor code (the checker's PASS 09:45:57), for all six readers alike
def engine(): [md5(f'{FAST}/{n}') == m or stop(f'{n} changed') for n, m in ENGINE.items()]; sys.path.append(FAST); import fastcpu; fastcpu.__file__ == f'{FAST}/fastcpu.py' or stop('another fastcpu.py was loaded'); fastcpu.on(); return fastcpu
def pins(): [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]; F.E.pins()
def folder(job=JOB):
    """where the machine's results lie: big ones come home to T9 and RESULT_ON_T9.txt names the place"""
    f = glob.glob(f'{job}/**/RESULT_ON_T9.txt', recursive=True); roots = [job] + [m for q in f for m in re.findall(r'DISK/[^\s\'"]+', open(q).read())]
    d = sorted({os.path.dirname(os.path.realpath(p)) for r in roots for p in glob.glob(f'{r}/**/T3__P16__0B__s511.json', recursive=True)}); len(d) == 1 or stop(f'{len(d)} folders hold the readers, one is needed'); return d[0]
def record(j, a, s):
    """j: a reader's record -> its weights' md5; stops unless it is this rule's reader, trained to the end beside the other five"""
    j['arm'] == a and j['seed'] == s and j['steps'] == 19200 and j['code'] == TRAINER and j['net'] == 'HS' and j['cell'] == '0B' and j['left_out'] == {} and not j['look'] or stop(f'{a} {s}: not the reader of FILED_REAL64'); bool(j['share']) == (a == 'P16') or stop(f'{a} {s}: wrong share of Paris 4'); return j['weights']
def readers(out):
    """all six or none -> (arm, start) -> weights' md5"""
    J = {}
    for a in ARMS:
        for s in STARTS: f = f'{out}/T3__{a}__0B__s{s}'; os.path.exists(f + '.json') and os.path.exists(f + '.pt') or stop(f'{a} {s} is missing: the word needs all six'); J[a, s] = json.load(open(f + '.json')); md5(f + '.pt') == record(J[a, s], a, s) or stop(f'{a} {s}: the weights are not those of the record')
    for k in ('torch', 'device', 'code', 'p4'): len({json.dumps(j[k]) for j in J.values()}) == 1 or stop(f'the six do not share one {k}')
    p = {json.dumps(j['pools'], sort_keys=True) for j in J.values()}; len(p) == 1 or stop('the six do not share the pools'); F = json.load(open(f'{out}/FETCHED_P4.json')); F['list'] == LIST or stop('another list of windows'); print('windows fetched', {k: v for k, v in F.items() if isinstance(v, (int, float, str)) and len(str(v)) < 60}); return {k: j['weights'] for k, j in J.items()}
def look(): return json.load(open(f'{ME}/out/LOOK64.json'))          # path of lab scale128's unpacked look folder with KEY.json, and KEY.json's md5
def key(): L = look(); md5(f"{L['path']}/KEY.json") == L['key'] and L['path'] == F.E.LK or stop('KEY.json'); return json.load(open(f"{L['path']}/KEY.json"))
def windows(K, part): part in PARTS or stop('part'); return [int(k) for k in sorted(K) if K[k].startswith('P4_') == (part == 'P4')]
def cmd_map(a, s, part, *few):
    pins(); s = int(s); a in ARMS and s in STARTS or stop('reader'); out = folder(); W = readers(out); K = key(); t = f'{a}__s{s}__{part}'; os.makedirs(HOME, exist_ok=True); os.path.exists(f'{HOME}/MAP__{t}.json') and stop('there already'); import time; t0 = time.time(); SN, px, a2, torch = F.ready(); fc = engine(); net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(f'{out}/T3__{a}__0B__s{s}.pt', map_location='cpu', weights_only=True)); net.eval(); C = np.load(f'{F.E.PO}/LOOK__RALLP_S__s511.npy', mmap_mode='r'); I = json.load(open(f'{F.E.LK}/INDEX.json'))['stats']; todo = [int(x) for x in few] or windows(K, part); O = {k: np.lib.format.open_memmap(f'{HOME}/{k}__{t}.npy', 'w+', np.float16, (len(todo), 1024, 1024)) for k in ('SEEN', 'BUILT')}; two = {int(q) for q in np.random.default_rng(893998).choice(todo, min(2, len(todo)), replace=False)}; g = {}; n = 0
    for j, i in enumerate(todo):
        v = np.load(f'{F.E.LK}/w{i:03d}.npy'); b, c, m = F.tiles(net, torch, SN, v, I[i], np.isfinite(np.asarray(C[i]))); O['BUILT'][j], O['SEEN'][j] = b, c; n += m; print(f'{time.time() - t0:.0f}s window {i:03d}: {m} of 4 tiles hold a blanked px', flush=True)
        if i in two: g[f'{i:03d}'] = F.same(px, net, v, I[i], b); g[f'{i:03d}'] <= 1e-6 or stop(f"window {i}: not the answers of px.infer")
    [o.flush() for o in O.values()]; json.dump(dict(reader=a, start=s, windows=todo, part=part, way=WAY, maker=PINS[f'{SC}/seen576.py'], engine=ENGINE, calls=dict(fc.COUNT), weights=W[a, s], as_judge=g, tiles=n, sec=round(time.time() - t0), **{k: md5(f'{HOME}/{k}__{t}.npy') for k in O}), open(f'{HOME}/MAP__{t}.json', 'w')); print('MAPPED', t, len(todo), 'windows,', n, 'tiles read twice; against px.infer', g, fc.COUNT)
def mine(home, a, s, part, want, N):
    """my maps of one reader, both ways; stops unless they were made this way, from these weights, for every window N of that part"""
    t = f'{a}__s{s}__{part}'; J = json.load(open(f'{home}/MAP__{t}.json')); J['way'] == WAY and J['maker'] == PINS[f'{SC}/seen576.py'] and J['reader'] == a and J['start'] == s and J['engine'] == ENGINE and J['calls']['conv pytorch'] == 0 or stop(f'{t}: maps made another way'); J['weights'] == want or stop(f'{t}: maps of other weights'); J['part'] == part and J['windows'] == N and len(J['as_judge']) == 2 and max(J['as_judge'].values()) <= 1e-6 or stop(f'{t}: a window or the proof is missing'); all(md5(f'{home}/{k}__{t}.npy') == J[k] for k in ('SEEN', 'BUILT')) or stop(f'{t}: another map than the recorded one'); return [(lambda i, m=np.load(f'{home}/{k}__{t}.npy', mmap_mode='r'): np.asarray(m[N.index(i)])) for k in ('SEEN', 'BUILT')]
def theirs(s):
    """RALLP_S read the same way: seen576.py's own maps of 0814's 57 windows"""
    J = json.load(open(f'{SEEN}/SEEN576__RALLP_S__s{s}.json')); f = f'{SEEN}/SEEN576__RALLP_S__s{s}.npy'; W = [i for i, _ in F.E.windows()]; J['code'] == PINS[f'{SC}/seen576.py'] and J['windows'] == W and md5(f) == J['SEEN576'] or stop(f'RALLP_S {s}: other maps'); m = np.load(f, mmap_mode='r'); return lambda i: np.asarray(m[W.index(i)])
def allowed(go, me): l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'REAL64 MAY BE READ' in q and me in q]; len(l) == 1 or stop("not exactly one line of the judge's with REAL64 MAY BE READ and this file's md5")
def cmd_tables(go, part):
    allowed(go, md5(os.path.abspath(__file__))); pins(); K = key(); N = windows(K, part); any(os.path.exists(f'{HOME}/{q}.npz') for q in PARTS[part]) and stop('scored already'); W = readers(folder()); V = {}; B = {}
    for (a, s), w in W.items(): V[f'{a}__s{s}'], B[f'{a}__s{s}'] = mine(HOME, a, s, part, w, N)
    if part == '0814': V.update({f'RALLP_S__s{s}': theirs(s) for s in STARTS})
    T = Q.truths({f'{i:03d}': K[f'{i:03d}'] for i in N})
    for q in PARTS[part]: r = S.table(B if q.endswith('BUILT') else V, *T[q.replace('_BUILT', '')]); np.savez(f'{HOME}/{q}.npz', **r); print(q, r['windows'], 'windows,', len(r['place']), 'places,', len(set(r['seg'])), 'pieces |', md5(f'{HOME}/{q}.npz'))
def word(q, starts, left):
    """q = (difference, half width at 95 %) -> the rule's words; HELPS and CLOSED can come together"""
    lo, hi = q[0] - q[1], q[0] + q[1]
    if hi < 0: return HURTS + '; ' + CLOSED
    w = [HELPS] if lo > 0 and min(starts) > 0 and min(left.values()) > 0 else []; w += [CLOSED] if hi < .03 else []
    return '; '.join(w) or OPEN + f' (a gain of up to {hi:+.3f} is not excluded)' + (' above 0, but one start or one piece carries it' if lo > 0 else '')
def one(f, key, carries=False, say=print):
    Z = np.load(f); R = Z['reader'].astype(str).tolist(); A, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(A).all() and len(set(pl)) == len(pl) or stop('a value is missing, or a place comes twice'); V = {a: np.array([A[R.index(f'{a}|{s}')] for s in STARTS]) for a in ARMS + ('RALLP_S',) if all(f'{a}|{s}' in R for s in STARTS)}; all(a in V for a in ARMS) or stop('a start is missing: no word'); nm = lambda a: 'R64' if a == 'P16' else a
    d = lambda a, b: RB.gap(V[a], V[b], seg, [V[a], V[b]], 1); say(f'\n{key}: {len(pl)} places on {len(set(seg))} pieces; how often ink beats bare papyrus (.5 = guessing). SECOND LOOK'); [say(f'   {nm(a):8s} {V[a].mean():.4f}   starts {np.round(V[a].mean(1), 4).tolist()}') for a in ('RALLP_S', 'P0', 'P16') if a in V]
    q = d('P16', 'P0'); D = V['P16'] - V['P0']; st = D.mean(1).round(4).tolist(); left = {str(k): round(float(D.mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; w = None; say(f'R64 - P0: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}] (95 %); by start {st}; with one piece left out {left}')
    if carries: w = 'TOO FEW PLACES FOR A WORD' if len(pl) < LEAST[0] or len(set(seg)) < LEAST[1] else word(q, D.mean(1).tolist(), {k: float(D.mean(0)[seg != k].mean()) for k in set(seg)}); say('WORD: ' + w)
    if 'RALLP_S' in V: h = d('P16', 'RALLP_S'); say(f'   beside, no word: R64 - RALLP_S {h[0]:+.4f} [{h[0] - h[1]:+.4f}, {h[0] + h[1]:+.4f}] (read the same way; they differ in more than the number of letters: pools, mix, machine)')
    return q, left, w
def cmd_read(home=HOME):
    o = one(f'{home}/SCROLL_MOVED.npz', 'SCROLL (0814, labels moved 8 px for every reader)', True); print('\nBESIDE, WITHOUT A WORD:'); [one(f'{home}/{q}.npz', q + (' = as built, 576 px tiles, blanked px at 0, no repair' if q.endswith('BUILT') else '')) for q in PARTS['0814'][1:]]; os.path.exists(f'{home}/PARIS4.npz') and (one(f'{home}/PARIS4.npz', 'PARIS4'), print("PARIS4: R64 learned from this scroll, so a gain there says little."))
    Z = np.load(f'{HOME1}/SCROLL_MOVED.npz'); R = Z['reader'].astype(str); print('REAL1S on the same 57 windows, READ WITH HOLES IN VIEW, 128 px crops; no difference to R64 may be taken:', {a: round(float(Z['auc'][[r.startswith(a + '|') for r in R]].mean()), 4) for a in OLD}); return o
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); none = lambda *x: None; g = np.random.default_rng(64); seg = np.repeat([f's{i}' for i in range(7)], (4, 3, 15, 2, 5, 3, 7)); pl = np.array([f'p{i}' for i in range(39)])
    def halt(f):
        try: f(); return ''
        except SystemExit as e: return str(e)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        def table(name, gain, sp=.02, ss=.004, drop=None, cut=39):
            n = [f'{a}|{s}' for a in ARMS + ('RALLP_S',) for s in STARTS]; q = g.normal(0, sp, 39); A = np.array([.65 + (gain + q if r[:3] == 'P16' else 0) + g.normal(0, ss) + g.normal(0, .01, 39) for r in n]); k = [i for i, r in enumerate(n) if r != drop]; np.savez(f'{d}/{name}.npz', auc=A[k][:, :cut], reader=np.array(n)[k], place=pl[:cut], seg=seg[:cut]); return f'{d}/{name}.npz'
        w = lambda *a, **k: one(table('t', *a, **k), 't', True, none)[2]; say('a planted +.08 is HELPS, a planted -.08 is HURTS', w(.08) == HELPS and w(-.08).startswith(HURTS)); say('no gain and little noise is CLOSED, never HELPS', w(0., sp=.005, ss=.001) == CLOSED); say('a small sure gain is HELPS and CLOSED at once', w(.015, sp=.003, ss=.0005) == HELPS + '; ' + CLOSED); many = [w(.02, ss=.03) for _ in range(200)]; c = [np.mean([x.startswith(OPEN) for x in many]), np.mean([HELPS in x for x in many]), np.mean([CLOSED in x for x in many])]; say(f'much noise (.03 a start), a true +.02, 200 made-up tables: NOT SETTLED {c[0]:.0%}, HELPS {c[1]:.0%}, CLOSED {c[2]:.0%}; most must be NOT SETTLED', c[0] > .75); say('a lost start: no word', 'start is missing' in halt(lambda: w(.08, drop='P0|512'))); say('too few places: no word', w(.08, cut=20).startswith('TOO FEW')); a = one(table('t', .05), 't', True, none); f = np.load(f'{d}/t.npz'); R = f['reader'].tolist(); X, Y = (np.array([f['auc'][R.index(f'{q}|{s}')] for s in STARTS]) for q in ('P16', 'P0')); import read_real1 as R1; say("the interval is the filed gap() of read_real1.py to the last digit", np.allclose(a[0], R1.gap(X, Y, seg, [X, Y]), atol=1e-12))
        say('above 0 in the mean, but one start below: no HELPS', HELPS not in word((.03, .02), (.05, .05, -.01), dict(a=.02)) and HELPS not in word((.03, .02), (.03, .03, .03), dict(a=-.001, b=.04)))
        j = dict(arm='P16', seed=512, steps=19200, code=TRAINER, net='HS', cell='0B', left_out={}, look=False, share=dict(letters=[0., .4, .4], bare=.5), weights='1' * 32); bad = [halt(lambda q=q: record({**j, **q}, 'P16', 512)) for q in (dict(steps=2), dict(seed=511), dict(code='0' * 32), dict(net='HS + 10 M'), dict(share=0), dict(arm='P0'), dict(left_out={'P16_511': 'time'}))]; say('the right record passes; fewer steps, another start, code, size, share, arm or a lost arm each stop', record(j, 'P16', 512) == '1' * 32 and all(bad))
        o = f'{d}/job/out/out'; os.makedirs(o); say('no readers at home: stop', '0 folders' in halt(lambda: folder(f'{d}/job'))); open(f'{o}/T3__P16__0B__s511.json', 'w').write('{}'); say('the folder with the readers is found; missing ones stop', folder(f'{d}/job') == os.path.realpath(o) and 'missing' in halt(lambda: readers(o)))
        import hashlib
        def six(**q):
            for a in ARMS:
                for s in STARTS: b = f'{a}{s}'.encode(); open(f'{o}/T3__{a}__0B__s{s}.pt', 'wb').write(b); json.dump({**j, 'arm': a, 'seed': s, 'share': j['share'] if a == 'P16' else 0, 'weights': hashlib.md5(b).hexdigest(), 'torch': '2', 'device': 'cuda', 'p4': 'x', 'pools': {}, **(q if (a, s) == ('P0', 513) else {})}, open(f'{o}/T3__{a}__0B__s{s}.json', 'w'))
            json.dump(dict(list=LIST), open(f'{o}/FETCHED_P4.json', 'w')); return readers(o)
        say('six good records on disk pass; other weights, another torch or another pack in one of them stop', len(six()) == 6 and all(halt(lambda q=q: six(**q)) for q in (dict(weights='0' * 32), dict(torch='3'), dict(p4='y'), dict(pools=dict(a=1)))))
        go, me = f'{d}/go', 'a' * 32; line = f"2026-12-22 09:00:00 [the judge] -> lab realp4: REAL64 MAY BE READ {me}\n"; res = []
        for t in (line, line.replace('[the judge]', '[lab realp4]'), line * 2, line.replace(me, 'b' * 32)): open(go, 'w').write(t); res.append(halt(lambda: allowed(go, me)))
        say("only one line of the judge's with this file's md5 opens the labels", res[0] == '' and all(res[1:]))
    pins(); K = key(); say("lab scale128's windows are at their place: 57 of 0814 and 95 of Paris 4", len(K) == 152 and windows(K, '0814') == [i for i, _ in F.E.windows()] and len(windows(K, '0814')) == 57 and len(windows(K, 'P4')) == 95)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        def put(**q):
            t = 'P16__s512__0814'; m = g.normal(0, 1, (4, 8, 8)).astype(np.float16); [np.save(f'{d}/{k}__{t}.npy', m + n) for n, k in enumerate(('SEEN', 'BUILT'))]; json.dump({**dict(reader='P16', start=512, part='0814', windows=[3, 5, 8, 9], way=WAY, maker=PINS[f'{SC}/seen576.py'], engine=ENGINE, calls={'conv pytorch': 0}, weights='1' * 32, as_judge={'000': 0., '001': 1e-7}), **{k: md5(f'{d}/{k}__{t}.npy') for k in ('SEEN', 'BUILT')}, **q}, open(f'{d}/MAP__{t}.json', 'w')); return m, mine(d, 'P16', 512, '0814', '1' * 32, [3, 5, 8, 9])
        m, v = put(); say('my own maps come back, both ways; maps made another way, of other weights, with a lost window, without the proof or changed since: stop', np.array_equal(v[0](8), m[2]) and np.array_equal(v[1](8), (m + 1)[2]) and all(halt(lambda q=q: put(**q)) for q in (dict(way='128 px crops'), dict(maker='0' * 32), dict(engine={}), dict(calls={'conv pytorch': 3}), dict(weights='2' * 32), dict(windows=[3, 5, 8]), dict(part='P4'), dict(as_judge={}), dict(as_judge={'000': 1e-3, '001': 0.}), dict(SEEN='0' * 32))))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(map=cmd_map, tables=cmd_tables, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
