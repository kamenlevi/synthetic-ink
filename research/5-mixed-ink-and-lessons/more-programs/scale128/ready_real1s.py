"""ready_real1s.py HOME: before any letter is opened for REAL1S: the six CHECK files the words need (RALLP_S and RALLP, three starts) and the six for prints only (RALL, RBARE). A missing or failed one of the first six stops; a missing one of the others is named. Same demands as ready_big1.py: ok = true, reader and start right, two windows within .001, at most one window in five unequal, every unequal window made here for every reader that has a check file. Exit 0 only if the read may go on. `test` tries it on made-up files."""
import sys, os, json
S = (511, 512, 513); NEED = ('RALLP_S', 'RALLP'); PRINT = ('RALL', 'RBARE'); N = 152
def ready(home, say=print):
    bad = []; off = set(); have = []; gone = []
    for a in NEED + PRINT:
        for s in S:
            f = f'{home}/CHECK__{a}__s{s}.json'
            if not os.path.exists(f): (bad if a in NEED else gone).append(f'{a} {s}: no check file'); say(f'MISSING {a} {s}'); continue
            J = json.load(open(f)); u = [int(x) for x in J['not_equal']]; off |= set(u); two = J['two']; ok = J['ok'] is True and J['reader'] == a and J['start'] == s and len(two) == 2 and max(two.values()) <= 1e-3; have.append((a, s)); say(f"{'PASS' if ok else 'FAIL'} {a} {s}: weights {J['weights'][:8]}, {N - len(u)} of {N} windows equal in both passes, unequal {u}, this processor against the card {({k: f'{v:.1e}' for k, v in two.items()})}"); ok or bad.append(f'{a} {s}: check failed'); len(u) * 5 > N and bad.append(f'{a} {s}: more than one window in five unequal, stop and go to the judge')
    if off:
        import numpy as np
        for a, s in have: h = f'{home}/here/LOOK__{a}__s{s}.npy'; H = np.load(h, mmap_mode='r') if os.path.exists(h) else None; m = [i for i in sorted(off) if H is None or not np.isfinite(H[i]).any()]; m and bad.append(f'{a} {s}: windows {m} not made here yet')
    say(f'windows unequal for any reader: {sorted(off)}'); gone and say('ONLY PRINTS ARE LOST: ' + '; '.join(gone)); say('READY' if not bad else 'NOT READY: ' + '; '.join(bad)); return not bad
def test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); q = lambda *a: None
    with tempfile.TemporaryDirectory() as d:
        def put(a, s, **k): json.dump(dict(dict(reader=a, start=s, weights='0' * 32, not_equal=[], two={'001': 1e-5, '100': 1e-6}, ok=True, map='1'), **k), open(f'{d}/CHECK__{a}__s{s}.json', 'w'))
        [put(a, s) for a in NEED + PRINT for s in S]; say('twelve good checks: ready', ready(d, q)); os.remove(f'{d}/CHECK__RBARE__s513.json'); out = []; say('a print reader missing: ready, and it is named', ready(d, lambda t: out.append(t)) and any('ONLY PRINTS ARE LOST: RBARE 513' in t for t in out)); os.remove(f'{d}/CHECK__RALLP__s512.json'); say('RALLP 512 missing: stop', not ready(d, q)); put('RALLP', 512, ok=False); say('RALLP 512 failed: stop', not ready(d, q)); put('RALLP', 512, start=511); say("another start's check: stop", not ready(d, q)); put('RALLP', 512); put('RALL', 511, ok=False); say('a print reader that failed its check: stop too, because something is wrong with the maps', not ready(d, q)); put('RALL', 511, not_equal=['007']); say('an unequal window not made here: stop', not ready(d, q)); put('RALL', 511, not_equal=[f'{i:03d}' for i in range(31)]); say('31 of 152 unequal: stop', not ready(d, q)); put('RALL', 511); say('good again: ready', ready(d, q))
    print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test() if sys.argv[1:] == ['test'] else sys.exit(0 if ready(sys.argv[1]) else 1)
