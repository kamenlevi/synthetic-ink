"""ready_big1.py HOME: the judge's conditions 1 and 2 of 22 Dec 06:04:00, before any letter is opened: nine CHECK files (three readers, three starts), ok = true in each, two windows compared in each, and no reader with more than one window in five unequal. Prints the nine lines and the windows that were unequal for any reader, with whether each was made again here for all nine. Exit 0 only if everything holds. `test` tries it on made-up files."""
import sys, os, json
S = (511, 512, 513); A = ('RALLP_H', 'RALLP', 'HALF_H'); N = 152
def ready(home, say=print):
    bad = []; off = set()
    for a in A:
        for s in S:
            f = f'{home}/CHECK__{a}__s{s}.json'
            if not os.path.exists(f): bad.append(f'{a} {s}: no check file'); say(f'MISSING {a} {s}'); continue
            J = json.load(open(f)); u = [int(x) for x in J['not_equal']]; off |= set(u); two = J['two']; ok = J['ok'] is True and J['reader'] == a and J['start'] == s and len(two) == 2 and max(two.values()) <= 1e-3; say(f"{'PASS' if ok else 'FAIL'} {a} {s}: weights {J['weights'][:8]}, {N - len(u)} of {N} windows equal in both passes, unequal {u}, this processor against the card {({k: f'{v:.1e}' for k, v in two.items()})}"); ok or bad.append(f'{a} {s}: check failed')
            len(u) * 5 > N and bad.append(f'{a} {s}: more than one window in five unequal, stop and go to the judge')
    if off:
        import numpy as np
        for a in A:
            for s in S:
                h = f'{home}/here/LOOK__{a}__s{s}.npy'; H = np.load(h, mmap_mode='r') if os.path.exists(h) else None; m = [i for i in sorted(off) if H is None or not np.isfinite(H[i]).any()]; m and bad.append(f'{a} {s}: windows {m} not made here yet')
    say(f'windows unequal for any reader: {sorted(off)}'); say('READY' if not bad else 'NOT READY: ' + '; '.join(bad)); return not bad
def test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); q = lambda *a: None
    with tempfile.TemporaryDirectory() as d:
        def put(a, s, **k): json.dump(dict(dict(reader=a, start=s, weights='0' * 32, not_equal=[], two={'001': 1e-5, '100': 1e-6}, ok=True, map='1'), **k), open(f'{d}/CHECK__{a}__s{s}.json', 'w'))
        [put(a, s) for a in A for s in S]; say('nine good checks: ready', ready(d, q)); os.remove(f'{d}/CHECK__HALF_H__s512.json'); say('one check file missing: stop', not ready(d, q)); put('HALF_H', 512, ok=False); say('one failed: stop', not ready(d, q)); put('HALF_H', 512, two={'001': 1e-5}); say('only one window compared: stop', not ready(d, q)); put('HALF_H', 512, start=511); say("another start's check in its place: stop", not ready(d, q)); put('HALF_H', 512, not_equal=['007']); say('an unequal window not made here: stop', not ready(d, q)); put('HALF_H', 512, not_equal=[f'{i:03d}' for i in range(31)]); say('31 of 152 unequal: stop', not ready(d, q)); put('HALF_H', 512); say('good again: ready', ready(d, q))
    print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test() if sys.argv[1:] == ['test'] else sys.exit(0 if ready(sys.argv[1]) else 1)
