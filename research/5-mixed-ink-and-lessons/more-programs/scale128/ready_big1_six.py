"""ready_big1_six.py HOME: ready_big1.py 2cae9068 for the case that HALF_H leaves the read as a whole (the judge 22 Dec, about 06:40): six CHECK files (RALLP_H and RALLP, three starts), every other condition as there, and nothing of HALF_H may lie in HOME, because score_big1.py's 'tables' takes swaps from every CHECK file it finds. `test` tries it on made-up files."""
import sys, os, json, ready_big1 as R
R.A = ('RALLP_H', 'RALLP')
def ready(home, say=print):
    q = sorted(f for _, _, fs in os.walk(home) for f in fs if 'HALF_H' in f)
    if q: say(f'NOT READY: HALF_H lies in HOME: {q}'); return False
    say('HALF_H has left the read: six files are asked for'); return R.ready(home, say)
def test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); q = lambda *a: None
    with tempfile.TemporaryDirectory() as d:
        def put(a, s, **k): json.dump(dict(dict(reader=a, start=s, weights='0' * 32, not_equal=[], two={'001': 1e-5, '100': 1e-6}, ok=True, map='1'), **k), open(f'{d}/CHECK__{a}__s{s}.json', 'w'))
        [put(a, s) for a in R.A for s in R.S]; say('six good checks: ready', ready(d, q)); put('HALF_H', 511); say('a check of HALF_H in HOME: stop', not ready(d, q)); os.remove(f'{d}/CHECK__HALF_H__s511.json'); os.makedirs(f'{d}/here'); open(f'{d}/here/LOOK__HALF_H__s511.npy', 'w').write(''); say('a map of HALF_H deeper in HOME: stop', not ready(d, q)); os.remove(f'{d}/here/LOOK__HALF_H__s511.npy'); os.remove(f'{d}/CHECK__RALLP_H__s512.json'); say('one of the six missing: stop', not ready(d, q)); put('RALLP_H', 512, ok=False); say('one failed: stop', not ready(d, q)); put('RALLP_H', 512, not_equal=['007']); say('an unequal window not made here: stop', not ready(d, q)); put('RALLP_H', 512); say('good again: ready', ready(d, q))
    print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test() if sys.argv[1:] == ['test'] else sys.exit(0 if ready(sys.argv[1]) else 1)
