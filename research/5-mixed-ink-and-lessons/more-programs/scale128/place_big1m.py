"""place_big1m.py: when the maps-only machine c1222-big1m is home and whole, its files go beside the first machines' files (pod_out/c1222-big1-511/-512/-513/out/out) by hard link. Overwrites nothing: one name that is there already stops everything before the first link (the judge about 06:43). Then the one question the judge set beforehand (about 06:40): is HALF_H's second pass, made on the second card, bit for bit pass 1 of the first card? One unequal or missing window in HALF_H, of any start, and HALF_H leaves the read as a whole. No label, no letter, no score.
  place | test"""
import sys, os, json, subprocess
POD = 'LABS/first_painters/data/pod_out'; HERE = os.path.dirname(os.path.abspath(__file__)); ALL = ('.npy', '__pass1.json', '__pass2.json', '.json'); PLAN = {('RALLP_H', 512): ALL, ('HALF_H', 512): ALL, ('HALF_H', 511): ('__pass2.json',), ('HALF_H', 513): ('__pass2.json',)}
def place(pod, say=print):
    src = f'{pod}/c1222-big1m/out/out'; todo = []; half = True
    for (a, s), kinds in PLAN.items():
        f = [f'LOOK__{a}__s{s}{k}' for k in kinds]; miss = [x for x in f if not os.path.exists(f'{src}/{x}')]
        if miss:
            if a == 'RALLP_H': say(f'STOP: {miss} did not come home'); return None
            half = False; say(f'{a} {s}: not made ({miss[0]} ..)'); continue
        todo += [(f'{src}/{x}', f'{pod}/c1222-big1-{s}/out/out/{x}') for x in f]
    old = [t for _, t in todo if os.path.exists(t)]
    if old: say(f'STOP: {len(old)} names are there already, nothing was linked: {[os.path.basename(t) for t in old][:3]}'); return None
    [os.link(a, b) for a, b in todo]; say(f'{len(todo)} files linked beside the first machines, nothing overwritten')
    for a in ('RALLP_H', 'HALF_H'):
        for s in (511, 512, 513):
            j = [f'{pod}/c1222-big1-{s}/out/out/LOOK__{a}__s{s}__pass{p}.json' for p in '12']
            if not all(map(os.path.exists, j)): half = half and a != 'HALF_H'; say(f'{a} {s}: a pass is missing'); continue
            x, y = (json.load(open(f)) for f in j); x['weights'] == y['weights'] and set(x['windows']) == set(y['windows']) or sys.exit(f'REFUSED: {a} {s}: the two passes do not belong together'); off = sorted(k for k in x['windows'] if x['windows'][k] != y['windows'][k]); say(f"{a} {s}: {len(x['windows']) - len(off)} of {len(x['windows'])} windows bit for bit equal in both passes" + (f', NOT: {off}' if off else '')); half = half and not (a == 'HALF_H' and off)
    say('HALF_H STAYS: nine CHECK files' if half else 'HALF_H LEAVES THE READ AS A WHOLE: six CHECK files, none of HALF_H in HOME'); return half
def test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); q = lambda *a: None
    def world(d, bad=None, gone=None, old=None):
        for s in (511, 512, 513):
            o = f'{d}/c1222-big1-{s}/out/out'; os.makedirs(o)
            for a in ('RALLP_H', 'HALF_H'):
                if s == 512: continue
                for p in ('12' if a == 'RALLP_H' else '1'): json.dump(dict(weights=f'{a}{s}', windows={'000': 'x', '001': 'y'}), open(f'{o}/LOOK__{a}__s{s}__pass{p}.json', 'w'))
        src = f'{d}/c1222-big1m/out/out'; os.makedirs(src)
        for (a, s), kinds in PLAN.items():
            for k in kinds:
                f = f'LOOK__{a}__s{s}{k}'
                if f != gone: json.dump(dict(weights=f'{a}{s}', windows={'000': 'x', '001': 'z' if f == bad else 'y'}), open(f'{src}/{f}', 'w'))
        old and open(f'{d}/c1222-big1-512/out/out/{old}', 'w').write('old'); return d
    with tempfile.TemporaryDirectory() as t:
        a = world(f'{t}/a'); say('all equal: HALF_H stays, ten files linked', place(a, q) is True and os.path.samefile(f'{a}/c1222-big1m/out/out/LOOK__RALLP_H__s512.npy', f'{a}/c1222-big1-512/out/out/LOOK__RALLP_H__s512.npy') and os.path.exists(f'{a}/c1222-big1-513/out/out/LOOK__HALF_H__s513__pass2.json')); say('a second try overwrites nothing and stops', place(a, q) is None)
        say('one window of HALF_H 513 differs between the cards: HALF_H leaves', place(world(f'{t}/b', bad='LOOK__HALF_H__s513__pass2.json'), q) is False); say('no time for the last pass: HALF_H leaves', place(world(f'{t}/c', gone='LOOK__HALF_H__s513__pass2.json'), q) is False); say('one window of RALLP_H 512 differs: HALF_H stays, that window is made again here for every reader', place(world(f'{t}/d', bad='LOOK__RALLP_H__s512__pass2.json'), q) is True); say('RALLP_H 512 did not come home: stop', place(world(f'{t}/e', gone='LOOK__RALLP_H__s512.npy'), q) is None); f = world(f'{t}/f', old='LOOK__HALF_H__s512.json'); say('a name that is there already: stop before the first link', place(f, q) is None and not os.path.exists(f'{f}/c1222-big1-512/out/out/LOOK__RALLP_H__s512.npy'))
    print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__':
    if sys.argv[1] == 'test': test()
    subprocess.run([sys.executable, '-I', f'{HERE}/home_ok.py', f'{POD}/c1222-big1m']).returncode == 0 or sys.exit('REFUSED: c1222-big1m is not home and whole'); r = place(POD); sys.exit(4 if r is None else 0 if r else 6)
