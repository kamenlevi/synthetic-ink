"""mkpod_big1.py: pod_big1.py = pod_real1.py 2494db3d (runs on three machines tonight) with the text changes below, each of which must hit exactly once."""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/pod_real1.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '2494db3d8726473fa9c5d3cc95086e92'
def sub(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
sub(s[:s.index('import glob')], '''"""pod_big1.py KIT OUT MAX_MINUTES MANIFEST_MD5 NAME: ONE 107 M READER ON REAL1's REAL LETTERS, ON A RENTED GPU (lab scale128, the test page + A1, the judge's the test rules). One machine = one start (NAME = big_511, big_512, big_513).
Made by mkpod_big1.py from pod_real1.py 2494db3d with one addition: when the training has ended and its weights lie in OUT with their md5s printed, and only then, look.zip is unpacked and bigmap.py, a second program, maps whole windows with the end weights, REAL1's small reader of the same start (if the kit has it) and the halfway weights, each twice, the second time in a new process and in reverse order.
On the machine: training windows as for REAL1; for the maps scans and papyrus masks under numbers. No letter list, no label of a judged window, no name of one, no score, no 0211. If time is short the maps wait and the weights come home.
Back come only weights, maps, records and logs; every scan is deleted at the end."""
''')
sub("R = dict(job='real1'", "R = dict(job='big1'"); s = s.replace('RESULT_REAL1.json', 'RESULT_BIG1.json')
sub("    os.path.isdir(NEW) and shutil.rmtree(NEW)          # the scans fetched here\n", "    os.path.isdir(NEW) and shutil.rmtree(NEW)          # the scans fetched here\n    os.path.isdir(LK) and shutil.rmtree(LK)            # the windows to look at\n")
sub("PUT = []; NEW = '/nonexistent'", "PUT = []; NEW = LK = '/nonexistent'")
sub("if rc == 19: end('SLOW_HOST: the timed steps', 19)\n", """if rc == 19: end('SLOW_HOST: the timed steps', 19)
if rc == 0 and R['trained'] and os.path.exists(f'{KIT}/look.zip'):          # the judge (308): weights first, with their md5s; then the scans to look at; then a second program
    R['weights'] = {os.path.basename(p): md5(p) for p in sorted(glob.glob(f'{OUT}/out/*.pt'))}; save(); log('WEIGHTS SAVED', json.dumps(R['weights'])); LK = f'{ROOT}/big1_look'.replace('//', '/'); os.path.exists(LK) and end('FAIL_TREE: the look folder is there already', 14)
    for z in ('look.zip', 'rallp.zip'):
        if os.path.exists(f'{KIT}/{z}'):
            with zipfile.ZipFile(f'{KIT}/{z}') as q: q.extractall(LK)
    I = json.load(open(f'{LK}/INDEX.json')); bad = [n for n, h_ in I['md5'].items() if md5(f'{LK}/{n}') != h_]; log('LOOK', len(I['stats']), 'windows, files wrong', len(bad)); MAP = os.path.join(os.path.dirname(K2), 'bigmap.py'); R['maps'] = {}
    for tag, f, kind in ((f'RALLP_H__s{START}', f'{OUT}/out/T3__RALLP_H__0B__s{START}.pt', 'H'), (f'RALLP__s{START}', f'{LK}/RALLP_{START}.pt', 'S'), (f'HALF_H__s{START}', f'{OUT}/out/HALF__RALLP_H__0B__s{START}.pt', 'H')):
        if bad or not os.path.exists(f): R['maps'][tag] = 'not on the machine' if not bad else 'files differ'; continue
        need = 4 if kind == 'H' else 1
        for p in '12':
            if left() < need: R['maps'][tag] = f'no time for pass {p}'; break
            t = time.time()
            try: q = subprocess.run([PY, '-B', MAP, 'map', LK, f'{OUT}/out', tag, f, kind, p], cwd=os.path.dirname(MAP), env=ENV, timeout=max(5, left() * 60 - 20), stdout=open(f'{OUT}/logs/map.txt', 'a'), stderr=subprocess.STDOUT).returncode
            except subprocess.TimeoutExpired: q = 'timeout'
            need = 1.15 * (time.time() - t) / 60 + .3
            if q: R['maps'][tag] = f'pass {p}: {q}'; break
        else: R['maps'][tag] = subprocess.run([PY, '-B', MAP, 'same', f'{OUT}/out', tag], cwd=os.path.dirname(MAP), env=ENV, capture_output=True, text=True).stdout.strip()[-400:]
        log('MAP', tag, R['maps'][tag]); save()
""")
open(f'{H}/pod_big1.py', 'w').write(s); print('pod_big1.py', hashlib.md5(s.encode()).hexdigest())
