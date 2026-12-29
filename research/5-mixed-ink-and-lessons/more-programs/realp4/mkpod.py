"""mkpod.py: pod_real2.py = lab scale128's pod_real1.py (md5 pinned) with the named changes below, each applied exactly once."""
import hashlib, sys
S = 'LABS/scale128/code/pod_real1.py'; s = open(S).read(); hashlib.md5(s.encode()).hexdigest() == '2494db3d8726473fa9c5d3cc95086e92' or sys.exit('pod_real1.py changed')
def r(a, b, n=1):
    global s
    s.count(a) == n or sys.exit(f'{s.count(a)} x {a[:80]}'); s = s.replace(a, b)
i = s.index('"""', 3) + 3; s = '''"""pod_real2.py KIT OUT MAX_MINUTES MANIFEST_MD5 NAME: PARIS 4's REAL LETTERS AT SCALE ON A RENTED GPU (lab realp4, the test page). One machine = one start (real2_511 ..): all arms side by side, one download.
Made by mkpod.py from lab scale128's pod_real1.py 2494db3d. Changes: (1) 12 cores, 40 GB of memory and 125 GB of disk or it stops; (2) before anything big it measures the download for 40 s and stops if the machine is too slow; (3) p4pack.py fetches and packs the listed public Paris 4 windows, or copies a ready pack (P4_READY); no new 0139 windows; (4) real2.py trains; (5) that pack is deleted at the end too, its list with md5s comes back.
TRAINING ONLY. No letter list, no scoring window, no score, no lock line is in the kit. No 0211 scan."""''' + s[i:]
r("os.environ.get('MINCORES', '9')) if DRY else 9", "os.environ.get('MINCORES', '12')) if DRY else 12"); r("job='real1'", "job='real2'"); r("RESULT_REAL1.json", "RESULT_REAL2.json")
r("    os.path.isdir(NEW) and shutil.rmtree(NEW)          # the scans fetched here\n", "    [shutil.rmtree(q) for q in (NEW, P4N) if os.path.isdir(q)]          # the scans fetched here\n"); r("PUT = []; NEW = '/nonexistent'", "PUT = []; NEW = P4N = '/nonexistent'")
r("if R['cores'] < MINCORES: end('SLOW_HOST: too few cores', 19)\n", '''if R['cores'] < MINCORES: end('SLOW_HOST: too few cores', 19)
def memory():
    
    n = []
    for f in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try: n.append(int(open(f).read()) / 1e9)
        except (OSError, ValueError): pass
    try: n.append(int(open('/proc/meminfo').read().split()[1]) / 1e6)
    except OSError: pass
    return min(n) if n else 0
R['memory_gb'], R['disk_gb'] = round(memory()), round(shutil.disk_usage(ROOT).free / 1e9); log('memory', R['memory_gb'], 'GB, disk free', R['disk_gb'], 'GB')
if not DRY and (R['memory_gb'] < 40 or R['disk_gb'] < 125): end('SLOW_HOST: too little memory or disk', 19)
''')
i = s.index("C = json.load(open(f'{KIT}/RUN.json')); K2 ="); j = s.index("t = time.time(); late = False\n", i); s = s[:i] + """C = json.load(open(f'{KIT}/RUN.json')); K3 = at(C['code2']); PK = at(C['pack']); P4N = f'{ROOT}/real2_p4'.replace('//', '/'); all(md5(at(p)) == h for p, h in C['pins'].items()) or end('FAIL_CODE', 15); md5(f'{KIT}/LIST_REAL2.json') == C['list2_md5'] or end('FAIL_CODE: the list', 15); os.path.exists(P4N) and end('FAIL_TREE: the Paris 4 pack is there already', 14)
E0 = dict(os.environ, LE_DIALS=at(C['dials']), PROXY_GB='28', PYTHONDONTWRITEBYTECODE='1'); READY = os.environ.get('P4_READY'); R['pack_from'] = READY or 'own download'          # P4_READY: a folder p4pack.py filled on another machine; it is copied and every window's md5 checked
def off(why): [p.kill() for p in J.values() if p.poll() is None]; end(why, 19)
if not READY and not DRY:
    q = subprocess.run([PY, '-B', PK, 'speed', f'{KIT}/LIST_REAL2.json'], env=dict(os.environ, MIN_MBS=str(C['min_mbs'])), capture_output=True, text=True, timeout=300); R['speed'] = q.stdout.strip()[-200:]; log(R['speed'])
    if q.returncode: off('SLOW_HOST: download')
J['p4'] = subprocess.Popen([PY, '-B', PK, 'copy', READY, C['list2_md5'], P4N] if READY else [PY, '-B', PK, 'fetch', f'{KIT}/LIST_REAL2.json', C['list2_md5'], P4N], env=dict(os.environ, PROCS=str(int(max(2, min(24, R['cores'] - 1)))), FETCH_MINUTES=str(C['fetch_minutes']), PYTHONDONTWRITEBYTECODE='1'), stdout=open(f'{OUT}/logs/p4.txt', 'w'), stderr=subprocess.STDOUT)
""" + s[j:]
r("if time.time() - t > 1080:", "if time.time() - t > max(1080, 60 * C['fetch_minutes'] + 300):"); r("print(open(f'{OUT}/logs/new.txt').read()[-3000:], flush=True)", "print(open(f'{OUT}/logs/p4.txt').read()[-3000:], flush=True)")
r("os.path.exists(f'{NEW}/FETCHED.json') and shutil.copyfile(f'{NEW}/FETCHED.json', f'{OUT}/out/FETCHED.json')\n", "os.path.exists(f'{P4N}/FETCHED.json') and shutil.copyfile(f'{P4N}/FETCHED.json', f'{OUT}/out/FETCHED_P4.json')\n")
r("[PY, '-B', K2, 'train', NEW, f'{OUT}/out', str(C['K']), str(START), *C['arms']], cwd=os.path.dirname(K2)", "[PY, '-B', K3, 'train', P4N, '-', f'{OUT}/out', str(C['K']), str(START), *C['arms']], cwd=os.path.dirname(K3)")
r("BUDGET = left() - 2;", "BUDGET = left() - 12;"); r("# 2 minutes for saving and md5s", "# 12 minutes for saving and md5s: writing the big reader took nine on BIG1's machine 512 (the judge 06:31:32)")
open('code/pod_real2.py', 'w').write(s); print('pod_real2.py', hashlib.md5(s.encode()).hexdigest())
