"""macL3.py = macL2.py bfb7761d WITHOUT any 3d run (the judge the test rules(b)): only 2 length runs of HL (9,600 and 19,200 steps), training loss only, report-only, then it ends. It waits for the checker's GO line and for macL2's running run to finish, stops macL2 by its PID and takes over. Below, macL2's text:
macL.py 637eb161 for the case A2 closed networks S and L ((35)): the 3D stem HL alone, so 3b-L = 3 runs, 3d-L = 12 runs, no 3c, and 3b's length = HL's own need (length3.need, unchanged). Nothing else changed.
A3's width-L steps on the Mac GPU (our order via the lead 23:15; the judge (35b)(4), (36)(c)). VENUE, declared before any run: the Mac (MPS, full precision) for 3b at width L, 3c at width L and 3d at width L (= step d2, seeds 14-16). None of these steps runs on a rented GPU.

Order: A2's filed read exists -> 3b-L (6 runs, training loss only) -> its pick by the filed rule -> [only if A2 selected width L: 3c-L, 24 runs] -> 3d-L, 24 runs, both readers. Code, labels, split, fetch list: the SAME kits as the rented runs (code3.bin, md5s checked), same length3.py / real3.py commands, only --device mps.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import night as N; import numpy as np, cv2
R = N.R; TEST = '--test' in sys.argv; M = f'{R}/data/night/macL' if not TEST else 'TMP'; T9 = 'DISK/prizes_renders/the painter lab/macL_win'; Q = 'TOOLS/prizes/gpuq/1-factory_a3macL'; KL, KR = f'{R}/data/a3speed/kit_len_v4', f'{R}/data/a3speed/kit_real_v3'; KM = {KL: '6c076a7d3ea2ca034598451c854bc409', KR: '8f0f73f2d5def9129e85cf4d1d41d95a'}; PACK = f'{R}/data/cgen5/pack'; NETS = ('HL',); DEV = 'cpu' if TEST else 'mps'; md5 = N.md5
def say(t, ext=False): N.wake('MAC LANE, width L: ' + t, ext) if not TEST else print(t, flush=True)
def unpack(K, W, step):
    """the same steps as podrun.py, for the same files"""
    assert md5(f'{K}/MANIFEST.json') == KM[K]; J = json.load(open(f'{K}/MANIFEST.json')); assert all(md5(f'{K}/{n}') == h for n, h in J.items()); [os.makedirs(q, exist_ok=True) for q in (f'{W}/sel', f'{W}/logs')]; zipfile.ZipFile(f'{K}/code3.bin').extractall(W); L = np.load(f'{K}/LABELS3.npz')
    for k, d, s in ([('0', W, '')] if step == 'b' else [('0', W, '_0'), ('1', W, '_1'), ('s', f'{W}/sel', '_s')]): o = L[f'o{s}']; t = L[f't{s}']; np.save(f'{d}/t_{k}.npy', np.stack([cv2.imdecode(t[a:b], cv2.IMREAD_GRAYSCALE) for a, b in zip(o[:-1], o[1:])])); np.save(f'{d}/pap_{k}.npy', L[f'pap{s}'])
    assert all(md5(f"{W}/{'sel/' if n.endswith('_s.npy') else ''}{n}") == h for n, h in json.load(open(f'{K}/UNPACKED.json')).items()), 'labels'
    for a, b in [(q, q) for q in ('MANIFEST_V5.json', 'STORES.json', 'SPLIT3.json')] + ([] if step == 'b' else [('LIST_ea1.json', 'LIST_ea1.json'), ('SEL_MANIFEST.json', 'sel/MANIFEST_V5.json'), ('SEL_STORES.json', 'sel/STORES.json')]): shutil.copyfile(f'{K}/{a}', f'{W}/{b}')
    assert all(md5(f'{W}/code/{n}') == h for n, h in json.load(open(f'{K}/CODE.json')).items()), 'code'; wl(K, f'{W}/win'); step == 'b' or os.path.lexists(f'{W}/sel/win') or os.symlink(f'{W}/win', f'{W}/sel/win')
def wl(K, d):
    """the listed public TRAIN windows, cut out of the Mac's own pack instead of downloaded; every md5 as in the fetch list"""
    os.makedirs(T9, exist_ok=True); os.makedirs(d, exist_ok=True); S = json.load(open(f'{PACK}/STORES.json'))['stores']; mm = {}
    for w in json.load(open(f'{K}/FETCH3_LIST.json'))['windows'][:2 if TEST else None]:
        p = f"{T9}/{w['win']}.npy"
        if not os.path.exists(p):
            s, i = S[w['win']]; v = np.array(mm.setdefault(s, np.load(f'{PACK}/sv_{s}.npy', mmap_mode='r'))[i]); assert hashlib.md5(v.tobytes()).hexdigest() == w['md5'], w['win']; np.save(p[:-4] + '.part.npy', v); os.replace(p[:-4] + '.part.npy', p)
        q = f"{d}/{w['win']}.npy"; os.path.lexists(q) or os.symlink(p, q)
def red(): return int(subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True, text=True).stdout or 1) >= 4
def job(W, tag, cmd, mins, out):
    """one run under one gpuq grant; True = its output file exists"""
    if os.path.exists(out): return
    while red(): hold(); time.sleep(120)
    hold(); open(f'{Q}.req', 'w').write(f'need_mb=9000 max_min={mins} alone=0 who=the painter lab what=A3 width L {tag}\n')
    try:
        while not os.path.exists(f'{Q}.go'): hold(); time.sleep(5)
        with open(f'{W}/logs/{tag}.txt', 'w') as h: p = subprocess.Popen(cmd + ['--go', f'{Q}.go'], stdout=h, stderr=subprocess.STDOUT, env=dict(os.environ, A3_KIT=W, PROXY_GB='14', OMP_NUM_THREADS='2'))
        t = time.time(); why = None
        while p.poll() is None:
            time.sleep(15)
            if red(): why = 'memory pressure RED'
            elif (time.time() - t) / 60 > mins - 2: why = 'over its time limit'
            if why: p.terminate(); p.wait(); break
    finally: os.path.exists(f'{Q}.req') and os.rename(f'{Q}.req', f'{M}/last.req')                      # taking the request away frees the slot
    if why == 'memory pressure RED': say(f'{tag} stopped: {why}; tried again in 10 min -> the lead'); time.sleep(600); return job(W, tag, cmd, mins, out)
    if p.returncode or not os.path.exists(out): x = open(f'{W}/logs/{tag}.txt').read(); e = re.findall(r'^([A-Za-z_][\w.]*(?:Error|Exception|Exit))\b', x, re.M); raise N.Stop(f'{tag} failed, rc {p.returncode}, {why or (e or ["unknown"])[-1]} (full text only in its own log)')
def hold():
    if os.path.exists(f'{M}/STOP'): raise N.Stop('STOP file')
    N.stopped()
def ok():
    """the checker's line: GO a3-mac-len: code macL3.py <md5 of this file>"""
    g = r'\d\d:\d\d \[the judge\] -> [^:]*: the checker[^:]*: GO a3-mac-len: code macL3\.py ' + md5(os.path.abspath(__file__)) + r'\b'; return any(re.match(g, l) for l in open(N.EX, errors='replace'))
def take():
    """macL2 may finish its running length run; then it is stopped by PID, with the run it has just begun"""
    q = lambda p: subprocess.run(['ps', '-p', str(p), '-o', 'command='], capture_output=True, text=True).stdout; old = int(open(f'{M}/PID_L2').read())
    while 'proxy4/macL2.py' in q(old) and not os.path.exists(f'{M}/out/LEN_HL_9600.json'): hold(); time.sleep(20)
    if 'proxy4/macL2.py' in q(old):
        k = [int(x.split()[0]) for x in subprocess.run(['ps', '-Ao', 'pid=,ppid='], capture_output=True, text=True).stdout.splitlines() if x.split()[1] == str(old)]; os.kill(old, 15); time.sleep(2); [os.kill(c, 15) for c in k if 'length3.py' in q(c)]; time.sleep(3)
        if os.path.exists(f'{Q}.req'): os.rename(f'{Q}.req', f'{M}/old_L2.req')
        time.sleep(30)
    open(f'{M}/PID', 'w').write(str(os.getpid()))
def main():
    os.makedirs(M, exist_ok=True); open(f'{M}/PID_L3', 'w').write(str(os.getpid()))
    while not (N.have() and ok()): hold(); time.sleep(20)
    take()
    B, O = f'{M}/w_b', f'{M}/out'; os.makedirs(O, exist_ok=True); unpack(KL, B, 'b'); PY = N.PY; P = f'{B}/code/proxy4'; say(f'length runs of HL only, 2 runs, training loss only, report-only ((37b)); no 3d run is ever made here', True)
    for s in (9600, 19200):                                                                 # 38,400 is left out: 12.6 h, over the 7 h limit of one grant, and report-only anyway
        for n in NETS: job(B, f'LEN_{n}_{s}', [PY, '-B', f'{P}/length3.py', B, f'{B}/SPLIT3.json', f'{O}/LEN_{n}_{s}.json', n, str(s), '--device', DEV], 420, f'{O}/LEN_{n}_{s}.json')
    o = {g: json.load(open(f'{O}/LEN_HL_{g}.json')) for g in (9600, 19200)}; say('length runs of HL done, report-only: training-loss progress ' + ', '.join(f'{v["progress"]:.3f} at {k:,} steps' for k, v in o.items()) + f' (HS: .350, .445); {o[19200]["ms_per_step"]:.0f} ms a step on the Mac. No 3d run is made. The lane ends', True)
if __name__ == '__main__':
    if TEST: unpack(KL, f'{M}/w_b', 'b'); print('OK', len(os.listdir(T9)), 'red', red(), 'go', ok()); sys.exit()
    try: main()
    except N.Stop as e: say(f'STOPPED: {e} -> the painter lab first, then the lead'); sys.exit(1)
    except Exception as e: say(f'STOPPED by a script error: {type(e).__name__} {e} -> the painter lab first, then the lead'); raise
