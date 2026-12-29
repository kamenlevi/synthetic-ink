"""rrcheck.py on made-up scores: sound -> PASS; one cell shifted in the 8 new repeats only -> FAIL; small bias in one cell -> PASS with REACHED blocked"""
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import shutil
def world(name, shift):
    D = f'{HERE}/mockrr_{name}'; os.makedirs(D); r = np.random.default_rng(1)
    for h in ('P4A', 'P4B'):
        n = 600; np.savez(f'{D}/F_REAL_{h}.npz', place=np.array([f'p{i % 60}' for i in range(n)]))
        for v, S in (('near', range(4)), ('RRX', range(4, 12))):
            T = []; R = {}
            for fr in ('crop', 'window'):
                for s in S:
                    o = r.permutation(n).tolist(); t = dict(id=f'RR|{fr}|{s}', A=f'{D}/F_REAL_{h}.npz', B=f'{D}/F_REAL_{h}.npz', ia=o[:300], ib=o[300:], fam=['cnn']); T.append(t); y = np.r_[np.zeros(300), np.ones(300)]; q = np.empty(600); q[y == 0] = (np.arange(300) + .5) / 300; q[y == 1] = (np.arange(300) + .5) / 300; R[t['id']] = q + y * shift(h, fr, s)          # equal grids: AUC .5 + shift, no scatter
            json.dump(dict(tasks=T), open(f'{D}/TASKS_{h}_{v}.json', 'w')); np.savez(f'{D}/P_cnn_{h}_{v}_0.npz', tasks_md5=md5f(f'{D}/TASKS_{h}_{v}.json'), **R)
    p = subprocess.run([sys.executable, '-I', '-B', f'{HERE}/rrcheck.py', f'mockrr_{name}', 'near'], capture_output=True, text=True); J = json.load(open(f'{D}/RRCHECK.json')); shutil.rmtree(D); return p.returncode, J['PASS'], {k: c['blocked_word'] for k, c in J['cells'].items() if c['blocked_word']}
a = world('ok', lambda h, f, s: .005 * (-1) ** s); b = world('new', lambda h, f, s: -.036 * (h == 'P4A' and f == 'window' and s >= 4) + .04 * (h == 'P4A' and f == 'window' and s < 4)); c = world('bias', lambda h, f, s: -.02 * (h == 'P4B' and f == 'crop')); d = world('up', lambda h, f, s: .02 * (h == 'P4B' and f == 'crop'))
print(a, b, c, d, sep='\n'); print('TEST', 'PASS' if a == (0, True, {}) and b[:2] == (1, False) and c == (0, True, {'P4B cnn crop': 'REACHED'}) and d == (0, True, {'P4B cnn crop': 'NOT REACHED'}) else 'FAIL')
