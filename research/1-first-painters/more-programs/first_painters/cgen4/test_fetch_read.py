""""""
import sys, os, json, subprocess, shutil; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, cg4, check
S = os.path.dirname(os.path.dirname(H)); T = sys.argv[1]; FO = json.load(open(f'{S}/data/cgen4/pack_v1/FOLDS.json'))['fold_of_segment']; V = {v: i for i, v in enumerate(check.VERS)}; I = {s: i for i, s in enumerate(check.SC)}; m5 = cg4.md5f
PINS = json.loads(open(f'{S}/data/cgen4/cloud_kern/ka_cgen4.py').read().split('PINS = ')[1].split('\n')[0].replace("'", '"'))
def make(name, paste=True, ring=1., ink=True, plant=True, texC=1., ctl=.2, mem=1., step=10000, status='OK', breakmd5=False, hole=False):
    K = f'{T}/{name}/cgen4'; shutil.rmtree(f'{T}/{name}', ignore_errors=True); os.makedirs(f'{K}/check'); r = np.random.default_rng(1); ly = np.exp(-.5 * ((np.arange(17) - 8) / 3.) ** 2) * 10
    for f in (0, 1):
        os.makedirs(f'{K}/fold{f}'); torch.save(dict(ema=dict(w=torch.ones(3)), step=step, cfg=dict(ch=(64, 128, 192, 256), fold=f, steps=10000, seed=20261215, segs=sorted(s for s in FO if FO[s] == f), cg4_md5=PINS['cg4.py'], train_md5=PINS['train.py'])), f'{K}/fold{f}/final.pt')
        open(f'{K}/fold{f}/train_log.jsonl', 'w').write('\n'.join(json.dumps(dict(step=s, loss=1 + 100 / s, neg=1., pos=1., t_lo=1., t_hi=1., gn=1., s_per_step=1., gpu_gb=9)) for s in range(50, 10001, 50) if not (hole and s == 500)))
        sg = sorted(s for s in FO if FO[s] == 1 - f); n = 150; st = np.repeat(check.BINS, n); seg = np.array([sg[i % len(sg)] for i in range(3 * n)]); N = len(st); pr = r.normal(0, 1, (N, 8, 17)); sc = np.exp(r.normal(3, .02, (N, 8, len(check.SC))))
        for v in ('real',) + (('gen',) if ink else ()) + (('tp',) if plant else ()): pr[:, V[v]] += ly
        for s in ('mean', 'q1', 'q99', 'q999', 'empty_bins', 'zero', 'sat'): sc[:, :, I[s]] = r.normal(0, 1, (N, 8))
        sc[:, V['blank0'], I['ring_grad']] *= ring; sc[:, V['tp'], I['band1-2']] *= texC; cn = lambda d: np.c_[r.normal(d, 1, N), r.normal(0, 1, N)]; ix = np.concatenate([np.nonzero(st == b)[0][:40] for b in check.BINS])
        np.savez(f'{K}/check/ROWS_{f}.npz', prof=pr, sc=sc, st=st, seg=seg, bseg=seg, meta='[]', fold=f, dry=False, ckpt_md5=m5(f'{K}/fold{f}/final.pt'), ckpt_step=10000, gen_steps=32, check_md5=PINS['check.py'], cnn_blank0=cn(0), cnn_blank0t=cn(0), cnn_paste=cn(1.5 if paste else 0), cnn_gen=cn(0), mem_idx=ix, mem_gen=r.normal(mem, .02, 120), mem_real=r.normal(1, .02, 120), mem_ctl=r.normal(ctl, .02, 10))
    o = {os.path.relpath(p, K): m5(p) for d, _, fs in os.walk(K) for p in (f'{d}/{q}' for q in fs) if p.endswith(('.pt', '.npz'))}
    if breakmd5: o['fold0/final.pt'] = '0' * 32
    json.dump(dict(status=status, pins=PINS, out_md5=o, train_rc={'0': 0, '1': 0}, total_s=60), open(f'{K}/RESULT_CGEN4.json', 'w')); return f'{T}/{name}'
def run(name, want, absent=(), **k):
    d = make(name, **k); o = f'{d}/OUT.json'; p = subprocess.run([sys.executable, '-I', f'{H}/fetch_read.py', d, o], capture_output=True, text=True); W = json.load(open(o)) if os.path.exists(o) else {}; t = p.stdout
    ok = want(W) and all(('\n' + x + '. ') not in t and not any(q.startswith(x) for q in W.get('checks', {})) for x in absent); print('ok  ' if ok else 'BAD ', name, W.get('verdicts'), W.get('withheld'), str(W.get('status'))[:90], 'all_pass', W.get('all_pass'))
    if not ok: print(t[-3000:], p.stderr[-2000:])
    return ok
vd = lambda **e: lambda W: all(W['verdicts'].get(k, '').startswith(v) for k, v in e.items()) and W['all_pass'] == (list(e.values()) == ['PASS'] * 4)
R = [run('good', vd(A='PASS', B='PASS', C='PASS', D='PASS')), run('no_paste', vd(A='UNINF'), 'BCD', paste=False), run('ring', lambda W: W['verdicts']['A'] == 'FAIL' and 'A taper' in W['checks'] and W['taper_passes_A'] and W['verdicts']['B'].startswith('bars met') and not W['all_pass'], ring=1.1),
     run('no_ink', vd(A='PASS', B='FAIL'), 'CD', ink=False), run('no_plant', vd(A='PASS', B='PASS', C='FAIL'), 'D', plant=False), run('c_texture', vd(A='PASS', B='PASS', C='FAIL', D='PASS'), texC=1.3), run('d_control', vd(D='UNINF'), ctl=1.), run('memorised', vd(A='PASS', B='PASS', C='PASS', D='FAIL'), mem=.8),
     run('unfinished', lambda W: W['status'].startswith('STOP') and not W['all_pass'], 'ABCD', step=9000), run('wall', lambda W: 'wall guard' in W['status'], 'ABCD', status='WALL_GUARD'), run('md5', lambda W: 'missing or changed' in W['status'], 'ABCD', breakmd5=True), run('log_hole', lambda W: 'gaps' in W['status'], 'ABCD', hole=True)]
print('TEST_FETCH_READ', 'PASS' if all(R) else 'FAIL', f'{sum(R)}/{len(R)}'); sys.exit(not all(R))
