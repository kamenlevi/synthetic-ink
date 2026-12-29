"""
Bands (factor on F_T', octaves): FAINT 2^[-0.5, +0.5], MEDIUM 2^[+0.5, +1.5], STRONG 2^[+1.5, +2.5], BROAD 2^[-0.5, +2.5] (all log-uniform within the band; the band's own law), MATCHED const 1;
  KNOWN-BAD: FAINT_SHIFT = FAINT moved up 0.3 octave (2^[-0.2, +0.8]), audited against FAINT's law: it must be flagged.
Per band, over batches k < K (the dial installed on the same built objects, removed after; Phased(MixB)), from train3arms15's LOG:
  
  DRAW AUDIT: per painted view's factor, quartiles vs the band law's quartiles lo x (hi / lo)^(.25 / .5 / .75), each within 10 % ((266) / (259) 4 (3)'s draw audit); per canonical item the draw is exact by construction;
  ACHIEVED: audit_p4t c64e7381's G8 (ratio form vs MATCHED, (265) B) and the per-letter dose quartiles, reported.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = 'LABS/first_painters/code/proxy4/next'; MR = 'LABS/p4mirror/code'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{HERE}/audit_p4t.py': 'c64e7381051fd8bc0768ec492a720f51', f'{HERE}/dial_bright.py': 'a61962633a9c29e2fc88ae1106a28c9c', f'{MR}/train3p4fm.py': '90eac3cc63b530ce6b7e972fc022aced'}
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path[:0] = [HERE, NX, MR]
import numpy as np, cv2
F_TP = 1.034
BANDS = {'MATCHED': ('const', 1.0), 'FAINT': ('logu', 2 ** -0.5, 2 ** 0.5), 'MEDIUM': ('logu', 2 ** 0.5, 2 ** 1.5), 'STRONG': ('logu', 2 ** 1.5, 2 ** 2.5), 'BROAD': ('logu', 2 ** -0.5, 2 ** 2.5), 'FAINT_SHIFT': ('logu', 2 ** -0.2, 2 ** 0.8)}
LAW = dict(BANDS, FAINT_SHIFT=BANDS['FAINT'])
def law_q(m): return [1.0] * 3 if m[0] == 'const' else [float(m[1] * (m[2] / m[1]) ** q) for q in (.25, .5, .75)]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'out')]; p.add_argument('--cfile', required=True); p.add_argument('--afile', default=None); p.add_argument('--k', type=int, default=100); p.add_argument('--seed', type=int, default=511); p.add_argument('--per', default='item', choices=['item', 'use']); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    import audit_p4t as AU, dial_bright as DB
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fm as FM; sys.argv = _argv
    X15, A = FM.X15, FM.A; s = a.seed; c = '0B'; a.todo = f'PUBFC:{s}'; t0 = time.time(); cgx, px, a2, run = A.frozen(); FM.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
    z, info = FM.build(a, px, a2, c, s, sp, 'P4A'); ink = info['ink']; F0 = X15.F_FE3; print('built mirror PUBF-C-M objects; F_FE3', F0, round(time.time() - t0), 's', flush=True)
    O = dict(tool='bands_audit.py', per=a.per, anchor_F=F_TP, seed=s, k=a.k, bands={}, code={'bands_audit.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()})
    for nm, m in BANDS.items():
        d = DB.Dial(X15, ink, F_TP, s, [m], per=a.per, force=True); d.log = 10 ** 9; zz = d.install(z); clip = [0, 0]; rows = []
        for k in range(a.k):
            X15.LOG = []; zz.at(k); E = X15.LOG; X15.LOG = None
            for e in E:
                B = np.asarray(e['B'], np.int16)
                for R_, K_, r_ in ((e['ua'], e['Ka'], e['s']), (e['ub'], e['Kb'], e['sb'])):
                    R = np.asarray(R_, np.int16); P = R != B; clip[0] += int((P & (R == 255)).sum()); clip[1] += int(P.sum()); o = AU.view(e['B'], R_, K_, r_, e['box']); o.update(place=str(e['w'])); rows.append(o)
        d.uninstall(); X15.F_FE3 == F0 or sys.exit('REFUSED: F_FE3 not restored')
        f = np.array([r['factor'] for r in d.rows]); fq = [float(np.percentile(f, q)) for q in (25, 50, 75)]; lq = law_q(LAW[nm]); rel = [x / y - 1 for x, y in zip(fq, lq)]; S = AU.summary(rows)
        O['bands'][nm] = dict(mode=list(m), law=list(LAW[nm]), F_range=[F_TP * (m[1] if m[0] != 'const' else 1), F_TP * (m[2] if m[0] != 'const' else 1)], clip255_share=clip[0] / max(clip[1], 1), clip_px=clip, clip_PASS=clip[0] / max(clip[1], 1) <= 0.05,
                              factor_q=fq, law_q=lq, rel=rel, draw_PASS=all(abs(x) <= 0.10 for x in rel), views=len(f), G8=S['G8'], G8_quartiles=S['G8_quartiles'], G5=S['G5'])
        print(nm, 'clip', round(O['bands'][nm]['clip255_share'], 4), 'draw q rel', [round(x, 3) for x in rel], 'G8', round(S['G8'], 4), round(time.time() - t0), 's', flush=True)
    g0 = O['bands']['MATCHED']['G8']
    for nm in O['bands']: O['bands'][nm]['G8_ratio_vs_MATCHED'] = O['bands'][nm]['G8'] / g0
    O['known_bad_flagged'] = not O['bands']['FAINT_SHIFT']['draw_PASS']; O['PASS'] = all(O['bands'][q]['draw_PASS'] for q in BANDS if q != 'FAINT_SHIFT') and O['known_bad_flagged']; O['clip_all_PASS'] = all(O['bands'][q]['clip_PASS'] for q in BANDS); O['sec'] = time.time() - t0
    json.dump(O, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out); print('BANDS', 'draw audit PASS' if O['PASS'] else 'FAIL', 'known-bad flagged', O['known_bad_flagged'], 'clip<=5% all', O['clip_all_PASS'], a.out, md5f(a.out), flush=True)
