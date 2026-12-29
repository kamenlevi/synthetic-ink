"""

  plus the audit-only COLLAPSED (logu 1 1) and the known-bad FAINT_SHIFT (2^[-0.2, +0.8], audited against FAINT's law). Each: Dial(X15, ink, 1.034, seed, modes, switch, per='use', force=True) on the same built objects, removed after.
Per mode, over batches k < K (Phased(MixB).at(k)), slot md5s (x and y of every slot) and train3arms15's LOG:
  IDENTITY: COLLAPSED's slot md5s == MATCHED's, every slot, every k < K (byte for byte). Also CURRIC's k < switch == BROAD's (phase 0 is BROAD byte for byte).
  DRAW AUDIT (rendered): per painted view's logged factor, quartiles vs the law's quartiles lo x (hi / lo)^(.25 / .5 / .75), each within 10 %; CURRIC per phase (phase 0 vs BROAD's law, phase 1 vs FAINT's); MATCHED: every factor == 1.
  
  CLIP: share of painted px (|rendered - bare| > 0) at 255 in the rendered tile; <= 5 % per mode ((267)).
  KNOWN-BAD: FAINT_SHIFT's rendered draw audit against FAINT's law must FAIL (flagged).
  ACHIEVED (reported, no gate): audit_p4t c64e7381's G8 per mode and its ratio to MATCHED ((265) B).
PASS = identity (both) and every draw audit (rendered and schedule) for MATCHED / BROAD / FAINT / CURRIC, and the known-bad flagged; clip reported with its own PASS.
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
TOL = 0.10; POD_STEPS = 19200
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
def slots(b): return [(h(b[0][j]), h(b[1][j])) for j in range(len(b[0]))]
def law_q(m): return [1.0] * 3 if m[0] == 'const' else [float(m[1] * (m[2] / m[1]) ** q) for q in (.25, .5, .75)]
def qgate(f, law):
    f = np.asarray(f, float); fq = [float(np.percentile(f, q)) for q in (25, 50, 75)]; lq = law_q(law); rel = [x / y - 1 for x, y in zip(fq, lq)]
    ok = bool(np.all(f == law[1])) if law[0] == 'const' else all(abs(x) <= TOL for x in rel)
    return dict(n=int(len(f)), factor_q=fq, law_q=lq, rel=rel, PASS=ok)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'out')]; p.add_argument('--cfile', required=True); p.add_argument('--afile', default=None)
    p.add_argument('--bands', required=True); p.add_argument('--bands-md5', required=True); p.add_argument('--k', type=int, default=200); p.add_argument('--seed', type=int, default=511); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); md5f(a.bands) == a.bands_md5 or sys.exit('REFUSED: band file md5')
    BF = json.load(open(a.bands)); F_TP = float(BF['anchor_F_TP']); SW = a.k // 2; T = lambda m: tuple(m)
    MODES = {q: ([T(m) for m in BF['modes'][q]['modes']], BF['modes'][q]['switch']) for q in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC')}
    MODES['COLLAPSED'] = ([T(m) for m in BF['audit_only']['COLLAPSED']['modes']], None); MODES['FAINT_SHIFT'] = ([T(m) for m in BF['audit_only']['FAINT_SHIFT']['modes']], None)
    BRD, FNT = MODES['BROAD'][0][0], MODES['FAINT'][0][0]; MODES['CURRIC'][0] == [BRD, FNT] or sys.exit('REFUSED: CURRIC is not BROAD then FAINT')
    LAWS = {'MATCHED': [MODES['MATCHED'][0][0]], 'COLLAPSED': [MODES['COLLAPSED'][0][0]], 'BROAD': [BRD], 'FAINT': [FNT], 'CURRIC': [BRD, FNT], 'FAINT_SHIFT': [FNT]}
    import audit_p4t as AU, dial_bright as DB
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fm as FM; sys.argv = _argv
    X15, A = FM.X15, FM.A; s = a.seed; c = '0B'; a.todo = f'PUBFC:{s}'; t0 = time.time(); cgx, px, a2, run = A.frozen(); FM.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
    z, info = FM.build(a, px, a2, c, s, sp, 'P4A'); ink = info['ink']; F0 = X15.F_FE3; print('built mirror PUBF-C-M objects; F_FE3', F0, round(time.time() - t0), 's', flush=True)
    O = dict(tool='bands2_audit.py', filed='(271) e1bfa33f', bands_file=os.path.abspath(a.bands), bands_md5=a.bands_md5, anchor_F=F_TP, seed=s, k=a.k, audit_switch=SW, pod_switch=BF['modes']['CURRIC']['switch'], modes={},
             code={'bands2_audit.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()}); SL = {}; vpb = 0
    for nm in ('MATCHED', 'COLLAPSED', 'BROAD', 'FAINT', 'CURRIC', 'FAINT_SHIFT'):
        ms, _sw = MODES[nm]; d = DB.Dial(X15, ink, F_TP, s, ms, switch=(SW if len(ms) == 2 else None), per='use', force=True); d.log = 10 ** 9; zz = d.install(z); clip = [0, 0]; rows = []; SL[nm] = []
        for k in range(a.k):
            X15.LOG = []; b = zz.at(k); E = X15.LOG; X15.LOG = None; SL[nm].append(slots(b))
            for e in E:
                B = np.asarray(e['B'], np.int16)
                for R_, K_, r_ in ((e['ua'], e['Ka'], e['s']), (e['ub'], e['Kb'], e['sb'])):
                    R = np.asarray(R_, np.int16); P = R != B; clip[0] += int((P & (R == 255)).sum()); clip[1] += int(P.sum()); o = AU.view(e['B'], R_, K_, r_, e['box']); o.update(place=str(e['w'])); rows.append(o)
        d.uninstall(); X15.F_FE3 == F0 or sys.exit('REFUSED: F_FE3 not restored'); 'use' not in vars(ink) or sys.exit('REFUSED: ink.use not removed')
        nk = {}
        for r in d.rows: nk[r['k']] = nk.get(r['k'], 0) + 1
        vpb = max(vpb, max(nk.values())); S = AU.summary(rows)
        draw = [qgate([r['factor'] for r in d.rows if r['phase'] == ph], LAWS[nm][ph]) for ph in range(len(LAWS[nm]))]
        O['modes'][nm] = dict(modes=[list(m) for m in ms], laws=[list(m) for m in LAWS[nm]], switch=(SW if len(ms) == 2 else None), info=d.info(), views=len(d.rows), views_per_batch_max=max(nk.values()),
                              draw_rendered=draw, draw_PASS=all(x['PASS'] for x in draw), clip255_share=clip[0] / max(clip[1], 1), clip_px=clip, clip_PASS=clip[0] / max(clip[1], 1) <= 0.05, G8=S['G8'], G8_quartiles=S['G8_quartiles'], G5=S['G5'])
        print(nm, 'clip', round(O['modes'][nm]['clip255_share'], 5), 'draw', [[round(x, 3) for x in q['rel']] + [q['n']] for q in draw], 'G8', round(S['G8'], 4), round(time.time() - t0), 's', flush=True)
    g0 = O['modes']['MATCHED']['G8']
    for nm in O['modes']: O['modes'][nm]['G8_ratio_vs_MATCHED'] = O['modes'][nm]['G8'] / g0
    bad = [k for k in range(a.k) if SL['COLLAPSED'][k] != SL['MATCHED'][k]]; badc = [k for k in range(SW) if SL['CURRIC'][k] != SL['BROAD'][k]]
    O['identity_collapsed'] = dict(PASS=not bad, batches=a.k, first_fails=bad[:20]); O['identity_curric_phase0'] = dict(PASS=not badc, batches=SW, first_fails=badc[:20])
    O['identity_matched_vs_broad_differ'] = sum(SL['MATCHED'][k] != SL['BROAD'][k] for k in range(a.k))
    sch = {}
    for sd in BF['seeds']:
        for nm in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC'):
            ms, psw = MODES[nm]; psw = psw if len(ms) == 2 else 10 ** 12; F = {0: [], 1: []}
            for k in range(POD_STEPS):
                ph = 0 if k < psw else 1
                for n in range(vpb): F[ph].append(DB.factor(ms[ph], sd, -1, ph, (k, n)))
            sch[f'{nm}:{sd}'] = [qgate(F[ph], LAWS[nm][ph]) for ph in range(len(LAWS[nm]))]
    O['draw_schedule'] = dict(steps=POD_STEPS, views_per_batch=vpb, seeds=BF['seeds'], results=sch, PASS=all(x['PASS'] for v in sch.values() for x in v))
    O['known_bad_flagged'] = not O['modes']['FAINT_SHIFT']['draw_PASS']
    O['PASS'] = O['identity_collapsed']['PASS'] and O['identity_curric_phase0']['PASS'] and all(O['modes'][q]['draw_PASS'] for q in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC')) and O['draw_schedule']['PASS'] and O['known_bad_flagged']
    O['clip_all_PASS'] = all(O['modes'][q]['clip_PASS'] for q in O['modes']); O['sec'] = time.time() - t0
    json.dump(O, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
    print('BANDS2', 'PASS' if O['PASS'] else 'FAIL', 'identity', O['identity_collapsed']['PASS'], O['identity_curric_phase0']['PASS'], 'schedule', O['draw_schedule']['PASS'], 'known-bad flagged', O['known_bad_flagged'], 'clip<=5% all', O['clip_all_PASS'], a.out, md5f(a.out), flush=True)
